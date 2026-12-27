# -*- coding: utf-8 -*-
"""Audio streaming: playback, local recording, and remote (TCP) streams.

They run on sounddevice, an optional dependency (``pip install "kudio[audio]"``)
imported only when a stream or recorder is created, so the package can be used
for offline processing without any audio hardware. Every device index here is
sounddevice's, the one :func:`kudio.list_devices` prints.
"""
from __future__ import annotations

import logging
import socket
import threading
import wave
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

from kudio._paths import given_path
from kudio._numbers import count, flag, within
from kudio._samples import as_float, channels_last
from kudio.core._policy import warn
from kudio.core.buffer import AudioBuffer
from kudio.core.io import (PathLike, _check_rate, _put_in_place, _read_native, _reason,
                           check_file)
from kudio.exceptions import DeviceError
from kudio.util import check as _check
from kudio.util.check import CheckDevice

__all__ = [
    'wave_decode',
    'wave_encode',
    'play_audio',
    'record',
    'Recorder',
    'RemoteStreamReader',
    'LocalStreamReader',
    'StreamRecorder',
    'PA_FLOAT32',
    'PA_INT16',
]

log = logging.getLogger(__name__)


def record(seconds: float, sr: int = 16000, channels: int = 1,
           device: Optional[int] = None) -> np.ndarray:
    """Blocking record for *seconds* via sounddevice. Requires
    ``kudio[audio]``.

    :param seconds: how long to record.
    :param sr: the rate, in Hz; 16000 by default.
    :param channels: how many channels, 1 by default.
    :param device: an index from :func:`kudio.list_devices`, the same
        numbering :class:`kudio.CheckDevice` and the streaming classes use.
        Omitted, it is the input :meth:`kudio.CheckDevice.default_input`
        names: the system's default input, or with none, the last input that
        opens and starts.
    :returns: float32 samples, shape ``(n,)`` for mono else
        ``(n, channels)``.
    :raises DeviceError: when the device does not record, with its index, or
        when no input is given and none starts.
    :raises ValueError: for *seconds* that are not a number of 0 or more, an
        *sr* that is not a positive whole rate and *channels* that are not a
        whole number of 1 or more.
    :raises DependencyError: when sounddevice is not there.

    >>> y = kudio.record(2.0, sr=16000)                  # doctest: +SKIP
    >>> y.shape                                          # doctest: +SKIP
    (32000,)
    """
    from kudio.util.check import _sounddevice
    sr = _check_rate(sr, where='record')
    seconds = within(seconds, 'seconds', 'record', low=0, of=' of seconds')
    channels = count(channels, 'channels', 'record')
    sd = _sounddevice()
    if device is None:
        with CheckDevice() as check:
            device = check.default_input()
    frames = int(seconds * sr)
    try:
        data = sd.rec(frames, samplerate=sr, channels=channels,
                      dtype='float32', device=device)
        sd.wait()
    except MemoryError:
        raise
    except Exception as e:
        raise DeviceError(f"record(): device {device} did not record at {sr} Hz: {e}; "
                          f"`kudio devices` lists the devices, and device= picks one") from e
    return data.squeeze()

#: PortAudio's code for 32-bit float samples (``paFloat32``), for
#: ``LocalStreamReader(wav_format=...)``: the stream gives float32.
PA_FLOAT32 = 1
#: PortAudio's code for 16-bit integer samples (``paInt16``), the default
#: ``wav_format``: the stream gives int16.
PA_INT16 = 8
#: the sample type each code opens a stream with
_DTYPES = {PA_FLOAT32: 'float32', PA_INT16: 'int16'}


def _pcm(raw: bytes, width: int, channels: int) -> np.ndarray:
    """Integer PCM bytes as a wave file holds them, as frames sounddevice plays:
    8-bit unsigned, 16 and 32 bits as they are, 24 bits widened to 32."""
    if width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        y = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) << 8
    else:
        y = np.frombuffer(raw, {1: np.uint8, 2: '<i2', 4: '<i4'}[width]).astype(
            {1: np.uint8, 2: np.int16, 4: np.int32}[width])
    return y.reshape(-1, channels)


def wave_decode(in_data: bytes, channels: int) -> np.ndarray:
    """Raw int16 bytes -> array of shape ``(chunk_length, channels)``.

    :param in_data: interleaved 16-bit samples, little-endian.
    :param channels: how many channels they interleave.
    :returns: int16, one column per channel, a view on *in_data*.
    :raises ValueError: for bytes that are no whole number of frames, and
        *channels* that are not a whole number of 1 or more.

    >>> kudio.wave_decode(kudio.wave_encode(np.array([[0.5, -0.5], [0.25, 0.0]])), 2)
    array([[ 16384, -16384],
           [  8192,      0]], dtype=int16)
    """
    channels = count(channels, 'channels', 'wave_decode')
    if len(in_data) % (2 * channels):
        raise ValueError(f"wave_decode(): {len(in_data)} bytes are no whole number of frames of "
                         f"{channels} 16-bit sample(s)")
    return np.frombuffer(in_data, dtype=np.int16).reshape(-1, channels)


def wave_encode(signal: np.ndarray) -> bytes:
    """Array ``(frames, channels)`` -> interleaved int16 bytes.

    int16 samples are written as they are, and so are 16-bit numbers in an
    array of 32- or 64-bit integers. Float audio, full scale at 1, and other
    integers on their type's are brought to 16 bits, rounded, and what is past
    full scale is held there with a warning.

    :param signal: the samples, mono ``(frames,)`` or ``(frames, channels)``.
    :returns: the frames one after the other, each channel's sample in turn,
        16 bits little-endian.
    :raises ValueError: for an array that is channels first, which would come
        out with the channels one after the other, samples that are not finite,
        64-bit integers that 16 bits do not hold, and floats past 2, which are
        16-bit numbers held as floats and not audio whose full scale is 1.

    >>> kudio.wave_encode(np.array([[0.5, -0.5], [0.25, 0.0]], dtype=np.float32))
    b'\\x00@\\x00\\xc0\\x00 \\x00\\x00'
    """
    signal = channels_last(signal, 'wave_encode')
    if (signal.dtype.kind in 'iu' and signal.dtype.itemsize >= 4
            and (not signal.size or (signal.min() >= -32768 and signal.max() <= 32767))):
        signal = signal.astype(np.int16)
    if signal.dtype != np.int16:
        y = as_float(signal, 'wave_encode')
        bad = int(np.count_nonzero(~np.isfinite(y)))
        if bad:
            raise ValueError(f"wave_encode(): got {bad} sample(s) that are not finite (NaN or inf)")
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 2:
            raise ValueError(f"wave_encode(): the samples are {signal.dtype} and go as high as "
                             f"{peak:g}, and float audio has its full scale at 1; pass 16-bit "
                             f"numbers as int16, and floats over 32768")
        scaled = np.round(y * 32768.0)
        over = int(np.count_nonzero((scaled > 32767) & (y > 1)) + np.count_nonzero(scaled < -32768))
        if over:
            warn(f"wave_encode(): {over} sample(s) are past full scale, the highest at {peak:.3g}, "
                 f"and are held there")
        signal = np.clip(scaled, -32768, 32767).astype(np.int16)
    return signal.flatten().tobytes()


def play_audio(wav: Union[str, Path, wave.Wave_read, np.ndarray],
               rate: Optional[int] = None, channels: int = 1) -> Optional[str]:
    """Play audio from a file path, an opened ``wave.Wave_read``, or an ndarray.

    ndarray input must be int16 or float32; *rate* is required in that case,
    and a ``(frames, channels)`` array plays on as many channels. A path is
    read the way :func:`kudio.file_load` reads one, so whatever that opens
    plays, at its own rate and with all its channels.
    Returns an error message string when the audio cannot be played, else
    ``None``. An array is queued and the call returns while it plays; an open
    ``wave.Wave_read`` plays to its end before the call returns. *channels* is
    not read: a 1-D array plays as one channel.

    :param wav: what to play.
    :param rate: the rate of an array, in Hz.
    :returns: ``None`` once it plays, or a short text saying why it cannot.
    :raises DependencyError: when sounddevice is not there.

    >>> kudio.play_audio('missing.wav')
    "input file can't be played"
    >>> kudio.play_audio(np.zeros(160))              # float64, not int16 or float32
    'unsupported dtype: float64'
    >>> tone = 0.5 * np.sin(np.arange(16000, dtype=np.float32) / 8)
    >>> kudio.play_audio(tone, 16000)                 # doctest: +SKIP
    """
    wav = given_path(wav, 'wav', 'play_audio', 'a path, a wave.Wave_read or an array of samples')
    if isinstance(wav, (str, Path)):
        if not Path(wav).is_file():
            return "input file can't be played"
        try:
            data, file_rate = _read_native(wav)
        except MemoryError:
            raise
        except Exception as e:                                # noqa: BLE001
            log.error("play_audio: %s: %s", wav, _reason(e, wav))
            return "input file can't be played"
        return play_audio(data, file_rate)

    if isinstance(wav, np.ndarray):
        if wav.dtype not in (np.int16, np.float32):
            log.error("play_audio: unsupported dtype %s", wav.dtype)
            return f"unsupported dtype: {wav.dtype}"
        sd = _check._sounddevice()
        try:
            sd.play(wav, rate)
            return None
        except MemoryError:
            raise
        except Exception as e:
            log.error("play_audio failed: %s", e)
            return f"can't be played: {e}"

    if isinstance(wav, wave.Wave_read):
        sd = _check._sounddevice()
        try:
            # `wave` reads integer PCM alone; a 4-byte width is 32-bit integers
            width, n_channels = wav.getsampwidth(), wav.getnchannels()
            dtype = {1: 'uint8', 2: 'int16', 3: 'int32', 4: 'int32'}[width]
            with sd.OutputStream(samplerate=wav.getframerate(), channels=n_channels,
                                 dtype=dtype) as stream:
                data = wav.readframes(1024)
                while data != b'':
                    stream.write(_pcm(data, width, n_channels))
                    data = wav.readframes(1024)
            return None
        except MemoryError:
            raise
        except Exception as e:
            log.error("play_audio failed: %s", e)
            return "can't be played"

    return "unsupported input"


class Recorder:
    """Blocking recorder for a fixed duration, through sounddevice.

    :param device: an input index from :func:`kudio.list_devices`. Omitted,
        the input :meth:`kudio.CheckDevice.default_input` names.
    :param record_times: how long each take is, in seconds; 3 by default.
    :param rate: the rate, in Hz; 16000 by default.
    :param channels: how many channels, 1 by default.
    :param frames_per_buffer: frames per block from the device, 512 by
        default. A take is a whole number of blocks.
    :raises ValueError: for a *rate* that is not a positive whole rate,
        *channels* or *frames_per_buffer* that are not a whole number of 1 or
        more, and *record_times* that are not a number of 0 or more.
    :raises DependencyError: when sounddevice is not there.

    >>> with kudio.Recorder(record_times=3, rate=16000) as r:   # doctest: +SKIP
    ...     take = r.start_record()
    ...     r.save('take.wav')
    True
    """

    def __init__(self, device: Optional[int] = None, record_times: int = 3,
                 rate: int = 16000, channels: int = 1,
                 frames_per_buffer: int = 512):
        rate = _check_rate(rate, 'rate', where='Recorder')
        channels = count(channels, 'channels', 'Recorder')
        frames_per_buffer = count(frames_per_buffer, 'frames_per_buffer', 'Recorder')
        within(record_times, 'record_times', 'Recorder', low=0, of=' of seconds')
        self._sd = _check._sounddevice()
        self.format = PA_INT16
        self.input_device_index = device
        self.record_times = record_times
        self.rate = rate
        self.channels = channels
        self.frames_per_buffer = frames_per_buffer
        self.stream = None
        self.frames: Optional[np.ndarray] = None  # interleaved int16 samples

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.terminate()

    def terminate(self) -> None:
        """Stop and close the stream, if one is open. :meth:`close` is the
        same call."""
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    close = terminate

    def start_record(self) -> np.ndarray:
        """Record for ``record_times`` seconds, a whole number of buffers;
        returns the waveform, int16, with one column per channel (squeezed for
        mono). Samples the computer was too late for are said in the log.

        :raises DeviceError: when the device does not open or start at
            ``rate``, with its index and the rate, as :func:`kudio.record`
            says it; and when the device has not delivered the take ten seconds
            after it should have.
        """
        n_reads = int(self.rate / self.frames_per_buffer * self.record_times)
        wanted = n_reads * self.frames_per_buffer * self.channels
        chunks: List[np.ndarray] = []
        got = [0]
        done = threading.Event()

        def take(in_data, frame_count, time_info, status):
            # a callback stream, which every host API opens: WDM-KS opens no other
            if status and getattr(status, 'input_overflow', False):
                log.warning("Recorder: input overflow, samples were lost")
            if got[0] < wanted:
                block = np.frombuffer(bytes(in_data), dtype=np.int16)[:wanted - got[0]]
                chunks.append(block)
                got[0] += block.size
                if got[0] >= wanted:
                    done.set()

        log.info("Recording %d second(s)...", self.record_times)
        if wanted:
            device = self.input_device_index
            if device is None:
                with CheckDevice() as check:
                    device = check.default_input()
            try:
                self.stream = self._sd.RawInputStream(
                    samplerate=self.rate, channels=self.channels, dtype='int16',
                    device=device, blocksize=self.frames_per_buffer, callback=take)
                self.stream.start()
            except Exception as e:
                # a stream that opened and did not start is closed, not left to the caller
                opened, self.stream = self.stream, None
                if opened is not None:
                    try:
                        opened.close()
                    except Exception:                                 # noqa: BLE001
                        pass
                if isinstance(e, MemoryError):          # closed, and said as it is
                    raise
                raise DeviceError(f"Recorder: device {device} did not record at {self.rate} Hz: "
                                  f"{e}; `kudio devices` lists the devices, and device= picks "
                                  f"one") from e
            finished = done.wait(n_reads * self.frames_per_buffer / self.rate + 10)
            self.terminate()
            if not finished:
                raise DeviceError(f"Recorder: the device gave {got[0] // self.channels} of "
                                  f"{wanted // self.channels} frames")
        self.frames = np.concatenate(chunks) if chunks else np.empty(0, np.int16)
        per_channel = [self.frames[c::self.channels] for c in range(self.channels)]
        return np.array(per_channel).T.squeeze()

    def save(self, file_dir: PathLike, rename: bool = False,
             resample: Optional[int] = None) -> bool:
        """Write the last recording to *file_dir* (16-bit PCM). :meth:`write`
        is the same call.

        :param file_dir: the file, as :func:`kudio.check_file` takes it: the
            suffix becomes ``.wav`` and a folder gets ``unknown.wav``.
        :param rename: write to the next free name, ``take2.wav``, when the
            file exists. False (the default) overwrites it.
        :param resample: write at this rate instead, in Hz.
        :returns: True once written; False when nothing was recorded yet or
            the writing failed, with the reason in the log.
        :raises ValueError: for a *rename* that is not True or False.
        """
        file_dir = given_path(file_dir, 'file_dir', 'Recorder.save')
        rename = flag(rename, 'rename', 'Recorder.save', ValueError)
        if self.frames is None:
            log.error("Recorder: nothing recorded yet")
            return False
        file_dir = check_file(file_dir, rename=rename)
        try:
            data = self.frames
            rate = self.rate
            if resample is not None and resample != self.rate:
                import scipy.signal
                # from the frames actually captured: the take is a whole
                # number of buffers, so it is never quite record_times long,
                # and stretching it to that length moved every pitch
                frames = len(data) // self.channels
                target = int(round(frames * resample / self.rate))
                data = scipy.signal.resample(
                    data.reshape(frames, self.channels), target, axis=0).reshape(-1)
                data = np.clip(np.round(data), np.iinfo(np.int16).min,
                               np.iinfo(np.int16).max).astype(np.int16)
                rate = resample

            def write(name: str) -> None:
                with wave.open(name, 'wb') as wf:
                    wf.setnchannels(self.channels)
                    wf.setsampwidth(2)  # int16
                    wf.setframerate(rate)
                    wf.writeframes(data.astype(np.int16).tobytes())

            _put_in_place(file_dir, 'WAV', write, keep_open=True)
            log.info("Recorder: saved -> %s", file_dir)
            return True
        except MemoryError:
            raise
        except Exception as e:
            log.error("Recorder: save failed: %s", e)
            return False

    write = save


class RemoteStreamReader(threading.Thread):
    """Receive an audio stream over TCP and feed it into an
    :class:`AudioBuffer` (optionally playing it back locally).

    The server sends frames of raw samples, *frame_size* of them each, and
    takes text commands; :meth:`terminate` sends it ``stop``.

    :param buffer: where each frame goes; ``None`` to only play it.

    >>> reader = kudio.RemoteStreamReader(kudio.AudioBuffer())    # doctest: +SKIP
    >>> reader.connect_remote_device('192.168.0.20', 5000)       # doctest: +SKIP
    True
    >>> reader.initialize_params(frame_size=2048)                # doctest: +SKIP
    >>> reader.start()                                           # doctest: +SKIP
    >>> reader.terminate()                                       # doctest: +SKIP
    """

    def __init__(self, buffer: Optional[AudioBuffer]):
        super().__init__(daemon=True)
        self.audio_buffer = buffer
        self.frame_size_: Optional[int] = None
        self.receive_buffer_size_: Optional[int] = None

        self._sd = None
        self.isReceiving = threading.Event()
        self.isPlaying = threading.Event()

        self.play_stream = None
        self.stream_dtype: Optional[int] = None
        self.data_type = None

        self.sk: Optional[socket.socket] = None
        self.break_count = 10

    def connect_remote_device(self, ip: str, port: int) -> bool:
        """Open the TCP connection, with a 5 s timeout on every read after it.

        :param ip: the server's address.
        :param port: its port.
        :returns: True once connected; False when it fails, with the reason in
            the log.
        """
        try:
            self.sk = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sk.connect((ip, port))
            self.sk.settimeout(5)
            log.info("Stream: connect success")
            return True
        except Exception as e:
            log.error("Stream: %s", e)
            return False

    def sock_send(self, input_data: str, recv_buffer_size: int
                  ) -> Optional[np.ndarray]:
        """Send a text command; returns decoded waveform when the reply is
        binary audio data.

        :param input_data: the command.
        :param recv_buffer_size: how many bytes a reply of audio is.
        :returns: the reply as int16 samples when it is audio; ``None`` for a
            text reply, which goes to the log, and for an empty command.
        :raises OSError: when the connection fails or a read times out.
        """
        if input_data == '':
            log.error("Stream: input data error")
            return None
        self.sk.send(input_data.encode("utf-8"))
        data = self.sk.recv(recv_buffer_size)
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError:
            text = None
        # printable text is a reply; anything else is audio. A silent reply,
        # all zero bytes, decodes as UTF-8 too, and is not text
        if text is not None and text.strip() and \
                all(c.isprintable() or c.isspace() for c in text):
            log.info("Stream: %s", text)
            return None
        while len(data) < recv_buffer_size:
            data += self.sk.recv(recv_buffer_size - len(data))
        waves = np.frombuffer(data, dtype=np.int16)
        log.info("Stream: wave shape %s", waves.shape)
        return waves

    def initialize_params(self, frame_size: int = 2048,
                          wav_format: str = '16bit') -> None:
        """Set the frame the server sends. Call it before :meth:`start`.

        :param frame_size: samples per frame, 2048 by default.
        :param wav_format: ``'16bit'`` (the default) for int16 frames,
            ``'32bit'`` for float32.
        :raises DependencyError: when sounddevice is not there.
        """
        _format = PA_FLOAT32 if wav_format.lower() == '32bit' else PA_INT16
        self._sd = _check._sounddevice()
        self.frame_size_ = frame_size
        self.receive_buffer_size_ = frame_size * (2 if _format == PA_INT16 else 4)
        self.stream_dtype = _format
        self.data_type = np.int16 if _format == PA_INT16 else np.float32

    def play_remote_audio(self, rate: int, channels: int = 1) -> None:
        """Play the frames as they arrive, through the default output.

        :param rate: the rate the server sends at, in Hz.
        :param channels: how many channels the frames interleave, 1 by default.
        """
        self.play_stream = self._sd.RawOutputStream(samplerate=rate, channels=channels,
                                                    dtype=_DTYPES[self.stream_dtype],
                                                    blocksize=self.frame_size_)
        self.play_stream.start()
        if self.play_stream.active:
            self.isPlaying.set()
            log.info("Stream: play stream opened")

    def run(self) -> None:
        """The receiving loop, which :meth:`start` runs on this thread. It
        stops when the server closes the connection, on :meth:`terminate`, and
        when one frame takes more than ten further reads; a frame of the wrong
        size is skipped with a warning."""
        if getattr(self, 'receive_buffer_size_', None) is None or self.sk is None:
            # recv(None) raised inside a loop that swallowed it, so starting
            # without either of these spun a core at 100% forever
            log.error("Stream: call connect_remote_device() and "
                      "initialize_params() before start()")
            return
        self.isReceiving.set()
        while self.isReceiving.is_set():
            try:
                data = self.sk.recv(self.receive_buffer_size_)
                cnt = 0
                while data and len(data) < self.receive_buffer_size_:
                    cnt += 1
                    # only the rest of this frame: asking for a whole frame
                    # again ran into the next one and threw both away
                    data += self.sk.recv(self.receive_buffer_size_ - len(data))
                    if cnt > self.break_count:
                        log.warning("Stream: auto break by break_count")
                        self.terminate()
                        break
                if not data:
                    log.warning("Stream: the server closed the connection")
                    self.isReceiving.clear()
                    break

                if len(data) != self.receive_buffer_size_:
                    log.warning("Stream: unexpected data size (%d)", len(data))
                    continue
                if self.audio_buffer is not None:
                    self.audio_buffer.add(np.frombuffer(data, dtype=self.data_type))

                if self.isPlaying.is_set():
                    self.play_stream.write(data)
            except socket.timeout:
                continue                    # nothing arrived for 5 s; keep waiting
            except OSError as e:
                log.warning("Stream: %s", e)
                self.isReceiving.clear()
                break
        log.info("Stream: stopped receiving")

    def terminate(self) -> None:
        """Send ``stop``, close the connection, and stop receiving and
        playing."""
        if self.sk is not None:
            try:
                self.sk.send(b'stop')
                log.info("Stream: sent stop command to server")
            except OSError:
                pass
            self.sk.close()
            self.sk = None
            log.info("Stream: closed local socket")
        if self.is_alive() or self.isReceiving.is_set():
            self.isReceiving.clear()
            log.info("Stream: receiving stopped")
        if self.play_stream is not None and self.play_stream.active:
            self.isPlaying.clear()
            self.play_stream.stop()
            self.play_stream.close()
            self.play_stream = None
            log.info("Stream: play stream stopped")


class LocalStreamReader:
    """Stream from a local microphone into an :class:`AudioBuffer`, with
    optional live monitoring through the default output device.

    >>> lsr = kudio.LocalStreamReader(channels=1, frame_size=2048,     # doctest: +SKIP
    ...                               wav_format=kudio.PA_INT16, buffer=kudio.AudioBuffer())
    >>> if lsr.get_status():                                          # doctest: +SKIP
    ...     lsr.play_audio()     # optional monitoring
    ...     lsr.stream_start()
    """

    def __init__(self,
                 device: Optional[int] = None,
                 rate: Optional[int] = None,
                 channels: int = 1,
                 frame_size: int = 2048,
                 wav_format: int = PA_INT16,
                 buffer: Optional[AudioBuffer] = None,
                 on_frame: Optional[Callable[[np.ndarray], None]] = None):
        """
        :param device: input index from :func:`kudio.list_devices`. Omitted,
            the input :meth:`kudio.CheckDevice.default_input` names: the
            system's default input, or with none, the last input that opens
            and starts.
        :param rate: sample rate. Omitted, the first of 16000, 22050 and 44100
            the device accepts, else its own default; :meth:`get_setup` says
            what was opened. A rate the device refuses leaves the reader
            unopened, and :attr:`error_` says why.
        :param channels: channel count, default 1
        :param frame_size: frames per buffer, default 2048
        :param wav_format: ``PA_FLOAT32`` (1) or ``PA_INT16`` (8)
        :param buffer: target AudioBuffer (optional)
        :param on_frame: called with each captured chunk. An
            :class:`AudioBuffer` **drops** frames once it is full, which is
            correct for a monitor and wrong for a recording; a callback lets
            the caller decide. It runs on PortAudio's thread, so it must
            return promptly — append, do not process. The chunk is its own
            copy, which the callback may keep.
        """
        self.audio_buffer = buffer
        self.on_frame = on_frame
        self.device_: Optional[int] = None
        self.rate_: Optional[int] = None
        self.channels_: Optional[int] = None
        self.frame_size_: Optional[int] = None
        self.receive_buffer_size_: Optional[int] = None
        #: why the last set_stream() opened nothing, or None
        self.error_: Optional[Exception] = None

        self.isInitial = threading.Event()
        self.isBroadcasting = threading.Event()
        self.isListening = threading.Event()
        self.play_stream = None
        self.rec_stream = None
        self._sd = None

        self.set_stream(device, rate, channels, frame_size, wav_format)

    def set_stream(self, device: Optional[int] = None, rate: Optional[int] = None,
                   channels: int = 1, frame_size: int = 2048,
                   wav_format: int = PA_INT16) -> bool:
        """Find and set up the input; the constructor calls it, and calling it
        again tries once more after :meth:`terminate` or a failure.

        The parameters are the constructor's.

        :returns: True when an input is set up; False for a *wav_format* it
            does not take, and for no usable input, whose reason is then in
            :attr:`error_`.
        :raises ValueError: for a *rate* that is not a positive whole rate,
            and *channels* or *frame_size* that are not a whole number of 1 or
            more.
        :raises DependencyError: when sounddevice is not there.
        """
        rate = _check_rate(rate, 'rate', optional=True, where='LocalStreamReader.set_stream')
        channels = count(channels, 'channels', type(self).__name__)
        frame_size = count(frame_size, 'frame_size', type(self).__name__)
        if wav_format not in (PA_FLOAT32, PA_INT16):
            # before PortAudio is opened, so a refused format leaves nothing running
            log.error("Stream: unsupported wav_format %r", wav_format)
            self.isInitial.clear()
            return False
        self._sd = _check._sounddevice()
        self.error_ = None
        try:
            with CheckDevice() as check:
                self.device_, self.rate_, self.channels_ = \
                    check.input_device(device, rate, channels)
        except Exception as e:
            self.error_ = e
            # no usable input device yet — stay uninitialized so the caller can
            # retry later (see get_status()) instead of crashing at construction
            log.warning("Stream: no input device available (%s)", e)
            self.isInitial.clear()
            return False

        self.frame_size_ = frame_size
        self.receive_buffer_size_ = frame_size * (2 if wav_format == PA_INT16 else 4)
        self.format = wav_format
        self.data_type = np.int16 if wav_format == PA_INT16 else np.float32
        self.isInitial.set()
        return True

    def get_status(self) -> bool:
        """True when an input is set up and not terminated."""
        return self.isInitial.is_set()

    def get_setup(self) -> Optional[Tuple[Optional[int], int, int]]:
        """What was opened: ``(device, rate, channels)``, or ``None`` when no
        input is set up."""
        return (self.device_, self.rate_, self.channels_) if self.get_status() else None

    def _require_device(self, what: str) -> None:
        if not self.get_status():
            raise DeviceError(f"LocalStreamReader.{what}(): no input device is "
                              f"open; check get_status(), or call set_stream() again")

    def play_audio(self) -> None:
        """Open a playback stream that echoes the microphone input.

        :raises DeviceError: when no input is set up.
        """
        self._require_device("play_audio")
        self.play_stream = self._sd.RawOutputStream(
            samplerate=self.rate_, channels=self.channels_,
            dtype=_DTYPES[self.format], blocksize=self.frame_size_)
        self.play_stream.start()
        if self.play_stream.active:
            self.isBroadcasting.set()
            log.info("Stream: broadcasting started")
        else:
            log.error("Stream: broadcasting failed")

    def _callback(self, in_data, frame_count, time_info, status):
        if self.isListening.is_set():
            if self.isBroadcasting.is_set():
                self.play_stream.write(in_data)
            # PortAudio's buffer is gone once this returns: the chunk is a copy
            data = np.frombuffer(bytes(in_data), dtype=self.data_type)
            if self.audio_buffer is not None:
                self.audio_buffer.add(data)
            if self.on_frame is not None:
                try:
                    self.on_frame(data)
                except Exception:
                    # caught here so one bad frame costs one frame: sounddevice
                    # would print the traceback and stop the stream, and the
                    # take would end without anyone stopping it
                    log.exception("Stream: on_frame callback raised")

    def stream_start(self) -> None:
        """Start capturing.

        :raises DeviceError: when the device opens and will not start, as a
            Bluetooth headset Windows lists while it is not connected does; the
            stream is closed again.
        """
        self._require_device("stream_start")
        self.rec_stream = self._sd.RawInputStream(
            samplerate=self.rate_, channels=self.channels_, dtype=_DTYPES[self.format],
            device=self.device_, blocksize=self.frame_size_, callback=self._callback)
        try:
            self.rec_stream.start()
        except Exception as e:
            self.rec_stream.close()
            self.rec_stream = None
            if isinstance(e, MemoryError):              # closed, and said as it is
                raise
            raise DeviceError(f"LocalStreamReader.stream_start(): device {self.device_} opened "
                              f"and did not start: {e}") from e
        self.isListening.set()

    def terminate(self) -> None:
        """Stop and close both streams. :meth:`set_stream` sets the input up
        again."""
        self.isInitial.clear()
        self.isBroadcasting.clear()
        if self.play_stream is not None and self.play_stream.active:
            self.play_stream.stop()
            self.play_stream.close()
            self.play_stream = None
            log.info("Stream: playing stream stopped")
        if self.rec_stream is not None and self.isListening.is_set():
            self.isListening.clear()
            self.rec_stream.stop()
            self.rec_stream.close()
            self.rec_stream = None
            log.info("Stream: recording stream stopped")


def _refused(reader: "LocalStreamReader", otherwise: str) -> None:
    """Raise what kept *reader* from opening: the DeviceError that names the
    device and the rate, or *otherwise*."""
    error = getattr(reader, "error_", None)
    if isinstance(error, DeviceError):
        raise DeviceError(f"StreamRecorder: {error}") from error
    raise DeviceError(otherwise) from error


class StreamRecorder:
    """Record for as long as you like, and watch the level while it happens.

    :func:`kudio.record` is one blocking call: you commit to a duration up
    front and nothing is observable until it returns. That is fine for a script
    and useless for a person at a microphone, who needs to see the level before
    committing and stop when the sentence ends.

    >>> rec = kudio.StreamRecorder(sr=16000).start()     # doctest: +SKIP
    >>> rec.level_db() > -60                             # doctest: +SKIP
    True
    >>> y = rec.stop()                     # doctest: +SKIP

    Capture runs on PortAudio's own thread; :meth:`level`, :meth:`tail` and
    :meth:`elapsed` are safe to poll from a UI timer. Nothing is dropped —
    unlike :class:`AudioBuffer`, which is a monitor and discards when full.

    Requires ``kudio[audio]`` (sounddevice).
    """

    def __init__(self, device: Optional[int] = None, sr: Optional[int] = None,
                 channels: int = 1, frame_size: int = 1024,
                 max_seconds: Optional[float] = 3600.0,
                 monitor: bool = False):
        """
        :param device: input index from :func:`kudio.list_devices`, or
            :class:`kudio.CheckDevice`, which numbers them the same way.
            Omitted, the input :meth:`kudio.CheckDevice.default_input` names:
            the system's default input, or with none, the last input that opens
            and starts.
        :param sr: sample rate. Omitted, the first of 16000, 22050 and 44100
            the device accepts, and its own default only when none of them
            opens. A rate given is the take's rate: one the device refuses is
            a :class:`~kudio.exceptions.DeviceError` naming the device and the
            rate, as :func:`kudio.record` says it.
        :param channels: how many channels, 1 by default.
        :param frame_size: frames per block from the device, 1024 by default.
        :param max_seconds: hard cap on the take, so a recorder left running
            cannot fill memory. ``None`` and ``inf`` remove the cap.
        :param monitor: echo the input to the default output while recording.
        :raises DeviceError: when no input opens, naming the device and the
            rate when one was given.
        :raises ValueError: for an *sr* that is not a positive whole rate,
            *channels* or *frame_size* that are not a whole number of 1 or
            more, a *max_seconds* that is not above 0 and a *monitor* that is
            not True or False.
        :raises DependencyError: when sounddevice is not there.
        """
        monitor = flag(monitor, 'monitor', 'StreamRecorder', ValueError)
        self._chunks: List[np.ndarray] = []
        self._lock = threading.Lock()
        self._level = 0.0
        self._frames = 0
        self._drained = 0                     # chunks already handed to drain()
        self._capped = False
        sr = _check_rate(sr, optional=True, where='StreamRecorder')
        self._channels = count(channels, 'channels', 'StreamRecorder')
        self._max_seconds = None if max_seconds is None else within(
            max_seconds, 'max_seconds', 'StreamRecorder', above=0, of=' of seconds', inf=True)
        self._monitor = monitor

        self._stream_args = (device, sr, self._channels, frame_size, PA_FLOAT32)
        self._reader = LocalStreamReader(
            device=device, rate=sr, channels=self._channels,
            frame_size=frame_size, wav_format=PA_FLOAT32,
            on_frame=self._on_frame)
        if not self._reader.get_status():
            _refused(self._reader, "no usable input device for StreamRecorder")
        self._sr = int(self._reader.rate_ or sr or 16000)
        self._channels = int(self._reader.channels_ or self._channels)

    # ------------------------------------------------------------- properties

    @property
    def sr(self) -> int:
        """The rate actually negotiated with the device, in Hz."""
        return self._sr

    @property
    def channels(self) -> int:
        """The channels actually opened."""
        return self._channels

    @property
    def recording(self) -> bool:
        """True while the stream is capturing."""
        return self._reader.isListening.is_set()

    @property
    def capped(self) -> bool:
        """True once ``max_seconds`` was reached and capture stopped growing."""
        return self._capped

    # ------------------------------------------------------------- capture

    def _on_frame(self, data: np.ndarray) -> None:
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        with self._lock:
            self._level = peak
            if self._capped:
                return
            frames = data.size // self._channels
            if self._max_seconds is not None and \
                    (self._frames + frames) / self._sr > self._max_seconds:
                self._capped = True
                log.warning("StreamRecorder: hit max_seconds=%.0f, "
                            "capture stopped", self._max_seconds)
                return
            self._chunks.append(data.copy())
            self._frames += frames

    def start(self) -> "StreamRecorder":
        """Open the stream and begin capturing. Idempotent.

        After :meth:`stop` it opens the stream again and the take goes on.

        :returns: the recorder itself.
        :raises DeviceError: when no input opens, when it will not start, and
            when it reopens at another rate or layout than the take so far.
        """
        if self.recording:
            return self
        if not self._reader.get_status():
            # stop() closes the stream; opening it again is what lets one
            # recorder take a second take instead of failing on a dead handle
            if not self._reader.set_stream(*self._stream_args):
                _refused(self._reader, "no input device could be opened")
            sr = int(self._reader.rate_ or self._sr)
            channels = int(self._reader.channels_ or self._channels)
            with self._lock:
                carried = bool(self._chunks)
            if carried and (sr, channels) != (self._sr, self._channels):
                # the take would hold two rates or two layouts end to end
                self._reader.terminate()
                raise DeviceError(
                    f"the device reopened at {sr} Hz, {channels} channel(s), "
                    f"and the take so far is {self._sr} Hz, {self._channels}; "
                    f"stop() and reset() before starting again")
            self._sr, self._channels = sr, channels
        if self._monitor:
            self._reader.play_audio()
        self._reader.stream_start()
        return self

    def stop(self) -> np.ndarray:
        """Close the stream and return everything captured.

        Mono comes back shaped ``(n,)`` and multi-channel ``(n, channels)`` —
        the layout :func:`kudio.file_load` and :func:`kudio.save_wave` use.
        Calling this twice returns the same take rather than an empty array.

        :returns: float32, the whole take.
        """
        if self.recording:
            self._reader.terminate()
        return self.take()

    def take(self) -> np.ndarray:
        """Everything captured so far, without stopping.

        :returns: float32, laid out as :meth:`stop` gives it.
        """
        with self._lock:
            chunks = list(self._chunks)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        flat = np.concatenate(chunks).astype(np.float32, copy=False)
        if self._channels > 1:
            usable = (flat.size // self._channels) * self._channels
            return flat[:usable].reshape(-1, self._channels)
        return flat

    # ------------------------------------------------------------- monitoring

    def level(self) -> float:
        """Peak of the most recent chunk, linear ``0..1``.

        :returns: the peak, 0.0 before the first chunk.
        """
        with self._lock:
            return self._level

    def level_db(self) -> float:
        """The same reading in dBFS; ``-inf`` for silence.

        :returns: dBFS, 0 at full scale.
        """
        peak = self.level()
        return 20.0 * float(np.log10(peak)) if peak > 0 else float('-inf')

    def elapsed(self) -> float:
        """Seconds captured so far.

        :returns: seconds, as a float.
        """
        with self._lock:
            return self._frames / self._sr if self._sr else 0.0

    def tail(self, seconds: float) -> np.ndarray:
        """The most recent *seconds* of audio, for a rolling display.

        Cheap enough to call from a repeating timer: it copies only the window
        asked for, not the whole take.

        :param seconds: how much, from the end.
        :returns: float32, laid out as :meth:`stop` gives it; shorter while
            the take is shorter.
        """
        want = int(round(seconds * self._sr)) * self._channels
        with self._lock:
            chunks, total = list(self._chunks), self._frames * self._channels
        if not chunks or want <= 0:
            return np.zeros(0, dtype=np.float32)
        collected: List[np.ndarray] = []
        got = 0
        for chunk in reversed(chunks):
            collected.append(chunk)
            got += chunk.size
            if got >= want:
                break
        flat = np.concatenate(list(reversed(collected)))[-min(want, total):]
        flat = flat.astype(np.float32, copy=False)
        if self._channels > 1:
            usable = (flat.size // self._channels) * self._channels
            return flat[:usable].reshape(-1, self._channels)
        return flat

    def drain(self) -> np.ndarray:
        """Audio captured **since the last call**, and never twice.

        :meth:`tail` returns a sliding window, which overlaps between calls —
        right for a display, wrong for anything stateful. Feeding overlapping
        audio to a streaming denoiser processes the same samples repeatedly and
        corrupts every recursive estimate it holds.

        :returns: float32, laid out as :meth:`stop` gives it; empty when
            nothing came in since the last call.

        >>> enhancer = kudio.StreamEnhancer(16000)                 # doctest: +SKIP
        >>> while rec.recording:                                   # doctest: +SKIP
        ...     clean = enhancer.process(rec.drain())
        """
        with self._lock:
            new, self._drained = self._chunks[self._drained:], len(self._chunks)
        if not new:
            return np.zeros(0, dtype=np.float32)
        flat = np.concatenate(new).astype(np.float32, copy=False)
        if self._channels > 1:
            usable = (flat.size // self._channels) * self._channels
            return flat[:usable].reshape(-1, self._channels)
        return flat

    def reset(self) -> None:
        """Throw the take away and start counting again, stream untouched.
        :attr:`capped` is cleared too."""
        with self._lock:
            self._chunks.clear()
            self._frames = 0
            self._drained = 0
            self._capped = False
            self._level = 0.0

    # ------------------------------------------------------------- lifecycle

    def __enter__(self) -> "StreamRecorder":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.recording:
            self._reader.terminate()
