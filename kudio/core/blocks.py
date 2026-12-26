# -*- coding: utf-8 -*-
"""A file read a block at a time, for recordings too long to hold.

:func:`kudio.file_load` puts the whole file in memory: 1.4 GB for an hour of stereo at
48 kHz. A check that only looks at a second or a minute at a time does not need that.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import math
import mmap
import os
import re
import stat
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import numpy as np
import soundfile as sf

from kudio._numbers import within
from kudio._paths import EMPTY, empty, given_path
from kudio.core._policy import warn
from kudio.core.io import (_MOST_CHUNKS, PathLike, _decoders, _headerless, _left_to_ffmpeg,
                           _not_valid, _nothing_to_read, _reason, _Unread, _warn_cut_wav,
                           _warn_decoded, _warn_zero_length)
from kudio.exceptions import AudioIOError

__all__ = ['Block', 'file_blocks']

#: encodings where a sample is the same wherever the reading began. A decoder that begins in
#: the middle of a file needs what came before. Begun a second early, 12 of 300 MP3 files were
#: still off, by up to 0.26, and libsndfile lands in the wrong place in the last page of an
#: Ogg Vorbis file, seconds long in a quiet one
_EXACT = ('PCM_', 'FLOAT', 'DOUBLE', 'ULAW', 'ALAW', 'IMA_ADPCM', 'MS_ADPCM')
#: what an MP3 decoder is late by, in samples. mpg123 takes them off the start of a file
#: that says how many frames it has
_LATE = 529
#: how many samples to ask memory for before any were read, 64 MB of float32. A minute of
#: stereo at 48 kHz is 23 MB
_ROOM = 1 << 24
#: how many parts of 4 KB ffmpeg may be ahead of whoever reads
_AHEAD = 1024
#: the kbit/s of Layer III, in MPEG-1 and in the lower rates of MPEG-2 and 2.5
_KBITS = ((0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
          (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160))
#: the first two bytes of a Layer III frame
_MP3_START = re.compile(rb'\xff[\xe2\xe3\xf2\xf3\xfa\xfb]')
#: the sample rates of MPEG-2.5, 2 and 1, by the version's number in the header
_RATES = {0: (11025, 12000, 8000), 2: (22050, 24000, 16000), 3: (44100, 48000, 32000)}


@dataclass(frozen=True, eq=False)
class Block:
    """A stretch of a file, from :func:`file_blocks`.

    New in 5.3, and may still change in the next minor version.

    :param samples: float32, ``(frames,)`` for a mono file and ``(frames, channels)`` for
        any other, as ``file_load(path, mono=False)`` gives them. The margins are in it.
    :param sr: the rate, in Hz.
    :param offset: which sample of the file ``samples[0]`` is, counted from 0.
    :param before: how many samples at the start are margin, and belong to the block before.
    :param after: how many at the end are margin, and belong to the block after.
    """

    samples: np.ndarray
    sr: int
    offset: int
    before: int
    after: int

    @property
    def own(self) -> np.ndarray:
        """The samples without the margins. ``samples[before:-after]`` is empty in the last
        block, where *after* is 0."""
        return self.samples[self.before:len(self.samples) - self.after]


def file_blocks(path: PathLike, *, seconds: float = 60.0, margin: float = 0.0,
                start: float = 0.0, end: Optional[float] = None) -> Iterator[Block]:
    """The samples of a file in blocks, at its own rate, one after the other.

    New in 5.3, and may still change in the next minor version.

    >>> tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(40000) / 16000)
    >>> kudio.save_wave("take.wav", tone, 16000)
    >>> for block in kudio.file_blocks("take.wav", seconds=1, margin=0.1):
    ...     print(block.offset, len(block.samples), block.before, block.after)
    0 14933 0 1600
    11733 16533 1600 1600
    25066 14934 1600 0

    The ``own`` samples of the blocks, joined, are what ``file_load(path, mono=False)`` gives,
    sample for sample, in every format it reads. The exception is an MP3 that does not say how
    many frames it has, or gives too few, as two files joined into one do. libsndfile then
    stops where it takes the end to be, 13.7 s into a file of 30 s; here such a file is read
    to its end. And where the header gives 0 frames, as ffmpeg leaves it when it is stopped,
    ``file_load`` also begins with what the encoder put before the sound, 529 samples of it or
    more. A place found here is then that much later in what ``file_load`` gives.

    A block takes *seconds* x rate x channels x 4 bytes: 23 MB for a minute of stereo at
    48 kHz, 737 MB for 64 channels, and with so many it is for you to ask for shorter ones.
    The block before is usually still there while the next one is read, so allow for two. An
    SDS and a 24-bit PAF, which hardly anything writes any more, are read whole before the
    first block. Of some of them libsndfile does not give the very end, fewer than 60 samples,
    and ``file_load`` does not have those either.

    Where the length is known the blocks are equally long, 50 s each in a file of 100 s, so
    that the last one is not a scrap of a few samples. Where it is not, as in a FLAC written
    to a pipe, each is *seconds* long and the last one is what is left.

    With *start* the samples are still those of the whole file, every one of them. PCM, float,
    mu-law, A-law and ADPCM are read from there. Anything else, MP3 and Ogg among them, has to
    be decoded from the beginning, because a decoder that starts in the middle gives other
    samples for a while. That took 2.3 s for an hour of MP3. So read a long one in one go
    rather than in parts that each begin at 0 again.

    A file that ends before its header says is read as far as it goes. There is a warning for
    a WAV, a FLAC, an MP3 whose header gives the number of its frames, and what is left to
    ffmpeg. There is none for an Ogg, an AIFF or any other: libsndfile takes what is there for
    the whole of it. One the decoder gives up on is an error at the block where it does; the
    blocks before it you have by then.

    The file is closed after the last block, or when you leave the loop. If you keep the
    iterator in a variable and stop early, call its ``close()``.

    :param path: the file to read, any that :func:`file_load` reads.
    :param seconds: the longest a block may be, its margins aside.
    :param margin: how many seconds more to give at either end of a block, for whatever has
        to see across its edges. There is less of it at the two ends of the file.
    :param start: where the first block begins, in seconds.
    :param end: where the last one ends, in seconds; None, the default, for the end of the
        file.
    :returns: an iterator over :class:`Block`. A file without samples gives none, and nor
        does a *start* past the end.
    :raises ValueError: for a time that is not a finite number, a *seconds* that is not above
        0, a *margin* or *start* below 0, and an *end* that is not after *start*.
    :raises AudioIOError: from the first block on, when there is no such file, it is a folder
        or empty, or it cannot be read.
    """
    path = given_path(path, 'path', 'file_blocks')
    seconds = within(seconds, 'seconds', 'file_blocks', above=0)
    margin = within(margin, 'margin', 'file_blocks', low=0)
    start = within(start, 'start', 'file_blocks', low=0)
    if end is not None:
        end = within(end, 'end', 'file_blocks', above=start)
    if empty(path):
        raise AudioIOError(f"Could not read audio file: {EMPTY}")
    return _blocks(Path(path), seconds, margin, start, end)


def _blocks(path: Path, seconds: float, margin: float, start: float,
            end: Optional[float]) -> Iterator[Block]:
    with _reading(path):
        source = _source(path)
    with contextlib.closing(source):
        source.warn()
        rate = source.rate
        # the largest float times a rate is inf, and that is no number of samples
        more, first, size = (round(min(t * rate, 2 ** 62)) for t in (margin, start, seconds))
        size = max(size, 1)
        last = math.inf if end is None or end * rate > 2 ** 62 else round(end * rate)
        span = min(last, math.inf if source.frames is None else source.frames) - first
        # so many samples in so many blocks
        span, blocks = (span, -(-span // size)) if 0 < span < math.inf else (size, 1)
        at = max(first - more, 0)             # the place in the file of the first sample held
        with _reading(path):
            source.go(at)
        held, told = source.room(0), False
        for i in itertools.count():
            begin = first + i * span // blocks
            finish = min(first + (i + 1) * span // blocks, last)
            if begin >= last:
                break
            with _reading(path):
                samples = source.after(held, finish + more - at)
            got = len(samples)
            if at + got <= begin:
                break
            new = samples[len(held):]
            # the largest and the smallest say it without an array as long as the block
            if not told and new.size and not np.all(np.isfinite((new.max(), new.min()))):
                told = True
                _warn_first_not_finite(path, samples, at, rate)
            finish = min(finish, at + got)
            keep = max(finish - more, 0)
            # a copy: whoever gets the block may write into it
            held = samples[keep - at:].copy()
            yield Block(samples, rate, at, begin - at, at + got - finish)
            at = keep
        source.warn_last()


def _warn_first_not_finite(path: Path, samples: np.ndarray, at: int, rate: int) -> None:
    bad = ~np.isfinite(samples)
    place = at + int(np.argmax(bad.any(axis=1) if bad.ndim == 2 else bad))
    warn(f"{path}: it has samples that are not finite (NaN or inf), the first at "
         f"{place / rate:.2f} s. This is a corrupt file, not a quiet one -- anything measured "
         f"from it comes back nan or -inf. Repair the clip or drop it from the set.")


def _unreadable(path: Path, e: BaseException) -> AudioIOError:
    return AudioIOError(f"Could not read audio file: {path} ({_reason(e, path)})")


def _in_packets(fh: sf.SoundFile) -> bool:
    """Is *fh* PCM in packets, which only an SDS and a 24-bit PAF are? libsndfile gives nothing
    more of the last one after a seek into it, nor after a read that ended in it."""
    return fh.format == 'SDS' or fh.format == 'PAF' and fh.subtype == 'PCM_24'


def _exact(fh: sf.SoundFile) -> bool:
    """Is a sample of *fh* the same wherever the reading began?"""
    return fh.subtype.startswith(_EXACT) and not _in_packets(fh)


class _reading:
    """What goes wrong with *path* in here as an AudioIOError that names it.

    Not a generator with contextlib.contextmanager: since Python 3.11 the error it is given
    and its own frame hold each other, and with them all that was in memory at the time."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> None:
        pass

    def __exit__(self, kind: Any, e: Optional[BaseException], trace: Any) -> None:
        if isinstance(e, Exception) and not isinstance(e, MemoryError):
            raise _unreadable(self.path, e) from e


# -- the two ways to read a file ---------------------------------------------------------
#
# Each has its `rate` and `channels`, and `frames`, how many samples there are per channel, or
# None where nothing says so before the end. `go` moves to a place, once, before the first
# `read`; `read` fills an array and says how much of it, less than all only at the end.

def _source(path: Path) -> Union[_Read, _Decoded]:
    """*path* ready to be read, by soundfile or by what soundfile leaves it to."""
    gone = _nothing_to_read(path)
    if gone:
        raise _Unread(gone)
    try:
        return _Read(path)
    except sf.LibsndfileError as e:
        if _left_to_ffmpeg(e, path) is None:
            raise
        # an error leads to the frames it came through, and those to the block being read. Kept
        # with what reads it, they would hold each other
        return _Decoded(path, e.with_traceback(None))


class _Source:
    rate: int
    channels: int
    frames: Optional[int]
    #: the most frames that `after` has given
    full = 0

    def room(self, frames: int) -> np.ndarray:
        return np.empty(frames if self.channels == 1 else (frames, self.channels), np.float32)

    def after(self, held: np.ndarray, frames: int) -> np.ndarray:
        """*held* and what follows it in the file, *frames* in all, or less at the end.

        *frames* comes from the rate, the channels and the length in the header, and a
        damaged header has a billion of anything. So the memory for them is not asked for
        before the file has shown that it holds as much: 64 MB at first, and twice that
        each time it was filled."""
        out = self.room(min(frames, max(self.full, _ROOM // self.channels)))
        n = len(held)
        out[:n] = held
        while True:
            n += self.read(out[n:])
            if n < len(out) or n == frames:
                self.full = max(self.full, n)
                # a copy, or a second of sound would hold on to all 64 MB
                return out if n == len(out) else out[:n].copy()
            larger = self.room(min(frames, 2 * n))
            larger[:n] = out
            out = larger

    def drop(self, frames: int) -> None:
        """Read *frames* and forget them."""
        room = self.room(min(frames, (1 << 20) // self.channels))
        while frames > 0:
            got = self.read(room[:frames])
            if not got:
                return
            frames -= got

    def read(self, out: np.ndarray) -> int:
        raise NotImplementedError

    def warn(self) -> None:
        """Say what is known of the file before it is read."""

    def warn_last(self) -> None:
        """Say what is known of it afterwards."""


class _Straight(sf.SoundFile):
    """A SoundFile that only reads on. soundfile's own seeks to where it is already after
    every read, and an MP3 decoder starts afresh there: read a second at a time, a file at
    8 kHz came out up to 0.6 off."""

    def seekable(self) -> bool:
        return False


class _Read(_Source):
    """A file soundfile reads."""

    def __init__(self, path: Path) -> None:
        self.path, self.headed = path, None
        head = _zero_length_head(path)
        self.no_length = head is not None
        self.fh = _Straight(str(path)) if head is None else self._with(*head)
        try:
            why = _headerless(path, self.fh.format)
            if why:
                raise _Unread(why)
            self.rate, self.channels = int(self.fh.samplerate), int(self.fh.channels)
            self.front, self.at, self.over = self.room(0), 0, False
            # a FLAC written to a pipe has no length, and gets the largest there is
            self.frames = self.fh.frames if self.fh.frames < 2 ** 62 else None
            # an MP2 has no place for its length, and libsndfile guesses it from the size. Of
            # an SDS or PAF it may leave out the end
            self.counted = (self.frames is not None and not _in_packets(self.fh)
                            and self.fh.subtype not in ('MPEG_LAYER_I', 'MPEG_LAYER_II'))
            self.said = 0
            if self.fh.subtype == 'MPEG_LAYER_III':
                self._to_its_end()
        except BaseException:
            self.close()
            raise

    def _with(self, head: bytes, skip: int) -> _Straight:
        """The file with *head* in place of its first *skip* bytes."""
        self.headed = _Headed(self.path, head, skip)
        try:
            return _Straight(self.headed)
        except BaseException:
            self.headed.close()
            raise

    def _to_its_end(self) -> None:
        """Have an MP3 read to its end. libsndfile stops after the frames the header gives,
        or, without one, after as many as it guesses from the size of the first."""
        self.frames, head, skip, late, self.counted, self.said = \
            _mp3_length(self.path, self.frames or 0)
        if head is None:
            return
        if late:
            self.fh.seek(0)
            self.front = self.fh.read(late, dtype='float32')
        self.fh.close()
        self.fh = self._with(head, skip)

    def go(self, place: int) -> None:
        if sf.SoundFile.seekable(self.fh):
            if self.frames is not None and _exact(self.fh):
                self.at = min(place, self.frames)
            # to 0 as well, as soundfile.read does: some samples of an MP3 move a step of
            # float32 without it
            self.fh.seek(self.at)
        if _in_packets(self.fh):
            self.front = self.fh.read(self.frames, dtype='float32')     # as file_load does
            # of an SDS that was cut libsndfile gives the last packet over and over, and only
            # the seek that soundfile does after a read is an error
            self.fh.seek(len(self.front))
        self.drop(place - self.at)

    def read(self, out: np.ndarray) -> int:
        n = min(len(self.front), len(out))
        out[:n], self.front = self.front[:n], self.front[n:]
        n += len(self.fh.read(out=out[n:]))
        self.at, self.over = self.at + n, self.over or n < len(out)
        return n

    def warn(self) -> None:
        if self.frames is not None:
            _warn_cut_wav(self.path, self.frames, self.rate)
        if self.no_length:
            _warn_zero_length(self.path, self.frames, self.rate)
        if self.said:
            warn(f"{self.path}: the header says {self.said / self.rate:.2f} s and "
                 f"{self.frames / self.rate:.2f} s are there. The file may have been cut short.")

    def warn_last(self) -> None:
        # an MP3 decoder drops up to three frames at the two ends. libsndfile reads some FLAC
        # files that break off to where they do, and says nothing
        slack = 5 * 1152 if self.fh.subtype == 'MPEG_LAYER_III' else 0
        if self.over and self.counted and self.frames - self.at > slack:
            warn(f"{self.path}: {self.at / self.rate:.2f} s could be read of the "
                 f"{self.frames / self.rate:.2f} s there should be. The file is damaged, or was "
                 f"cut short.")

    def close(self) -> None:
        self.fh.close()
        if self.headed is not None:
            self.headed.close()


class _Decoded(_Source):
    """A file soundfile refused with *error*, by way of audioread and ffmpeg."""

    def __init__(self, path: Path, error: sf.LibsndfileError) -> None:
        self.path, self.error = path, error
        self.parts, self.left = _decoded(path, error), b''
        self.rate, self.channels, self.header = next(self.parts)
        # the header's figure comes rounded down to a tenth of a second
        self.frames = math.ceil((self.header + 0.1) * self.rate) if self.header > 0 else None
        self.count, self.over = 0, False

    def go(self, place: int) -> None:
        self.drop(place)

    def read(self, out: np.ndarray) -> int:
        flat, n = out.reshape(-1), 0
        while n < len(flat):
            # a part may end in the middle of a sample
            got = np.frombuffer(self.left, '<i2', len(self.left) // 2)[:len(flat) - n]
            if not len(got):
                part = next(self.parts, None)
                if part is None:
                    self.over = True
                    break
                self.left += part
                continue
            flat[n:n + len(got)] = got.astype(np.float32) / 32768.0
            n, self.left = n + len(got), self.left[2 * len(got):]
        self.count += n // self.channels
        return n // self.channels

    def warn_last(self) -> None:
        seconds = self.count / self.rate if self.over else self.header
        _warn_decoded(self.path, self.error, seconds, self.header, self.over)

    def close(self) -> None:
        self.parts.close()


def _decoded(path: Path, error: sf.LibsndfileError) -> Iterator[Any]:
    """What :func:`kudio.core.io._decode` hands to a function, one after the other: first
    ``(rate, channels, seconds)`` as the header has them, then the 16-bit samples."""
    refused, invalid = _left_to_ffmpeg(error, path), _not_valid(error, path)
    try:
        decoders = _decoders(refused)
    except _Unread:
        if invalid:
            raise _Unread(invalid) from error
        raise
    import audioread
    cause: Optional[BaseException] = None
    try:
        with audioread.audio_open(os.path.abspath(str(path)), backends=decoders) as reader:
            rate, channels, got = int(reader.samplerate), int(reader.channels), False
            if rate > 0 and channels > 0:
                with _not_too_far_ahead(reader):
                    yield rate, channels, float(reader.duration)
                    for part in reader:
                        got = True
                        yield part
            if got:
                return
    except (audioread.DecodeError, EOFError, OSError) as e:
        cause = e.with_traceback(None)      # held here, it must not lead back here either
    if invalid:
        raise _Unread(invalid) from cause or error
    raise _Unread(f"{refused}, and it could not be decoded either: the file is damaged, "
                  f"cut short or holds no audio") from cause


@contextlib.contextmanager
def _not_too_far_ahead(reader: Any) -> Iterator[None]:
    """ffmpeg waits when it is :data:`_AHEAD` parts ahead.

    audioread has a thread that takes whatever ffmpeg gives into a queue without an end. If
    the blocks are looked at more slowly than ffmpeg decodes, that is the whole file: 690 MB
    for an hour of stereo at 48 kHz."""
    parts = getattr(getattr(reader, 'stdout_reader', None), 'queue', None)
    if parts is None:                       # one of the decoders that wait by themselves
        yield
        return
    parts.maxsize = _AHEAD
    try:
        yield
    finally:
        # to close it audioread waits for that thread, and the thread for room in the queue
        with parts.mutex:
            parts.maxsize = math.inf
            parts.not_full.notify_all()


# -- headers that do not say how long the file is ----------------------------------------

class _Headed(io.RawIOBase):
    """The file *path* with *head* in place of its first *skip* bytes, for libsndfile to
    read: a header put right without the file being changed, or held in memory."""

    def __init__(self, path: Path, head: bytes, skip: int) -> None:
        super().__init__()
        self.path = str(path)
        self.file, self.head, self.skip, self.at = open(self.path, 'rb'), head, skip, 0
        self.size = len(head) + os.fstat(self.file.fileno()).st_size - skip

    def __repr__(self) -> str:
        return repr(self.path)                           # for the errors of soundfile

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        self.at = offset + {os.SEEK_SET: 0, os.SEEK_CUR: self.at, os.SEEK_END: self.size}[whence]
        return self.at

    def readinto(self, out: Any) -> int:
        out = memoryview(out).cast('B')
        n = len(self.head[self.at:self.at + len(out)])
        out[:n] = self.head[self.at:self.at + n]
        if n < len(out):
            # over the end of the head as well: libsndfile takes less for the end of the file
            self.file.seek(self.at + n - len(self.head) + self.skip)
            n += self.file.readinto(out[n:])
        self.at += n
        return n

    def close(self) -> None:
        self.file.close()
        super().close()


def _zero_length_head(path: Path) -> Optional[Tuple[bytes, int]]:
    """A header for a RIFF WAV that gives the length of its samples as 0 while samples follow
    it, and how many bytes of the file it stands for; None for any other file.
    :func:`kudio.core.io._zero_length_fix` puts the whole of the file right, in memory."""
    found = os.stat(str(path))
    if not stat.S_ISREG(found.st_mode):
        return None
    with open(str(path), 'rb') as f:
        head, kept = f.read(12), b''
        if head[:4] != b'RIFF' or head[8:] != b'WAVE':
            return None
        for _ in range(_MOST_CHUNKS):
            chunk = f.read(8)
            if len(chunk) < 8:
                return None
            name, length = struct.unpack('<4sI', chunk)
            if name == b'data':
                break
            start = f.tell()
            # what says how to read the samples. A cover picture may be there as well
            if name in (b'fmt ', b'fact') and length < 1024:
                kept += chunk + f.read(length + length % 2)
            f.seek(start + length + length % 2)
        else:
            return None
        at = f.tell()
    if length or at >= found.st_size:
        return None
    # one of 4 GB or more has no length to give, and libsndfile reads it to its end
    size = found.st_size - at
    return (struct.pack('<4sI4s', b'RIFF', min(len(kept) + size + 12, 0xFFFFFFFF), b'WAVE')
            + kept + struct.pack('<4sI', b'data', min(size, 0xFFFFFFFF))), at


def _mp3_length(path: Path, frames: int) -> Tuple[int, Optional[bytes], int, int, bool, int]:
    """``(frames, head, skip, late, counted, said)`` of an MP3 that has *frames* samples as
    libsndfile sees it. The first is how many there are, by counting its frames. Where
    libsndfile would not read them all, *head* is what to put in place of its first *skip*
    bytes, and *late* how many samples of the start get lost that way. *counted* is False
    for a file whose frames could not be counted, and *said* is how many samples the header
    gives where that is more than there are, or else 0."""
    if not stat.S_ISREG(os.stat(str(path)).st_mode):
        return frames, None, 0, 0, False, 0
    with open(str(path), 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        first, count = _mp3_frames(m)
        if not count:
            return frames, None, 0, 0, False, 0
        header = m[first:first + 4]
        size, samples = _mp3_frame(header)
        tag = bytearray(m[first:first + size])
    at = max(tag.find(name, 0, 48) for name in (b'Xing', b'Info'))
    if at >= 0 and tag[at + 7] & 1:
        count -= 1                                       # the tag is a frame without sound
        said, = struct.unpack_from('>I', tag, at + 8)
        if abs(count - said) <= 1:
            # it says what to take off the two ends as well, 4095 samples each at the most.
            # On Windows mpg123 does not believe in more than 932,067 frames, 6.8 h at
            # 44.1 kHz, and guesses
            total = count * samples
            return (min(frames, total) if frames >= total - 8192 else total), None, 0, 0, True, 0
        # several files in one with the header of the first, or a file that was cut
        struct.pack_into('>I', tag, at + 8, count)
        # what to take off the end belonged to another end. It is 21 bytes into LAME's part,
        # which follows what the flags say there is
        flags = tag[at + 7]
        lame = at + 12 + 4 * (flags >> 1 & 1) + 100 * (flags >> 2 & 1) + 4 * (flags >> 3 & 1)
        if lame + 23 < len(tag):
            tag[lame + 22] &= 0xF0
            tag[lame + 23] = 0
        return (count * samples, bytes(tag), first + size, 0, True,
                said * samples if said > count else 0)
    if count * samples <= frames:
        return count * samples, None, 0, 0, True, 0
    # a frame of the same kind, at a bit rate with room for this
    made = bytes((255, header[1] | 1, 0x90 | header[2] & 0x0C, header[3] & 0xC0))
    low, mono = samples == 576, header[3] >> 6 == 3
    side = (9 if mono else 17) if low else (17 if mono else 32)
    made += bytes(side) + b'Info' + struct.pack('>II', 1, count)
    return count * samples, made.ljust(_mp3_frame(made)[0], b'\0'), first, _LATE, True, 0


def _mp3_frame(header: bytes) -> Optional[Tuple[int, int]]:
    """``(bytes, samples)`` of the Layer III frame that *header* begins, None when it does
    not begin one."""
    if len(header) < 4 or header[0] != 0xFF or header[1] & 0xE6 != 0xE2:
        return None
    version, kbits, rate = header[1] >> 3 & 3, header[2] >> 4, header[2] >> 2 & 3
    if version == 1 or kbits in (0, 15) or rate == 3:
        return None
    samples = 1152 if version == 3 else 576
    return (samples // 8 * _KBITS[version != 3][kbits] * 1000 // _RATES[version][rate]
            + (header[2] >> 1 & 1), samples)


def _mp3_frames(m: Any) -> Tuple[int, int]:
    """Where the first frame of an MP3 begins and how many there are of its kind."""
    first, count, at, kind, lost = 0, 0, 0, None, True
    sizes: Dict[bytes, int] = {}

    def size(place: int) -> int:
        header = m[place:place + 4]
        if header in sizes:
            return sizes[header]
        frame = _mp3_frame(header)
        if frame is None or kind not in (None, _mp3_kind(header)):
            return 0
        sizes[header] = frame[0]
        return frame[0]

    while at + 4 <= len(m):
        n = size(at)
        # a picture has bytes like these too: after a break it takes two frames in a row
        if n and lost and at + n < len(m) and not size(at + n):
            n = 0
        if n:
            if kind is None:
                first, kind = at, _mp3_kind(m[at:at + 4])
                sizes.clear()
            count, at, lost = count + (at + n <= len(m)), at + n, False
        elif m[at:at + 3] == b'ID3':
            a, b, c, d = m[at + 6:at + 10].ljust(4, b'\0')
            at += 10 + (a << 21 | b << 14 | c << 7 | d)
        else:
            # a card that was erased holds 0xFF from one end to the other
            found, lost = _MP3_START.search(m, at + 1), True
            if found is None:
                break
            at = found.start()
    return first, count


def _mp3_kind(header: bytes) -> Tuple[int, int, bool]:
    """What stays the same through a file: version and layer, rate, one channel or two."""
    return header[1] & 0x1E, header[2] & 0x0C, header[3] >> 6 == 3
