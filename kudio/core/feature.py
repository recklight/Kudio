# -*- coding: utf-8 -*-
"""Feature extraction and spectrogram <-> waveform conversions.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np

from kudio import _textfile
from kudio._numbers import count, flag, real, whole
from kudio._paths import EMPTY, SOURCE, empty, given_path
from kudio._progress import tqdm
from kudio._samples import (as_float, channels_last, finite, in_float32, one_channel,
                            real_samples)
from kudio.core import _mel, _spectral
from kudio.core._policy import called_as, sample_rate, warn
from kudio.core.io import (PathLike, _clipping_said_by, _read_mono, _reason, file_load,
                           save_wave)
from kudio.exceptions import AudioIOError, FeatureError

__all__ = [
    'wave_separate', 'wave_slicing', 'features2matrix',
    'waveform_to_spectrogram', 'spectrogram_to_waveform',
    'file_to_spectrogram', 'save_spectrogram_as_wave',
    'mfcc', 'mfcc_from_files', 'logspec_from_files', 'melspectrogram',
    'mel_band_hz',
    'denoise_wav2spec', 'denoise_spec2wav',
    'stack_context', 'ContextFrames', 'frame_windows', 'Standardizer',
]

log = logging.getLogger(__name__)

#: added to the complex spectrum so a silent bin has a logarithm. A Python
#: float, not ``np.finfo(float).eps``: under NumPy 2 a numpy float64 scalar
#: promotes a complex64 spectrum to complex128, doubling every spectrogram
#: computed from float32 audio. The value is float64's eps, so a digitally
#: silent bin comes out at -31.3, the floor models trained on these features know.
_EPS = float(np.finfo(float).eps)


def _mono(y, where: str) -> np.ndarray:
    """*y* as a 1-D float array, integers on their own full scale, or a
    FeatureError."""
    return _one_axis(one_channel(y, where, FeatureError), where)


def _one_axis(y: np.ndarray, where: str) -> np.ndarray:
    if y.ndim != 1:
        raise FeatureError(f"{where}(): takes a mono waveform (n,), got shape {y.shape}; "
                           f"pick a channel or mix down first")
    return y


def _clip(y, where: str) -> np.ndarray:
    """:func:`_mono`, of finite numbers."""
    return finite(_mono(y, where), where, FeatureError)


def _samples(value, name: str, where: str) -> int:
    """*value* as a number of samples, 1 or more."""
    return count(value, name, where, FeatureError, ' of samples')


def _keep(value, name: str, where: str) -> Optional[int]:
    """How many samples to cut a clip to, None for all of it."""
    if value is None:
        return None
    keep = whole(value)
    if keep is None or keep < 1:
        raise FeatureError(f"{where}(): {name} is a whole number of samples to keep, 1 or more, "
                           f"or None for all of them, got {value!r}")
    return keep


def _geometry(n_fft, hop_length, win_length, where: str) -> Tuple[int, int, int]:
    """The three sizes of a transform, *win_length* defaulting to *n_fft*."""
    n_fft = _samples(n_fft, 'n_fft', where)
    win_length = n_fft if win_length is None else _samples(win_length, 'win_length', where)
    if win_length > n_fft:
        raise FeatureError(f"{where}(): win_length ({win_length}) cannot exceed n_fft ({n_fft})")
    return n_fft, _samples(hop_length, 'hop_length', where), win_length


def wave_separate(wave: np.ndarray, channels: int) -> list:
    """Split a multi-channel waveform into per-channel arrays, each a view of
    *wave*: an interleaved one, ``(n,)``, by taking every *channels*-th sample,
    and ``(frames, channels)`` by its columns. A row or a column is the
    interleaved waveform it holds.

    :raises FeatureError: for an array that is channels first, one with another
        number of columns than *channels*, an interleaved one that is no whole
        number of frames, and a *channels* that is not a whole number of 1 or more.

    :param wave: ``(frames, channels)``, or the channels interleaved in one
        vector.
    :param channels: how many channels it holds.
    :returns: a list of *channels* 1-D arrays.

    >>> stereo = np.stack([np.arange(4.0), -np.arange(4.0)], axis=1)
    >>> left, right = kudio.wave_separate(stereo, 2)
    >>> right
    array([-0., -1., -2., -3.])
    >>> [c.tolist() for c in kudio.wave_separate(stereo.reshape(-1), 2)]
    [[0.0, 1.0, 2.0, 3.0], [-0.0, -1.0, -2.0, -3.0]]
    """
    channels = count(channels, 'channels', 'wave_separate', FeatureError)
    wave = channels_last(wave, 'wave_separate', FeatureError)
    if wave.ndim == 2 and wave.shape[1] == 1:
        wave = wave[:, 0]
    if wave.ndim not in (1, 2):
        raise FeatureError(f"wave_separate(): takes (frames,) or (frames, channels), got shape "
                           f"{wave.shape}")
    if wave.ndim == 1:
        if len(wave) % channels:
            raise FeatureError(f"wave_separate(): {len(wave)} interleaved samples are no whole "
                               f"number of frames of {channels} channels")
        return [wave[c::channels] for c in range(channels)]
    if wave.shape[1] != channels:
        raise FeatureError(f"wave_separate(): the array holds {wave.shape[1]} channels, and "
                           f"{channels} {'was' if channels == 1 else 'were'} asked for")
    return [wave[:, c] for c in range(channels)]


def waveform_to_spectrogram(y: np.ndarray,
                            sequence: bool = False,
                            forward_backward: int = 0,
                            norm: bool = False,
                            hop_length: int = 256,
                            n_fft: int = 512,
                            win_length: Optional[int] = None,
                            window: str = 'hamming',
                            desired_length: Optional[int] = None) -> np.ndarray:
    """Waveform -> log-power spectrogram ``(frames, bins)``, ``log10(|X|^2)``.

    :param y: a mono waveform, shape ``(n,)``.
    :param sequence: return ``(1, frames, dim)`` instead, for a sequence model.
    :param forward_backward: stack this many context frames on each side,
        zero-padded (:func:`stack_context` does the same for any feature).
    :param norm: standardise each frequency bin over this clip.
    :param hop_length: samples between frames.
    :param n_fft: FFT size; there are ``n_fft // 2 + 1`` bins.
    :param win_length: window length, defaulting to *n_fft*.
    :param window: a window :func:`scipy.signal.get_window` takes, by name or as
        ``(name, parameter)``, or its values.
    :param desired_length: cut the waveform to this many samples first.
    :raises FeatureError: for anything but a 1-D waveform of finite samples, for
        a size that is not a whole number of 1 or more, and for a window there
        is not. Of a ``(frames, channels)`` array, pick a channel or mix down
        first.

    A clip shorter than a frame is transformed with the zeros around it, and a
    warning says so.

    :returns: ``(frames, bins)``, or ``(1, frames, bins)`` with *sequence*:
        float32 of float32 or float16 samples, float64 of float64 or integer
        ones.

    >>> y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    >>> spec = kudio.waveform_to_spectrogram(y)
    >>> spec.shape, spec.dtype
    ((63, 257), dtype('float32'))
    >>> kudio.waveform_to_spectrogram(y, forward_backward=1).shape
    (63, 771)
    """
    return _to_spectrogram(y, sequence, forward_backward, norm, hop_length, n_fft,
                           win_length, window, desired_length, 'waveform_to_spectrogram')


def _to_spectrogram(y, sequence, forward_backward, norm, hop_length, n_fft, win_length,
                    window, desired_length, where: str, context_name: str = 'forward_backward',
                    length_name: str = 'desired_length') -> np.ndarray:
    """:func:`waveform_to_spectrogram`, its refusals in the name of *where* and
    of the arguments as *where* calls them: :meth:`STFT.forward` takes the
    context as *context*, :func:`logspec_from_files` the length as
    *desired_samples*."""
    sequence = flag(sequence, 'sequence', where, FeatureError)
    norm = flag(norm, 'norm', where, FeatureError)
    if forward_backward:
        # None and False stack nothing, as 0 does
        forward_backward = _context(forward_backward, where, context_name)
    n_fft, hop_length, win_length = _geometry(n_fft, hop_length, win_length, where)
    y = _clip(y, where)[:_keep(desired_length, length_name, where)]
    _spectral.power_fits(y, n_fft, where)
    D = _spectral.stft(y, n_fft, hop_length, win_length, window, where)
    D += _EPS
    Sxx = np.abs(D)
    del D
    Sxx **= 2
    np.log10(Sxx, out=Sxx)

    if norm:
        # statistics in float64 -- a steady bin has a tiny std, and dividing
        # by it in float32 leaves the normalised mean visibly off zero --
        # then stored at the precision the audio came in at
        S64 = Sxx.astype(np.float64)
        Sxx_mean = np.mean(S64, axis=1, keepdims=True)
        Sxx_std = np.std(S64, axis=1, keepdims=True) + 1e-12
        Sxx = ((S64 - Sxx_mean) / Sxx_std).astype(Sxx.dtype)

    spec = Sxx.T                                  # (frames, bins)
    if forward_backward:
        spec = stack_context(spec, forward_backward, pad='zero')
    return spec.reshape(1, *spec.shape) if sequence else spec


def spectrogram_to_waveform(y: np.ndarray, enhanced_spec: np.ndarray,
                            sequence: bool = False, hop_length: int = 256,
                            n_fft: int = 512,
                            win_length: Optional[int] = None,
                            window: str = 'hamming') -> np.ndarray:
    """Log-power spectrogram -> waveform, reusing the phase of reference *y*.

    *enhanced_spec* is ``(frames, bins)`` with one row per frame of *y*, the
    shape :func:`waveform_to_spectrogram` gives for it. The result has exactly
    ``len(y)`` samples.

    :param y: the waveform the spectrogram came from, normally the noisy input
        a model cleaned; its phase is used.
    :param enhanced_spec: ``(frames, bins)`` of log10 power.
    :param sequence: *enhanced_spec* is ``(1, frames, bins)``. False by
        default.
    :param hop_length: samples between frames, 256 by default.
    :param n_fft: FFT size, 512 by default.
    :param win_length: window length, *n_fft* by default.
    :param window: Hamming by default.
    :returns: a waveform of ``len(y)`` samples, float64 when *enhanced_spec* is
        float64 and float32 otherwise.
    :raises FeatureError: for a spectrogram that is not one row per frame of
        *y* (context stacked, windows padded, another geometry), and for a
        geometry whose windows leave gaps between them.

    >>> y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    >>> spec = kudio.waveform_to_spectrogram(y)
    >>> spec[:, 129:] -= 2.0                     # 4 kHz and up, 20 dB down
    >>> out = kudio.spectrogram_to_waveform(y, spec)
    >>> out.shape
    (16000,)
    """
    return _to_waveform(y, enhanced_spec, sequence, hop_length, n_fft, win_length, window,
                        'spectrogram_to_waveform')


def _to_waveform(y, enhanced_spec, sequence, hop_length, n_fft, win_length, window,
                 where: str) -> np.ndarray:
    """:func:`spectrogram_to_waveform`, its refusals in the name of *where*."""
    sequence = flag(sequence, 'sequence', where, FeatureError)
    n_fft, hop_length, win_length = _geometry(n_fft, hop_length, win_length, where)
    _spectral.refuse_gaps(n_fft, hop_length, win_length, window, where)
    if sequence:
        enhanced_spec = np.squeeze(enhanced_spec)
    y = channels_last(real_samples(y, where, FeatureError), where, FeatureError)
    y = _one_axis(y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y, where)
    if np.issubdtype(y.dtype, np.unsignedinteger):
        # only the phase is taken from *y*, which no scale changes; the
        # midpoint unsigned audio sits on is an offset, which does
        y = as_float(y, where, FeatureError)
    finite(y, where, FeatureError)
    D = _spectral.stft(in_float32(y, where, FeatureError), n_fft, hop_length, win_length,
                       window, where)
    D += _EPS
    enhanced_spec = np.asarray(enhanced_spec)
    if enhanced_spec.shape != D.T.shape:
        raise FeatureError(
            f"{where}(): the spectrogram is {enhanced_spec.shape} but the reference gives "
            f"{D.T.shape} (frames, bins): it needs one row per frame of the "
            f"reference, with no context stacked and no window padding")
    enhanced_spec = _numbers(enhanced_spec, where)
    if enhanced_spec.dtype.kind in 'iu':
        enhanced_spec = enhanced_spec.astype(np.float64)
    bad = int(np.count_nonzero(np.isnan(enhanced_spec) | np.isposinf(enhanced_spec)))
    if bad:                                             # -inf is no power at all
        raise FeatureError(f"{where}(): {bad} number(s) of the spectrogram are NaN or inf")
    phase = np.exp(1j * np.angle(D))
    del D
    magnitude = np.sqrt(10 ** enhanced_spec).T
    reverse = np.multiply(magnitude, phase)
    del magnitude, phase
    short = _spectral.past_reach(reverse.shape[1], len(y), n_fft, hop_length, win_length,
                                 window, where)
    if short:
        warn(f"{where}(): {short} of the {len(y)} samples of y lie past the last window "
             f"of the spectrogram, so nothing is left to rebuild them from and they come "
             f"back as zeros")
    # with its length the inverse rebuilds the last partial hop; trimming and
    # padding afterwards repeated one sample over the last len(y) % hop_length
    return _spectral.istft(reverse, n_fft, hop_length, win_length, window, len(y), where)


def file_to_spectrogram(file: PathLike,
                        sequence: bool = False,
                        forward_backward: int = 0,
                        norm: bool = False,
                        hop_length: int = 256,
                        n_fft: int = 512,
                        win_length: Optional[int] = None,
                        desired_length: Optional[int] = None,
                        resample_rate: Optional[int] = None,
                        window: str = 'hamming') -> np.ndarray:
    """File -> log-power spectrogram (see :func:`waveform_to_spectrogram`).

    *window* comes last, after the arguments callers already pass by
    position.

    :param file: the file to read, mixed to mono.
    :param resample_rate: the rate to read it at, in Hz; None keeps the
        file's own.
    :param sequence: return ``(1, frames, bins)``, for a sequence model.
    :param forward_backward: frames of context stacked on each side,
        zero-padded. 0 by default.
    :param norm: standardise each frequency bin over this clip.
    :param hop_length: samples between frames, 256 by default.
    :param n_fft: FFT size, 512 by default.
    :param win_length: window length, *n_fft* by default.
    :param desired_length: cut the waveform to this many samples first.
    :returns: float32 ``(frames, bins)`` of log10 power.
    :raises AudioIOError: for a file that cannot be read.
    :raises FeatureError: for what :func:`waveform_to_spectrogram` refuses.

    >>> y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    >>> kudio.save_wave("take.wav", y, 16000)
    >>> kudio.file_to_spectrogram("take.wav").shape
    (63, 257)
    >>> kudio.file_to_spectrogram("take.wav", resample_rate=8000).shape
    (32, 257)
    """
    file = given_path(file, 'file', 'file_to_spectrogram')
    return _file_spectrogram(file, sequence, forward_backward, norm, hop_length, n_fft,
                             win_length, desired_length, resample_rate, window,
                             'file_to_spectrogram')[0]


def _file_spectrogram(file, sequence, forward_backward, norm, hop_length, n_fft, win_length,
                      desired_length, resample_rate, window, where: str,
                      length_name: str = 'desired_length') -> Tuple[np.ndarray, int]:
    """:func:`file_to_spectrogram` and the rate it was taken at, its refusals in
    the name of *where*."""
    from kudio.core.io import _check_rate
    resample_rate = _check_rate(resample_rate, 'resample_rate', optional=True, where=where)
    with called_as(where, 'file_load'):
        y, sr = file_load(file, sr=resample_rate, mono=True)
    return _to_spectrogram(y, sequence, forward_backward, norm, hop_length, n_fft,
                           win_length, window, desired_length, where,
                           length_name=length_name), sr


def save_spectrogram_as_wave(wave_out_dir: PathLike, noisy_file: PathLike,
                             enhanced_spec: np.ndarray,
                             squeeze: bool = False, hop_length: int = 256,
                             n_fft: int = 512,
                             win_length: Optional[int] = None,
                             window: str = 'hamming') -> None:
    """Reconstruct a waveform from *enhanced_spec* (phase from *noisy_file*)
    and write it as 16-bit PCM, clipped at full scale.

    :param wave_out_dir: the path of the file to write, such as
        ``out/enhanced.wav``: a file, not a folder, whatever the name says.
        Its extension chooses the format, and missing folders are made.
    :param noisy_file: the file the spectrogram was made from, whose phase
        is put back.
    :param enhanced_spec: ``(frames, bins)`` of log10 power, as
        :func:`spectrogram_to_waveform` takes it.
    :param squeeze: drop a leading axis of 1, a sequence model's batch.
    :param hop_length: samples between frames, 256 by default.
    :param n_fft: FFT size, 512 by default.
    :param win_length: window length, *n_fft* by default.
    :param window: Hamming by default.
    :raises AudioIOError: for a path that is not one, an array say, which is
        what the arguments in another order give; for a *wave_out_dir* that is
        a folder; and for a file that cannot be read or written.

    >>> y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    >>> kudio.save_wave("take.wav", y, 16000)
    >>> spec = kudio.file_to_spectrogram("take.wav")
    >>> kudio.save_spectrogram_as_wave("out/enhanced.wav", "take.wav", spec)
    >>> kudio.audio_info("out/enhanced.wav").frames
    16000
    """
    wave_out_dir = given_path(wave_out_dir, 'wave_out_dir', 'save_spectrogram_as_wave')
    noisy_file = given_path(noisy_file, 'noisy_file', 'save_spectrogram_as_wave')
    where = 'save_spectrogram_as_wave'
    squeeze = flag(squeeze, 'squeeze', where, FeatureError)
    for name, value in (('wave_out_dir', wave_out_dir), ('noisy_file', noisy_file)):
        if not isinstance(value, (str, os.PathLike)):
            # an array in its place is printed whole by its repr
            shape = f" of shape {np.shape(value)}" if isinstance(value, np.ndarray) else ""
            raise AudioIOError(f"{where}(): {name} is a path, got "
                               f"{type(value).__name__}{shape}; the arguments are "
                               f"(wave_out_dir, noisy_file, enhanced_spec)")
    if empty(wave_out_dir):
        raise AudioIOError(f"Could not write audio file: {EMPTY}")
    if empty(noisy_file):
        raise AudioIOError(f"Could not load audio file: {EMPTY}")
    if os.path.isdir(wave_out_dir):
        raise AudioIOError(f"{where}(): wave_out_dir is the path of the file to write, "
                           f"and {wave_out_dir} is a folder; name the file in it, such "
                           f"as {os.path.join(wave_out_dir, 'enhanced.wav')}")
    try:
        y, rate = _read_mono(noisy_file)
    except MemoryError:
        raise
    except Exception as e:
        raise AudioIOError(f"Could not load audio file: {noisy_file} "
                           f"({_reason(e, noisy_file)})") from e
    y_out = _to_waveform(y, enhanced_spec, squeeze, hop_length, n_fft, win_length,
                         window, where)
    with _clipping_said_by(where):
        save_wave(wave_out_dir, y_out, rate)


def mfcc(y: np.ndarray, sr: int, n_mfcc: int = 40, *,
         n_fft: Optional[int] = None, hop_length: Optional[int] = None,
         n_mels: Optional[int] = None, fmax: Optional[float] = None) -> np.ndarray:
    """Waveform -> MFCC, shaped ``(1, n_frames, n_mfcc)``. *y* is mono.

    The orthonormal DCT of the mel bands in dB, nothing further than 80 dB under
    the largest of the clip. The frames are 2048 samples long under a Hann
    window, 512 apart, and there are 128 bands from 0 Hz to half the rate;
    *n_fft*, *hop_length*, *n_mels* and *fmax* are for others. These are librosa's
    defaults, and the coefficients are its coefficients.

    At 192 kHz the defaults leave 3 of the 128 bands without a single FFT bin, and
    a warning says so; an *n_fft* of 8192, or 64 bands, leaves none empty.

    :param sr: the rate of *y*, in Hz.
    :param n_mfcc: coefficients per frame, 40 by default.
    :returns: ``(1, frames, n_mfcc)``, float32 of float32 or float16 samples
        and float64 of float64 or integer ones; ``[0]`` drops the batch axis.

    >>> y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    >>> kudio.mfcc(y, 16000).shape
    (1, 32, 40)
    >>> kudio.mfcc(y, 16000, n_mfcc=13, n_fft=512, hop_length=256)[0].shape
    (63, 13)

    :raises FeatureError: for an *n_mfcc* above the number of mel bands, which is
        all the coefficients a DCT of them has; for an empty clip and samples
        that are not finite; and for a size that is not a whole number of 1 or
        more.
    """
    sr = sample_rate(sr, "mfcc", FeatureError)
    y = _clip(y, "mfcc")
    if y.size == 0:
        # the zeros around it would make a frame of silence, -1131 in c0
        raise FeatureError("mfcc(): the clip is empty, so it has no frame to take "
                           "coefficients of")
    return _mfcc(y, sr, n_mfcc, "mfcc", n_fft, hop_length, n_mels, fmax)[np.newaxis]


def _mfcc(y: np.ndarray, sr: float, n_mfcc, where: str, n_fft=None, hop_length=None,
          n_mels=None, fmax=None) -> np.ndarray:
    """``(frames, n_mfcc)``."""
    n_mfcc = count(n_mfcc, 'n_mfcc', where, FeatureError)
    n_mels = 128 if n_mels is None else count(n_mels, 'n_mels', where, FeatureError)
    n_fft = 2048 if n_fft is None else _samples(n_fft, 'n_fft', where)
    hop_length = 512 if hop_length is None else _samples(hop_length, 'hop_length', where)
    if fmax is not None:
        top = real(fmax)
        if top is None or top <= 0:
            raise FeatureError(f"{where}(): fmax is a frequency in hertz above 0, got {fmax!r}")
        fmax = top
    if n_mfcc > n_mels:
        raise FeatureError(f"{where}(): n_mfcc={n_mfcc} asks for more coefficients than "
                           f"{n_mels} mel bands have; raise n_mels or lower n_mfcc")
    bands = _mel.power(y, sr, n_fft, hop_length, n_mels, fmax=fmax, who=where)
    return _mel.cepstrum(_mel.decibels(bands, range_db=80.0), n_mfcc).T


def mel_band_hz(n_mels: int, sr: float, *, fmin: float = 0.0,
                fmax: Optional[float] = None) -> np.ndarray:
    """The frequency each mel band is centred on, in hertz: ``n_mels`` of them,
    lowest first, what to label the axis of :func:`melspectrogram` with, or of
    :class:`SpectrogramStream` in mel.

    The bands are evenly spaced on Slaney's mel scale, which is linear up to 1 kHz
    and logarithmic above. Only the centres are given: the two feet, *fmin* under
    the lowest band and *fmax* over the highest, are not among them.

    >>> kudio.mel_band_hz(4, 16000).round(1)
    array([ 603.3, 1237.4, 2305.2, 4294.3])

    :param fmin: where the lowest band starts. :func:`mfcc` and
        :func:`melspectrogram` start at 0.
    :param fmax: where the highest one ends, half of *sr* when omitted.
    :returns: float64, *n_mels* frequencies in Hz.
    :raises FeatureError: for an *n_mels* that is not a whole number of 1 or more,
        and for limits that are not ``0 <= fmin < fmax``.
    """
    sr = sample_rate(sr, "mel_band_hz", FeatureError)
    n_mels = count(n_mels, 'n_mels', "mel_band_hz", FeatureError)
    return _mel.centres(n_mels, *_limits(fmin, fmax, sr, "mel_band_hz"))


def _limits(fmin, fmax, sr: float, where: str) -> Tuple[float, float]:
    """The range of mel bands, *fmax* defaulting to half the rate."""
    low, high = real(fmin), sr / 2.0 if fmax is None else real(fmax)
    if low is None or high is None or not 0 <= low < high:
        raise FeatureError(f"{where}(): need 0 <= fmin < fmax, in hertz, got fmin={fmin!r} and "
                           f"fmax={high if fmax is None else fmax!r}")
    return low, high


def mfcc_from_files(wav_list: Sequence, n_mfcc: int = 40,
                    desired_samples: Optional[int] = None,
                    desired_length: Optional[int] = None) -> np.ndarray:
    """Load each wave file and stack their MFCC matrices ``(n_files, frames, n_mfcc)``.

    :param wav_list: the files, read mono at their own rates, which have to be
        one rate: the mel bands are laid out from the rate, and the band of
        one row would not be that of another.
    :param n_mfcc: coefficients per frame, 40 by default.
    :returns: float32 ``(n_files, frames, n_mfcc)``.
    :param desired_samples: cut each file to this many samples.
    :param desired_length: cut each file to this many **seconds** (the
        spectrogram functions' ``desired_length`` counts samples).
    :raises FeatureError: for an empty list, files at more than one rate,
        files that do not give the same number of frames, samples that are
        not finite, and a length that is not a number above 0.

    >>> y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    >>> kudio.save_wave("take.wav", y, 16000)
    >>> kudio.save_wave("short.wav", y[:8000], 16000)
    >>> kudio.mfcc_from_files(["take.wav", "short.wav"], n_mfcc=13,
    ...                       desired_samples=8000).shape
    (2, 16, 13)
    """
    where = "mfcc_from_files"
    keep = _keep(desired_samples, 'desired_samples', where)
    seconds = None if desired_length is None else real(desired_length)
    if desired_length is not None and (seconds is None or seconds <= 0):
        raise FeatureError(f"{where}(): desired_length is a number of seconds to keep, above 0, "
                           f"or None for all of them, got {desired_length!r}")
    matrices, rates = [], []
    for i, wav_dir in enumerate(tqdm(wav_list, desc="[kudio] MFCC")):
        wav_dir = given_path(wav_dir, f'wav_list[{i}]', where)
        y, sr = file_load(wav_dir)
        rates.append((wav_dir, sr))
        _one_rate(rates, where)
        if seconds is not None:
            y = y[:int(round(sr * seconds))]
        if y[:keep].size == 0:
            raise FeatureError(f"{where}(): {wav_dir} has no samples, so it has no frame to "
                               f"take coefficients of")
        matrices.append(_mfcc(finite(y[:keep], where, FeatureError), sr, n_mfcc, where))
        _one_shape(matrices, wav_dir, where)
    if not matrices:
        raise FeatureError(f"{where}(): got no files")
    return np.stack(matrices)


def _one_rate(rates: list, where: str) -> None:
    """Say which file is at another rate than the first, as soon as it is:
    bin k of a spectrogram, or mel band k, is a frequency set by the rate.
    *rates* holds ``(file, rate)`` in the order read."""
    (first, sr), (file, rate) = rates[0], rates[-1]
    if rate != sr:
        raise FeatureError(f"{where}(): {file} is at {rate} Hz and the first file, "
                           f"{first}, at {sr} Hz; a frequency bin is not the same "
                           f"frequency at the two rates, and they are stacked. Bring the "
                           f"files to one rate first, kudio.convert_folder(src, dst, "
                           f"sr={sr}) for one")


def _one_shape(matrices: list, file, where: str) -> None:
    """Say which *file* does not fit the ones before it, as soon as it does not.
    The frames are the axis before the last: (frames, n), or (1, frames, bins)."""
    first, last = matrices[0], matrices[-1]
    if last.shape != first.shape:
        raise FeatureError(f"{where}(): {file} gives {last.shape[-2]} frames and the first "
                           f"file {first.shape[-2]}, and they are stacked; cut every file to "
                           f"one length")


def logspec_from_files(wav_list: Sequence,
                       sequence: bool,
                       forward_backward: int,
                       norm: bool,
                       hop_length: int = 256,
                       n_fft: int = 512,
                       win_length: Optional[int] = None,
                       desired_samples: Optional[int] = None,
                       window: str = 'hamming') -> np.ndarray:
    """Convert each file to a log spectrogram and stack them.

    :param wav_list: the files, read mono at their own rates, which have to be
        one rate: bin k is a frequency set by the rate, and that of one file
        would not be that of another.
    :param sequence: one ``(frames, bins)`` per file, stacked into
        ``(n_files, frames, bins)``; every file has to give as many frames.
        False joins all the frames into one ``(rows, bins)``.
    :param forward_backward: frames of context stacked on each side,
        zero-padded.
    :param norm: standardise each frequency bin over each file.
    :param hop_length: samples between frames, 256 by default.
    :param n_fft: FFT size, 512 by default.
    :param win_length: window length, *n_fft* by default.
    :param desired_samples: cut each file to this many samples first.
    :param window: Hamming by default.
    :returns: float32, ``(rows, bins)`` or ``(n_files, frames, bins)``.
    :raises FeatureError: for an empty list, files at more than one rate,
        files that do not give the same number of frames with *sequence*,
        where each is one item of the stack, and what
        :func:`file_to_spectrogram` raises.

    >>> y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    >>> kudio.save_wave("take.wav", y, 16000)
    >>> kudio.save_wave("short.wav", y[:8000], 16000)
    >>> files = ["take.wav", "short.wav"]
    >>> kudio.logspec_from_files(files, sequence=False, forward_backward=0, norm=False).shape
    (95, 257)
    >>> kudio.logspec_from_files(files, sequence=True, forward_backward=0, norm=False,
    ...                          desired_samples=8000).shape
    (2, 32, 257)
    """
    sequence = flag(sequence, 'sequence', 'logspec_from_files', FeatureError)
    norm = flag(norm, 'norm', 'logspec_from_files', FeatureError)
    spectrograms, rates = [], []
    for i, file in enumerate(tqdm(wav_list, desc='[kudio] log-spectrograms')):
        file = given_path(file, f'wav_list[{i}]', 'logspec_from_files')
        spectrogram, sr = _file_spectrogram(
            file, sequence, forward_backward, norm, hop_length, n_fft, win_length,
            desired_samples, None, window, 'logspec_from_files',
            length_name='desired_samples')
        rates.append((file, sr))
        _one_rate(rates, 'logspec_from_files')
        spectrograms.append(spectrogram)
        if sequence:
            _one_shape(spectrograms, file, 'logspec_from_files')
    if not spectrograms:
        raise FeatureError("logspec_from_files(): got no files")
    return np.vstack(spectrograms)


def melspectrogram(source: Union[PathLike, np.ndarray], n_mels: int = 64,
                   n_frames: int = 5,
                   n_fft: int = 1024, hop_length: int = 512,
                   power: float = 2.0, *,
                   sr: Optional[int] = None) -> np.ndarray:
    """Audio -> stacked log-mel feature vectors ``(n_vectors, n_mels * n_frames)``.

    *source* is a file path **or** a waveform; a waveform requires *sr*, the
    same way :func:`mfcc` does. With a path, *sr* resamples the file to that
    rate, and leaving it out keeps the file's own.

    The window is Hann, not the Hamming of :class:`STFT` and
    :func:`waveform_to_spectrogram`. :func:`mel_band_hz` gives the frequency
    each band is centred on.

    >>> y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    >>> kudio.melspectrogram(y, sr=16000).shape        # 5 frames of 64 bands a row
    (28, 320)
    >>> kudio.melspectrogram(y, sr=16000, n_frames=1).shape
    (32, 64)

    :param source: a file, or a mono waveform.
    :param n_mels: mel bands, 64 by default.
    :param n_frames: consecutive frames joined in each row, 5 by default.
    :param n_fft: FFT size, 1024 by default.
    :param hop_length: samples between frames, 512 by default.
    :param sr: the rate of a waveform, in Hz; for a file, the rate to read it
        at.
    :returns: float32 ``(rows, n_mels * n_frames)`` in dB; a clip shorter than
        *n_frames* frames gives no rows.
    :param power: the exponent of the magnitude spectrogram the bands are taken
        of: 2 for power, 1 for magnitude. The features are in dB either way.
    :raises FeatureError: for anything but one channel of finite samples, for a
        size that is not a whole number of 1 or more, for a *power* that is
        not above 0, and for a waveform without *sr*.
    """
    source = given_path(source, 'source', 'melspectrogram', SOURCE)
    where = "melspectrogram"
    n_mels = count(n_mels, 'n_mels', where, FeatureError)
    n_frames = count(n_frames, 'n_frames', where, FeatureError)
    n_fft = _samples(n_fft, 'n_fft', where)
    hop_length = _samples(hop_length, 'hop_length', where)
    exponent = real(power)
    if exponent is None or exponent <= 0:
        raise FeatureError(f"{where}(): power is an exponent above 0, got {power!r}")
    dims = n_mels * n_frames
    if isinstance(source, (bytes, bytearray)):
        raise FeatureError(f"{where}(): takes a path as text, or a waveform, and got bytes")
    if isinstance(source, (str, os.PathLike)):
        # sr is the rate asked for, not the file's own
        y, sr = file_load(source, sr=sr, mono=True)
        y = finite(y, where, FeatureError)
    else:
        if sr is None:
            raise FeatureError("melspectrogram(): needs sr= when given a waveform")
        sr = sample_rate(sr, where, FeatureError)
        y = in_float32(_clip(source, where), where, FeatureError)
    mel = _mel.power(y, sr, n_fft, hop_length, n_mels, exponent, who=where)
    log_mel = 20.0 / exponent * np.log10(np.maximum(mel, sys.float_info.epsilon))
    n_vectors = log_mel.shape[1] - n_frames + 1
    if n_vectors < 1:
        return np.empty((0, dims), dtype=np.float32)
    vectors = np.zeros((n_vectors, dims), dtype=np.float32)
    for t in range(n_frames):
        vectors[:, n_mels * t: n_mels * (t + 1)] = log_mel[:, t: t + n_vectors].T
    return vectors


def denoise_wav2spec(waveform: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Peak-normalized magnitude spectrogram + phase, for denoising models.

    The two come back in different layouts: the spectrogram as
    ``(1, frames, bins)`` and the phase as ``(bins, frames)``, the way
    :func:`denoise_spec2wav` takes them back.

    :param waveform: a mono waveform.
    :returns: ``(spectrogram, phase)``, ``(1, frames, bins)`` and
        ``(bins, frames)``, Hann frames of 512 every 256 samples.
    :raises FeatureError: for a silent clip, which has no peak to normalise by.

    >>> y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    >>> spec, phase = kudio.denoise_wav2spec(y)
    >>> spec.shape, phase.shape
    ((1, 63, 257), (257, 63))
    """
    waveform = _clip(waveform, "denoise_wav2spec")
    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if not peak > 0:
        raise FeatureError("denoise_wav2spec(): got a silent clip; there is no "
                           "peak to normalise by")
    D = _spectral.stft(waveform / peak, 512, 256, 512, 'hann', "denoise_wav2spec")
    D += np.finfo(float).eps
    Sxx = np.abs(D)
    phase = np.angle(D)
    Sxx_mean = np.mean(Sxx, axis=1, keepdims=True)
    Sxx_std = np.std(Sxx, axis=1, keepdims=True) + 1e-12
    Sxx_r = (Sxx - Sxx_mean) / Sxx_std
    return np.reshape(Sxx_r.T, (1, Sxx_r.shape[1], Sxx_r.shape[0])), phase


def denoise_spec2wav(spec: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """A waveform from a magnitude spectrogram and a phase in the geometry
    :func:`denoise_wav2spec` uses, Hann frames of 512 every 256 samples, scaled
    to a peak of 1.

    It is not the inverse of :func:`denoise_wav2spec`. That one standardises
    each bin by its mean and spread over the clip, and neither is passed on,
    so *spec* is taken as the magnitude itself, what a model gives back, say.
    And with no length to go by it stops at the last whole hop: a clip of
    ``len(y)`` samples comes back as ``len(y) - len(y) % 256``, 15872 of
    16000, the last part of a hop having no frame of its own after it.

    :param spec: ``(frames, bins)``, with or without the axis of 1 in front.
    :param phase: ``(bins, frames)``.
    :returns: a waveform with a peak of 1, float64 when *spec* or *phase* is
        float64 and float32 otherwise.
    :raises FeatureError: for two that do not go together, or anything but finite
        real numbers.

    >>> y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    >>> magnitude = np.abs(kudio.STFT(window="hann").analyse(y))
    >>> phase = kudio.denoise_wav2spec(y)[1]
    >>> out = kudio.denoise_spec2wav(magnitude, phase)
    >>> len(out), float(np.max(np.abs(out)))
    (15872, 1.0)
    """
    where = "denoise_spec2wav"
    spec, phase = _numbers(spec, where), _numbers(phase, where)
    if phase.ndim != 2 or spec.shape not in (phase.shape[::-1], (1,) + phase.shape[::-1]):
        raise FeatureError(f"{where}(): takes a spectrogram (1, frames, bins) or (frames, bins) "
                           f"and its phase (bins, frames), got shapes {spec.shape} and "
                           f"{phase.shape}")
    spec = finite(spec, where, FeatureError).reshape(phase.shape[::-1]).T
    pred_wav = _spectral.istft(np.multiply(spec, np.exp(1j * finite(phase, where, FeatureError))),
                               512, 256, 512, 'hann', who=where)
    peak = float(np.max(np.abs(pred_wav))) if pred_wav.size else 0.0
    return pred_wav / peak if peak > 0 else pred_wav


def _numbers(values, where: str) -> np.ndarray:
    """*values* as an array of real numbers."""
    values = np.asarray(values)
    if values.dtype.kind not in 'fiu':
        raise FeatureError(f"{where}(): takes real numbers, got {values.dtype}")
    return values


def _matrix(frames, where: str, dtype=np.float32) -> np.ndarray:
    """*frames* as float32, or *dtype*: booleans, integers and floats. Complex
    numbers would lose their imaginary part, and objects and text are no numbers
    until something says which."""
    try:
        frames = np.asarray(frames)
    except (TypeError, ValueError) as e:              # rows of different lengths
        raise FeatureError(f"{where}(): takes a matrix of numbers: {e}") from None
    if frames.dtype.kind not in 'biuf':
        raise FeatureError(f"{where}(): takes real numbers, got {frames.dtype}")
    return np.asarray(frames, dtype=dtype)


_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _in_float32(work: Callable[[np.ndarray], np.ndarray], frames: np.ndarray,
                where: str) -> np.ndarray:
    """``work(frames)`` in float32, or worked out in float64 where a sum or a
    difference inside went past what float32 holds, as long as what comes out
    fits in float32."""
    with np.errstate(over='ignore', invalid='ignore'):
        out = work(frames)
    if np.isfinite(out).all() or not np.isfinite(frames).all():
        return out.astype(np.float32, copy=False)
    with np.errstate(over='ignore', invalid='ignore'):
        wide = work(frames.astype(np.float64))
    if not np.isfinite(wide).all():          # NaN in the statistics: it was never float32's
        return out.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(wide)))
    if peak > _FLOAT32_MAX:
        raise FeatureError(f"{where}(): the numbers that come out go as high as {peak:g}, and "
                           f"float32, which it gives them back in, holds {_FLOAT32_MAX:.2g} at "
                           f"most")
    return wide.astype(np.float32)


def _context(context, where: str, name: str = 'context') -> int:
    number = whole(context)
    if number is None or number < 0:
        raise FeatureError(f"{where}(): {name} must be >= 0, a whole number, got {context!r}")
    return number


def stack_context(frames: np.ndarray, context: int,
                  pad: str = 'edge') -> np.ndarray:
    """Stack ``±context`` neighbouring frames onto each frame.

    ``(frames, dim)`` -> ``(frames, dim * (2 * context + 1))``, one output row
    per input row: the edges are padded rather than dropped, so a prediction
    made from the result lines up 1:1 with the input.

    Works on *any* feature matrix — MFCC, mel, log-spectrogram — unlike the
    ``forward_backward`` argument of :func:`waveform_to_spectrogram`, which
    only reaches the spectrogram it computes itself.

    :param frames: ``(frames, dim)``.
    :param context: frames taken on each side, 0 or more.
    :param pad: ``'edge'`` repeats the first/last frame; ``'zero'`` pads with
        zeros, which is what ``forward_backward`` uses. Zero is not silence: in
        log10 power it is a power of 1, and after a :class:`Standardizer` it is
        the mean frame. ``'edge'`` avoids inventing a step at the boundary.

    >>> kudio.stack_context(np.zeros((10, 40)), context=2).shape
    (10, 200)

    No frames are ``(0, dim * (2 * context + 1))``, as :class:`ContextFrames`
    gives them.

    :returns: ``(frames, dim * (2 * context + 1))``, oldest frame first in each
        row.
    :raises FeatureError: for anything but a matrix of real numbers, and a
        *context* that is not a whole number of 0 or more.
    """
    frames = _matrix(frames, 'stack_context')
    if frames.ndim != 2:
        raise FeatureError(f"stack_context(): frames must be 2-D, got shape {frames.shape}")
    context = _context(context, 'stack_context')
    if context == 0:
        return frames.copy()                   # never the caller's own array
    if pad not in ('edge', 'zero'):
        raise FeatureError(f"stack_context(): pad must be 'edge' or 'zero', got {pad!r}")

    width = 2 * context + 1
    n, dim = frames.shape
    if not n:                                           # no edge to repeat
        return np.empty((0, dim * width), dtype=np.float32)
    mode = 'edge' if pad == 'edge' else 'constant'
    padded = np.pad(frames, ((context, context), (0, 0)), mode=mode)
    out = np.empty((n, dim * width), dtype=np.float32)
    for i in range(width):
        out[:, i * dim:(i + 1) * dim] = padded[i:i + n]
    return out


class ContextFrames:
    """:func:`stack_context` over a whole corpus, stacked a batch at a time.

    Stacking ±5 frames makes every row eleven rows wide, so a training set
    stacked up front takes eleven times the memory of its features. This
    keeps the features once -- each utterance padded at its own edges, so no
    window reaches into the next utterance -- and stacks only the rows asked
    for:

    >>> rng = np.random.default_rng(0)
    >>> features = [rng.standard_normal((n, 40)) for n in (300, 120)]
    >>> bank = kudio.ContextFrames(features, context=5)
    >>> bank.shape
    (420, 440)
    >>> bank[[0, 299, 300]].shape          # indices, a slice or a mask
    (3, 440)

    Row *i* is row *i* of ``np.vstack([stack_context(f, context, pad) for f in
    features])``, so a target built with ``np.vstack(targets)`` lines up with
    it index for index. A single ``(frames, dim)`` matrix is one utterance; a
    3-D array is read as a stack of them.

    :param utterances: the feature matrices, ``(frames, dim)`` each, one dim
        for all.
    :param context: frames taken on each side, 0 or more.
    :param pad: ``'edge'``, the default, or ``'zero'``, as in
        :func:`stack_context`.
    :raises FeatureError: for no utterance at all, matrices of different
        widths or of another shape, a *context* that is not a whole number of
        0 or more, and a *pad* it does not know.
    """

    def __init__(self, utterances: Union[np.ndarray, Sequence[np.ndarray]],
                 context: int, pad: str = 'edge'):
        context = _context(context, 'ContextFrames')
        if pad not in ('edge', 'zero'):
            raise FeatureError(f"ContextFrames(): pad must be 'edge' or 'zero', got {pad!r}")
        if isinstance(utterances, np.ndarray) and utterances.ndim == 2:
            utterances = [utterances]
        mats = [_matrix(u, 'ContextFrames') for u in utterances]
        if not mats:
            raise FeatureError("ContextFrames(): needs at least one utterance")
        if any(m.ndim != 2 for m in mats) or len({m.shape[1] for m in mats}) != 1:
            raise FeatureError("ContextFrames(): every utterance must be (frames, dim) "
                               f"with one dim, got {sorted({m.shape for m in mats})}")
        self.context = context
        self.dim = int(mats[0].shape[1])
        mode = 'edge' if pad == 'edge' else 'constant'
        padded, centres, offset = [], [], 0
        for m in mats:
            if not len(m):
                continue
            padded.append(np.pad(m, ((context, context), (0, 0)), mode=mode))
            centres.append(offset + context + np.arange(len(m)))
            offset += len(m) + 2 * context
        self._frames = (np.concatenate(padded) if padded
                        else np.empty((0, self.dim), np.float32))
        self._centres = (np.concatenate(centres) if centres
                         else np.empty(0, dtype=np.intp))
        self._window = np.arange(-context, context + 1)

    @property
    def shape(self) -> Tuple[int, int]:
        """``(rows, dim * (2 * context + 1))``, as ``np.vstack`` would give.

        :returns: the shape of the stacked matrix, which is never built whole.
        """
        return len(self), self.dim * len(self._window)

    def __len__(self) -> int:
        return len(self._centres)

    def __getitem__(self, index) -> np.ndarray:
        centres = self._centres[index]
        rows = np.atleast_1d(centres)[:, None] + self._window
        out = self._frames[rows].reshape(len(rows), -1)
        return out[0] if np.ndim(centres) == 0 else out

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        out = self[:]
        return out if dtype is None else out.astype(dtype)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"<ContextFrames {self.shape[0]} x {self.shape[1]} "
                f"(context ±{self.context}, {self._frames.nbytes / 2**20:.0f} MiB)>")


def frame_windows(frames: np.ndarray, n_frames: int,
                  pad: str = 'edge') -> np.ndarray:
    """Cut a feature matrix into fixed-length windows.

    ``(frames, dim)`` -> ``(n_windows, n_frames, dim)``. The tail is padded
    rather than dropped, so a clip shorter than one window still yields one —
    the shape sequence models are trained on.

    >>> kudio.frame_windows(np.zeros((60, 40)), n_frames=16).shape
    (4, 16, 40)

    :param frames: ``(frames, dim)``.
    :param n_frames: frames in each window, 1 or more.
    :param pad: ``'edge'``, the default, fills the tail with copies of the last
        frame; ``'zero'`` with zeros.
    :returns: ``(ceil(frames / n_frames), n_frames, dim)``.
    :raises FeatureError: for anything but a matrix with at least one frame,
        an *n_frames* that is not a whole number of 1 or more, and a *pad* it
        does not know.
    """
    frames = _matrix(frames, 'frame_windows')
    if frames.ndim != 2:
        raise FeatureError(f"frame_windows(): frames must be 2-D, got shape {frames.shape}")
    given, n_frames = n_frames, whole(n_frames)
    if n_frames is None or n_frames < 1:
        raise FeatureError(f"frame_windows(): n_frames must be >= 1, a whole number, got {given!r}")
    if pad not in ('edge', 'zero'):
        raise FeatureError(f"frame_windows(): pad must be 'edge' or 'zero', got {pad!r}")

    n, dim = frames.shape
    if n == 0:
        raise FeatureError("frame_windows(): there are no frames to cut into windows; "
                           "a clip too short for its features gives an empty matrix")
    n_windows = max(1, int(np.ceil(n / n_frames)))
    missing = n_windows * n_frames - n
    if missing:
        mode = 'edge' if pad == 'edge' else 'constant'
        frames = np.pad(frames, ((0, missing), (0, 0)), mode=mode)
    return frames.reshape(n_windows, n_frames, dim)


class Standardizer:
    """Per-column mean/std normalisation, with the statistics saved alongside.

    Fit on the training features, then reused verbatim at inference — the
    statistics are as much a part of a trained model as its weights, and a
    model loaded without them produces confident nonsense.

    >>> train = np.random.default_rng(0).standard_normal((500, 4)) * [1, 2, 3, 4]
    >>> std = kudio.Standardizer().fit(train)
    >>> x = std.transform(train)
    >>> np.allclose(x.mean(axis=0), 0, atol=1e-6), np.allclose(x.std(axis=0), 1)
    (True, True)
    >>> np.allclose(std.inverse(x), train, atol=1e-4)
    True
    >>> std.save("stats").name
    'stats.npz'

    :param mean: each column's mean, to start from statistics already known;
        None, the default, until :meth:`fit`.
    :param std: each column's standard deviation, likewise.
    """

    def __init__(self, mean: Optional[np.ndarray] = None,
                 std: Optional[np.ndarray] = None):
        self.mean = mean
        self.std = std

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        if not self.fitted:
            return "<Standardizer unfitted>"
        return f"<Standardizer dim={len(self.mean)}>"

    @property
    def fitted(self) -> bool:
        """Whether there are statistics to apply, from :meth:`fit`,
        :meth:`load` or the constructor.

        >>> kudio.Standardizer().fitted
        False
        """
        return self.mean is not None and self.std is not None

    def fit(self, frames: np.ndarray) -> "Standardizer":
        """Learn each column's mean and standard deviation from *frames*
        ``(rows, dim)`` -- the training set, never the data it is applied to.

        :param frames: ``(rows, dim)``.
        :returns: the Standardizer itself, so that ``Standardizer().fit(x)``
            reads as one step. 1e-8 is added to every deviation.
        :raises FeatureError: for anything but a matrix of finite numbers with a
            row or more, and for numbers past what float32, which it works in,
            holds. The statistics are as they were.

        >>> train = np.random.default_rng(0).standard_normal((500, 4)) * [1, 2, 3, 4]
        >>> std = kudio.Standardizer().fit(train)
        >>> std.mean.shape, std.std.shape
        ((4,), (4,))
        """
        # looked at as they came: cast to float32 first, 1e39 was inf, and
        # called not finite
        frames = _matrix(frames, 'Standardizer.fit', np.float64)
        if frames.ndim != 2:
            raise FeatureError(f"Standardizer.fit(): frames must be 2-D, got shape {frames.shape}")
        if not frames.size:
            raise FeatureError(f"Standardizer.fit(): got no frames to learn from, shape "
                               f"{frames.shape}")
        bad = int(np.count_nonzero(~np.isfinite(frames)))
        if bad:
            raise FeatureError(f"Standardizer.fit(): got {bad} number(s) that are not finite (NaN "
                               f"or inf), and one is the mean of its whole column")
        peak = float(np.max(np.abs(frames)))
        if peak > _FLOAT32_MAX:
            raise FeatureError(f"Standardizer.fit(): the numbers go as high as {peak:g}, and "
                               f"float32, which it works in, holds {_FLOAT32_MAX:.2g} at most")
        frames = frames.astype(np.float32)
        # a deviation is no larger than the peak, but its square was summed in
        # float32: past 1.8e19 that was inf
        mean = _in_float32(lambda f: f.mean(axis=0), frames, 'Standardizer.fit')
        std = _in_float32(lambda f: f.std(axis=0), frames, 'Standardizer.fit')
        self.mean, self.std = mean, std + 1e-8
        return self

    def transform(self, frames: np.ndarray) -> np.ndarray:
        """``(frames - mean) / std``, column by column, as float32. *frames* are
        ``(rows, dim)``, or anything else whose last axis is *dim* long: one
        frame, or a batch of sequences.

        :param frames: what to standardise.
        :returns: float32, the shape of *frames*.
        :raises FeatureError: for frames of another width, and for a
            Standardizer with no statistics.

        >>> train = np.random.default_rng(0).standard_normal((500, 4)) * [1, 2, 3, 4]
        >>> std = kudio.Standardizer().fit(train)
        >>> std.transform(train[:2]).shape, std.transform(train[:2]).dtype
        ((2, 4), dtype('float32'))
        """
        frames = self._columns(frames, 'transform')
        return _in_float32(lambda f: (f - self.mean) / self.std, frames, 'Standardizer.transform')

    def inverse(self, frames: np.ndarray) -> np.ndarray:
        """Undo :meth:`transform` — used to map a prediction back.

        :param frames: standardised frames, the last axis *dim* long.
        :returns: ``frames * std + mean``, float32.
        :raises FeatureError: for frames of another width, and for a
            Standardizer with no statistics.

        >>> train = np.random.default_rng(0).standard_normal((500, 4)) * [1, 2, 3, 4]
        >>> std = kudio.Standardizer().fit(train)
        >>> np.allclose(std.inverse(std.transform(train)), train, atol=1e-4)
        True
        """
        frames = self._columns(frames, 'inverse')
        return _in_float32(lambda f: f * self.std + self.mean, frames, 'Standardizer.inverse')

    @staticmethod
    def _numbers(frames, where: str) -> np.ndarray:
        return _matrix(frames, f'Standardizer.{where}')

    def _columns(self, frames, where: str) -> np.ndarray:
        # one of another width would be spread over the columns, or they over it
        self._check(where)
        frames = self._numbers(frames, where)
        fitted = np.shape(self.mean)
        if fitted and (not frames.ndim or frames.shape[-1] != fitted[-1]):
            raise FeatureError(f"Standardizer.{where}(): was fitted on frames {fitted[-1]} wide, "
                               f"and got shape {frames.shape}")
        return frames

    def fit_transform(self, frames: np.ndarray) -> np.ndarray:
        """:meth:`fit` on *frames*, then :meth:`transform` them.

        :param frames: ``(rows, dim)``.
        :returns: the standardised frames, float32.
        :raises FeatureError: for what :meth:`fit` refuses.

        >>> train = np.random.default_rng(0).standard_normal((500, 4)) * [1, 2, 3, 4]
        >>> kudio.Standardizer().fit_transform(train).shape
        (500, 4)
        """
        with called_as('Standardizer.fit_transform', 'Standardizer.fit',
                       'Standardizer.transform'):
            return self.fit(frames).transform(frames)

    def _check(self, where: str) -> None:
        if not self.fitted:
            raise FeatureError(f"Standardizer.{where}(): it has not been fitted; call "
                               f"fit() first")

    def save(self, path: PathLike) -> Path:
        """Write the statistics to an ``.npz`` file and return its path.

        numpy adds ``.npz`` to a name without it, so the path returned is the
        file actually written: ``save('stats')`` returns ``stats.npz``.

        :param path: where to write; missing folders are made.
        :returns: the path of the file written.
        :raises FeatureError: for a Standardizer with no statistics.

        >>> train = np.random.default_rng(0).standard_normal((500, 4)) * [1, 2, 3, 4]
        >>> kudio.Standardizer().fit(train).save("runs/stats").as_posix()
        'runs/stats.npz'
        """
        path = given_path(path, 'path', 'Standardizer.save')
        self._check('save')
        path = Path(path)
        if path.suffix != '.npz':
            path = path.parent / (path.name + '.npz')
        _textfile.in_the_way(path, 'statistics file')
        path.parent.mkdir(parents=True, exist_ok=True)
        with _textfile.said(path, 'statistics file', 'write'):
            np.savez(str(path), mean=self.mean, std=self.std)
        return path

    @classmethod
    def load(cls, path: PathLike) -> "Standardizer":
        """Read statistics :meth:`save` wrote. ``'stats'`` finds ``stats.npz``.

        :param path: the file :meth:`save` wrote.
        :returns: a fitted :class:`Standardizer`.

        >>> train = np.random.default_rng(0).standard_normal((500, 4)) * [1, 2, 3, 4]
        >>> path = kudio.Standardizer().fit(train).save("stats")
        >>> kudio.Standardizer.load("stats").fitted
        True
        """
        path = given_path(path, 'path', 'Standardizer.load')
        path = Path(path)
        if not path.exists() and path.suffix != '.npz':
            path = path.parent / (path.name + '.npz')
        with _textfile.said(path, 'statistics file', 'read'):
            try:
                data = np.load(str(path))
            except ValueError:
                # what numpy says of any file that is not one, a JSON say, is
                # that it will not unpickle it
                data = None
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise ValueError(f"Could not read statistics file: {path} (it is not an .npz "
                             f"that Standardizer.save writes)")
        with data:
            if not {'mean', 'std'} <= set(data.files):
                raise ValueError(f"Could not read statistics file: {path} (it holds no "
                                 f"mean and std, as an .npz that Standardizer.save writes "
                                 f"does)")
            return cls(mean=data['mean'], std=data['std'])


def wave_slicing(y: np.ndarray, frame_length: int = 2048,
                 hop_length: int = 512, is_reshape: bool = True) -> np.ndarray:
    """Slice a mono waveform into overlapping frames: one after the other in one
    vector, or ``(frame_length, frames)`` without *is_reshape*, a read-only view
    of *y*. Samples past the last whole frame are left out.

    :param frame_length: samples in a frame, 2048 by default.
    :param hop_length: samples between frames, 512 by default.
    :param is_reshape: one vector, True by default; False gives
        ``(frame_length, frames)``.
    :returns: the frames, as one vector or ``(frame_length, frames)``.
    :raises FeatureError: for a clip shorter than a frame, and for a size that is
        not a whole number of 1 or more.

    >>> kudio.wave_slicing(np.arange(10.0), frame_length=4, hop_length=2, is_reshape=False)
    array([[0., 2., 4., 6.],
           [1., 3., 5., 7.],
           [2., 4., 6., 8.],
           [3., 5., 7., 9.]])
    """
    is_reshape = flag(is_reshape, 'is_reshape', 'wave_slicing', FeatureError)
    frame_length = _samples(frame_length, 'frame_length', "wave_slicing")
    hop_length = _samples(hop_length, 'hop_length', "wave_slicing")
    y = channels_last(y, "wave_slicing", FeatureError)
    y = _one_axis(y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y, "wave_slicing")
    if len(y) < frame_length:
        raise FeatureError(f"wave_slicing(): the clip has {len(y)} sample(s), fewer than one "
                           f"frame of {frame_length}")
    frames = np.lib.stride_tricks.sliding_window_view(y, frame_length)[::hop_length]
    return frames.reshape(-1) if is_reshape else frames.T


def features2matrix(features: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate feature matrices ``(rows, dim)``, and label each row with the
    place of its matrix in the list.

    :param features: ``(rows, dim)`` matrices, one dim for all.
    :returns: ``(matrix, labels)``: the rows one under another, and for each
        row the position of its matrix in the list, as floats.
    :raises FeatureError: for an empty list, and for anything in it that is not a
        matrix as wide as the first.

    >>> matrix, labels = kudio.features2matrix([np.zeros((3, 2)), np.ones((2, 2))])
    >>> matrix.shape, labels
    ((5, 2), array([0., 0., 0., 1., 1.]))
    """
    matrices = [np.asarray(f) for f in features]
    if not matrices:
        raise FeatureError("features2matrix(): joins matrices, and there are none")
    for i, m in enumerate(matrices):
        if m.ndim != 2:
            raise FeatureError(f"features2matrix(): joins matrices (rows, dim), and item {i} has "
                               f"shape {m.shape}")
        if m.shape[1] != matrices[0].shape[1]:
            raise FeatureError(f"features2matrix(): item {i} has {m.shape[1]} columns and item 0 "
                               f"has {matrices[0].shape[1]}")
    labels = np.concatenate([i * np.ones(len(m)) for i, m in enumerate(matrices)])
    return np.vstack(matrices), labels
