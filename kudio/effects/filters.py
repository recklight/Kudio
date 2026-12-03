# -*- coding: utf-8 -*-
"""Butterworth band filters.

The everyday shaping moves — drop the rumble below 80 Hz, throw away everything
above the band you actually care about, isolate one. `wavelet_low_pass_filter`
in :mod:`kudio.enhance` is a denoising algorithm that happens to be low-pass;
this is the plain filter, and the two are not substitutes.

Filtering is **zero-phase by default** (`scipy.signal.sosfiltfilt`): the signal
is run forwards and backwards, so nothing is shifted in time. That matters when
a filtered copy has to line up sample-for-sample with the original — an A/B, a
spectrogram overlay, a training target. Pass ``zero_phase=False`` for the
causal, real-time-shaped version.
"""
from __future__ import annotations

from typing import Sequence, Tuple, Union

import numpy as np

from kudio._numbers import count, flag, real
from kudio._samples import channels_last, finite, real_samples, to_float
from kudio.core._policy import sample_rate
from kudio.exceptions import FeatureError

__all__ = ['highpass', 'lowpass', 'bandpass', 'bandstop', 'band_filter']

_BTYPES = ('highpass', 'lowpass', 'bandpass', 'bandstop')


def _check_cutoff(cutoff: Union[float, Sequence[float]], sr: int,
                  btype: str, where: str) -> Union[float, Tuple[float, float]]:
    nyquist = sr / 2.0
    if btype in ('bandpass', 'bandstop'):
        try:
            low, high = (real(c) for c in cutoff)  # type: ignore[misc]
        except (TypeError, ValueError):
            raise FeatureError(
                f"{where}(): {btype} needs two cutoffs, got {cutoff!r}") from None
        if low is None or high is None or not 0.0 < low < high < nyquist:
            raise FeatureError(
                f"{where}(): {btype} needs 0 < low < high < Nyquist ({nyquist:.1f} Hz), "
                f"got {cutoff!r}")
        return low, high

    value = real(cutoff)
    if value is None or not 0.0 < value < nyquist:
        raise FeatureError(
            f"{where}(): cutoff must be between 0 and Nyquist ({nyquist:.1f} Hz) for "
            f"sr={sr}, got {cutoff!r}")
    return value


def band_filter(y: np.ndarray, sr: int, cutoff: Union[float, Sequence[float]],
                btype: str = 'highpass',
                order: int = 4, zero_phase: bool = True) -> np.ndarray:
    """Butterworth filter of any of the four kinds.

    :param y: mono, or ``(frames, channels)``.
    :param sr: its rate, in Hz.
    :param cutoff: one frequency in Hz, or ``(low, high)`` for band types.
    :param btype: ``'highpass'``, the default, ``'lowpass'``, ``'bandpass'``
        or ``'bandstop'``.
    :param order: filter order. Zero-phase filtering applies it twice, so the
        effective roll-off is ``2 * order``.
    :param zero_phase: forwards-and-backwards (no delay) when True.
    :returns: the filtered audio, the shape and type of *y*.
    :raises FeatureError: for a *btype* it does not know, and for what the
        four functions below refuse.

    A ``(frames, channels)`` array is filtered along its frames, each channel
    on its own. Integer audio comes back in its own type, rounded and held to
    the type's range: a filter overshoots at an edge, and cast straight back a
    near-full-scale int16 square wave through a 2 kHz low-pass had 1194
    samples wrap round to the other sign.

    >>> sr = 16000
    >>> t = np.arange(sr) / sr
    >>> def level(x, f):     # dB at frequency f, in the middle of the clip
    ...     return round(20 * np.log10(np.std(x[4000:12000]) / np.std(np.sin(2 * np.pi * f * t))))
    >>> level(kudio.band_filter(np.sin(2 * np.pi * 1000 * t), sr, 2000, btype="lowpass"), 1000)
    0
    """
    return _filtered(y, sr, cutoff, btype, order, zero_phase, 'band_filter')


def _filtered(y, sr, cutoff, btype: str, order, zero_phase, where: str) -> np.ndarray:
    """:func:`band_filter`, its refusals in the name of *where*, the function
    called: band_filter itself, or highpass and the others it does for."""
    zero_phase = flag(zero_phase, 'zero_phase', where, FeatureError)
    if btype not in _BTYPES:
        raise FeatureError(f"{where}(): btype must be one of {_BTYPES}, got {btype!r}")
    order = count(order, 'order', where, FeatureError)

    sr = sample_rate(sr, where, FeatureError)
    wn = _check_cutoff(cutoff, sr, btype, where)
    y = channels_last(y, where, FeatureError)
    if y.ndim > 2:
        raise FeatureError(f"{where}(): expected (frames,) or (frames, channels), got shape "
                           f"{y.shape}")
    x, back = to_float(y, where, FeatureError)
    if y.size == 0:
        return y.copy()
    finite(np.asarray(x), where, FeatureError)             # one NaN is all that follows it

    # here and not with the module, which `import kudio` loads: scipy.signal
    # takes twice as long to import as the rest of kudio together
    from scipy.signal import butter, sosfilt, sosfiltfilt

    # axis=0 throughout: scipy filters the last axis by default, which on a
    # channels-last array is the channel axis
    sos = butter(order, wn, btype=btype, fs=sr, output='sos')
    if not zero_phase:
        return back(sosfilt(sos, x, axis=0))

    # sosfiltfilt reflects the signal at both ends by 3 * n_sections * 2
    # samples; a clip shorter than that cannot be padded and scipy raises.
    # Shrinking the pad is better than refusing to filter a short selection.
    padlen = min(3 * (2 * len(sos) + 1), y.shape[0] - 1)
    if padlen < 1:
        raise FeatureError(
            f"{where}(): the clip is too short to filter ({y.shape[0]} samples)")
    return back(sosfiltfilt(sos, x, axis=0, padlen=padlen))


def highpass(y: np.ndarray, sr: int, cutoff: float = 80.0, order: int = 4,
             zero_phase: bool = True) -> np.ndarray:
    """Remove everything below *cutoff* Hz — rumble, handling noise, DC drift.

    >>> sr = 16000
    >>> t = np.arange(sr) / sr
    >>> def level(x, f):     # dB at frequency f, in the middle of the clip
    ...     return round(20 * np.log10(np.std(x[4000:12000]) / np.std(np.sin(2 * np.pi * f * t))))
    >>> level(kudio.highpass(np.sin(2 * np.pi * 50 * t), sr, cutoff=80), 50)          # mains hum
    -33
    >>> level(kudio.highpass(np.sin(2 * np.pi * 1000 * t), sr, cutoff=80), 1000)      # the voice
    0

    :param cutoff: in Hz, 80 by default.
    :param y: mono, or ``(frames, channels)``.
    :param sr: its rate, in Hz.
    :param order: filter order, 4 by default; zero-phase filtering applies it
        twice.
    :param zero_phase: forwards and backwards, with no delay, when True, the
        default; False is the one-pass causal filter.
    :returns: the filtered audio, the shape and type of *y*.
    :raises FeatureError: for an edge not strictly between 0 and Nyquist, band
        edges the wrong way round, NaN or inf samples, and a *zero_phase* that
        is not True or False.
    """
    zero_phase = flag(zero_phase, 'zero_phase', 'highpass', FeatureError)
    return _filtered(y, sr, cutoff, 'highpass', order, zero_phase, 'highpass')


def lowpass(y: np.ndarray, sr: int, cutoff: float = 8000.0, order: int = 4,
            zero_phase: bool = True) -> np.ndarray:
    """Remove everything above *cutoff* Hz — hiss, and anything past the band
    a downstream model was trained on.

    A *cutoff* at or above Nyquist leaves nothing to remove, so the clip comes
    back unchanged (a copy). That is also what the 8 kHz default does to audio
    at 16 kHz and below.

    >>> sr = 16000
    >>> t = np.arange(sr) / sr
    >>> def level(x, f):     # dB at frequency f, in the middle of the clip
    ...     return round(20 * np.log10(np.std(x[4000:12000]) / np.std(np.sin(2 * np.pi * f * t))))
    >>> level(kudio.lowpass(np.sin(2 * np.pi * 6000 * t), sr, cutoff=3000), 6000) < -60
    True

    :param cutoff: in Hz, 8000 by default.
    :param y: mono, or ``(frames, channels)``.
    :param sr: its rate, in Hz.
    :param order: filter order, 4 by default; zero-phase filtering applies it
        twice.
    :param zero_phase: forwards and backwards, with no delay, when True, the
        default; False is the one-pass causal filter.
    :returns: the filtered audio, the shape and type of *y*.
    :raises FeatureError: for an edge not strictly between 0 and Nyquist, band
        edges the wrong way round, NaN or inf samples, and a *zero_phase* that
        is not True or False.
    """
    zero_phase = flag(zero_phase, 'zero_phase', 'lowpass', FeatureError)
    sr = sample_rate(sr, 'lowpass', FeatureError)
    if real(cutoff) is not None and real(cutoff) >= sr / 2.0:
        return finite(channels_last(real_samples(y, 'lowpass', FeatureError),
                                    'lowpass', FeatureError), 'lowpass', FeatureError).copy()
    return _filtered(y, sr, cutoff, 'lowpass', order, zero_phase, 'lowpass')


def bandpass(y: np.ndarray, sr: int, low: float = 300.0, high: float = 3400.0,
             order: int = 4, zero_phase: bool = True) -> np.ndarray:
    """Keep only ``low..high`` Hz. The default is the telephone band.

    >>> sr = 16000
    >>> t = np.arange(sr) / sr
    >>> def level(x, f):     # dB at frequency f, in the middle of the clip
    ...     return round(20 * np.log10(np.std(x[4000:12000]) / np.std(np.sin(2 * np.pi * f * t))))
    >>> level(kudio.bandpass(np.sin(2 * np.pi * 100 * t), sr), 100) < -60
    True
    >>> level(kudio.bandpass(np.sin(2 * np.pi * 1000 * t), sr), 1000)
    0

    :param low: the lower edge in Hz, 300 by default.
    :param high: the upper edge in Hz, 3400 by default.
    :param y: mono, or ``(frames, channels)``.
    :param sr: its rate, in Hz.
    :param order: filter order, 4 by default; zero-phase filtering applies it
        twice.
    :param zero_phase: forwards and backwards, with no delay, when True, the
        default; False is the one-pass causal filter.
    :returns: the filtered audio, the shape and type of *y*.
    :raises FeatureError: for an edge not strictly between 0 and Nyquist, band
        edges the wrong way round, NaN or inf samples, and a *zero_phase* that
        is not True or False.
    """
    zero_phase = flag(zero_phase, 'zero_phase', 'bandpass', FeatureError)
    return _filtered(y, sr, (low, high), 'bandpass', order, zero_phase, 'bandpass')


def bandstop(y: np.ndarray, sr: int, low: float = 45.0, high: float = 55.0,
             order: int = 4, zero_phase: bool = True) -> np.ndarray:
    """Remove ``low..high`` Hz. The default straddles 50 Hz mains hum; use
    ``(55, 65)`` where the mains run at 60.

    >>> sr = 16000
    >>> t = np.arange(sr) / sr
    >>> def level(x, f):     # dB at frequency f, in the middle of the clip
    ...     return round(20 * np.log10(np.std(x[4000:12000]) / np.std(np.sin(2 * np.pi * f * t))))
    >>> level(kudio.bandstop(np.sin(2 * np.pi * 50 * t), sr), 50)
    -53
    >>> level(kudio.bandstop(np.sin(2 * np.pi * 1000 * t), sr), 1000)
    0

    :param low: the lower edge in Hz, 45 by default.
    :param high: the upper edge in Hz, 55 by default.
    :param y: mono, or ``(frames, channels)``.
    :param sr: its rate, in Hz.
    :param order: filter order, 4 by default; zero-phase filtering applies it
        twice.
    :param zero_phase: forwards and backwards, with no delay, when True, the
        default; False is the one-pass causal filter.
    :returns: the filtered audio, the shape and type of *y*.
    :raises FeatureError: for an edge not strictly between 0 and Nyquist, band
        edges the wrong way round, NaN or inf samples, and a *zero_phase* that
        is not True or False.
    """
    zero_phase = flag(zero_phase, 'zero_phase', 'bandstop', FeatureError)
    return _filtered(y, sr, (low, high), 'bandstop', order, zero_phase, 'bandstop')
