# -*- coding: utf-8 -*-
"""Everyday editing moves: fades, reversal, DC removal.

None of these are clever. They are here because every audio editor has them and
because doing them by hand is where the off-by-one lives — a fade that reaches
zero one sample early leaves a click exactly where the fade was meant to
prevent one.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from kudio._numbers import within
from kudio._samples import as_float, channels_last, finite, to_float
from kudio.core._policy import called_as, sample_rate, warn
from kudio.exceptions import FeatureError

__all__ = ['fade_in', 'fade_out', 'fade', 'reverse', 'remove_dc',
           'crossfade', 'splice']

SHAPES = ('linear', 'cosine', 'exponential')
_EXP_FLOOR_DB = -60.0
#: Enough to remove the step at a cut, short enough that nothing is heard to
#: happen. Below ~2 ms the click starts coming back.
DEFAULT_CROSSFADE = 0.005


def _ramp(n: int, shape: str, name: str) -> np.ndarray:
    """A rising 0 → 1 curve of *n* samples, inclusive at both ends."""
    if shape not in SHAPES:
        raise FeatureError(f"{name}(): shape must be one of {SHAPES}, got {shape!r}")
    if n <= 1:
        return np.ones(max(n, 0), dtype=np.float64)

    t = np.linspace(0.0, 1.0, n)
    if shape == 'linear':
        return t
    if shape == 'cosine':
        # raised cosine: flat at both ends, so the fade neither starts nor
        # stops abruptly -- the shape a crossfade wants
        return 0.5 - 0.5 * np.cos(np.pi * t)
    # exponential: linear in decibels, which is what "fade out" sounds like.
    # Rescaled so it still reaches exactly 0 and 1 rather than the -60 dB floor.
    curve = 10.0 ** (_EXP_FLOOR_DB * (1.0 - t) / 20.0)
    return (curve - curve[0]) / (1.0 - curve[0])


def _shape(shape: str, where: str) -> str:
    if shape not in SHAPES:
        raise FeatureError(f"{where}(): shape must be one of {SHAPES}, got {shape!r}")
    return shape


def _clip_length(n_samples: int, sr: int) -> str:
    """How long a clip is, in samples too: a clip of one sample is 0.000 s to
    three places, which reads as an empty one."""
    return f"{n_samples} sample(s), {n_samples / sr:g} s"


def _fade_samples(n_samples: int, duration: float, sr: int, name: str, where: str) -> int:
    duration = within(duration, name, where, FeatureError, low=0, of=' of seconds')
    n = int(round(duration * sr))
    if n > n_samples:
        raise FeatureError(f"{where}(): {name}={duration:g} s is longer than the clip, "
                           f"{_clip_length(n_samples, sr)}")
    return n


def fade_in(y: np.ndarray, sr: int, duration: float = 0.01,
            shape: str = 'linear') -> np.ndarray:
    """Ramp the first *duration* seconds up from silence.

    >>> y = np.ones(16000)                       # one second of a constant
    >>> faded = kudio.fade_in(y, 16000, duration=0.05, shape='cosine')
    >>> round(float(faded[0]), 2), round(float(faded[400]), 2), round(float(faded[800]), 2)
    (0.0, 0.5, 1.0)

    A 10 ms default is the usual anti-click amount: long enough to remove the
    step at the start of a cut, short enough not to be heard as a fade.

    :param duration: seconds of ramp, 0.01 by default.
    :param y: mono, or ``(frames, channels)``.
    :param sr: its rate, in Hz.
    :param shape: ``'linear'``, the default, ``'cosine'`` or ``'exponential'``.
    :returns: a faded copy, the shape and type of *y*.
    :raises FeatureError: for a fade longer than the clip, a *shape* it does
        not know, and NaN or inf samples.
    """
    return _faded(y, sr, duration, shape, 'fade_in')


def fade_out(y: np.ndarray, sr: int, duration: float = 0.01,
             shape: str = 'linear') -> np.ndarray:
    """Ramp the last *duration* seconds down to silence.

    :param duration: seconds of ramp, 0.01 by default.
    :param y: mono, or ``(frames, channels)``.
    :param sr: its rate, in Hz.
    :param shape: ``'linear'``, the default, ``'cosine'`` or ``'exponential'``.
    :returns: a faded copy, the shape and type of *y*.
    :raises FeatureError: for a fade longer than the clip, a *shape* it does
        not know, and NaN or inf samples.

    >>> y = np.ones(16000)                       # one second of a constant
    >>> faded = kudio.fade_out(y, 16000)
    >>> float(faded[-161]), float(faded[-1])
    (1.0, 0.0)
    """
    return _faded(y, sr, duration, shape, 'fade_out')


def _faded(y: np.ndarray, sr: int, duration: float, shape: str,
           name: str) -> np.ndarray:
    sr = sample_rate(sr, name, FeatureError)
    shape = _shape(shape, name)
    y = channels_last(y, name, FeatureError)
    x, back = to_float(y, name, FeatureError)
    n = _fade_samples(y.shape[0], duration, sr, 'duration', name)
    if n == 0 or y.size == 0:
        return y.copy()
    out = x.astype(np.float64, copy=True)
    curve = _ramp(n, shape, name)
    if name == 'fade_out':
        out[-n:] *= curve[::-1] if y.ndim == 1 else curve[::-1, None]
    else:
        out[:n] *= curve if y.ndim == 1 else curve[:, None]
    return back(out)


def fade(y: np.ndarray, sr: int, fade_in_s: float = 0.01,
         fade_out_s: float = 0.01, shape: str = 'linear') -> np.ndarray:
    """Fade both ends in one call.

    The two ramps are checked against the clip length **together**, so a fade
    in and a fade out that overlap is an error rather than a silently
    multiplied middle.

    :param fade_in_s: seconds of ramp at the start, 0.01 by default.
    :param fade_out_s: seconds of ramp at the end, 0.01 by default.
    :param y: mono, or ``(frames, channels)``.
    :param sr: its rate, in Hz.
    :param shape: ``'linear'``, the default, ``'cosine'`` or ``'exponential'``.
    :returns: a faded copy, the shape and type of *y*.
    :raises FeatureError: for a fade longer than the clip, a fade in and a fade
        out that overlap, a *shape* it does not know, and NaN or inf samples.

    >>> y = np.ones(16000)                       # one second of a constant
    >>> faded = kudio.fade(y, 16000, fade_in_s=0.01, fade_out_s=0.01)
    >>> float(faded[0]), float(faded[8000]), float(faded[-1])
    (0.0, 1.0, 0.0)
    """
    sr = sample_rate(sr, 'fade', FeatureError)
    shape = _shape(shape, 'fade')
    y = channels_last(y, 'fade', FeatureError)
    n_in = _fade_samples(y.shape[0], fade_in_s, sr, 'fade_in_s', 'fade')
    n_out = _fade_samples(y.shape[0], fade_out_s, sr, 'fade_out_s', 'fade')
    if n_in + n_out > y.shape[0]:
        raise FeatureError(
            f"fade(): the fades overlap: fade_in_s={fade_in_s:g} s and "
            f"fade_out_s={fade_out_s:g} s are longer together than the clip, "
            f"{_clip_length(y.shape[0], sr)}")
    with called_as('fade', 'fade_in', 'fade_out'):
        return fade_out(fade_in(y, sr, fade_in_s, shape), sr, fade_out_s, shape)


def crossfade(first: np.ndarray, second: np.ndarray, sr: int,
              duration: float = DEFAULT_CROSSFADE,
              shape: str = 'equal_power') -> np.ndarray:
    """Join two clips through a short overlap, instead of butting them together.

    A hard splice puts a step in the waveform, and a step is a click. Blending
    the last *duration* of *first* into the first *duration* of *second*
    removes it.

    >>> sr = 16000
    >>> before, replacement, after = np.ones(8000), np.zeros(4000), np.ones(8000)
    >>> joined = kudio.crossfade(before, after, sr)      # 5 ms
    >>> len(joined)                                       # 80 samples of overlap
    15920

    **The result is shorter than the two parts** by *duration* — the overlap is
    shared, not inserted. That is not a rounding error to be papered over: a
    caller tracking positions in the audio has to account for it, and hiding it
    would make those positions silently wrong.

    Two clips of different types are read each on its own scale, and the result
    is of the first one's type: an int16 take from a recorder and a float one
    from a file meet at the level each was recorded at.

    :param shape: ``'equal_power'`` (sine/cosine) holds the perceived level
        steady when the two sides are **unrelated** — two different takes, two
        different sources. ``'linear'`` holds the *sum* steady, which is right
        when both sides are the same signal continuing; equal-power on alike
        material bumps the level by up to 3 dB. :func:`splice` therefore
        defaults to linear and this defaults to equal-power.

    A *duration* longer than either clip is cut to the shorter one's length,
    and a warning gives the overlap that was used, so the result is shorter
    than the parts by that and not by *duration*.
    """
    joined, used, asked = _joined(first, second, sr, duration, shape, 'crossfade')
    if used < asked:
        warn(f"crossfade(): duration={float(duration):g} s is {asked} samples, more than "
             f"the shorter clip has, so the overlap is {used} samples ({used / sr:g} s) "
             f"and the result that much shorter than the two")
    return joined


def _crossfade_shape(shape: str, where: str) -> None:
    if shape not in ('equal_power', 'linear'):
        raise FeatureError(
            f"{where}(): shape must be 'equal_power' or 'linear', got {shape!r}")


def _joined(first: np.ndarray, second: np.ndarray, sr: int, duration: float,
            shape: str, where: str) -> Tuple[np.ndarray, int, int]:
    """:func:`crossfade` for *where*, the function called, with the overlap
    it used and the one *duration* asked for, in samples."""
    sr = sample_rate(sr, where, FeatureError)
    first = channels_last(first, where, FeatureError)
    second = channels_last(second, where, FeatureError)
    a, back = to_float(first, where, FeatureError)
    b = as_float(second, where, FeatureError)
    # checked before the cases that need neither: a duration of -1 or a shape
    # of 'sine' went through whenever a side was empty or the overlap 0
    duration = within(duration, 'duration', where, FeatureError, low=0, of=' of seconds')
    _crossfade_shape(shape, where)
    if first.size == 0:
        return second.copy(), 0, 0
    if second.size == 0:
        return first.copy(), 0, 0
    if first.ndim not in (1, 2) or first.shape[1:] != second.shape[1:]:
        raise FeatureError(f"{where}(): joins two clips of as many channels, (frames,) or "
                           f"(frames, channels), and got shapes {first.shape} and {second.shape}")

    asked = int(round(duration * sr))
    n = min(asked, first.shape[0], second.shape[0])
    if n <= 0:
        if first.dtype == second.dtype:        # end to end, as they are
            return np.concatenate([first, second]), n, asked
        return back(np.concatenate([a, b])), n, asked

    t = np.linspace(0.0, 1.0, n)
    if shape == 'equal_power':
        down, up = np.cos(t * np.pi / 2.0), np.sin(t * np.pi / 2.0)
    else:
        down, up = 1.0 - t, t
    if first.ndim > 1:
        down, up = down[:, None], up[:, None]

    # an equal-power seam rises 3 dB above two int16 clips at 30000; `back`
    # holds it to the type's range
    blended = a[-n:] * down + b[:n] * up
    return back(np.concatenate([a[:-n], blended, b[n:]])), n, asked


def splice(parts: Sequence[np.ndarray], sr: int, duration: float = DEFAULT_CROSSFADE,
           shape: str = 'linear') -> np.ndarray:
    """Join several clips end to end, crossfading every seam.

    >>> sr = 16000
    >>> before, replacement, after = np.ones(8000), np.zeros(4000), np.ones(8000)
    >>> merged = kudio.splice([before, replacement, after], sr)
    >>> len(merged)                                       # two seams of 80
    19840

    Empty parts are skipped rather than producing a seam with nothing on one
    side. The result is shorter than the sum of the parts by one *duration* per
    seam; :func:`crossfade` explains why that matters. It is of the first
    part's type, whatever the others are. A seam where *duration* is longer
    than a part it joins is cut to that part's length, as in :func:`crossfade`,
    and one warning for the whole splice gives the overlaps used.

    **The default shape differs from `crossfade`'s, deliberately.** A splice
    joins two moments of the *same* recording, which are usually alike, and
    equal-power over-shoots on alike material: measured on a sine cut at a
    period boundary, equal-power raised the peak from 0.500 to 0.567 while
    linear left it at 0.500. A crossfade between genuinely different material
    is the other case, and defaults the other way.

    :param parts: the clips, in order; mono or ``(samples, channels)``.
    :param sr: their rate, in Hz.
    :param duration: each crossfade, in seconds.
    :param shape: ``'linear'`` (the default) or ``'equal_power'``, as
        :func:`crossfade` takes it.
    :returns: the joined clip; an empty float32 array when every part is
        empty.
    :raises FeatureError: for one array where a list of clips belongs, a
        *duration* under 0, a *shape* it does not know and a rate that is not
        positive.
    """
    sr = sample_rate(sr, 'splice', FeatureError)
    within(duration, 'duration', 'splice', FeatureError, low=0, of=' of seconds')
    _crossfade_shape(shape, 'splice')
    if isinstance(parts, np.ndarray) and parts.ndim < 2:
        raise FeatureError(f"splice(): takes a list of clips, and got one array of shape "
                           f"{parts.shape}")
    usable = [channels_last(p, 'splice', FeatureError)
              for p in parts if np.asarray(p).size]
    if not usable:
        return np.zeros(0, dtype=np.float32)
    merged = usable[0].copy()                  # never hand back the caller's array
    cut, asked = [], 0
    for part in usable[1:]:
        merged, used, asked = _joined(merged, part, sr, duration, shape, 'splice')
        if used < asked:
            cut.append(used)
    if cut:
        warn(f"splice(): duration={float(duration):g} s is {asked} samples, more than a part "
             f"has at {len(cut)} of the {len(usable) - 1} seam(s), which overlap by "
             f"{', '.join(map(str, cut))} samples instead")
    return merged


def reverse(y: np.ndarray) -> np.ndarray:
    """Play the waveform backwards. Multi-channel audio keeps its channels.

    :param y: mono or ``(samples, channels)``.
    :returns: a new array, the last sample first.

    >>> kudio.reverse(np.array([1.0, 2.0, 3.0]))
    array([3., 2., 1.])
    """
    y = channels_last(y, 'reverse', FeatureError)
    # a copy every time: of a view that runs backwards, y[::-1] runs forwards
    # through the caller's own samples, and ascontiguousarray handed those back
    return y[::-1].copy()


def remove_dc(y: np.ndarray) -> np.ndarray:
    """Subtract the mean, per channel.

    A constant offset costs headroom and shows up as an audible thump at every
    cut. This removes a *constant* one; an offset that drifts over a long
    recording is a very low frequency, and :func:`kudio.highpass` is the tool
    for that.

    :param y: mono or ``(samples, channels)``.
    :returns: *y* with each channel's mean taken out, in its own type.
    :raises FeatureError: for samples that are not finite.

    >>> kudio.remove_dc(np.array([[1.0, 10.0], [3.0, 30.0]]))
    array([[ -1., -10.],
           [  1.,  10.]])
    """
    y = channels_last(y, 'remove_dc', FeatureError)
    x, back = to_float(y, 'remove_dc', FeatureError)
    if y.size == 0:
        return y.copy()
    finite(np.asarray(x), 'remove_dc', FeatureError)       # one NaN is the mean of it all
    # accumulate in float64: a float32 mean over a long clip carries enough
    # rounding error to leave behind the offset it was asked to remove
    offset = np.mean(x, axis=0, dtype=np.float64, keepdims=True)
    return back(x - offset)
