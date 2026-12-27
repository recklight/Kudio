# -*- coding: utf-8 -*-
"""Rooms: describe one, apply it, measure what it did.

Noise is *additive*: :class:`kudio.Synthesizer` mixes it at a chosen SNR, and
:func:`kudio.spectral_enhance` takes it back out. Reverberation is the other
kind, and it is **convolutive**: the room does not add anything, it smears what
was already there across time. This module describes a room, puts a clip in
it, and measures one from its impulse response.

>>> speech = 0.3 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)
>>> ir = kudio.rir(16000, rt60=0.6, drr_db=6.0, seed=0)
>>> wet = kudio.apply_rir(speech, ir)
>>> print(kudio.rt60(ir, 16000))
T30 0.60 s (EDT 0.55 s)  ·  C50 +11.7 dB  ·  DRR +6.0 dB  ·  fit 1.000

**Removing it is a different problem and is not here.** Spectral subtraction
has nothing to subtract, and the single-channel predictive methods did not
survive measurement. What this module is for is *making* controlled
reverberation, for augmentation, and *measuring* it when you have an impulse
response.

Everything here is mono: a ``(frames, channels)`` array is refused rather than
read as one interleaved signal twice as long.

**The room here is a statistical one, not a real one.** Exponentially decaying
noise is the textbook model of a diffuse tail and it is what an augmentation
pipeline wants: one knob, reproducible, and the answer known in advance. It has
no early-reflection pattern, so it will not stand in for a measured impulse
response when the *shape* of the early energy is what matters. Feed
:func:`apply_rir` a real one when you have it.

**Every measurement says how much to believe it.** A decay curve that is not
straight -- noise reaching the floor, a recording that was never impulsive --
produces a T30 anyway. :attr:`Reverberation.fit` is the R² of the line that was
fitted, and it is the difference between "this room rings for 600 ms" and "this
arithmetic ran". A response cut off while it still rang has a straight curve
and a short T30, and :attr:`Reverberation.tail_db` is what gives it away.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import numpy as np

from kudio._numbers import flag, generator, real, within
from kudio._samples import finite, fits, one_channel
from kudio.core._policy import sample_rate, warn
from kudio.exceptions import FeatureError

__all__ = ['Reverberation', 'rir', 'apply_rir', 'rt60', 'schroeder_curve',
           'MAX_EDT_RATIO', 'MIN_TAIL_DB']

log = logging.getLogger(__name__)

#: ISO 3382-1 evaluates the decay from -5 dB, to skip the direct sound, down to
#: -25 (T20) or -35 (T30); each is then extrapolated to a full 60 dB.
_T20_RANGE = (-5.0, -25.0)
_T30_RANGE = (-5.0, -35.0)
#: Early decay time uses the first 10 dB, which is what a listener hears as
#: "liveness" and often disagrees with T30 in a room that is not diffuse.
_EDT_RANGE = (0.0, -10.0)

#: Clarity splits early from late energy at these times, in milliseconds.
#: 50 ms is the speech figure, 80 ms the music one.
_C50_MS = 50.0
_C80_MS = 80.0

#: Half-width of the window counted as the direct sound, in milliseconds.
_DIRECT_MS = 2.5

#: The longest response :func:`rir` makes, in samples. It goes by the rate, and
#: a damaged header can say any: half a second at 20 MHz takes 660 MB.
_MOST_SAMPLES = 2 ** 25

#: How far EDT and T30 may disagree before the measurement stops counting as
#: one. A sanity bound, not a figure from the standard -- see
#: :meth:`Reverberation.reliable`.
MAX_EDT_RATIO = 2.0

#: How far the T30 line has to have fallen by the end of the response: the
#: range ends 35 dB down, and ISO 3382-1 asks for 10 dB more than that.
MIN_TAIL_DB = 45.0

_EPS = 1e-20


@dataclass(frozen=True)
class Reverberation:
    """What a room does, measured from its impulse response.

    :param t20: reverberation time from the -5 to -25 dB decay, in seconds.
    :param t30: the same from -5 to -35 dB. The usual figure quoted as "the
        RT60", and the one :attr:`seconds` returns.
    :param edt: early decay time -- the first 10 dB, extrapolated. Closer to
        what a listener calls liveness, and it disagrees with T30 in a room
        that is not diffuse.
    :param c50: clarity for speech, in dB: energy in the first 50 ms from the
        onset, as :func:`rt60` finds it, against everything after it. Positive
        means the direct sound wins.
    :param c80: the same split at 80 ms, the figure used for music.
    :param drr: direct-to-reverberant ratio in dB, taking +/-2.5 ms around the
        peak as the direct sound.
    :param fit: R² of the straight line fitted to the T30 decay. **Read this
        before quoting the rest.**
    :param sr: the rate the response was measured at, in Hz.
    :param tail_db: how far the T30 line, carried on, has fallen by the last
        sample of the response, in dB. Under :data:`MIN_TAIL_DB` with a
        straight fit, the response stopped while it still rang, and T30 comes
        out short: cut at 0.3 to 0.6 of its T60, a :func:`rir` room measured
        35 to 1 % short, its line 26 to 42 dB down at the cut. Low alone, it
        does not say so: a whole response that sinks into a noise floor gives
        T30 a shallow line, and 48 :func:`rir` rooms over floors 40 to 60 dB
        down fell 18 to 23 dB by their end, with a fit of 0.76 to 0.89. Read
        it with :attr:`fit`. nan where there is no T30.

    >>> room = kudio.rt60(kudio.rir(16000, rt60=0.6, drr_db=6.0, seed=0), 16000)
    >>> print(room)
    T30 0.60 s (EDT 0.55 s)  ·  C50 +11.7 dB  ·  DRR +6.0 dB  ·  fit 1.000
    """

    t20: float
    t30: float
    edt: float
    c50: float
    c80: float
    drr: float
    fit: float
    sr: int
    tail_db: float = float('nan')

    @property
    def seconds(self) -> float:
        """The reverberation time, in seconds -- T30 by convention.


        :returns: :attr:`t30`, in seconds.
        """
        return self.t30

    def reliable(self, minimum: float = 0.9,
                 edt_ratio: float = MAX_EDT_RATIO) -> bool:
        """Was this an impulse response, and was its decay straight?

        Two questions, because the R² alone answers only the second. Backward
        integration makes *any* signal decay monotonically, and over a long
        clip that decay can be quite straight -- this repo's speech fixture
        fits at R² 0.94 and comes back with a 3.9 second "reverberation time".

        What gives it away is that its EDT and T30 disagree by a factor of
        eleven. In a diffuse room the first 10 dB and the 5-to-35 dB span
        describe the same tail and land close together, so a large
        disagreement usually means the two spans were measuring different
        things. A room that is not diffuse can do it too: Schroeder's 1965
        measurement in a concert hall, a band 38 Hz wide centred at 167 Hz,
        fell at 0.89 s per 60 dB over its first 10 dB and 2.09 s over the rest,
        which puts EDT/T30 near 0.43. *edt_ratio* is a sanity bound and not a
        figure from the standard: over 40 seeds of ``rir(16000, 0.6)`` the
        ratio runs 0.87 to 1.16 at ``drr_db=6`` and 0.95 to 1.09 at 0.

        A close microphone has no EDT to compare: the direct sound alone
        carries the first 10 dB of the decay, so the EDT is ``nan``. That says
        nothing against the tail, and the decay is then judged on its fit
        alone.

        A response that stops while it still rings is not one either: its
        decay is as straight as any, and T30 short. :attr:`tail_db` under
        :data:`MIN_TAIL_DB` with a straight fit is that case; one that sinks
        into a noise floor has a low :attr:`tail_db` too, and a fit that is not
        straight.

        :param minimum: the R² the T30 fit has to reach, 0.9 by default.
        :param edt_ratio: how far EDT and T30 may be apart, as a factor of 1 or
            more.
        :returns: True when the fit reaches *minimum*, the response goes on
            until the T30 line is :data:`MIN_TAIL_DB` down and, where there is
            an EDT, EDT and T30 are within *edt_ratio* of each other.

        >>> room = kudio.rt60(kudio.rir(16000, rt60=0.6, drr_db=6.0, seed=0), 16000)
        >>> room.reliable(), room.reliable(minimum=1.01)
        (True, False)
        """
        bound = real(edt_ratio)
        if bound is None or bound < 1.0:
            # 0 divided by zero, and under 1 no ratio could ever be within it
            raise FeatureError(f"Reverberation.reliable(): edt_ratio is a factor of 1 or "
                               f"more, got {edt_ratio!r}")
        if not (np.isfinite(self.fit) and self.fit >= minimum):
            return False
        if not np.isfinite(self.t30) or self.t30 <= 0:
            return False
        if np.isfinite(self.tail_db) and self.tail_db < MIN_TAIL_DB:
            return False
        if not np.isfinite(self.edt):
            return True
        ratio = self.edt / self.t30
        return 1.0 / bound <= ratio <= bound

    def summary(self) -> dict:
        """T20, T30, EDT, C50, C80, DRR, the fit and :attr:`tail_db` as plain
        numbers, for a report or a CSV row: the last, read with the fit, tells
        a response cut off while it still rang from a whole one.

        >>> room = kudio.rt60(kudio.rir(16000, rt60=0.6, drr_db=6.0, seed=0), 16000)
        >>> sorted(room.summary())
        ['c50', 'c80', 'drr', 'edt', 'fit', 't20', 't30', 'tail_db']
        """
        return {'t20': self.t20, 't30': self.t30, 'edt': self.edt,
                'c50': self.c50, 'c80': self.c80, 'drr': self.drr,
                'fit': self.fit, 'tail_db': self.tail_db}

    def __str__(self) -> str:
        if not np.isfinite(self.t30):
            if np.isfinite(self.drr) and self.drr >= 35.0:
                # after the direct sound the curve stands about drr dB down, so
                # at 40 dB it is past -35 at once: it falls too fast, not too little
                return (f"no usable decay (fit {self.fit:.3f}) — the direct sound holds "
                        f"so much of the energy, DRR {_signed(self.drr, 1)} dB, that the "
                        f"decay falls past -35 dB at once, leaving nothing between -5 "
                        f"and -35 dB to fit")
            return (f"no usable decay (fit {self.fit:.3f}) — the tail never "
                    f"falls 35 dB, so there is nothing to extrapolate")
        # No symbol: this string gets printed, and a legacy console cannot
        # encode a warning sign. The middle dot and the em dash it already
        # uses survive cp950; U+26A0 raises UnicodeEncodeError on the way out.
        note = ""
        if not self.reliable():
            straight = np.isfinite(self.fit) and self.fit >= 0.9
            if straight and replace(self, tail_db=float('nan')).reliable():
                note = (f"  — but the response stops {self.tail_db:.0f} dB into its decay, "
                        f"so T30 is short")
            elif straight:
                note = "  — but EDT and T30 disagree, so this may not be an impulse response"
            else:
                note = "  — but the decay is not straight, so read it with care"
        edt = (f"EDT {self.edt:.2f} s" if np.isfinite(self.edt)
               else "no EDT: the direct sound alone falls 10 dB")
        return (f"T30 {self.t30:.2f} s ({edt})  ·  "
                f"C50 {_signed(self.c50, 1)} dB  ·  DRR {_signed(self.drr, 1)} dB  ·  "
                f"fit {self.fit:.3f}{note}")


def _signed(value: float, places: int, width: int = 0) -> str:
    """*value* with its sign, to *places*, where what rounds to zero is +0:
    a DRR of -1e-15 dB is no more negative than one of 0."""
    return f"{round(value, places) + 0.0:+{width}.{places}f}"


def rir(sr: int, rt60: float = 0.5, *, drr_db: float = 0.0,
        seconds: Optional[float] = None,
        seed: Optional[int] = None) -> np.ndarray:
    """A synthetic room impulse response: exponentially decaying noise.

    :param sr: the rate to build it at, in Hz.
    :param rt60: the tail this room is asked for, in seconds -- the time the
        envelope takes to fall 60 dB.
    :param drr_db: how far the direct path sits above the reverberant energy,
        in dB. This is distance in a readable unit: a close microphone is
        +10 dB or more, a metre or two away is around 0, and the far end of a
        hall is negative. Solved for exactly over 2.5 ms either side of the
        direct sound at sample 0, the window :func:`rt60` puts around the
        largest sample, so rt60 measures back what was asked for. In a short
        room with a weak direct sound, a tenth of a second and -3 dB say, a
        sample of the tail can be the larger one; rt60 then reads another
        DRR, and a warning gives the figure it reads.
    :param seconds: how long to make it. Defaults to 1.5x *rt60*, which holds
        the decay well past the 35 dB that T30 needs.
    :param seed: makes the room reproducible, the way
        :class:`kudio.Synthesizer` makes a mixture reproducible.
    :returns: the impulse response, float32, the direct sound at sample 0.
    :raises FeatureError: for an *rt60* or *seconds* that is not above 0, a
        *drr_db* that is not finite or is below what the tail carries in the
        direct sound's window, a response that ends inside that window, its
        first 2.5 ms, with nothing after it to set the direct sound against,
        and one of more than 33554432 samples, 11 minutes at 48 kHz.

    >>> ir = kudio.rir(16000, rt60=0.6, drr_db=6.0, seed=0)
    >>> room = kudio.rt60(ir, 16000)
    >>> round(float(room.t30), 2), round(float(room.drr), 1)
    (0.6, 6.0)
    """
    sr = sample_rate(sr, 'rir', FeatureError)
    rt60 = within(rt60, 'rt60', 'rir', FeatureError, above=0, of=' of seconds')
    drr_db = within(drr_db, 'drr_db', 'rir', FeatureError, of=' of dB')
    length = rt60 * 1.5 if seconds is None else within(
        seconds, 'seconds', 'rir', FeatureError, above=0,
        of=' of seconds (None is 1.5 times rt60)')
    asked = (f"seconds={length:g} is" if seconds is not None else
             f"rt60={rt60:g} makes it 1.5 times that, {length:g} s,")
    if length * sr > _MOST_SAMPLES:
        raise FeatureError(
            f"rir(): {asked} {length * sr:.0f} samples at {sr} Hz, and it makes "
            f"{_MOST_SAMPLES} at the most. If the rate is right, "
            + ("pass a shorter seconds=" if seconds is not None else
               "lower rt60 or pass a shorter seconds="))
    n = int(round(length * sr))
    half = int(round(_DIRECT_MS / 1000.0 * sr))
    least = half + 2                    # the direct sample, its window, one after
    if n < least:
        raise FeatureError(
            f"rir(): {asked} {n} samples at {sr} Hz, and nothing of it lies past "
            f"the direct sound's first {_DIRECT_MS:g} ms; it takes at least "
            f"{least / sr:g} s ({least} samples)"
            + ("" if seconds is not None else ": raise rt60 or pass a longer seconds="))

    rng = generator(seed, 'rir', FeatureError)
    t = np.arange(n, dtype=np.float64) / sr
    # -60 dB of amplitude at t = rt60, which is what the name means
    envelope = 10.0 ** (-3.0 * t / rt60)
    tail = rng.standard_normal(n) * envelope
    tail[0] = 0.0                       # sample 0 belongs to the direct path

    # Solve for the direct sample that produces the DRR asked for, using the
    # same +/-2.5 ms split the measurement uses. Anything else would give a
    # knob whose number does not come back out.
    inside = float(np.sum(tail[1:half + 1] ** 2))
    outside = float(np.sum(tail[half + 1:] ** 2))
    wanted = outside * 10.0 ** (drr_db / 10.0)
    if wanted <= inside:
        needed = _length_for_drr(rt60, drr_db, sr, half)
        if seconds is not None and needed is not None and needed > n:
            # too short a response, not too low a ratio: 3 ms of it was blamed
            # on drr_db, with a longer rt60 for advice
            raise FeatureError(
                f"rir(): seconds={length:g} is too short for drr_db={drr_db:g} at "
                f"rt60={rt60:g}: what lies past the direct sound's first {_DIRECT_MS:g} ms "
                f"carries too little to set the direct sound against; it takes about "
                f"{needed / sr:.2g} s")
        # The early reflections inside the direct window already exceed the
        # ratio asked for; a room this diffuse cannot be built this way.
        raise FeatureError(
            f"rir(): drr_db={drr_db:g} is below what this tail already carries in its "
            f"first {_DIRECT_MS:g} ms "
            f"({10 * np.log10(max(inside, _EPS) / max(outside, _EPS)):.1f} dB). "
            f"Ask for a higher drr_db, or a longer rt60, whose tail puts less "
            f"of its energy inside that window.")
    tail[0] = float(np.sqrt(wanted - inside))
    out = (tail / (np.max(np.abs(tail)) + _EPS)).astype(np.float32)
    read = _drr(out[_onset(out):], sr)
    if not abs(read - drr_db) <= 0.05:
        warn(f"rir(): a sample of the tail is at least as large as the direct sound, so "
             f"rt60() takes the DRR around it and reads {read:.2f} dB, not the "
             f"{drr_db:g} dB asked for; a higher drr_db or a longer rt60 keeps the "
             f"direct sound the largest")
    return out


def _length_for_drr(rt60: float, drr_db: float, sr: int, half: int):
    """About how many samples a response needs for *drr_db*, on the energy its
    envelope gives the tail rather than on one draw of the noise; None when no
    length is enough, the tail inside the direct window being too much."""
    r = 10.0 ** (-6.0 / (rt60 * sr))              # the energy from one sample to the next
    inside = r * (1.0 - r ** half) / (1.0 - r)     # samples 1 to half
    share = 1.0 - inside * (1.0 - r) / (r ** (half + 1) * 10.0 ** (drr_db / 10.0))
    if not share > 0.0:
        return None
    return half + 1 + int(np.ceil(np.log(share) / np.log(r)))


def apply_rir(y: np.ndarray, ir: np.ndarray, *,
              trim: bool = True, normalise: bool = True) -> np.ndarray:
    """Put *y* in the room described by *ir*.

    :param y: a mono waveform, at the rate of *ir*.
    :param ir: a mono impulse response.
    :param trim: return the same number of samples that went in. The
        convolution is longer by the length of the tail, and a clip that grows
        every time it is processed stops lining up with everything measured
        against it.
    :param normalise: keep the output's peak where the input's was. A room
        with a loud direct path has a gain, and an augmentation pipeline that
        also changes the level is measuring two things at once.
    :returns: *y* in the room, float32.
    :raises FeatureError: for empty audio or an empty impulse response, and
        for an impulse response that is all zeros, which would hand back
        digital silence as the clip in that room.

    >>> y = 0.3 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)
    >>> wet = kudio.apply_rir(y, kudio.rir(16000, rt60=0.6, seed=0))
    >>> len(wet) == len(y), bool(np.isclose(np.max(np.abs(wet)), np.max(np.abs(y))))
    (True, True)
    """
    trim = flag(trim, 'trim', 'apply_rir', FeatureError)
    normalise = flag(normalise, 'normalise', 'apply_rir', FeatureError)
    y = _mono("apply_rir", y, "audio")
    ir = _mono("apply_rir", ir, "impulse response")
    if y.size == 0 or ir.size == 0:
        raise FeatureError("apply_rir(): needs audio and an impulse response, "
                           f"got {y.size} and {ir.size} samples")
    if not np.any(ir):
        raise FeatureError("apply_rir(): the impulse response is all zeros, so the "
                           "output would be digital silence, with no peak to keep "
                           "where the input's was")

    from scipy.signal import fftconvolve
    with np.errstate(over='ignore', invalid='ignore'):
        wet = fftconvolve(y, ir)
    if not np.isfinite(wet).all():
        # each finite, a loud clip in a loud response multiplied past
        # float64, and the peak checked below was NaN, which passed. With
        # normalise the response's own level is no part of the result
        peak_ir = float(np.max(np.abs(ir)))
        if normalise:
            with np.errstate(over='ignore', invalid='ignore'):
                wet = fftconvolve(y, ir / peak_ir)
        if not np.isfinite(wet).all():
            raise FeatureError(f"apply_rir(): the audio and the response go as high as "
                               f"{float(np.max(np.abs(y))):g} and {peak_ir:g}, and the clip in "
                               f"the room is past what float64 holds; audio runs from -1 to 1")
    if trim:
        wet = wet[:len(y)]
    if normalise:
        peak_in = float(np.max(np.abs(y)))
        peak_out = float(np.max(np.abs(wet)))
        if peak_out > 0 and peak_in > 0:
            wet = wet * (peak_in / peak_out)
    fits(wet, 'apply_rir', FeatureError, works='float32', what='the samples in the room',
         role='gives back')
    return wet.astype(np.float32)


def schroeder_curve(ir: np.ndarray) -> np.ndarray:
    """Backward-integrated energy decay of *ir*, in dB, starting at 0.

    Schroeder's method (M. R. Schroeder, "New method of measuring reverberation
    time", J. Acoust. Soc. Am. 37(3), pp. 409-412, 1965,
    doi:10.1121/1.1909343): the decay you would get by averaging the decays
    of infinitely many noise excitations, each switched off once the room has
    settled, obtained from one impulse response by integrating its squared
    values from the end backwards (his eq. 6). It is what makes a single
    measurement readable.

    :param ir: a mono impulse response.
    :returns: dB, as long as *ir*, from 0 down; ``-inf`` throughout for a
        response of zeros.
    :raises FeatureError: for an empty response and more than one channel.

    >>> curve = kudio.schroeder_curve(kudio.rir(16000, rt60=0.6, seed=0))
    >>> round(float(curve[0]), 1), round(float(curve[1000]), 1)
    (0.0, -8.9)
    """
    ir = _mono("schroeder_curve", ir, "impulse response")
    if ir.size == 0:
        raise FeatureError("schroeder_curve(): needs an impulse response")
    fits(ir, 'schroeder_curve', FeatureError, squares=ir.size, what="the response's samples")
    energy = np.cumsum((ir ** 2)[::-1])[::-1]
    total = energy[0]
    if total <= 0:
        return np.full(len(ir), -np.inf)
    with np.errstate(divide='ignore'):
        return 10.0 * np.log10(np.maximum(energy / total, _EPS))


def _in_band(ir: np.ndarray, sr: int, band) -> np.ndarray:
    """*ir* through a zero-phase band-pass, with a quarter of a second of
    zeros on each side while it is filtered: the backward pass then starts
    and ends on silence, not on a mirror image of the first sample. The
    zeros in front stay, holding what the filter rings before the direct
    sound; the onset is found past them."""
    from kudio.core._policy import called_as
    from kudio.effects.filters import _filtered
    pad = int(round(0.25 * sr))
    padded = np.concatenate([np.zeros(pad), ir.astype(np.float64), np.zeros(pad)])
    with called_as('rt60', 'band_filter'):
        try:
            low, high = band
        except (TypeError, ValueError):
            raise FeatureError(f"rt60(): band is a (low, high) pair in Hz, got "
                               f"{band!r}") from None
        out = _filtered(padded, sr, (low, high), 'bandpass', 4, True, 'band_filter')
    return out[:pad + len(ir)]


def _mono(where: str, x, what: str) -> np.ndarray:
    """*x* as a 1-D float64 array, refusing a ``(frames, channels)`` one.

    Flattened, it would be one interleaved signal: a stereo clip would come
    out of apply_rir twice as long, and a two-column copy of a 0.6 s response
    would measure 1.2 s with a perfect fit.
    """
    x = np.asarray(one_channel(x, where, FeatureError), dtype=np.float64)
    if x.ndim != 1:
        raise FeatureError(f"{where}(): takes mono {what}, got shape {x.shape}; "
                           f"pass one channel at a time")
    return finite(x, where, FeatureError)


def _drr(ir: np.ndarray, sr: int) -> float:
    """The direct-to-reverberant ratio of *ir*, in dB: what lies within
    2.5 ms of its largest sample against the rest."""
    peak = int(np.argmax(np.abs(ir)))
    half = int(round(_DIRECT_MS / 1000.0 * sr))
    lo, hi = max(0, peak - half), min(len(ir), peak + half + 1)
    energy = np.asarray(ir, dtype=np.float64) ** 2
    direct = float(np.sum(energy[lo:hi]))
    reverberant = float(np.sum(energy) - direct)
    return (10.0 * np.log10(max(direct, _EPS) / reverberant)
            if reverberant > 0 else float('inf' if direct > 0 else 'nan'))


def _band_drr(ir: np.ndarray, sr: int, band) -> float:
    """The DRR of *ir* in *band*: the direct sound taken where :func:`_drr`
    takes it in the whole band, 2.5 ms either side of the largest sample, and
    it and the rest each put through the band-pass on its own.

    The band-pass spreads the direct sound over as long as the filter rings,
    the 125 Hz octave's over tens of ms, and a window of 2.5 ms around the
    peak of the filtered response held only part of it: the octave's DRR came
    out 5 to 9 dB under the whole band's for a tail with the same spectrum.
    A window widened to hold it would hold that much of the tail as well. The
    two parts add up to the filtered response, the filter being linear.
    """
    peak = int(np.argmax(np.abs(ir)))
    half = int(round(_DIRECT_MS / 1000.0 * sr))
    lo, hi = max(0, peak - half), min(len(ir), peak + half + 1)
    direct = np.zeros(len(ir))
    direct[lo:hi] = ir[lo:hi]
    near = float(np.sum(_in_band(direct, sr, band) ** 2))
    far = float(np.sum(_in_band(ir - direct, sr, band) ** 2))
    return (10.0 * np.log10(max(near, _EPS) / far)
            if far > 0 else float('inf' if near > 0 else 'nan'))


def _onset(ir: np.ndarray) -> int:
    """Where the response starts: the first sample within 20 dB of its peak,
    so the time the sound takes to reach the microphone, and any silence
    before it, is not counted as part of the decay."""
    level = np.abs(ir)
    return int(np.argmax(level >= 0.1 * level.max())) if level.max() > 0 else 0


def _decay_time(curve: np.ndarray, sr: int,
                span: Tuple[float, float]) -> Tuple[float, float]:
    """Seconds to fall 60 dB, extrapolated from the *span* of the curve.

    Returns ``(seconds, r_squared)``. The R² is the point: a decay that is not
    a straight line still has a best-fit slope, and the slope of a curve that
    was never straight is a number about nothing.
    """
    top, bottom = span
    start = int(np.argmax(curve <= top)) if np.any(curve <= top) else 0
    if not np.any(curve <= bottom):
        return float('nan'), float('nan')
    stop = int(np.argmax(curve <= bottom))
    if stop <= start + 1:
        return float('nan'), float('nan')

    x = np.arange(start, stop, dtype=np.float64) / sr
    segment = curve[start:stop]
    slope, intercept = np.polyfit(x, segment, 1)
    if slope >= 0:
        return float('nan'), float('nan')

    predicted = slope * x + intercept
    spread = float(np.sum((segment - segment.mean()) ** 2))
    r2 = 1.0 - float(np.sum((segment - predicted) ** 2)) / spread \
        if spread > 0 else float('nan')
    return float(-60.0 / slope), r2


def _clarity(ir: np.ndarray, sr: int, split_ms: float) -> float:
    """Early energy against late, in dB, split *split_ms* after the onset, the
    first sample of *ir*: ISO 3382-1 counts every parameter from the direct
    sound's arrival, its t = 0. The onset is the first sample within 20 dB of
    the peak. Where the direct sound is the largest sample, as in the
    responses :func:`rir` makes, that is the peak itself; where something
    before the peak comes within 20 dB of it -- a direct sound weaker than a
    reflection after it, a recording that is not a response at all -- it is
    earlier, and the split is 50 ms after that, not after the peak. Through a
    band-pass the direct sound is spread out and its peak lies inside it:
    counted from that peak, the start of it was left out of the early energy,
    and C50 came out 1 to 2 dB low."""
    edge = int(round(split_ms / 1000.0 * sr)) + 1
    early = float(np.sum(ir[:edge] ** 2))
    late = float(np.sum(ir[edge:] ** 2))
    if late <= 0:
        return float('inf' if early > 0 else 'nan')
    return 10.0 * np.log10(max(early, _EPS) / late)


def rt60(ir: np.ndarray, sr: int, *,
         band: Optional[Tuple[float, float]] = None) -> Reverberation:
    """Measure a room from its impulse response, with ISO 3382-1's
    evaluation ranges.

    T20, T30 and EDT are read off one backward-integrated decay curve
    (:func:`schroeder_curve`); C50 and C80 are energy ratios taken from the
    onset on, ISO 3382-1's t = 0 -- the peak where the direct sound is the
    largest sample, and earlier where something before the peak comes within
    20 dB of it -- and the DRR is the energy within 2.5 ms of the largest
    sample against the rest. It measures the whole band unless *band*
    says otherwise: ISO 3382-1 measures in octave or one-third-octave bands
    (its 5.1), so pass ``band=(707, 1414)`` for the 1 kHz octave, say, for a
    figure to set beside one measured to the standard. The response is
    filtered there with zeros around it, so the filter starts and ends on
    silence. Filter it yourself only the same way: a zero-phase filter run
    over a response that starts on its peak, as :func:`rir` makes one, pads
    the start with a mirror image of that peak and puts it back in, and the
    1 kHz octave of a 0.6 s room came back with an EDT of 0.005 s and 10 dB
    more DRR. The response is measured from its onset,
    the first sample within 20 dB of the peak, so leading silence -- time of
    flight, converter latency -- is not counted as decay. In a band the onset
    is that of the filtered response, and the direct sound of the DRR is the
    one found in the whole band, it and the rest each filtered to the band:
    the band-pass spreads the direct sound out, over tens of ms in the 125 Hz
    octave, and no window around the filtered peak holds it without holding
    the tail as well.

    The band-pass rings before the direct sound as well as after it, for some
    17 ms in the 125 Hz octave, and the onset is where that starts. Of a room
    whose tail has the spectrum of its direct sound, as :func:`rir` makes one,
    eight rooms of 0.3 to 1 s at 16 and 44.1 kHz gave, on average, a C50 1 to
    4 dB under the whole band's in the 125 Hz octave, the most in the
    shortest room; up to 2.1 dB under in the 250 and 500 Hz octaves; and
    within 1 dB from 1 kHz up. C80 comes out a little closer, and the DRR
    within 2 dB in every octave.

    Those are averages, and a single room goes further below 1 kHz. Of 64
    rooms per octave (0.3 to 1 s, 16 and 44.1 kHz, DRR 0 and 6 dB, four
    seeds), the C50 of one came out 12.0 dB under to 2.2 dB over the whole
    band's in the 125 Hz octave, 26 of them more than 2 dB off, and 5.1
    under to 1.4 over at 250 Hz; its DRR 5.1 dB under to 2.5 over at 250 Hz,
    and more than 2 dB off in 37 of the 384 measurements over the six
    octaves, 3 of them at 1 kHz and none above. From 2 kHz up, C50, C80 and
    DRR were each within 1.6 dB of the whole band's.

    It does not find or remove a noise floor. ISO 3382-1 asks for a response
    at least 45 dB above the background for T30, and 35 dB for T20 (its
    4.2.1); a recorded response with less has no T30 to quote, and
    :meth:`Reverberation.reliable` cannot tell: check the raw response first.

    A response cut off while it still rings is told, though: the T30 line,
    carried on to its last sample, has fallen less than :data:`MIN_TAIL_DB`
    there, and T30 comes out short. :attr:`Reverberation.tail_db` gives how
    far, and :meth:`Reverberation.reliable` says False; where nothing else is
    wrong with the decay, it warns as well.

    >>> ir = kudio.rir(16000, rt60=0.6, drr_db=6.0, seed=0)
    >>> room = kudio.rt60(ir, 16000)
    >>> round(room.seconds, 2), room.reliable()
    (0.6, True)

    :param ir: a mono impulse response.
    :param sr: its rate, in Hz.
    :param band: ``(low, high)`` in Hz: measure in that band, through a
        fourth-order Butterworth band-pass run forwards and backwards.
    :returns: a :class:`Reverberation`.
    :raises FeatureError: for a response of fewer than 2 samples, of samples that
        are not finite, or of nothing but zeros, and for a *band* that is not
        ``0 < low < high`` under Nyquist.
    """
    sr = sample_rate(sr, 'rt60', FeatureError)
    ir = _mono("rt60", ir, "impulse response")
    fits(ir, 'rt60', FeatureError, squares=max(ir.size, 1), what="the response's samples")
    whole = ir
    if band is not None and ir.size >= 2 and np.all(np.isfinite(ir)):
        ir = _in_band(ir, sr, band)
        fits(ir, 'rt60', FeatureError, squares=ir.size, what="the band's samples")
    if ir.size < 2:
        raise FeatureError(f"rt60(): needs an impulse response, got {ir.size} "
                           f"sample(s)")
    if not np.any(ir):
        raise FeatureError("rt60(): the impulse response is all zeros, and with no energy in "
                           "it there is no decay to time and no ratio to take")
    ir = ir[_onset(ir):]

    curve = schroeder_curve(ir)
    t20, _ = _decay_time(curve, sr, _T20_RANGE)
    t30, fit = _decay_time(curve, sr, _T30_RANGE)
    edt, _ = _decay_time(curve, sr, _EDT_RANGE)

    drr = _drr(ir, sr) if band is None else _band_drr(whole, sr, band)

    tail_db = float('nan')
    if np.isfinite(t30):
        # the line from where the curve is 5 dB down, at T30's slope, to the
        # last sample: backward integration bends a cut response down to its
        # end, so the curve itself always reaches -35 dB
        start = int(np.argmax(curve <= _T30_RANGE[0]))
        tail_db = -_T30_RANGE[0] + (len(ir) - start) / sr * 60.0 / t30

    room = Reverberation(t20=t20, t30=t30, edt=edt,
                         c50=_clarity(ir, sr, _C50_MS),
                         c80=_clarity(ir, sr, _C80_MS),
                         drr=drr, fit=fit, sr=sr, tail_db=tail_db)
    # said only of a decay believed but for its tail: speech stops short of
    # 45 dB as well, and what is wrong with it is that it is no response
    if tail_db < MIN_TAIL_DB and replace(room, tail_db=float('nan')).reliable():
        warn(f"rt60(): the response stops {tail_db:.0f} dB into its decay by the T30 "
             f"line, short of the {MIN_TAIL_DB:.0f} dB T30 needs, so it was cut off "
             f"while it still rang and T30 is short; measure it for longer")
    return room
