# -*- coding: utf-8 -*-
"""Line two recordings up before measuring one against the other.

The SNR family in kudio -- :func:`kudio.si_sdr`, :func:`kudio.snr`,
:func:`kudio.segmental_snr`, :func:`kudio.sdi` -- compares sample *i* of one
signal with sample *i* of the other. Every reference metric but PESQ, and
:func:`kudio.mcd` with ``match_gain=False``, trims to the shorter of the two;
the SNR family also assumes the rest lines up, which is
right for a process that returns what it was given and wrong for anything that
introduces a delay. PESQ runs its own time alignment and STOI forgives about a
millisecond, so the damage below is the SNR family's. A trim large enough to matter
is warned about, and past :data:`kudio.core.evaluator.MAX_LENGTH_MISMATCH`
refused -- but a delay that leaves the lengths equal is invisible to that
check, and this is the module for it.

How wrong is worth seeing. A clip scored against **itself**, shifted:

=========  ==========
shift      SI-SDR
=========  ==========
0          +145 dB
1 sample   +10.6 dB
1 ms       -10.1 dB
10 ms      -11.1 dB
=========  ==========

One sample costs 134 dB. A millisecond scores worse than not processing at
all, and nothing in the number says "these are misaligned" rather than "your
denoiser destroyed the signal" -- which is the wrong conclusion to hand
somebody about work that may be fine.

>>> rng = np.random.default_rng(0)
>>> clean = rng.standard_normal(4 * 16000)
>>> processed = np.concatenate([np.zeros(128), clean]) + 0.1 * rng.standard_normal(64128)
>>> shift = kudio.find_delay(clean, processed, 16000)
>>> print(shift)
lags by 128 samples (8.0 ms), correlation 0.995
>>> a, b = kudio.align(clean, processed, 16000)
>>> round(kudio.si_sdr(a, b), 1)
20.0

**The confidence is half of it.** Cross-correlation always has a maximum, so
it always returns a delay -- including for two recordings that have nothing to
do with each other. :attr:`Alignment.correlation` is what separates "these are
the same take, 8 ms apart" from "these are different recordings and the number
means nothing", and :func:`align` refuses rather than lining up two unrelated
signals and letting a metric put a number on the result.

**Polarity is reported, not silently fixed.** An inverted copy correlates at
-1: it is the same take, and something in the chain flipped it. That is a
finding, so it is named rather than corrected on the way past.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from kudio._numbers import within
from kudio._samples import channels_last, finite, fits, real_samples
from kudio.core._policy import called_as, sample_rate, warn
from kudio.exceptions import FeatureError

__all__ = ['Alignment', 'find_delay', 'align', 'MIN_CORRELATION']

log = logging.getLogger(__name__)

#: Below this, two signals are not the same recording and the delay between
#: them does not mean anything. Chosen low: real pairs -- a denoised take
#: against its source, a resampled copy -- sit well above 0.8 even when the
#: processing is aggressive, and the point of the threshold is to catch
#: "somebody picked the wrong file", not to grade the processing.
MIN_CORRELATION = 0.5

#: Seconds under which the shorter of two signals of unequal length is
#: warned about: on excerpts of recorded speech the raw peak put 2 s ones
#: in the wrong place up to 2.3% of the time, and those of 3 s or more 2
#: times in 1980.
_SHORT_SECONDS = 3.0


@dataclass(frozen=True)
class Alignment:
    """Where two recordings sit relative to each other.

    :param delay: samples by which *deg* sits **after** *ref*. Negative means
        it starts first. Zero means they already line up.
    :param correlation: normalised cross-correlation at that delay, in
        ``[-1, 1]``. Negative means one of them is polarity-inverted.
    :param overlap: samples the two share once the delay is taken out.
    :param sr: the rate the delay was measured at, in Hz.

    >>> clean = np.random.default_rng(0).standard_normal(4 * 16000)
    >>> late = np.concatenate([np.zeros(128), clean])          # 8 ms late
    >>> found = kudio.find_delay(clean, late, 16000)
    >>> print(found)
    lags by 128 samples (8.0 ms), correlation 1.000
    >>> found.delay, found.milliseconds, found.overlap
    (128, 8.0, 64000)
    """

    delay: int
    correlation: float
    sr: int
    overlap: int

    @property
    def seconds(self) -> float:
        """The delay in seconds, negative when *deg* starts first."""
        return self.delay / self.sr if self.sr else 0.0

    @property
    def milliseconds(self) -> float:
        """The delay in milliseconds, negative when *deg* starts first."""
        return self.seconds * 1000.0

    @property
    def inverted(self) -> bool:
        """Is one of the two polarity-flipped relative to the other?

        :returns: True when the correlation at the delay is negative.

        >>> clean = np.random.default_rng(0).standard_normal(4 * 16000)
        >>> late = np.concatenate([np.zeros(128), clean])          # 8 ms late
        >>> kudio.find_delay(clean, -late, 16000).inverted
        True
        """
        return self.correlation < 0

    @property
    def strength(self) -> float:
        """How alike they are, ignoring polarity: ``abs(correlation)``.

        :returns: from 0 to 1.
        """
        return abs(self.correlation)

    def confident(self, minimum: Optional[float] = None) -> bool:
        """Are these plausibly the same recording? *minimum* defaults to
        :data:`MIN_CORRELATION` as it is when called, so raising that raises
        it everywhere.

        :param minimum: the strength to reach, from 0 to 1.
        :returns: True when :attr:`strength` reaches it.

        >>> clean = np.random.default_rng(0).standard_normal(4 * 16000)
        >>> late = np.concatenate([np.zeros(128), clean])          # 8 ms late
        >>> found = kudio.find_delay(clean, late, 16000)
        >>> found.confident(), found.confident(minimum=1.01)
        (True, False)
        """
        return self.strength >= (MIN_CORRELATION if minimum is None else minimum)

    def apply(self, ref: np.ndarray,
              deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Trim both signals to the region they share at this delay.

        Separate from :func:`find_delay` so a delay measured once -- on a loud
        passage, say -- can be applied to a whole set of files that came
        through the same chain. What comes back are slices of what went in;
        copy one before writing into it.

        :param ref: the reference, at the rate the delay was measured at.
        :param deg: the signal that sits *delay* samples after it.
        :returns: ``(ref, deg)``, both cut to the samples they share.

        >>> clean = np.random.default_rng(0).standard_normal(4 * 16000)
        >>> late = np.concatenate([np.zeros(128), clean])          # 8 ms late
        >>> found = kudio.find_delay(clean, late, 16000)
        >>> a, b = found.apply(clean, late)
        >>> len(a), len(b), bool(np.array_equal(a, b))
        (64000, 64000, True)
        """
        ref = channels_last(ref, 'Alignment.apply', FeatureError)
        deg = channels_last(deg, 'Alignment.apply', FeatureError)
        if self.delay > 0:
            deg = deg[self.delay:]
        elif self.delay < 0:
            ref = ref[-self.delay:]
        n = min(len(ref), len(deg))
        return ref[:n], deg[:n]

    def __str__(self) -> str:
        if self.delay == 0:
            where = "already aligned"
        else:
            side = "lags" if self.delay > 0 else "leads"
            n = abs(self.delay)
            where = (f"{side} by {n} sample{'' if n == 1 else 's'} "
                     f"({abs(self.milliseconds):.1f} ms)")
        note = ", polarity inverted" if self.inverted else ""
        return f"{where}, correlation {self.strength:.3f}{note}"


def _mono(name: str, y: np.ndarray) -> np.ndarray:
    # the numbers as they are: neither the lag nor a normalised correlation
    # depends on the scale
    y = channels_last(real_samples(y, name, FeatureError), name, FeatureError)
    if y.ndim > 1 and y.shape[1:] != (1,):
        raise FeatureError(
            f"{name}(): takes mono audio, got shape {y.shape}. Mix down first "
            f"(y.mean(axis=1)) -- which channel led is a question of its own.")
    return finite(y.astype(np.float64, copy=False).reshape(-1), name, FeatureError)


def find_delay(ref: np.ndarray, deg: np.ndarray, sr: int, *,
               max_seconds: Optional[float] = None) -> Alignment:
    """Measure how far *deg* sits after *ref*, to the nearest sample.

    :param max_seconds: bound the search to this much delay either way; None
        and ``inf`` do not, and search every lag the two overlap at.
        Worth setting when you know the answer is small: an unbounded search
        over a long file can find a better-correlating match half a minute
        away in something as repetitive as speech, and be perfectly right
        about a passage nobody meant.
    :returns: an :class:`Alignment`. It always returns one -- ask it whether
        to believe it.

    Both signals must already be at *sr*; loudness and pitch survive a
    resample and a sample offset does not, so aligning two rates would be
    measuring a delay in units that do not exist yet.

    The delay is the lag where the raw cross-correlation peaks; only the
    correlation reported is normalised over the overlap. A signal much
    shorter than the other is therefore pulled toward where the longer one
    is loud, rather than to where it came from. Cut from recordings of
    speech 1 to 16 s long, excerpts of 0.25 s were put in the wrong place
    35 to 58% of the time, of 1 s 10 to 14%, of 2 s up to 2.3%, and of 3 s
    or more 2 times in 1980; a deg as long as ref and late by up to 50 ms
    was put wrong 1 to 3 times in 144 at 1 s and under. So two signals of
    unequal length whose shorter one is under 3 s are warned about; check
    :attr:`Alignment.correlation`, and bound the search with *max_seconds*
    where the delay is known to be small.

    :param ref: the reference, mono.
    :param deg: the signal whose delay is measured, mono, at the same rate.
    :param sr: the rate of both, in Hz.
    :raises FeatureError: for a side with no samples or more than one
        channel, an *sr* that is not a positive rate, and a *max_seconds* under
        0.

    >>> clean = np.random.default_rng(0).standard_normal(4 * 16000)
    >>> kudio.find_delay(clean, np.concatenate([np.zeros(128), clean]), 16000).delay
    128
    """
    a = _mono("find_delay", ref)
    b = _mono("find_delay", deg)
    sr = sample_rate(sr, 'find_delay', FeatureError)
    # correlated through their spectra, each at most its length times its peak,
    # and the product of the two has to be a float64
    fits(a, 'find_delay', FeatureError, power=a.size, what="ref's samples")
    fits(b, 'find_delay', FeatureError, power=b.size, what="deg's samples")
    if a.size == 0 or b.size == 0:
        raise FeatureError("find_delay(): needs audio on both sides, got "
                           f"{a.size} and {b.size} samples")
    (short, shorter), (long, longer) = sorted([(a.size, 'ref'), (b.size, 'deg')])
    if short < long and short < _SHORT_SECONDS * sr:
        bound = "" if max_seconds is not None else \
            ", and bound the search with max_seconds where the delay is known to be small"
        warn(f"find_delay(): {shorter} is {short / sr:.3g} s against {long / sr:.3g} s of "
             f"{longer}, and under {_SHORT_SECONDS:g} s the peak of the cross-correlation "
             f"can fall where {longer} is loud rather than where {shorter} came from; "
             f"check the correlation it gives{bound}")

    # A DC offset correlates with everything, including a step of silence, and
    # would drag the peak toward whichever lag overlaps most.
    a = a - a.mean()
    b = b - b.mean()

    from scipy.signal import correlate, correlation_lags
    corr = correlate(b, a, mode="full", method="fft")
    lags = correlation_lags(len(b), len(a), mode="full")

    if max_seconds is not None:
        limit = within(max_seconds, 'max_seconds', 'find_delay', FeatureError, low=0,
                       of=' of seconds', inf=True) * sr
        limit = round(min(limit, float(len(lags))))
        keep = np.abs(lags) <= limit
        if not keep.any():                     # limit smaller than one sample
            keep = lags == 0
        corr, lags = corr[keep], lags[keep]

    delay = int(lags[int(np.argmax(np.abs(corr)))])

    # Normalise over the region the two actually share at that delay, rather
    # than over their whole lengths: a genuine match that only overlaps for a
    # second would otherwise score as badly as a mismatch.
    left, right = (a[-delay:], b) if delay < 0 else (a, b[delay:])
    n = min(len(left), len(right))
    left, right = left[:n], right[:n]
    with np.errstate(over='ignore'):
        energy = np.dot(left, left) * np.dot(right, right)
    # each a float64 and their product not: from 1e75 or so at 19200 samples
    energy = float(np.sqrt(energy) if np.isfinite(energy) else
                   np.sqrt(np.dot(left, left)) * np.sqrt(np.dot(right, right)))
    correlation = float(np.dot(left, right) / energy) if energy > 0 else 0.0
    return Alignment(delay=delay, correlation=correlation, sr=sr,
                     overlap=int(n))


def align(ref: np.ndarray, deg: np.ndarray, sr: int, *,
          max_seconds: Optional[float] = None,
          min_correlation: Optional[float] = None
          ) -> Tuple[np.ndarray, np.ndarray]:
    """Return *ref* and *deg* trimmed to the region they share, lined up.

    The pair comes back ready for :func:`kudio.si_sdr` and friends, as slices
    of what was passed in; copy one before writing into it.

    :param sr: the rate of both signals, in Hz.
    :param max_seconds: bound the search to this much delay either way, as in
        :func:`find_delay`.
    :param min_correlation: refuse below this (:data:`MIN_CORRELATION` when
        not given), because two unrelated recordings still have a best lag
        and lining them up at it produces a confident-looking number about
        nothing. Pass ``0`` to align whatever you have anyway.
    :raises FeatureError: when the two do not look like the same recording.

    >>> clean = np.random.default_rng(0).standard_normal(4 * 16000)
    >>> late = np.concatenate([np.zeros(128), clean])          # 8 ms late
    >>> round(kudio.si_sdr(clean, late[:len(clean)]), 1)      # as the files sit
    -48.5
    >>> a, b = kudio.align(clean, late, 16000)
    >>> round(kudio.si_sdr(a, b)) > 100                         # lined up
    True
    """
    min_correlation = MIN_CORRELATION if min_correlation is None else within(
        min_correlation, 'min_correlation', 'align', FeatureError)
    with called_as('align', 'find_delay'):
        found = find_delay(ref, deg, sr, max_seconds=max_seconds)
    if not found.confident(min_correlation):
        raise FeatureError(
            f"align(): these do not look like the same recording: best correlation "
            f"{found.strength:.3f} at {found.delay} samples, below "
            f"{min_correlation:g}. Aligning them would put a number on two "
            f"unrelated signals; pass min_correlation=0 to do it anyway.")
    if found.inverted:
        log.warning("align: the two are polarity-inverted relative to each "
                    "other (correlation %.3f); lining them up as they are",
                    found.correlation)
    return found.apply(ref, deg)
