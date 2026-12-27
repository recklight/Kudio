# -*- coding: utf-8 -*-
"""Statistical single-channel speech enhancement, as a set of interchangeable parts.

Every method here is the same three decisions:

1. **estimate the noise** power spectrum, frame by frame;
2. from that, estimate the **a priori SNR** — how much speech is in this bin;
3. turn that into a **gain** between 0 and 1 and multiply the spectrum by it.

`trad_enhance` fuses all three into one function with no parameters, so there
is no way to ask what any of them contributed. Splitting them apart is what
makes the methods comparable: swap the gain rule and hold the noise estimator
still, and the difference you hear is the gain rule.

What separates them in practice:

============  ===============================================================
`specsub`     Subtract the noise spectrum. Cheapest, and the reason
              "musical noise" has a name: isolated surviving bins warble.
`multiband`   Spectral subtraction with a per-band over-subtraction factor.
              Colored noise is not equally loud everywhere, and one global
              factor over-suppresses where it is quiet.
`wiener`      Gain ``xi / (1 + xi)``. Smooth, so much less musical noise, at
              the cost of muffling the speech at low SNR.
`mmse_stsa`   Ephraim & Malah (1984): MMSE estimate of the spectral
              *amplitude*, assuming Gaussian coefficients. Keeps more speech
              than Wiener: for the same xi and gamma its gain is never lower,
              so it also leaves a little more noise.
`logmmse`     Ephraim & Malah (1985): MMSE of the *log* amplitude, an error
              measure they found more suitable for speech than the
              amplitude's own. Its gain is always below MMSE-STSA's, so it
              leaves less residual noise. The usual default.
`omlsa`       `logmmse` weighted by a speech-presence probability
              (Cohen & Berdugo 2001). Suppresses hard where there is
              probably no speech at all, gently where there might be.
`spectral_gate` A threshold mask rather than a statistical estimator: bins
              below (noise mean + n sigma) are attenuated. Not principled,
              very predictable, and good on steady broadband noise.
============  ===============================================================

The decision-directed a priori SNR (Ephraim & Malah) is shared by
`wiener` / `mmse_stsa` / `logmmse` / `omlsa`::

    xi(k, l) = alpha * A(k, l-1)^2 / lambda_d + (1 - alpha) * max(gamma - 1, 0)

with ``alpha = 0.98``: it is the smoothing that removes musical noise, and
also what makes these methods lag a sudden onset by a frame or two.

**Two things to know before reaching for any of them.**

*They are for noisy audio, and they damage clean audio.* Every one trades
speech distortion for noise removal. On the test suite's harmonic clip over
white noise, the seven over `mcra` raise the SNR by +7.8 dB on average at 0 dB
in and +6.1 at 5 dB; at 10 dB the average is +3.8 and one of them already does
harm, and at 20 dB all seven measure **worse than doing nothing** (−4.1 dB).
`compare_enhancers(reference=…)` reports `delta_snr_db` precisely so that
shows up rather than being assumed away.

*They need to hear the noise on its own.* Noise estimation works from the quiet
parts, so a clip that is wall-to-wall speech gives them almost nothing to
measure. At 5 dB SNR, `logmmse` gained +7.1 dB on the clip with pauses and
+0.1 dB on one without. If a recording has no pauses, `noise='initial'` with a
leading second of room tone beats anything adaptive: +9.5 dB against +2.2 for
`mcra`.

>>> t = np.arange(32000) / 16000
>>> voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) / 4
>>> voice = voice * (np.sin(2 * np.pi * 2 * t) > 0)       # syllables and pauses
>>> noisy = voice + 0.1 * np.random.default_rng(0).standard_normal(t.size)
>>> clean = kudio.spectral_enhance(noisy, 16000)                # logmmse
>>> clean = kudio.spectral_enhance(noisy, 16000, method='omlsa', noise='quantile')
>>> round(kudio.si_sdr(voice, noisy), 1), round(kudio.si_sdr(voice, clean), 1)
(3.9, 11.6)
"""
from __future__ import annotations

import contextlib
import logging
import numbers
import os
import pickle
import shutil
import sys
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from kudio import _fast
from kudio._paths import PATHS, given_path
from kudio._numbers import count, flag, real, within
from kudio._samples import as_float, finite, fits, one_channel
from kudio.core._framing import convolve_same
from kudio.core._policy import called_as, sample_rate, warn
from kudio.core.io import ConvertResult, PathLike
from kudio.exceptions import FeatureError

__all__ = [
    'Param', 'Method', 'METHODS', 'NOISE_ESTIMATORS',
    'spectral_enhance', 'estimate_noise_psd',
    'NoiseTracker', 'make_noise_tracker', 'make_gain_rule',
    'EnhanceResult', 'compare_enhancers', 'CustomEnhancer', 'CUSTOM_NOISE',
    'EnhanceFolderResult', 'enhance_folder',
]

log = logging.getLogger(__name__)

_EPS = 1e-12
#: A posteriori SNR is clamped here (40 dB). Left unbounded, one loud frame
#: sends the decision-directed estimate somewhere it takes seconds to leave.
_GAMMA_MAX = 10.0 ** 4
#: Floor on the a priori SNR, -25 dB, as in the reference implementations.
_XI_MIN = 10.0 ** (-25.0 / 10.0)
#: What a custom enhancer's `noise` column says: it brought its own, and
#: naming one of kudio's estimators beside it would be a lie.
CUSTOM_NOISE = 'own'


# --------------------------------------------------------------------- schema

@dataclass(frozen=True)
class Param:
    """One tunable knob, described well enough to build a control from it.

    ``name`` is the keyword it goes by, ``label`` what a control shows,
    ``default``, ``low`` and ``high`` its value and range, ``step`` and
    ``decimals`` how a spin box moves and shows it, ``suffix`` its unit as
    shown (``' dB'``), and ``help`` a sentence for a tooltip.

    >>> kudio.METHODS["omlsa"].params[-1].name, kudio.METHODS["omlsa"].params[-1].high
    ('q', 0.95)
    """
    name: str
    label: str
    default: float
    low: float
    high: float
    step: float = 0.01
    decimals: int = 2
    suffix: str = ""
    help: str = ""


@dataclass(frozen=True)
class Method:
    """An enhancement method: what it is, and what it lets you turn.

    ``name`` is what :func:`spectral_enhance` takes, ``label`` what a GUI
    shows, ``summary`` a sentence on what it does, ``params`` its
    :class:`Param` entries, and ``reference`` the work it comes from, empty
    for a method without one.

    >>> m = kudio.METHODS["omlsa"]
    >>> m.label, [p.name for p in m.params]
    ('OM-LSA', ['alpha', 'gain_floor_db', 'q'])
    """
    name: str
    label: str
    summary: str
    params: Tuple[Param, ...] = ()
    reference: str = ""

    def defaults(self) -> Dict[str, float]:
        """Each parameter's default, by name.

        >>> kudio.METHODS["omlsa"].defaults()
        {'alpha': 0.98, 'gain_floor_db': -25.0, 'q': 0.3}
        """
        return {p.name: p.default for p in self.params}


# Parameters shared by the decision-directed family.
_ALPHA = Param('alpha', 'alpha (SNR smoothing)', 0.98, 0.50, 0.999, 0.005, 3,
               help="Decision-directed smoothing. Higher removes more musical "
                    "noise and lags speech onsets more.")
_GAIN_FLOOR = Param('gain_floor_db', 'gain floor', -25.0, -80.0, 0.0, 1.0, 1, " dB",
                    help="How far a bin may be attenuated. A hard zero sounds "
                         "worse than a quiet noise bed: total suppression is "
                         "what makes the residue audible as warbling.")
_OVERSUB = Param('over_subtraction', 'over-subtraction', 2.0, 1.0, 8.0, 0.1, 1,
                 help="Subtract this multiple of the noise estimate. Higher "
                      "takes more of the noise and, past a point, the speech "
                      "with it; Berouti et al. used 3 to 6 at 0 dB SNR, with "
                      "the floor tied to the noise power.")
_FLOOR = Param('spectral_floor', 'spectral floor', 0.002, 0.0, 0.2, 0.001, 3,
               help="What is left where the subtraction went negative, as a "
                    "fraction of the noisy spectrum.")

#: Every gain rule by name. Each one describes its own parameters -- range,
#: default, step, unit and a sentence on what turning it costs -- so a GUI or a
#: command line can build its controls from here instead of restating them.
METHODS: Dict[str, Method] = {m.name: m for m in (
    Method('specsub', 'Spectral subtraction',
           "Subtract the noise spectrum. Cheapest, and the origin of musical "
           "noise: isolated surviving bins warble between frames.",
           (_OVERSUB, _FLOOR, _GAIN_FLOOR),
           "Boll 1979"),
    Method('multiband', 'Multi-band spectral subtraction',
           "Spectral subtraction with a per-band over-subtraction factor set "
           "from each band's own SNR — colored noise is not equally loud "
           "everywhere, and one global factor over-suppresses where it is not.",
           (Param('bands', 'bands', 6, 2, 32, 1, 0,
                  help="Linearly spaced. More bands track colored noise more "
                       "closely and are noisier to estimate."),
            _FLOOR, _GAIN_FLOOR),
           "Kamath & Loizou 2002; factor rule Berouti et al. 1979"),
    Method('wiener', 'Wiener (decision-directed)',
           "Gain xi/(1+xi). Smooth, so far less musical noise than subtraction "
           "— it muffles the speech at low SNR instead.",
           (_ALPHA, _GAIN_FLOOR)),
    Method('mmse_stsa', 'MMSE-STSA',
           "MMSE estimate of the spectral amplitude under a Gaussian model. "
           "Keeps more speech than Wiener: for the same SNRs its gain is "
           "never lower, so it also leaves a little more noise.",
           (_ALPHA, _GAIN_FLOOR),
           "Ephraim & Malah 1984"),
    Method('logmmse', 'log-MMSE',
           "MMSE of the log amplitude, an error measure Ephraim and Malah found "
           "more suitable for speech. Its gain is always below MMSE-STSA's, so "
           "it leaves less residual noise. The usual default, and hard to beat "
           "without a model.",
           (_ALPHA, _GAIN_FLOOR),
           "Ephraim & Malah 1985"),
    Method('omlsa', 'OM-LSA',
           "log-MMSE weighted by the probability that there is any speech in "
           "the bin at all: suppress hard where there is probably none, gently "
           "where there might be.",
           (_ALPHA, _GAIN_FLOOR,
            Param('q', 'P(no speech)', 0.30, 0.01, 0.95, 0.05, 2,
                  help="A priori probability that a bin holds no speech. "
                       "Higher suppresses more and risks clipping onsets.")),
           "Cohen & Berdugo 2001"),
    Method('spectral_gate', 'Spectral gate',
           "A threshold mask, not a statistical estimator: attenuate every bin "
           "below (noise mean + n sigma), then smooth the mask so the edges do "
           "not click. Unprincipled, very predictable.",
           (Param('n_std_thresh', 'threshold', 1.5, 0.0, 6.0, 0.1, 1, " sigma",
                  help="How far above the noise floor a bin has to be to be "
                       "kept."),
            Param('prop_decrease', 'strength', 1.0, 0.0, 1.0, 0.05, 2,
                  help="1.0 applies the mask in full; lower mixes the original "
                       "back in, which trades noise for artefacts."),
            Param('freq_smooth_hz', 'smooth (freq)', 500.0, 0.0, 4000.0, 50.0, 0, " Hz",
                  help="Blur the mask across frequency. Unsmoothed masks are "
                       "what musical noise sounds like."),
            Param('time_smooth_ms', 'smooth (time)', 50.0, 0.0, 500.0, 10.0, 0, " ms",
                  help="Blur the mask across time.")),
           "Spectral gating, after noisereduce"),
)}

#: The four noise estimators by name, each with a sentence on what it assumes
#: about the recording. Pick one with ``spectral_enhance(..., noise=name)``.
NOISE_ESTIMATORS: Dict[str, str] = {
    'mcra': "Minima-controlled recursive averaging: tracks the noise while "
            "speech is present, by watching each bin's running minimum. The "
            "general-purpose choice, and what trad_enhance uses. It starts "
            "from the opening frame, so after a quiet opening it can leave "
            "noise in some bins for the first second or two.",
    'quantile': "A low quantile of each bin over the whole file, scaled to the "
                "mean of steady noise (the 15th percentile of noise power is "
                "0.16 of its mean, 7.9 dB low). Offline only — it needs to see "
                "the future — and usually the most accurate of these when the "
                "noise is steady and the file is not one continuous shout.",
    'initial': "Average of the first few frames, assumed to be room tone. "
               "Exact when that is true and badly wrong when it is not.",
    'minimum': "Running minimum over a sliding window, bias-compensated. "
               "Follows non-stationary noise faster than MCRA and is noisier.",
}


# ------------------------------------------------------------ noise estimation

class NoiseTracker:
    """A noise estimator as **state plus one update**, not a whole-file pass.

    Written as a batch function, a tracker cannot be used on a live stream;
    written twice — once batch, once streaming — the two drift. So the update
    rule lives here once, and the offline path is a loop over it.

    ``quantile`` is the exception and is deliberately not a tracker: it needs
    to see the future. :func:`make_noise_tracker` makes one by name.

    >>> t = np.arange(32000) / 16000
    >>> voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) / 4
    >>> voice = voice * (np.sin(2 * np.pi * 2 * t) > 0)       # syllables and pauses
    >>> noisy = voice + 0.1 * np.random.default_rng(0).standard_normal(t.size)
    >>> power = np.abs(kudio.STFT().analyse(noisy)) ** 2
    >>> tracker = kudio.make_noise_tracker("mcra")
    >>> noise = [tracker.update(frame) for frame in power]
    >>> len(noise), noise[0].shape
    (126, (257,))
    """
    #: can this run on audio that has not finished arriving?
    streamable = True

    def update(self, power: np.ndarray) -> np.ndarray:
        """One frame in, that frame's noise PSD out.

        The frame is taken as it comes: real, finite power of 0 or more, which is
        what :func:`spectral_enhance` and :class:`StreamEnhancer` hand it after
        refusing anything else. Checking it here as well made a frame of either 8 %
        slower. A NaN given straight to it stays in the estimate until
        :meth:`reset`.

        :param power: one frame's power spectrum, ``(bins,)``.
        :returns: the noise power spectrum for that frame, ``(bins,)``.
        """
        raise NotImplementedError

    @staticmethod
    def _as_float64(power: np.ndarray) -> np.ndarray:
        """Recursive estimators must not inherit the caller's precision.

        These accumulate over hundreds of frames. Fed float32 — which is what
        an STFT hands back — the estimate drifts ~2% from the same arithmetic
        in float64 over five seconds of audio, so the offline and streaming
        paths would disagree purely on the dtype the caller happened to have.
        """
        return np.asarray(power, dtype=np.float64)


# StreamEnhancer pickles these trackers; see its __setstate__ before adding or renaming attributes
class _MCRATracker(NoiseTracker):
    """Minima-controlled recursive averaging."""

    def __init__(self, ass: float = 0.8, ad: float = 0.95, ap: float = 0.2,
                 delta: float = 5.0, window: int = 100):
        self.ass, self.ad, self.ap = ass, ad, ap
        self.delta, self.window = delta, window
        self._n = 0
        self._smoothed = None

    def update(self, power: np.ndarray) -> np.ndarray:
        power = self._as_float64(power)
        if self._smoothed is None:
            self._smoothed = power.copy()
            self._p_min = power.copy()
            self._p_tmp = power.copy()
            self._speech_p = np.zeros_like(power)
            self._estimate = power.copy()

        self._smoothed = self.ass * self._smoothed + (1.0 - self.ass) * power
        if self._n and self._n % self.window == 0:
            self._p_min = np.minimum(self._p_tmp, self._smoothed)
            self._p_tmp = self._smoothed.copy()
        else:
            self._p_min = np.minimum(self._p_min, self._smoothed)
            self._p_tmp = np.minimum(self._p_tmp, self._smoothed)
        # a bin far above its own running minimum probably holds speech, so
        # stop adapting there -- otherwise the noise estimate eats the speech
        indicator = (self._smoothed / np.maximum(self._p_min, _EPS)
                     > self.delta).astype(float)
        self._speech_p = self.ap * self._speech_p + (1.0 - self.ap) * indicator
        adapt = self.ad + (1.0 - self.ad) * self._speech_p
        self._estimate = adapt * self._estimate + (1.0 - adapt) * power
        self._n += 1
        return self._estimate.copy()


class _InitialTracker(NoiseTracker):
    """Mean of the opening frames, then held. Exact when they really are noise."""

    def __init__(self, n_frames: int = 6):
        self.n_frames = max(1, int(n_frames))
        self._seen = 0
        self._total = None
        self._level = None

    def update(self, power: np.ndarray) -> np.ndarray:
        power = self._as_float64(power)
        if self._seen < self.n_frames:
            self._total = power.copy() if self._total is None else self._total + power
            self._seen += 1
            self._level = self._total / self._seen
        return self._level.copy()


class _MinimumTracker(NoiseTracker):
    """Sliding-window minimum with a fixed bias correction.

    The minimum of a noisy quantity underestimates its mean, hence *bias*; a
    proper minimum-statistics tracker derives that correction from the window
    length rather than assuming it, which is the part left out here.
    """

    def __init__(self, window: int = 60, bias: float = 1.5,
                 smoothing: float = 0.85):
        self.window, self.bias, self.smoothing = int(window), bias, smoothing
        self._running = None
        self._history: deque = deque(maxlen=int(window))

    def update(self, power: np.ndarray) -> np.ndarray:
        power = self._as_float64(power)
        self._running = power.copy() if self._running is None else \
            self.smoothing * self._running + (1.0 - self.smoothing) * power
        self._history.append(self._running.copy())
        return np.min(np.stack(self._history), axis=0) * self.bias


_TRACKERS = {'mcra': _MCRATracker, 'initial': _InitialTracker,
             'minimum': _MinimumTracker}


def make_noise_tracker(method: str = 'mcra', **kwargs) -> NoiseTracker:
    """A stateful tracker for *method*.

    :param method: ``'mcra'``, the default, ``'initial'`` or ``'minimum'``.
    :param kwargs: the estimator's settings, as :data:`NOISE_ESTIMATORS` lists
        them.
    :returns: a :class:`NoiseTracker`, fed one frame at a time.

    >>> kudio.make_noise_tracker("mcra", window=100).update(np.ones(257)).shape
    (257,)

    :raises FeatureError: for ``quantile``, which is not a tracker — it is a
        statistic over the whole file, and there is no honest way to compute it
        one frame at a time.
    """
    if method not in NOISE_ESTIMATORS:
        raise FeatureError(
            f"make_noise_tracker(): unknown noise estimator {method!r}. "
            f"Choose from {', '.join(sorted(NOISE_ESTIMATORS))}")
    if method == 'quantile':
        raise FeatureError(
            "make_noise_tracker(): 'quantile' takes a low quantile over the whole file, "
            "so it cannot run on audio that has not finished arriving. Use 'mcra' (adaptive) "
            "or 'initial' (assumes the opening is room tone) for streaming.")
    cls = _TRACKERS[method]
    _check_noise_kwargs(method, kwargs, cls, 'make_noise_tracker')
    return cls(**kwargs)


def _check_noise(method: str, kwargs: dict, where: str = 'estimate_noise_psd',
                 given: str = '') -> None:
    """Everything :func:`estimate_noise_psd` refuses before it looks at the
    audio: an unknown estimator, a key it does not take, a quantile outside
    0 to 1. :func:`enhance_folder` calls it once, before the first file, and
    :func:`spectral_enhance` and :class:`StreamEnhancer` before the first
    frame, with *given* the name of the dict the settings came in."""
    if method not in NOISE_ESTIMATORS:
        raise FeatureError(
            f"{where}(): unknown noise estimator {method!r}. "
            f"Choose from {', '.join(sorted(NOISE_ESTIMATORS))}")
    if method == 'quantile':
        _check_noise_kwargs(method, kwargs, None, where, given)
        q = kwargs.get('quantile', 0.15)
        if real(q) is None or not 0.0 < real(q) < 1.0:
            raise FeatureError(f"{where}(): {_key('quantile', given)} must be between 0 "
                               f"and 1, got {q!r}")
    else:
        _check_noise_kwargs(method, kwargs, _TRACKERS[method], where, given)


def _key(name: str, given: str) -> str:
    """*name* as the caller wrote it: noise_kwargs['window'], or window."""
    return f"{given}[{name!r}]" if given else name


#: what the estimators' settings can be. Past it the estimate is none, and what is
#: subtracted nothing: a bias of -1 gave the clip back as it was
_NOISE_COUNTS = ('window', 'n_frames')
_NOISE_RANGES = {'ass': dict(low=0, high=1), 'ad': dict(low=0, high=1),
                 'ap': dict(low=0, high=1), 'smoothing': dict(low=0, high=1),
                 'delta': dict(above=0), 'bias': dict(above=0)}


def _check_noise_kwargs(method: str, kwargs: dict, cls=None,
                       where: str = 'estimate_noise_psd', given: str = '') -> None:
    """Refuse a noise_kwargs key the estimator does not take, by its public
    name: a bare TypeError would name the private class behind it. And a
    value that is none, in the name of *where* and as *given* holds it."""
    import inspect
    takes = (['quantile'] if cls is None else
             [p for p in inspect.signature(cls.__init__).parameters if p != 'self'])
    unknown = set(kwargs) - set(takes)
    if unknown:
        raise FeatureError(
            f"{where}(): noise estimator {method!r} does not take "
            f"{', '.join(sorted(unknown))}. It takes: {', '.join(takes)}")
    for name, value in kwargs.items():
        if name in _NOISE_COUNTS:
            count(value, _key(name, given), where, FeatureError, ' of frames')
        elif name in _NOISE_RANGES:
            within(value, _key(name, given), where, FeatureError, **_NOISE_RANGES[name])


def estimate_noise_psd(power: np.ndarray, method: str = 'mcra',
                       **kwargs) -> np.ndarray:
    """Noise power spectrum for every frame of ``power`` ``(frames, bins)``.

    See :data:`NOISE_ESTIMATORS` for what each one assumes. It is as large a
    lever as the gain rule, because a gain rule can only be as good as the
    noise it is told about.

    :param power: ``(frames, bins)``, the squared magnitude of an STFT.
    :param method: one of :data:`NOISE_ESTIMATORS`, ``'mcra'`` by default.
    :param kwargs: the estimator's settings.
    :returns: ``(frames, bins)``, the noise power in each.
    :raises FeatureError: for anything but real, finite power of 0 or more in
        two dimensions, an unknown method and a setting it does not take or that
        is out of its range.

    >>> t = np.arange(32000) / 16000
    >>> voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) / 4
    >>> voice = voice * (np.sin(2 * np.pi * 2 * t) > 0)       # syllables and pauses
    >>> noisy = voice + 0.1 * np.random.default_rng(0).standard_normal(t.size)
    >>> power = np.abs(kudio.STFT().analyse(noisy)) ** 2
    >>> kudio.estimate_noise_psd(power, "quantile").shape
    (126, 257)
    """
    _check_noise(method, kwargs)
    power = finite(np.asarray(power), 'estimate_noise_psd', FeatureError)
    if power.ndim != 2 or not power.size:
        raise FeatureError(f"estimate_noise_psd(): takes a power spectrogram (frames, bins), got "
                           f"shape {power.shape}")
    below = int(np.count_nonzero(power < 0))
    if below:
        raise FeatureError(f"estimate_noise_psd(): {below} of the powers are below 0, and a "
                           f"power, |X|**2, never is; a spectrogram in dB is no power")
    power = np.maximum(np.asarray(power, dtype=np.float64), _EPS)
    if method == 'quantile':
        q = float(kwargs.get('quantile', 0.15))
        # Steady noise power in a bin is exponentially distributed, so its
        # q-th quantile is -ln(1 - q) times its mean: the 15th percentile sat
        # 7.9 dB under the noise it was meant to describe. Dividing that out
        # took this estimator from the weakest of the four on the test clips
        # (2.8 dB of SI-SDR gained, averaged over the gain rules) to the best
        # (7.8 to 8.4).
        level = np.quantile(power, q, axis=0) / -np.log1p(-q)
        return np.tile(level, (power.shape[0], 1))

    tracker = make_noise_tracker(method, **kwargs)
    fast = _fast.kernels()
    compiled = _tracker_settings('estimate_noise_psd', tracker) if fast else None
    if compiled is not None:
        return fast.track_noise(power, *compiled)
    return np.stack([tracker.update(frame) for frame in power])


# ----------------------------------------------------------------- gain rules

# StreamEnhancer pickles this and the _gain_* functions by name; see its __setstate__
class DecisionDirected:
    """The a priori SNR estimator of Ephraim & Malah, as state plus an update.

    ``gain_fn(xi, gamma) -> gain`` is the only thing that changes between
    Wiener, MMSE-STSA, log-MMSE and OM-LSA; everything around it — the a
    posteriori SNR, the smoothing, the feedback of the previous frame's
    estimate — is identical, and is why they can be compared at all. It is also
    already recursive, which is what makes those four streamable for free.

    :param alpha: the weight of the fed-back estimate against this frame's,
        held to the 0.5 to 0.999 :func:`spectral_enhance` takes. Past 1 or
        under 0 the two are no longer averaged at all.
    :param gain_fn: ``gain_fn(xi, gamma) -> gain``, the a priori and a
        posteriori SNR in, the gain out.
    :raises FeatureError: for an *alpha* outside that range, and a *gain_fn*
        that cannot be called.

    >>> wiener = kudio.DecisionDirected(lambda xi, gamma: xi / (1 + xi))
    >>> gains = wiener.update(np.full(257, 4.0), np.ones(257))   # power, noise
    >>> gains.shape, bool(gains.max() <= 1)
    ((257,), True)
    """

    def __init__(self, gain_fn, alpha: float = 0.98):
        if not callable(gain_fn):
            # a name, 'wiener', was taken and called at the first update()
            raise FeatureError(f"DecisionDirected(): gain_fn is a function, "
                               f"gain_fn(xi, gamma) -> gain, got {type(gain_fn).__name__} "
                               f"{gain_fn!r:.40}; make_gain_rule() takes a method's name")
        value = real(alpha)
        if value is None or not _ALPHA.low <= value <= _ALPHA.high:
            raise FeatureError(f"DecisionDirected(): alpha={alpha!r} is outside "
                               f"{_ALPHA.low:g} to {_ALPHA.high:g}")
        self.gain_fn, self.alpha = gain_fn, value
        self._previous = None             # |A(k, l-1)|^2, the fed-back estimate

    def update(self, power: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """This frame's gains, from its power and the noise in it, both taken as
        they come, as :meth:`NoiseTracker.update` takes its frame.

        :param power: the frame's power spectrum, ``(bins,)``.
        :param noise: the noise power in it, ``(bins,)``.
        :returns: a gain for each bin, ``(bins,)``.
        """
        gamma = np.minimum(power / noise, _GAMMA_MAX)
        instant = np.maximum(gamma - 1.0, 0.0)
        if self._previous is None:
            xi = np.maximum(instant, _XI_MIN)          # nothing to feed back yet
        else:
            xi = np.maximum(
                self.alpha * self._previous / noise + (1.0 - self.alpha) * instant,
                _XI_MIN)
        gain = self.gain_fn(xi, gamma)
        self._previous = (gain ** 2) * power
        return gain


def _decision_directed(power: np.ndarray, noise: np.ndarray, alpha: float,
                       gain_fn) -> np.ndarray:
    """The offline path: a loop over :class:`DecisionDirected`, compiled where
    kudio-fast is installed."""
    # made first either way, so that its checks refuse what they refuse with
    # kudio-fast installed or not
    state = DecisionDirected(gain_fn, alpha)
    fast = _fast.kernels()
    usable = (fast and _plain('spectral_enhance', alpha)
              and _arrays('spectral_enhance', power, noise))
    rule = _gain_rule('spectral_enhance', gain_fn) if usable else None
    if rule is not None:
        name, q, g_min = rule
        return fast.decision_directed(power, noise, name, state.alpha, q=q, g_min=g_min)
    return np.stack([state.update(power[n], noise[n])
                     for n in range(power.shape[0])])


def _gain_wiener(xi, gamma):
    return xi / (1.0 + xi)


def _gain_mmse_stsa(xi, gamma):
    """Ephraim & Malah 1984, eqs. (7) and (14): the amplitude estimate of
    (7) over R_k, with v from (8).

    ``G = (sqrt(pi)/2) * (sqrt(v)/gamma) * exp(-v/2) *
          [(1+v) I0(v/2) + v I1(v/2)]``

    ``exp(-v/2) I_n(v/2)`` overflows on its own for large v, so it is evaluated
    through `scipy.special.ive`, which is exactly that product. As v grows the
    whole thing tends to the Wiener gain, ``xi / (1 + xi)``, as Ephraim and
    Malah note of a high SNR, and from v = 500 on that gain is taken in its
    place. It is not the same there: the formula stays 1/(4 gamma) above it,
    5e-4 at v = 500 with gamma = 1 + xi (0.004 dB), so the gain steps down by
    that much where one gives way to the other. The formula itself is finite
    well past it, to v = 1e6 at least.
    """
    from scipy.special import ive
    v = np.minimum(xi / (1.0 + xi) * gamma, 700.0)
    half = v / 2.0
    gain = (np.sqrt(np.pi) / 2.0) * (np.sqrt(v) / np.maximum(gamma, _EPS)) * \
        ((1.0 + v) * ive(0, half) + v * ive(1, half))
    # Wiener from v = 500, which the formula tends to, 1/(4 gamma) under it
    return np.where(np.isfinite(gain) & (v < 500.0), gain, xi / (1.0 + xi))


def _gain_logmmse(xi, gamma):
    """Ephraim & Malah 1985, eqs. (20)-(21): ``G = xi/(1+xi) * exp(0.5 * E1(v))``."""
    from scipy.special import exp1
    a = xi / (1.0 + xi)
    v = np.maximum(np.minimum(a * gamma, 700.0), _EPS)
    return a * np.exp(0.5 * exp1(v))


def _gain_omlsa_factory(q: float, g_min: float):
    """log-MMSE weighted by speech presence (Cohen & Berdugo 2001).

    ``p = 1 / (1 + q/(1-q) * (1+xi) * exp(-v))`` and
    ``G = G_LSA^p * G_min^(1-p)`` — a geometric mean, so a bin the detector is
    unsure about lands between "suppress" and "keep" rather than flipping.
    """
    ratio = q / max(1.0 - q, _EPS)

    def gain(xi, gamma):
        a = xi / (1.0 + xi)
        v = np.maximum(np.minimum(a * gamma, 700.0), _EPS)
        lsa = _gain_logmmse(xi, gamma)
        p = 1.0 / (1.0 + ratio * (1.0 + xi) * np.exp(-v))
        return np.clip(lsa, _EPS, None) ** p * (g_min ** (1.0 - p))
    gain.omlsa = (q, g_min)         # what kudio-fast needs to run the same rule
    return gain


def _subtraction_gains(power: np.ndarray, noise: np.ndarray,
                       over_subtraction: float,
                       spectral_floor: float) -> np.ndarray:
    """Power spectral subtraction, expressed as a gain so it composes."""
    fast = _fast.kernels()
    if (fast and _plain('spectral_enhance', over_subtraction, spectral_floor)
            and _arrays('spectral_enhance', power, noise)):
        return fast.subtraction_gains(power, noise, over_subtraction, spectral_floor)
    estimate = power - over_subtraction * noise
    estimate = np.maximum(estimate, spectral_floor * power)
    return np.sqrt(estimate / np.maximum(power, _EPS))


def _band_alpha(snr_db: np.ndarray) -> np.ndarray:
    """Per-band over-subtraction from the band's SNR.

    Suppress hard where there is nothing to lose and barely at all where the
    band is mostly speech: 4.75 below -5 dB, sliding to 1.0 above 20 dB.
    That is Berouti, Schwartz and Makhoul's rule (Proc. ICASSP 1979, eq. 4 and
    Fig. 2: 4 at 0 dB, 3/20 less per dB, no higher below -5 dB, 1 from 20 dB),
    applied to each band's SNR rather than the frame's.
    """
    return np.clip(np.where(snr_db < -5.0, 4.75,
                            np.where(snr_db > 20.0, 1.0,
                                     4.0 - 3.0 * snr_db / 20.0)), 1.0, 4.75)


def _multiband_gains(power: np.ndarray, noise: np.ndarray, bands: int,
                     spectral_floor: float) -> np.ndarray:
    """Spectral subtraction with a separate factor per frequency band."""
    n_frames, n_bins = power.shape
    edges = np.linspace(0, n_bins, int(bands) + 1).astype(int)
    fast = _fast.kernels()
    if (fast and _plain('spectral_enhance', spectral_floor)
            and _arrays('spectral_enhance', power, noise)):
        return fast.multiband_gains(power, noise, edges, spectral_floor)
    estimate = np.empty_like(power)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        band_power = power[:, lo:hi]
        band_noise = noise[:, lo:hi]
        snr_db = 10.0 * np.log10(
            np.maximum(band_power.sum(axis=1), _EPS)
            / np.maximum(band_noise.sum(axis=1), _EPS))
        alpha = _band_alpha(snr_db)[:, None]
        estimate[:, lo:hi] = band_power - alpha * band_noise
    estimate = np.maximum(estimate, spectral_floor * power)
    return np.sqrt(estimate / np.maximum(power, _EPS))


def _smooth_mask(mask: np.ndarray, freq_bins: int, time_frames: int) -> np.ndarray:
    """Separable box blur over (time, frequency). An unsmoothed mask warbles."""
    out = mask
    # a box wider than all there is on both sides of a value adds nothing but zeros
    if time_frames > 1:
        kernel = np.ones(min(time_frames, 2 * mask.shape[0] + 1)) / time_frames
        out = np.apply_along_axis(
            lambda col: convolve_same(col, kernel), 0, out)
    if freq_bins > 1:
        kernel = np.ones(min(freq_bins, 2 * mask.shape[1] + 1)) / freq_bins
        out = np.apply_along_axis(
            lambda row: convolve_same(row, kernel), 1, out)
    return out


def _spectral_gate_gains(power: np.ndarray, noise: np.ndarray, *,
                         n_std_thresh: float, prop_decrease: float,
                         freq_smooth_hz: float, time_smooth_ms: float,
                         sr: int, n_fft: int, hop_length: int) -> np.ndarray:
    """Keep bins above (noise mean + n sigma); attenuate the rest."""
    db = 10.0 * np.log10(np.maximum(power, _EPS))
    noise_db = 10.0 * np.log10(np.maximum(noise, _EPS))
    spread = noise_db.std(axis=0, keepdims=True)
    if not np.any(spread > 0):                 # a held-constant noise estimate
        spread = db.std(axis=0, keepdims=True)
    threshold = noise_db + n_std_thresh * spread

    mask = (db > threshold).astype(np.float64)
    freq_width = max(1, int(round(freq_smooth_hz / (sr / n_fft))))
    time_width = max(1, int(round(time_smooth_ms / 1000.0 * sr / hop_length)))
    mask = _smooth_mask(mask, freq_width, time_width)
    return 1.0 - prop_decrease * (1.0 - np.clip(mask, 0.0, 1.0))


#: Methods whose gain is a function of (xi, gamma) alone, and which therefore
#: run inside :class:`DecisionDirected`. The other three look at the whole
#: spectrum at once and are handled separately.
RECURSIVE_METHODS = ('wiener', 'mmse_stsa', 'logmmse', 'omlsa')


def _settings(value: Any, name: str, where: str) -> dict:
    """*value*, settings by name, as a dict; {} for None. A string or a list of
    pairs got as far as Python's ``argument after ** must be a mapping``."""
    from collections.abc import Mapping
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise FeatureError(f"{where}(): {name} is a dict of settings by name, got "
                           f"{type(value).__name__} {value!r:.60}")
    return dict(value)


def make_gain_rule(method: str, settings: Optional[dict] = None
                   ) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The per-frame gain function for one of :data:`RECURSIVE_METHODS`.

    Exposed so the streaming enhancer resolves a method name the same way the
    offline one does, instead of keeping its own mapping to fall out of step.

    :param method: one of ``'wiener'``, ``'mmse_stsa'``, ``'logmmse'`` or
        ``'omlsa'``.
    :returns: ``rule(power, noise) -> gains``, carrying its state from frame
        to frame.
    :param settings: the method's parameters, as :func:`spectral_enhance`
        takes them, the rest from ``METHODS[method]``.
    :raises FeatureError: for a method with no per-frame rule, and for a
        setting the method does not take or outside the range
        ``METHODS[method]`` gives it, as :func:`spectral_enhance` refuses
        them: ``gain_floor`` for ``gain_floor_db`` was dropped without a word,
        and ``q=-1`` gave gains up to 2.1.

    >>> rule = kudio.make_gain_rule("wiener", {"alpha": 0.95})
    >>> rule(np.full(257, 4.0), np.ones(257)).shape
    (257,)
    """
    if method not in RECURSIVE_METHODS:
        raise FeatureError(
            f"make_gain_rule(): {method!r} is not a per-frame gain rule. "
            f"Choose from {', '.join(RECURSIVE_METHODS)}")
    settings = _settings(settings, 'settings', 'make_gain_rule')
    defaults = METHODS[method].defaults()
    unknown = set(settings or {}) - set(defaults)
    if unknown:
        raise FeatureError(
            f"make_gain_rule(): {method!r} does not take {', '.join(sorted(unknown))}. "
            f"It takes: {', '.join(sorted(defaults))}")
    settings = {**defaults, **(settings or {})}
    _check_ranges(method, settings, 'make_gain_rule')
    if method == 'omlsa':
        g_min = 10.0 ** (settings.get('gain_floor_db', -25.0) / 20.0)
        return _gain_omlsa_factory(settings['q'], g_min)
    return {'wiener': _gain_wiener,
            'mmse_stsa': _gain_mmse_stsa,
            'logmmse': _gain_logmmse}[method]


# ------------------------------------------------------- what kudio-fast takes
#
# Each says whether kudio-fast would run a loop as kudio does. Where it would
# not, the loop stays in Python, and under use_fast('require') kudio._fast.unused
# makes that a FeatureError naming *where*, the function that was called.

def _plain(where: str, *values) -> bool:
    """Every one a Python int or float. A numpy scalar among the settings
    changes the dtype numpy works some steps in, which the compiled loops do
    not follow, so the loop it goes into stays in Python."""
    odd = sorted({f"{type(v).__module__}.{type(v).__name__}" for v in values
                  if type(v) not in (int, float)})
    if not odd:
        return True
    _fast.unused(where, f"takes the settings only as Python ints and floats "
                        f"(got {', '.join(odd)}); give Python numbers")
    return False


def _arrays(where: str, power, noise) -> bool:
    """Power in float32 or float64 and noise in float64, of one shape: what
    kudio's own paths hand the loops, and all that kudio-fast takes."""
    if (power.dtype in (np.float32, np.float64) and noise.dtype == np.float64
            and power.ndim == 2 and power.shape == noise.shape):
        return True
    _fast.unused(where, f"takes power in float32 or float64 and noise in float64, of one "
                        f"shape (got {power.dtype} {power.shape} and {noise.dtype} {noise.shape})")
    return False


def _tracker_settings(where: str, tracker):
    """The settings of one of kudio's trackers in the order kudio-fast takes
    them, or None for a tracker it does not run or a setting it would not
    take the same way."""
    kind = type(tracker)
    if kind is _MCRATracker:
        name, values = 'mcra', [tracker.ass, tracker.ad, tracker.ap, tracker.delta, tracker.window]
    elif kind is _InitialTracker:
        name, values = 'initial', [tracker.n_frames]
    elif kind is _MinimumTracker:
        name, values = 'minimum', [tracker.window, tracker.bias, tracker.smoothing]
    else:
        return _fast.unused(where, f"runs only kudio's own noise trackers (got {kind.__name__})")
    if not _plain(where, *values):
        return None
    return name, values


def _gain_rule(where: str, gain_fn):
    """``(name, q, g_min)`` for one of the gain rules :func:`make_gain_rule`
    returns, or None for any other function."""
    for rule, name in ((_gain_wiener, 'wiener'),
                       (_gain_mmse_stsa, 'mmse_stsa'),
                       (_gain_logmmse, 'logmmse')):
        if gain_fn is rule:
            return name, 0.0, 0.0
    omlsa = getattr(gain_fn, 'omlsa', None)
    if omlsa is None:
        name = getattr(gain_fn, '__qualname__', type(gain_fn).__name__)
        return _fast.unused(where, f"runs only the gain rules make_gain_rule() returns "
                                   f"(got {name})")
    if not _plain(where, *omlsa):
        return None
    return ('omlsa',) + tuple(omlsa)


# -------------------------------------------------------------------- the API

def spectral_enhance(y: np.ndarray, sr: int, method: str = 'logmmse', *,
                     noise: str = 'mcra',
                     n_fft: int = 512,
                     hop_length: Optional[int] = None,
                     window: str = 'hann',
                     noise_kwargs: Optional[dict] = None,
                     **params) -> np.ndarray:
    """Enhance *y* with one of the methods in :data:`METHODS`.

    >>> t = np.arange(32000) / 16000
    >>> voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) / 4
    >>> voice = voice * (np.sin(2 * np.pi * 2 * t) > 0)       # syllables and pauses
    >>> noisy = voice + 0.1 * np.random.default_rng(0).standard_normal(t.size)
    >>> clean = kudio.spectral_enhance(noisy, 16000)                # logmmse
    >>> clean = kudio.spectral_enhance(noisy, 16000, method='omlsa', q=0.4)
    >>> clean = kudio.spectral_enhance(noisy, 16000, noise='quantile')
    >>> clean.shape, round(kudio.si_sdr(voice, clean), 1)
    ((32000,), 12.0)

    The output is the **same length** as the input, so it lines up sample for
    sample with what it came from.

    :param sr: the rate of *y*, in Hz.
    :param method: see :data:`METHODS`; each entry lists its own parameters.
    :param window: Hann by default; any window :func:`scipy.signal.get_window`
        takes.
    :param noise_kwargs: the noise estimator's settings, as
        :data:`NOISE_ESTIMATORS` lists them.
    :param noise: see :data:`NOISE_ESTIMATORS`. The estimator matters at least
        as much as the gain rule.
    :param hop_length: samples between frames, ``n_fft // 4`` when not given or 0.
        Half of *n_fft* suits every usual window. Where frames overlap less,
        what the gain leaves at the edge of one is divided by next to nothing,
        so a hop that lets the overlapping windows fall under 9% of their peak
        is refused. The clip is padded with zeros until every frame over its
        last sample is there, and cut back after, so a gain of 1 gives every
        sample back, the last ones too.
    :param params: method parameters, defaulted from ``METHODS[method]``.
    :raises FeatureError: on an unknown method, non-mono audio, samples that
        are not finite, a clip too short to frame, or a *hop_length* too long
        for its window.
    """
    if method not in METHODS:
        raise FeatureError(
            f"spectral_enhance(): unknown method {method!r}. Choose from "
            f"{', '.join(sorted(METHODS))}")
    sr = sample_rate(sr, 'spectral_enhance', FeatureError)
    n_fft = count(n_fft, 'n_fft', 'spectral_enhance', FeatureError, ' of samples')

    y = one_channel(y, 'spectral_enhance', FeatureError)
    fits(y, 'spectral_enhance', FeatureError, works='float32')
    y = np.ascontiguousarray(np.asarray(y, dtype=np.float32).squeeze())
    if y.ndim != 1:
        raise FeatureError(
            f"spectral_enhance(): takes mono audio, got shape {y.shape}")
    if y.size < n_fft:
        raise FeatureError(
            f"spectral_enhance(): clip is shorter than one {n_fft}-sample frame "
            f"({y.size} samples); pass a smaller n_fft")
    if not np.all(np.isfinite(y)):
        raise FeatureError(
            f"spectral_enhance(): got {int(np.count_nonzero(~np.isfinite(y)))} "
            f"sample(s) that are not finite (NaN or inf); repair the clip first")

    hop_length = hop_length or n_fft // 4
    noise_kwargs = _settings(noise_kwargs, 'noise_kwargs', 'spectral_enhance')
    _check_noise(noise, noise_kwargs, 'spectral_enhance', 'noise_kwargs')
    settings = METHODS[method].defaults()
    unknown = set(params) - set(settings)
    if unknown:
        raise FeatureError(
            f"spectral_enhance(): {method!r} does not take {', '.join(sorted(unknown))}. "
            f"It takes: {', '.join(sorted(settings)) or 'nothing'}")
    settings.update(params)
    _check_ranges(method, settings, 'spectral_enhance')

    from kudio.core.stft import STFT
    with called_as('spectral_enhance', 'STFT'):
        stft = STFT(sr=sr, n_fft=n_fft, hop_length=hop_length, window=window)
    _check_overlap(stft._overlap(), n_fft, hop_length, 'spectral_enhance')
    # the end padded with zeros until every frame over the last sample is
    # there: short of that, the last samples are under the edge of one window
    # or of none, and come back faded or as zeros
    from kudio.core._spectral import power_fits
    power_fits(y, n_fft, 'spectral_enhance')                  # its power, below
    spec = stft._analyse(_padded_to_reach(y, stft), 'spectral_enhance')   # (frames, bins)
    # the noise and the gains come from the frames up to the first that
    # reaches the last sample, and the frames after that one take its gains:
    # an estimate over the whole clip, the quantile's or the gate's, would
    # otherwise count those frames of zeros and change from the first sample
    n_est = _frames_reaching(len(y), stft)
    power = np.maximum(np.abs(spec[:n_est]) ** 2, _EPS)
    with called_as('spectral_enhance', 'estimate_noise_psd', 'make_noise_tracker'):
        noise_psd = estimate_noise_psd(power, noise, **(noise_kwargs or {}))

    g_min = 10.0 ** (settings.get('gain_floor_db', -25.0) / 20.0)

    if method == 'specsub':
        gains = _subtraction_gains(power, noise_psd,
                                   settings['over_subtraction'],
                                   settings['spectral_floor'])
    elif method == 'multiband':
        gains = _multiband_gains(power, noise_psd, settings['bands'],
                                 settings['spectral_floor'])
    elif method == 'spectral_gate':
        gains = _spectral_gate_gains(
            power, noise_psd, n_std_thresh=settings['n_std_thresh'],
            prop_decrease=settings['prop_decrease'],
            freq_smooth_hz=settings['freq_smooth_hz'],
            time_smooth_ms=settings['time_smooth_ms'],
            sr=sr, n_fft=n_fft, hop_length=hop_length)
        g_min = 0.0                     # the gate's own strength is the floor
    else:
        gains = _decision_directed(power, noise_psd, settings['alpha'],
                                   make_gain_rule(method, settings))

    gains = np.clip(gains, g_min, 1.0)
    gains = np.concatenate([gains, np.repeat(gains[-1:], len(spec) - n_est, axis=0)])
    return _fade_thin_tail(stft.synthesise(spec * gains, length=len(y)), stft, len(spec))


#: How thin the overlap of the windows may get between frames, as a share of
#: what it is at its thickest. The inverse divides by it, and a frame that has
#: been through a gain does not fall to zero with its window. Seven methods
#: under eight windows gave at most 1.01 times the peak that went in where the
#: share was 0.09 or more, 1.08 times from 0.06 to there and 1.78 at 0.003.
_THIN_OVERLAP = 0.09
#: The same at the end of a clip, where the last frame may be the only one: the
#: last sample under a Hann window, 255 past the centre of 512, has 1e-9 of it
#: and came out at 109 times the peak of the clip. At 0.01 the worst was 1.05.
_THIN_TAIL = 0.03


def _padded_to_reach(y: np.ndarray, stft) -> np.ndarray:
    """*y* with as few zeros after it as it takes for every frame over its
    last sample to be there, so that sample has the overlap the middle of
    the clip has; *y* itself when it already does.

    Padding only until one window reached the last sample left it under the
    edge of that window alone: at hop = n_fft / 2 the end came back faded,
    to 7.6e-7 of itself with Hann at 512/256.
    """
    y = np.asarray(y)
    pad = 0
    # the frame after the last starts past the last sample
    while stft.n_frames(len(y) + pad) * stft.hop_length - stft.n_fft // 2 < len(y):
        pad += 1
    return np.concatenate([y, np.zeros(pad, dtype=y.dtype)]) if pad else y


def _frames_reaching(n: int, stft) -> int:
    """How many frames *stft* makes of *n* samples padded with as few zeros as
    it takes for a window to lie over the last of them."""
    pad = 0
    while stft._reach(stft.n_frames(n + pad)) < n:
        pad += 1
    return stft.n_frames(n + pad)


def _check_overlap(overlap: np.ndarray, n_fft: int, hop_length: int, name: str) -> None:
    """Refuse a hop the windows do not overlap enough for; *overlap* is their
    summed energy at each place of a hop."""
    thinnest, thickest = float(np.min(overlap)), float(np.max(overlap))
    if not thinnest >= _THIN_OVERLAP * thickest:
        share = thinnest / thickest if thickest > 0 else 0.0
        raise FeatureError(
            f"{name}(): hop_length={hop_length} is too long for n_fft={n_fft} and its "
            f"window: between frames the overlapping windows fall to {share:.1%} of "
            f"their peak, under {_THIN_OVERLAP:.0%}, and dividing by that makes the "
            f"result louder than the clip. Half of n_fft or less, {max(1, n_fft // 2)}, "
            f"suits the usual windows")


def _fade_thin_tail(out: np.ndarray, stft, n_frames: int) -> np.ndarray:
    """*out* with the samples at its end faded that the last frame covers with
    next to nothing of its window, rather than divided up from it."""
    energy = stft._window_energy()
    size, hop = stft.n_fft, stft.hop_length
    covered = np.zeros(size)                       # over the last n_fft samples
    for k in range(n_frames - 1, -1, -1):
        start = k * hop - size // 2 - (len(out) - size)
        if start + size <= 0:
            break
        a, b = max(0, start), min(size, start + size)
        if a < b:
            covered[a:b] += energy[a - start:b - start]
    share = covered / (_THIN_TAIL * float(np.max(stft._overlap())))
    if np.any(share < 1.0):
        out[-size:] *= np.minimum(share, 1.0)
    return out


def _check_ranges(method: str, settings: dict, where: str) -> None:
    """Hold each parameter to the range :data:`METHODS` gives it. A gain floor
    of +10 dB would clip every gain to 1 and hand the input back as its own
    "enhanced" version, with nothing said. *where* is the function called."""
    for param in METHODS[method].params:
        value = real(settings[param.name])
        if value is None:
            raise FeatureError(f"{where}(): {method}: {param.name} has to be a finite "
                               f"number, got {settings[param.name]!r}")
        if not param.low <= value <= param.high:
            raise FeatureError(
                f"{where}(): {method}: {param.name}={value:g} is outside "
                f"{param.low:g} to {param.high:g}{param.suffix}")


# ------------------------------------------------------------------ comparison

@dataclass(frozen=True)
class CustomEnhancer:
    """Anything that denoises, wrapped so it can be ranked with the rest.

    The statistical methods are named by a string; a trained model, a wrapper
    around someone else's library, or a one-off experiment is a function. Both
    belong in the same table — "is the model actually better than log-MMSE"
    is the question people have, and answering it by running two tools and
    comparing two printouts is how it goes unanswered.

    >>> from kudioenhance.inference import Enhancer       # doctest: +SKIP
    >>> model = Enhancer.load("runs/exp1")                # doctest: +SKIP
    >>> kudio.compare_enhancers(y, sr, ['logmmse', ('model', model.enhance)])  # doctest: +SKIP

    A function of ``(y, sr)`` given bare or as ``(name, function)`` is wrapped
    in one; ``name`` is its row's name, ``fn`` the function and ``label`` what
    a GUI shows.

    >>> t = np.arange(32000) / 16000
    >>> voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) / 4
    >>> voice = voice * (np.sin(2 * np.pi * 2 * t) > 0)       # syllables and pauses
    >>> noisy = voice + 0.1 * np.random.default_rng(0).standard_normal(t.size)
    >>> halve = kudio.CustomEnhancer("halve", lambda y, sr: 0.5 * y)
    >>> [r.label for r in kudio.compare_enhancers(noisy, 16000, ["logmmse", halve],
    ...                                           metrics=False)]
    ['logmmse + mcra', 'halve + own']
    """
    name: str
    fn: Any = field(repr=False)
    label: str = ""

    def __call__(self, y: np.ndarray, sr: int) -> np.ndarray:
        return self.fn(y, sr)


def _as_enhancer(item, where: str = 'compare_enhancers'):
    """Normalise one entry of ``methods`` to a name or a CustomEnhancer."""
    if isinstance(item, str):
        if item not in METHODS:
            raise FeatureError(
                f"{where}(): unknown method {item!r}. Choose from "
                f"{', '.join(sorted(METHODS))}, or pass (name, callable)")
        return item
    if isinstance(item, CustomEnhancer):
        return item
    if isinstance(item, tuple) and len(item) == 2:
        name, fn = item
        if not callable(fn):
            raise FeatureError(f"{where}(): {name!r}: expected (name, callable)")
        return CustomEnhancer(name=str(name), fn=fn)
    if callable(item):
        return CustomEnhancer(name=getattr(item, '__name__', 'custom'), fn=item)
    raise FeatureError(
        f"{where}(): cannot run {item!r}: give a method name, a callable, or "
        f"(name, callable)")


@dataclass(frozen=True)
class EnhanceResult:
    """One run's output, with everything needed to rank it against another.

    A run is a **(method, noise estimator) pair**, not just a method: the two
    are separate choices of comparable size, so collapsing them into one name
    would hide half of what produced the result.

    The reference metrics are ``None`` when no clean reference was given — the
    normal case for a real recording, and the reason `noise_floor_db` and
    `lufs` are always filled in.

    ``method`` and ``noise`` name the run, ``audio`` is its output and
    ``seconds`` how long it took. With a reference, ``snr_db``, ``si_sdr_db``
    and ``delta_snr_db`` (the SNR gained over the input) are in dB, ``stoi``
    from 0 to 1, and ``pesq`` on the scale asked for, None without
    ``kudio[pesq]``. ``error`` holds what went wrong in a run that failed.

    >>> t = np.arange(32000) / 16000
    >>> voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) / 4
    >>> voice = voice * (np.sin(2 * np.pi * 2 * t) > 0)       # syllables and pauses
    >>> noisy = voice + 0.1 * np.random.default_rng(0).standard_normal(t.size)
    >>> r = kudio.compare_enhancers(noisy, 16000, ["logmmse"], reference=voice,
    ...                             metrics=False)[0]
    >>> r.label, r.error
    ('logmmse + mcra', None)
    """
    method: str
    audio: np.ndarray = field(repr=False)
    seconds: float
    lufs: float
    noise_floor_db: float
    noise: str = 'mcra'
    snr_db: Optional[float] = None
    si_sdr_db: Optional[float] = None
    delta_snr_db: Optional[float] = None
    pesq: Optional[float] = None
    stoi: Optional[float] = None
    error: Optional[str] = None

    @property
    def label(self) -> str:
        """``method + noise`` — what actually distinguishes one run.

        :returns: ``'logmmse + mcra'``, say.
        """
        return f"{self.method} + {self.noise}"

    def __str__(self) -> str:  # pragma: no cover - presentation only
        if self.error:
            return f"{self.label}: failed — {self.error}"
        parts = [f"{self.label:<26}", f"{self.seconds * 1000:6.0f} ms",
                 f"floor {self.noise_floor_db:+6.1f} dB"]
        if self.si_sdr_db is not None:
            parts.append(f"SI-SDR {self.si_sdr_db:+6.2f} dB")
        if self.delta_snr_db is not None:
            parts.append(f"dSNR {self.delta_snr_db:+5.2f} dB")
        if self.pesq is not None:
            parts.append(f"PESQ {self.pesq:.2f}")
        return "  ".join(parts)


def compare_enhancers(y: np.ndarray, sr: int,
                      methods: Optional[Sequence[str]] = None, *,
                      noises: Optional[Sequence[str]] = None,
                      reference: Optional[np.ndarray] = None,
                      metrics: bool = True,
                      pesq_mode: str = 'auto',
                      pesq_scale: str = 'lqo',
                      **common) -> List[EnhanceResult]:
    """Run several methods over the same clip and measure each one.

    >>> t = np.arange(32000) / 16000
    >>> voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) / 4
    >>> voice = voice * (np.sin(2 * np.pi * 2 * t) > 0)       # syllables and pauses
    >>> noisy = voice + 0.1 * np.random.default_rng(0).standard_normal(t.size)
    >>> results = kudio.compare_enhancers(noisy, 16000, reference=voice, metrics=False)
    >>> len(results), results[0].si_sdr_db >= results[-1].si_sdr_db     # best first
    (7, True)

    **Both axes can be swept.** `methods` chooses gain rules, `noises` chooses
    noise estimators, and giving both compares the full grid:

    >>> len(kudio.compare_enhancers(noisy, 16000, ['logmmse'],
    ...                             noises=list(kudio.NOISE_ESTIMATORS)))
    4
    >>> len(kudio.compare_enhancers(noisy, 16000, noises=['mcra', 'quantile']))   # 2 x all
    14

    That second axis is not decoration: the estimator moves the result as
    much as the gain rule does, so a comparison that sweeps only `methods` is
    looking at half the problem. Which of the two dominates depends on the
    clip, which is the reason to measure rather than assume.

    With a *reference* you get SNR, SI-SDR and (where installed) PESQ / STOI,
    plus **`delta_snr_db`: the improvement over the untouched input**, which is
    the number that actually answers "did this help". Without one you get the
    residual noise floor and the loudness, which is what a real recording
    allows.

    A run that raises is reported with `error` set rather than taking the whole
    comparison down — a comparison exists to find out which ones work. So is
    one whose output the length check refuses against *reference*, a custom
    enhancer that returns a third of the clip for instance: its row carries the
    refusal, and the other runs are scored.

    :param sr: the rate of *y*, in Hz.
    :param metrics: score STOI and, with ``kudio[pesq]``, PESQ as well as the
        SNRs. True by default; it needs *reference*.
    :param pesq_mode: as *mode* in :func:`kudio.pesq`.
    :param pesq_scale: as *scale* in :func:`kudio.pesq`.
    :param common: passed to every run (`n_fft=`, `alpha=`, ...). Anything a
        given method does not accept is dropped for that method, so one call
        can hold the framing still across all of them.
    :raises FeatureError: on an unknown method or estimator, on passing
        ``noise=`` and ``noises=`` together or ``noises=[]``, or on a clip with
        NaN or inf in it.
    :raises ValueError: when *reference* and *y* differ in length by more
        than :data:`~kudio.core.evaluator.MAX_LENGTH_MISMATCH` allows. That
        pair is the baseline every `delta_snr_db` is taken from, so it stops
        the comparison instead of failing one row.
    """
    metrics = flag(metrics, 'metrics', 'compare_enhancers', FeatureError)
    entries = [_as_enhancer(m) for m in
               (methods if methods is not None else list(METHODS))]
    names = [e for e in entries if isinstance(e, str)]

    if noises is not None and 'noise' in common:
        raise FeatureError(
            "compare_enhancers(): pass noises=[...] to sweep the estimator, or "
            "noise='...' to fix it, not both")
    estimators = list(noises) if noises is not None \
        else [common.pop('noise', 'mcra')]
    unknown = [n for n in estimators if n not in NOISE_ESTIMATORS]
    if unknown:
        raise FeatureError(f"compare_enhancers(): unknown noise estimator(s): {', '.join(unknown)}")
    if not estimators:
        raise FeatureError("compare_enhancers(): noises is empty; leave it out for 'mcra'")

    taken = {'n_fft', 'hop_length', 'window', 'noise_kwargs'}
    for name in names:
        if name in METHODS:
            taken |= set(METHODS[name].defaults())
    stray = set(common) - taken
    if stray:
        # dropping a key per method is deliberate -- alpha means nothing to
        # specsub -- but one no method takes is a typo, and alpah=0.5 would
        # run every method on its defaults
        raise FeatureError(f"compare_enhancers(): no method here takes "
                           f"{', '.join(sorted(stray))}")

    sr = sample_rate(sr, 'compare_enhancers', FeatureError)
    y = one_channel(y, 'compare_enhancers', FeatureError)
    fits(y, 'compare_enhancers', FeatureError, works='float32')
    y = np.atleast_1d(np.asarray(y, dtype=np.float32))
    if not np.all(np.isfinite(y)):
        # every run would fail on it, one line each, and the table would
        # still come back as if something had been compared
        raise FeatureError(
            f"compare_enhancers(): got {int(np.count_nonzero(~np.isfinite(y)))} "
            f"sample(s) that are not finite (NaN or inf); repair the clip first")
    baseline = (_reference_metrics(reference, y, sr, metrics, pesq_mode,
                                   pesq_scale)
                if reference is not None else None)

    # Warm up before timing anything. scipy's FFT, windows, Bessel and
    # exponential-integral functions are imported by the first run that uses
    # them, which was charged 0.4 s for it on Python 3.9 and 1 s on 3.13, where
    # the run itself takes 0.02 s a second -- in a table whose entire purpose is
    # comparing runs against each other.
    _warm_up(y, sr, names, estimators[0])

    results: List[EnhanceResult] = []
    for entry in entries:
        if isinstance(entry, CustomEnhancer):
            # it brings its own everything, so the estimator sweep does not
            # apply and saying 'mcra' beside it would be a lie
            results.append(_run_one(entry.name, CUSTOM_NOISE,
                                    lambda: entry(y, sr),
                                    y, sr, reference, baseline, metrics,
                                    pesq_mode, pesq_scale))
            continue

        allowed = set(METHODS[entry].defaults())
        kwargs = {k: v for k, v in common.items()
                  if k in allowed or k in ('n_fft', 'hop_length', 'window',
                                           'noise_kwargs')}
        for estimator in estimators:
            results.append(_run_one(
                entry, estimator,
                lambda name=entry, est=estimator:
                    spectral_enhance(y, sr, name, noise=est, **kwargs),
                y, sr, reference, baseline, metrics,
                pesq_mode, pesq_scale))
    return results


def _run_one(name, estimator, call, y, sr, reference, baseline, metrics,
             pesq_mode='auto', pesq_scale='lqo') -> EnhanceResult:
    """Time one run and measure it, reporting a failure rather than raising.

    The measuring is inside the try as well. An output the length check
    refuses, say a custom enhancer that hands back a third of the clip, is that
    run's failure; raised from here it ended the comparison and took every
    other row with it.
    """
    started = time.perf_counter()
    elapsed = None
    try:
        out = call()
        elapsed = time.perf_counter() - started
        return _measure(name, estimator, np.asarray(out, dtype=np.float32), y,
                        sr, elapsed, reference, baseline, metrics,
                        pesq_mode, pesq_scale)
    except MemoryError:
        raise
    except Exception as e:                                  # noqa: BLE001
        log.warning("%s + %s failed: %s", name, estimator, e)
        return EnhanceResult(
            method=name, noise=estimator, audio=np.zeros(0, dtype=np.float32),
            seconds=(time.perf_counter() - started if elapsed is None
                     else elapsed),
            lufs=float('nan'), noise_floor_db=float('nan'),
            error=f"{type(e).__name__}: {e}")


@dataclass(frozen=True)
class EnhanceFolderResult(ConvertResult):
    """What :func:`enhance_folder` did.

    A :class:`kudio.ConvertResult` — same `written` / `total` / `failed` — plus
    `floors`, the before-and-after noise floor of each file when it was asked
    for: ``(path, before_dbfs, after_dbfs)`` per file, empty unless
    ``report=True``. Subclassing rather than inventing a parallel type keeps one shape for
    "I processed a folder". ``outputs`` lists the files written.

    >>> t = np.arange(32000) / 16000
    >>> voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) / 4
    >>> voice = voice * (np.sin(2 * np.pi * 2 * t) > 0)       # syllables and pauses
    >>> noisy = voice + 0.1 * np.random.default_rng(0).standard_normal(t.size)
    >>> kudio.save_wave("noisy/a.wav", noisy, 16000)
    >>> result = kudio.enhance_folder("noisy", "enhanced", report=True)
    >>> print(result)
    1/1 written, 0 failed
    >>> len(result.floors)
    1
    """
    floors: Tuple[Tuple[Any, float, float], ...] = ()

    def mean_reduction_db(self) -> Optional[float]:
        """Average drop in noise floor, or ``None`` without a report.

        :returns: the mean of each file's floor before minus after, in dB,
            over the files ``report=True`` measured.
        """
        usable = [(b, a) for _, b, a in self.floors
                  if b is not None and a is not None
                  and np.isfinite(b) and np.isfinite(a)]
        if not usable:
            return None
        return float(np.mean([b - a for b, a in usable]))


def _denoise_file(f: PathLike, named: Callable[[PathLike], Path], *, run: Callable,
                  sr: Optional[int], subtype: str,
                  report: bool) -> Tuple[Path, Optional[float], Optional[float]]:
    """One file of :func:`enhance_folder`: where it went, which is what *named* says once
    there is something to write, and its noise floor before and after."""
    from kudio.core.io import _clipping_said_by, file_load, save_wave
    from kudio.core.report import audio_report
    y, rate = file_load(f, sr=sr, mono=True)
    before = audio_report(y, rate).noise_floor_dbfs if report else None
    out = np.asarray(run(y, rate), dtype=np.float32)
    after = audio_report(out, rate).noise_floor_dbfs if report else None
    target = named(f)
    with _clipping_said_by('enhance_folder'):
        save_wave(target, out, rate, subtype=subtype)
    return target, before, after


@contextlib.contextmanager
def _one_by_one(one: Callable, sent: bytes, who: str, files: Sequence[PathLike],
                named: Callable[[PathLike], Path], out_root: Path,
                workers: int) -> Iterator[Iterator[Callable[[], Any]]]:
    """For each of *files*, in their order, what to call for ``one(f, named)``.

    Several *workers* write theirs into a folder of their own under *out_root*, as soon
    as they get to them. The call then takes what one of them did for its own: only
    there is the output given a name, put in its place and warned of, so that all of it
    goes by the order of the files and not by which worker was done first. *sent* is
    *one* pickled, and every file has a copy made of that. *who* is the method's name."""
    box = None
    try:
        if workers > 1:
            from kudio.core.io import _temporary_beside
            box = Path(_temporary_beside(str(out_root / 'jobs')))
            try:
                box.mkdir()
            except OSError:             # nothing can be written there, as each file will say
                workers = 1
        if workers == 1:
            yield (partial(one, f, named) for f in files)
            return
        from kudio._workers import Workers
        tasks = [(f, box / f".{k}.wav") for k, f in enumerate(files)]
        # a warning that is an error has to be one where it is given; all others are sent
        # back, and what becomes of them is settled here
        filters = [('error' if action == 'error' else 'always', *rest)
                   for action, *rest in warnings.filters]
        if not any(action == 'error' for action, *_ in filters):
            filters = []
        work = partial(_in_a_worker, sent, who, filters, np.geterr())
        strangers: Dict[str, dict] = {}
        with Workers(workers, 'enhance_folder', method='spawn', share=True) as pool:
            yield (partial(_as_if_here, one, sent, named, *task, strangers, made)
                   for task, made in zip(tasks, pool.imap(work, tasks)))
    finally:
        if box is not None:
            shutil.rmtree(box, ignore_errors=True)


def _in_a_worker(sent: bytes, who: str, filters: List[Any], errors: Dict[str, str],
                 task: Tuple[PathLike, Path]) -> Optional[bytes]:
    """``one(f, named)`` where the name is a temporary one and numpy's error state is
    *errors*: what was warned of, with a None where the name was asked for, and what it
    gave, pickled. None if it failed, warned of something that cannot be sent, or could
    not be copied into this process."""
    f, temporary = task
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')         # where it was sent from it is imported
        try:
            one = pickle.loads(sent)
        except (AttributeError, ImportError) as e:
            raise FeatureError(
                f"enhance_folder(): the processes jobs starts cannot load {who!r} "
                f"({type(e).__name__}: {e}). They import it by name, so it has to be in a .py "
                f"file, not in a notebook or at a prompt; jobs=1 takes any callable") from e
        except Exception:                                            # noqa: BLE001
            return None         # no memory, the GPU's say, for one more copy of a model
    with warnings.catch_warnings(record=True) as heard, np.errstate(**errors):
        warnings.simplefilter('always')
        warnings.filters[:0] = filters

        def named(_):
            heard.append(None)
            return temporary
        try:
            answer = one(f, named)
            return pickle.dumps((_to_be_said(heard), answer))
        except Exception:                                            # noqa: BLE001
            return None


def _to_be_said(heard: Sequence[Any]) -> List[Any]:
    """What :func:`_say_here` takes for each warning of *heard*; a None stays one. An
    error where the text alone does not make the same warning again."""
    names = {vars(m).get('__file__'): vars(m).get('__name__') for m in list(sys.modules.values())
             if isinstance(m, type(sys))} if any(heard) else {}
    said: List[Any] = []
    for given in heard:
        if given is not None:
            text, name = str(given.message), names.get(given.filename) or given.filename
            again = given.category(text)
            if (str(again), again.args, vars(again)) != (text, given.message.args,
                                                         vars(given.message)):
                raise ValueError(text)
            given = (text, given.category, given.filename, given.lineno,
                     '__main__' if name == '__mp_main__' else name)
        said.append(given)
    return said


def _as_if_here(one: Callable, sent: bytes, named: Callable[[PathLike], Path], f: PathLike,
                temporary: Path, strangers: Dict[str, dict], made: Optional[bytes]) -> Any:
    """What ``one(f, named)`` gives and warns of, out of what :func:`_in_a_worker` made of
    it. What failed there is done again here, and its error is the one raised here. That
    takes a copy of *one* as well, or *one* itself where there is no room for a copy."""
    from kudio.core.io import _moved
    heard = None
    if made is not None:
        with contextlib.suppress(Exception):    # a warning of a class only the worker can find
            heard, answer = pickle.loads(made)
    if heard is None:
        with contextlib.suppress(Exception):
            one = pickle.loads(sent)
        return one(f, named)
    target = None
    for said in heard:
        if said is None:
            target = named(f)
        else:
            text = said[0] if target is None else said[0].replace(str(temporary), str(target))
            _say_here(text, *said[1:], strangers)
    _moved(temporary, target)
    return (target, *answer[1:])


def _say_here(message: str, category: type, filename: str, lineno: int, name: str,
              strangers: Dict[str, dict]) -> None:
    """Give a warning a worker heard at *lineno* of *filename*, in the module *name*. Where
    that module keeps which lines have warned, *strangers* does for one that is not
    imported here."""
    from multiprocessing import process
    if filename == process.__file__:
        # kudio's own is said of the first line outside kudio: there the one that runs
        # the worker, here the one that called enhance_folder
        warn(message)
        return
    module = sys.modules.get(name)
    home = vars(module) if isinstance(module, type(sys)) else strangers.setdefault(filename, {})
    warnings.warn_explicit(message, category, filename, lineno, name,
                           home.setdefault('__warningregistry__', {}))


def _read_once_written(files: Sequence[PathLike], targets: Sequence[Path]) -> bool:
    """Whether one of *files* is where the output of an earlier one goes: a file listed
    twice, say, denoised in place."""
    def place(path):
        return os.path.normcase(os.path.realpath(path))

    written = set()
    for f, target in zip(files, targets):
        if place(f) in written:
            return True
        written.add(place(target))
    return False


def enhance_folder(src: Any, dst: PathLike,
                   method: Union[str, Callable, Tuple[str, Callable]] = 'logmmse', *,
                   noise: str = 'mcra',
                   n_fft: int = 512,
                   hop_length: Optional[int] = None,
                   window: str = 'hann',
                   noise_kwargs: Optional[dict] = None,
                   sr: Optional[int] = None,
                   subtype: str = 'PCM_16',
                   overwrite: bool = False,
                   progress: Optional[Callable[[int, int, Path], None]] = None,
                   on_error: str = 'collect',
                   report: bool = False,
                   jobs: int = 1,
                   **params) -> EnhanceFolderResult:
    """Denoise every ``.wav`` file under *src* into *dst*.

    The counterpart of :func:`kudio.convert_folder`, and it mirrors the input's
    directory structure the same way -- a folder from itself, a list or a
    ``.txt`` list from the deepest folder its files share -- so two files with
    the same name in different subfolders do not collide.

    >>> t = np.arange(32000) / 16000
    >>> voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) / 4
    >>> voice = voice * (np.sin(2 * np.pi * 2 * t) > 0)       # syllables and pauses
    >>> noisy = voice + 0.1 * np.random.default_rng(0).standard_normal(t.size)
    >>> for name in ("day1/a.wav", "day1/b.wav", "day2/a.wav"):
    ...     kudio.save_wave(f"noisy/{name}", noisy, 16000)
    >>> result = kudio.enhance_folder("noisy/", "clean/", 'logmmse')
    >>> print(result)
    3/3 written, 0 failed

    :param method: a name from :data:`METHODS`, or anything
        :class:`CustomEnhancer` accepts — a callable, or ``(name, callable)``.
        A trained model is the obvious second case.
    :param noise: as in :func:`spectral_enhance`, like the four below. A
        callable *method* ignores all five.
    :param n_fft: as in :func:`spectral_enhance`.
    :param hop_length: as in :func:`spectral_enhance`.
    :param window: as in :func:`spectral_enhance`.
    :param noise_kwargs: as in :func:`spectral_enhance`.
    :param sr: resample every file to this rate as it is read; ``None`` keeps
        each file's own.
    :param subtype: the WAV subtype the outputs are written in.
    :param overwrite: an output whose name is taken goes to the next free
        one, ``x2.wav`` beside ``x.wav``, and the file there is left as it is
        (:func:`kudio.check_file`); ``True`` replaces it.
    :param progress: ``callback(done, total, path)``, called after each file,
        written or failed.
    :param report: also measure each file's noise floor before and after, and
        return them on the result -- worth it when the question is "did this
        help" rather than "run it".
    :param on_error: ``'collect'`` (default) records a file that fails and
        carries on; ``'raise'`` stops at the first one. A missing package
        (:class:`~kudio.exceptions.DependencyError`, soxr for *sr*) is raised
        either way: it would fail every file the same way.
    :param jobs: files denoised at once, each in a process of its own; on Windows
        before Python 3.13 31 at most, and the BLAS threads are shared out among the
        processes there are. The files, their names and order, the failures, the
        warnings and the calls of *progress* are those of 1, but for a module the
        method imports only as it runs: each process that imports it gives the
        warnings of its import, under ``always`` once each, and where a file is done
        again in this process a warning of that module can come twice under
        ``default``. It takes about 0.8 s
        before the first file is done, so it is for long files or many: with
        log-MMSE at 16 kHz, four processes were 2.96 times as fast on 200 files of
        10 s and 2.32 times on 200 of 3 s, and a few files take longer than without.
        A script that passes more than 1 needs the ``if __name__ == '__main__':``
        guard any spawned pool needs, and a callable *method* has to pickle, as a
        function at the top of a ``.py`` file does; each file gets a copy of it as it
        was when it was passed. A file that fails is tried once more in this process,
        and the error is that one; a model too large for the others to have a copy of
        does its files here. The processes have the caller's warning filters, numpy
        error state and :func:`~kudio.use_fast`, and nothing else set for this process
        alone, such as ``np.random.seed``. Killed outright, the call leaves a folder
        named ``.kudio-jobs.*.tmp`` in *dst*, which can be deleted.
    :param params: method parameters, defaulted from ``METHODS[method]``. A
        callable takes none — it was configured before it got here.

    :returns: an :class:`EnhanceFolderResult`.
    :raises FeatureError: before the first file is read, for an unknown
        method or noise estimator, a parameter or *noise_kwargs* key it does
        not take, a value outside its range, or a frame and a hop that cannot
        be put together again. Met file by file, each of
        these would fail every file the same way. For *jobs* that is no whole
        number from 1 as well, and above 1 for a callable that does not pickle
        or, once they have started, that the processes cannot import.
    :raises ValueError: before the first file as well, for an *sr* that is not
        a positive whole rate, a *subtype* a WAV file does not hold, and a
        *dst* given as ''.
    :raises KudioError: when one of the processes dies.
    """
    src = given_path(src, 'src', 'enhance_folder', PATHS)
    dst = given_path(dst, 'dst', 'enhance_folder')
    overwrite = flag(overwrite, 'overwrite', 'enhance_folder', FeatureError)
    report = flag(report, 'report', 'enhance_folder', FeatureError)
    if isinstance(jobs, bool) or not isinstance(jobs, numbers.Integral) or jobs < 1:
        raise FeatureError(f"enhance_folder(): jobs is how many files are denoised at once, a "
                           f"whole number from 1, got {jobs!r}")
    from kudio._workers import most
    from kudio.core.io import WAVE_SUFFIX, _check_rate, _check_subtype, check_file, check_input
    from kudio.exceptions import AudioIOError, DependencyError

    sr = _check_rate(sr, optional=True, where='enhance_folder')
    _check_subtype(subtype, 'enhance_folder')
    entry = _as_enhancer(method, 'enhance_folder')
    if on_error not in ('collect', 'raise'):
        raise FeatureError(f"enhance_folder(): on_error must be 'collect' or 'raise', got "
                           f"{on_error!r}")
    if isinstance(entry, CustomEnhancer):
        if params:
            raise FeatureError(
                f"enhance_folder(): {entry.name!r} is a callable, which takes no "
                f"method parameters, but got {', '.join(sorted(params))}")
        run = entry
    else:
        # Validate the parameters here rather than letting each file trip over
        # them: with on_error='collect' a typo would otherwise come back as 412
        # identical failures instead of one sentence about the typo.
        unknown = set(params) - set(METHODS[entry].defaults())
        if unknown:
            raise FeatureError(
                f"enhance_folder(): {entry!r} does not take {', '.join(sorted(unknown))}. It "
                f"takes: {', '.join(sorted(METHODS[entry].defaults())) or 'nothing'}")

        settings = METHODS[entry].defaults()
        settings.update(params)
        _check_ranges(entry, settings, 'enhance_folder')
        # the estimator's name and keys too: noise='mcar' would come back as
        # "0/2 written, 2 failed", the same refusal once per file; and so would a
        # hop the frames cannot be put together from
        noise_kwargs = _settings(noise_kwargs, 'noise_kwargs', 'enhance_folder')
        _check_noise(noise, noise_kwargs, 'enhance_folder', 'noise_kwargs')
        from kudio.core.stft import STFT
        size = count(n_fft, 'n_fft', 'enhance_folder', FeatureError, ' of samples')
        step = hop_length or size // 4
        with called_as('enhance_folder', 'STFT'):
            stft = STFT(sr=sr or 16000, n_fft=size, hop_length=step, window=window)
        _check_overlap(stft._overlap(), size, step, 'enhance_folder')

        run = partial(spectral_enhance, method=entry, noise=noise, n_fft=n_fft,
                      hop_length=hop_length, window=window,
                      noise_kwargs=noise_kwargs, **params)
    one = partial(_denoise_file, run=run, sr=sr, subtype=subtype, report=report)
    who = getattr(entry, 'name', entry)
    sent = b''
    if jobs > 1:
        try:
            sent = pickle.dumps(one)
        except Exception as e:                                       # noqa: BLE001
            raise FeatureError(
                f"enhance_folder(): jobs={jobs} hands {who!r} to other processes, and "
                f"it does not pickle ({type(e).__name__}: {e}). A function at the top of a "
                f"module does, and jobs=1 takes any callable") from e

    from kudio._paths import EMPTY, empty
    from kudio.core.io import (_holds, _not_in_dst, _not_into_itself, _output_folder,
                               _progress, _relative, _source_root, _source_there, _walked)
    _progress(progress, 'enhance_folder')
    _output_folder(dst, 'enhance_folder')
    if empty(src):
        raise AudioIOError(f"enhance_folder(): no audio files found in {EMPTY}")
    _source_there(src, 'enhance_folder')
    _not_into_itself(src, dst, 'enhance_folder')
    with called_as('enhance_folder', 'check_input'):
        files, skipped = check_input(src)
    # what a run wrote into a dst inside a folder it walks would be walked
    # again on the next run. Files named one by one are taken as named: a list
    # of them with their own folder as dst, overwrite=True, denoises them in
    # place, which is how a conversion's outputs get a denoise pass of their own
    if any(_holds(folder, dst) for folder in _walked(src)):
        files = _not_in_dst(files, src, dst, 'enhance_folder')
    if not files:
        raise AudioIOError(f"enhance_folder(): no audio files found in {src!r}")

    # the same layout rule as convert_folder: a list landing flat would turn
    # day1/take1 and day2/take1 into take1 and take12
    root = _source_root(src, files, where='enhance_folder')
    out_root = Path(dst)
    out_root.mkdir(parents=True, exist_ok=True)

    def wanted(f):
        return (out_root / _relative(f, root)).with_suffix(WAVE_SUFFIX)

    def named(f):
        return Path(check_file(wanted(f), rename=not overwrite))

    workers = most(min(int(jobs), len(files)))
    if workers > 1 and overwrite and _read_once_written(files, [wanted(f) for f in files]):
        workers = 1
    outputs, floors = [], []
    failed = [(Path(str(item)), "not an existing .wav file") for item in skipped]
    with _one_by_one(one, sent, who, files, named, out_root, workers) as calls:
        for n, (f, call) in enumerate(zip(files, calls), 1):
            try:
                target, before, after = call()
                outputs.append(target)
                if report:
                    floors.append((target, before, after))
            except (DependencyError, MemoryError):
                raise
            except Exception as e:                              # noqa: BLE001
                if on_error == 'raise':
                    raise
                failed.append((Path(f), f"{type(e).__name__}: {e}"))
            if progress is not None:
                progress(n, len(files), Path(f))

    return EnhanceFolderResult(written=len(outputs), total=len(files) + len(skipped),
                               outputs=outputs, failed=failed,
                               floors=tuple(floors))


def _warm_up(y: np.ndarray, sr: int, names: Sequence[str], noise: str) -> None:
    """Pay for every import there is before the clock starts."""
    sample = y[:min(len(y), int(sr))] if len(y) else y
    if sample.size < 512:
        return
    for name in names:
        try:
            spectral_enhance(sample, sr, name, noise=noise)
        except MemoryError:
            raise
        except Exception:                                   # noqa: BLE001
            pass          # a run that cannot work will be reported properly


def _measure(name, estimator, out, noisy, sr, elapsed, reference, baseline,
             metrics, pesq_mode='auto',
             pesq_scale='lqo') -> EnhanceResult:
    from kudio.core.report import audio_report

    try:
        report = audio_report(out, sr)
        floor, lufs = report.noise_floor_dbfs, report.lufs
    except MemoryError:
        raise
    except Exception:                                       # noqa: BLE001
        floor = lufs = float('nan')

    snr = si_sdr = delta = pesq = stoi = None
    if reference is not None:
        scores = _reference_metrics(reference, out, sr, metrics,
                                    pesq_mode, pesq_scale)
        snr, si_sdr, pesq, stoi = scores
        if baseline is not None and snr is not None and baseline[0] is not None:
            delta = snr - baseline[0]
    return EnhanceResult(method=name, noise=estimator, audio=out,
                         seconds=elapsed, lufs=lufs, noise_floor_db=floor,
                         snr_db=snr, si_sdr_db=si_sdr, delta_snr_db=delta,
                         pesq=pesq, stoi=stoi)


def _reference_metrics(reference, degraded, sr, metrics,
                       pesq_mode='auto', pesq_scale='lqo'):
    """``(snr, si_sdr, pesq, stoi)``, under the same length check as every
    other metric: a mismatch warns, and past MAX_LENGTH_MISMATCH it raises.
    PESQ gets the two whole, since it finds the delay between them itself."""
    from kudio.core._policy import checked
    from kudio.core.evaluator import _cut, _sides, si_sdr as _si_sdr, snr as _snr

    ref = np.atleast_1d(np.asarray(as_float(reference, 'compare_enhancers', FeatureError),
                                   dtype=np.float32).squeeze())
    deg = np.atleast_1d(np.asarray(as_float(degraded, 'compare_enhancers', FeatureError),
                                   dtype=np.float32).squeeze())
    if min(len(ref), len(deg)) == 0:
        return (None, None, None, None)
    has_pesq = has_stoi = False
    if metrics:
        from kudio.core.evaluator import check_metrics_install
        has_pesq, has_stoi, _ = check_metrics_install()
        has_pesq = has_pesq and int(sr) in (8000, 16000)
    whole = _sides(ref, deg, names=('the reference', 'the clip'),
                   caller='compare_enhancers')
    ref, deg = _cut(*whole, names=('the reference', 'the clip'),
                    caller='compare_enhancers', whole_for='PESQ' if has_pesq else None)

    try:
        # the pair has been called faint above if it is; not again by snr
        # and si_sdr
        with checked():
            snr = float(_snr(ref, deg))
            si_sdr = float(_si_sdr(ref, deg))
    except MemoryError:
        raise
    except Exception:                                       # noqa: BLE001
        snr = si_sdr = None
    pesq = stoi = None
    if metrics:
        # PESQ and STOI only: eval_metrics would run a full BSS-eval SDR on
        # every run as well, for a number nothing here reports. Each in its own
        # try, so a PESQ that finds no utterance does not take STOI with it.
        from kudio.core.evaluator import _compute
        if has_pesq:
            try:
                with checked():
                    pesq = _compute('pesq', ref, deg, int(sr), pesq_mode,
                                    pesq_scale, whole)
            except MemoryError:
                raise
            except Exception as e:                          # noqa: BLE001
                log.debug("PESQ could not be computed: %s", e)
        if has_stoi:
            try:
                stoi = _compute('stoi', ref, deg, int(sr))
            except MemoryError:
                raise
            except Exception as e:                          # noqa: BLE001
                log.debug("STOI could not be computed: %s", e)
    return (snr, si_sdr, pesq, stoi)
