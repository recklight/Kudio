# -*- coding: utf-8 -*-
"""Enhancement for audio that has not finished arriving.

`spectral_enhance` needs the whole clip. That is fine for a file and useless
for a microphone: you cannot monitor a take through a denoiser that only runs
once the take is over.

Everything needed is recursive. The decision-directed a priori SNR
feeds the previous frame's estimate into this one, and MCRA updates its noise
estimate a frame at a time — both are *state plus an update*, and
:class:`StreamEnhancer` is the overlap-add machinery around them. It shares
those objects with the offline path rather than reimplementing the maths, so
each frame gets the same update. The frames are not the same ones: the
offline STFT centres frame *k* on sample ``k * hop``, padding the start, and
a stream cannot pad with audio it has not heard, so its frame *k* starts
there. On a clip that opens with a second of noise, the first second of the
stream differs from the offline output by 2 to 7 dB under it. ``'mcra'``
and ``'minimum'`` forget where they started and follow the offline output
to 30 dB and more within four seconds, ``'minimum'`` to the bit; ``'initial'``
averages its opening frames once and keeps that, so the stream stays about
27 dB from the offline output to the end, an SI-SDR 0.2 to 0.4 dB apart.

>>> enhancer = kudio.StreamEnhancer(sr=16000, method='logmmse')
>>> for block in microphone:                             # doctest: +SKIP
...     play(enhancer.process(block))
>>> tail = enhancer.flush()                              # doctest: +SKIP

**What it costs.** One analysis frame of latency —
:attr:`~StreamEnhancer.latency_seconds`, 32 ms at the default 512-point frame
and 16 kHz. And it is not free of the offline version's judgement: the noise
estimator has only heard what has arrived so far, so the first second is
always the worst second.

**What cannot stream.** `quantile` is a statistic over the whole file;
`spectral_gate`, `specsub` and `multiband` in kudio look at the spectrogram as
a block. :data:`STREAMABLE_METHODS` is the list that does, and asking for
anything else raises rather than quietly giving you something different from
what the same name does offline.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from kudio import _fast
from kudio._numbers import count
from kudio._samples import fits, one_channel
from kudio.core._framing import overlapped
from kudio.core._policy import called_as, sample_rate
from kudio.enhance.spectral import (
    METHODS,
    RECURSIVE_METHODS,
    DecisionDirected,
    _check_overlap,
    _gain_rule,
    _plain,
    _tracker_settings,
    make_gain_rule,
    make_noise_tracker,
)
from kudio.exceptions import FeatureError

__all__ = ['StreamEnhancer', 'STREAMABLE_METHODS']

log = logging.getLogger(__name__)

#: The methods whose gain depends only on this frame's (xi, gamma).
STREAMABLE_METHODS = RECURSIVE_METHODS

_EPS = 1e-12


class StreamEnhancer:
    """Denoise a stream block by block, with a one-frame delay.

    :param sr: sample rate.
    :param method: one of :data:`STREAMABLE_METHODS`.
    :param noise: ``'mcra'``, ``'initial'`` or ``'minimum'`` — see
        :func:`kudio.make_noise_tracker`. ``'quantile'`` cannot stream.
    :param n_fft: analysis frame; also the latency.
    :param hop_length: ``n_fft // 4`` when omitted, and when 0. One too long for
        the window is refused, as :func:`kudio.spectral_enhance` refuses it.
    :param window: any window name :func:`scipy.signal.get_window` accepts,
        ``'hann'`` by default.
    :param noise_kwargs: settings for the noise tracker, as
        :func:`kudio.make_noise_tracker` takes them.
    :param params: method parameters, defaulted from ``METHODS[method]``.
    :raises FeatureError: for a *method* that does not stream, a parameter
        the method does not take or one out of its range, a *noise* tracker
        that cannot stream, a window it does not know, and an *n_fft* or
        *hop_length* that is not a whole number of samples of 1 or more.

    The first ``n_fft - hop_length`` samples, 384 at the defaults, 24 ms at
    16 kHz, come back faded in. Only some of the frames over them have
    arrived, and dividing by that share of the window energy would scale
    them up instead, an output peak of 6.5 from an input of 0.37. The rest,
    the end included, comes back whole where the gain is 1.

    >>> rng = np.random.default_rng(0)
    >>> t = np.arange(16000) / 16000
    >>> noisy = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(16000)
    >>> enh = kudio.StreamEnhancer(16000)
    >>> enh.process(noisy[:300]).shape          # less than a frame: nothing yet
    (0,)
    >>> parts = [enh.process(b) for b in np.array_split(noisy[300:], 40)]
    >>> out = np.concatenate(parts + [enh.flush()])
    >>> out.shape, enh.frames_seen
    ((16000,), 125)
    """

    def __init__(self, sr: int, method: str = 'logmmse', *,
                 noise: str = 'mcra', n_fft: int = 512,
                 hop_length: Optional[int] = None,
                 window: str = 'hann',
                 noise_kwargs: Optional[dict] = None,
                 **params):
        sr = sample_rate(sr, 'StreamEnhancer', FeatureError)
        if method not in STREAMABLE_METHODS:
            offline = "" if method not in METHODS else \
                f" It works offline: kudio.spectral_enhance(y, sr, {method!r})."
            raise FeatureError(
                f"StreamEnhancer(): {method!r} does not run on a stream: it runs the "
                f"decision-directed rules, {', '.join(STREAMABLE_METHODS)}, "
                f"whose state carries from one frame to the next.{offline}")

        settings = METHODS[method].defaults()
        unknown = set(params) - set(settings)
        if unknown:
            raise FeatureError(
                f"StreamEnhancer(): {method!r} does not take {', '.join(sorted(unknown))}. "
                f"It takes: {', '.join(sorted(settings))}")
        settings.update(params)
        from kudio.enhance.spectral import _check_noise, _check_ranges, _settings
        _check_ranges(method, settings, 'StreamEnhancer')
        noise_kwargs = _settings(noise_kwargs, 'noise_kwargs', 'StreamEnhancer')
        _check_noise(noise, noise_kwargs, 'StreamEnhancer', 'noise_kwargs')

        self.sr = sr
        self.method = method
        self.noise = noise
        self.n_fft = count(n_fft, 'n_fft', 'StreamEnhancer', FeatureError, ' of samples')
        self.hop_length = max(1, self.n_fft // 4) if not hop_length else \
            count(hop_length, 'hop_length', 'StreamEnhancer', FeatureError, ' of samples')
        self.settings = settings
        self._noise_kwargs = noise_kwargs
        self._g_min = 10.0 ** (settings.get('gain_floor_db', -25.0) / 20.0)

        self._window = _get_window(window, self.n_fft, 'StreamEnhancer')
        _check_overlap(overlapped(self._window ** 2, self.hop_length), self.n_fft,
                       self.hop_length, 'StreamEnhancer')
        # Analysis and synthesis both apply the window (WOLA), so a sample is
        # divided by the w^2 of every frame over it. That sum is a constant
        # only for some windows and hops -- Hann at half its length swings
        # between 0.5 and 1 -- so it is kept for each position within a hop,
        # not as one number: one number left a ripple at the hop rate, down
        # to 0.667 of the input with Hann at 50% overlap and a gain of 1.
        self._steady = _steady_sum(self._window ** 2, self.hop_length)
        self.reset()

    def __setstate__(self, state: dict) -> None:
        """A stream read back from a pickle, or copied.

        The pickle holds what the kudio that wrote it had: the stream's own
        attributes, and with them its noise tracker and its DecisionDirected
        with the gain function that one calls, which pickle keeps by name.
        Whatever 5.x has added to the stream since gets its value here, worked
        out from the stream's own settings, so a stream pickled by an earlier
        5.x loads and goes on; tests/test_stream_pickles.py holds streams that
        5.0.0 and 5.0.1 pickled. An attribute added later needs its value here
        too: a stream pickled before it would load without it and fail the
        first time the attribute is used. One added to the trackers or to
        DecisionDirected does the same, with no __setstate__ of theirs to
        catch it, and a gain function renamed or moved keeps such a stream
        from loading at all.
        """
        state = dict(state)
        if '_steady' not in state:
            # from 5.0.1; 5.0.0 divided by the overlap or by one number for
            # the whole hop, _wola_norm, whichever was larger
            state.pop('_wola_norm', None)
            state['_steady'] = _steady_sum(state['_window'] ** 2, state['hop_length'])
        # kudio-fast's stream core, from 5.2. Without one the stream goes on
        # in Python from the sums it brought along, until its own reset()
        state.setdefault('_core', None)
        self.__dict__.update(state)

    def _normalise(self, values: np.ndarray, norm: np.ndarray) -> np.ndarray:
        """Undo the windowing, **never amplifying**.

        At the very first and very last samples only one frame has been seen,
        so the accumulated window energy is a fraction of the steady-state
        value. Dividing by it scales those samples up by whatever that fraction
        happens to be — measured at the end of a take: an output peak of 6.5
        from an input peak of 0.37, which clips the moment it is written.

        Clamping the divisor at the steady state turns that into a short fade
        instead. The edges genuinely carry less information than the middle;
        attenuating them says so, amplifying them lies about it. *values*
        start at a frame boundary, so the steady state of each is that of
        its place within the hop.
        """
        steady = np.resize(self._steady, len(values))
        return values / np.maximum(norm, steady)

    # ------------------------------------------------------------- properties

    @property
    def latency_seconds(self) -> float:
        """How far behind the output runs: one analysis frame, in seconds."""
        return self.n_fft / self.sr

    @property
    def frames_seen(self) -> int:
        """Frames analysed since the last :meth:`reset`."""
        return self._frames

    @property
    def backend(self) -> str:
        """``'kudio-fast'`` or ``'python'``: which runs this stream's frames.

        Settled when the stream is made and on :meth:`reset`, by
        :func:`~kudio.use_fast` or ``KUDIO_FAST`` as they were then. A copy, or
        a stream read back from a pickle, keeps the backend of the stream it
        came from until its own :meth:`reset`, whatever the mode, so code that
        has to know asks here rather than of :func:`~kudio.fast_info`.
        """
        return 'python' if self._core is None else 'kudio-fast'

    # ---------------------------------------------------------------- process

    def reset(self) -> None:
        """Forget every buffer and estimate, keeping the configuration.

        Call it between two recordings, so the noise estimate of one does not
        start the other.
        """
        # first: if _compiled() raises below, a MemoryError importing
        # kudio-fast or a core refusing the settings, the stream is left reset
        # and running in Python, not half reset with the old core
        self._core = None
        with called_as('StreamEnhancer', 'make_noise_tracker', 'estimate_noise_psd'):
            self._tracker = make_noise_tracker(self.noise, **self._noise_kwargs)
        self._state = DecisionDirected(
            make_gain_rule(self.method, self.settings),
            self.settings.get('alpha', 0.98))
        self._input = np.zeros(0, dtype=np.float64)
        #: one frame wide; index 0 is always the next sample to hand out, and
        #: the buffer slides by one hop per frame. Every frame therefore lands
        #: at offset 0 *of the slid buffer*, which is what makes successive
        #: frames overlap correctly instead of stacking on top of each other.
        self._acc = np.zeros(self.n_fft, dtype=np.float64)
        self._norm = np.zeros(self.n_fft, dtype=np.float64)
        self._pending: list = []
        self._frames = 0
        self._samples_in = 0
        self._samples_out = 0
        self._core = self._compiled()
        if self._core is not None:
            # the core does its own overlap-add, so these two go. A kudio with
            # no hand-over, 5.0.1, that loads a pickle of this stream then stops
            # with a TypeError at its next frame or flush(), where it would
            # have gone on, wrong, from sums that never moved
            self._acc = self._norm = None

    def _compiled(self):
        """kudio-fast's run of these frames, or None where it is switched off,
        not installed or would not do them as :meth:`_consume_frame` does;
        under require, the error that says why it cannot."""
        fast = _fast.kernels()
        if fast is None:
            return None
        tracker = _tracker_settings('StreamEnhancer', self._tracker)
        rule = _gain_rule('StreamEnhancer', self._state.gain_fn)
        # read from the setting: DecisionDirected keeps a float whatever it was given
        given = self.settings.get('alpha', 0.98)
        if tracker is None or rule is None or not _plain('StreamEnhancer', given, self._g_min):
            return None
        name, q, g_min = rule
        return fast.StreamCore(self._window, self.hop_length, self._steady, *tracker,
                               name, self._state.alpha, self._g_min, q=q, g_min=g_min)

    def process(self, block: np.ndarray) -> np.ndarray:
        """Feed a block in; get the enhanced audio that is finished back.

        The returned block is **not** the same length as the input — nothing
        comes out until a whole frame has arrived, and then it emerges in
        hop-sized pieces. Concatenate what comes back and call :meth:`flush`
        at the end; sample *i* of that concatenation lines up with sample *i*
        of the input.

        :param block: mono samples, any length, at the rate given.
        :returns: float32, the samples that are finished; empty until a whole
            frame has arrived.
        :raises FeatureError: for a block that is not mono, or holds NaN or inf.
            The stream is as it was before it.
        """
        block = np.asarray(one_channel(block, 'StreamEnhancer.process', FeatureError),
                           dtype=np.float64)
        if block.ndim != 1:
            # flattened, a stereo block is one interleaved signal twice as long
            raise FeatureError(f"StreamEnhancer.process(): takes mono blocks, got shape "
                               f"{block.shape}")
        bad = int(np.count_nonzero(~np.isfinite(block)))
        if bad:
            # in the noise estimate it would be NaN for good
            raise FeatureError(f"StreamEnhancer.process(): got {bad} sample(s) that are not finite "
                               f"(NaN or inf); repair the block first, or feed zeros in its place")
        fits(block, 'StreamEnhancer.process', FeatureError, works='float32', role='gives back')
        self._input = np.concatenate([self._input, block])
        self._samples_in += len(block)

        if self._core is not None:
            done = self._core.consume(self._input)
            frames = len(done) // self.hop_length
            if frames:
                self._pending.append(done)
                self._frames += frames
                self._input = self._input[frames * self.hop_length:]
            return self._emit()
        while len(self._input) >= self.n_fft:
            self._consume_frame(self._input[:self.n_fft])
            self._input = self._input[self.hop_length:]
        return self._emit()

    def flush(self) -> np.ndarray:
        """Everything still in flight, once no more audio is coming.

        Pads the last partial frame with zeros so the tail is processed rather
        than dropped — a stream that quietly loses its final 30 ms is the kind
        of bug that only shows up on short takes — and stops where the input
        stopped, so the whole output is as long as the whole input.

        :returns: float32, the rest of the output.

        >>> rng = np.random.default_rng(0)
        >>> t = np.arange(16000) / 16000
        >>> noisy = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(16000)
        >>> enh = kudio.StreamEnhancer(16000)
        >>> out = np.concatenate([enh.process(noisy), enh.flush()])
        >>> len(out) == len(noisy)
        True
        """
        while len(self._input):
            padded = np.zeros(self.n_fft, dtype=np.float64)
            take = min(len(self._input), self.n_fft)
            padded[:take] = self._input[:take]
            self._consume_frame(padded)
            self._input = self._input[self.hop_length:] \
                if len(self._input) > self.hop_length else self._input[:0]

        # drain whatever the accumulator still holds, up to the last sample any
        # frame actually reached
        if self._core is not None:
            tail = self._core.drain()
            if len(tail):
                self._pending.append(tail)
        else:
            covered = int(np.count_nonzero(self._norm > 1e-8))
            if covered:
                tail = self._normalise(self._acc[:covered], self._norm[:covered])
                self._pending.append(tail.astype(np.float32))
            self._acc[:] = 0.0
            self._norm[:] = 0.0
        out = self._emit()
        # what lies past the last input sample came out of the zero padding;
        # left on, 16000 samples in would come back as 16383
        extra = self._samples_out - self._samples_in
        if extra > 0:
            out = out[:len(out) - extra]
            self._samples_out -= extra
        return out

    # ---------------------------------------------------------------- internal

    def _consume_frame(self, samples: np.ndarray) -> None:
        if self._core is not None:
            self._pending.append(self._core.consume(samples))
            self._frames += 1
            return
        windowed = samples * self._window
        spectrum = np.fft.rfft(windowed, n=self.n_fft)
        power = np.maximum(np.abs(spectrum) ** 2, _EPS)

        noise = np.maximum(self._tracker.update(power), _EPS)
        gain = np.clip(self._state.update(power, noise), self._g_min, 1.0)

        frame = np.fft.irfft(spectrum * gain, n=self.n_fft) * self._window
        self._acc += frame
        self._norm += self._window ** 2
        self._frames += 1

        # the leading hop can receive nothing further -- the next frame starts
        # one hop later -- so it is final, and the buffer slides past it
        hop = self.hop_length
        ready = self._normalise(self._acc[:hop], self._norm[:hop])
        self._pending.append(ready.astype(np.float32))
        self._acc = np.concatenate([self._acc[hop:], np.zeros(hop)])
        self._norm = np.concatenate([self._norm[hop:], np.zeros(hop)])

    def _emit(self) -> np.ndarray:
        if not self._pending:
            return np.zeros(0, dtype=np.float32)
        out = np.concatenate(self._pending)
        self._pending = []
        self._samples_out += len(out)
        return out


def _get_window(name: str, size: int, who: str) -> np.ndarray:
    """The window, or kudio's refusal in the name of *who* when there is no
    such: scipy's own ValueError named neither."""
    from kudio.core import _spectral
    return np.asarray(_spectral.window(name, size, who), dtype=np.float64)


def _steady_sum(window: np.ndarray, hop: int) -> np.ndarray:
    """What a windowed overlap-add sums to at each of the *hop* positions
    after a frame boundary, once every frame over them has arrived: the
    window at that position, one hop on, two hops on, ..."""
    return np.array([window[i::hop].sum() for i in range(hop)])
