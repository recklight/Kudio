# -*- coding: utf-8 -*-
"""Waveform / spectrogram data augmentation.

Every function is pure (returns a new array) and, where randomness is involved,
accepts a ``seed`` for reproducibility.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import numpy as np

from kudio._numbers import generator, real, whole
from kudio._samples import channels_last, finite, real_samples, times, to_float
from kudio.core._policy import called_as, sample_rate, warn
from kudio.effects import _vocoder
from kudio.exceptions import FeatureError

__all__ = [
    'time_stretch', 'pitch_shift', 'gain', 'random_gain',
    'normalize', 'normalize_db',
    'add_noise_snr', 'reverb', 'spec_augment',
]


def _each_channel(y: np.ndarray, fn: Callable[[np.ndarray], np.ndarray],
                  name: str) -> np.ndarray:
    """*fn* on a mono clip, or on every channel of a ``(frames, channels)`` one."""
    y = np.asarray(y)
    if y.ndim == 1:
        return fn(y)
    if y.ndim != 2 or not y.shape[1]:
        raise FeatureError(f"{name}(): takes (frames,) or (frames, channels), got shape "
                           f"{y.shape}")
    return np.stack([fn(y[:, c]) for c in range(y.shape[1])], axis=1)


def _read(y, name: str):
    """*y* in kudio's layout and as float, and what puts a result back."""
    return to_float(channels_last(y, name, FeatureError), name, FeatureError)


def _vocoded(y, name: str, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """*fn* on every channel of *y* that has samples in it, read and put back as
    :func:`_read` does: finite ones, and enough for a frame of the phase vocoder or
    a warning."""
    x, back = _read(y, name)
    x = finite(np.asarray(x), name, FeatureError)
    if x.ndim in (1, 2) and x.size and len(x) < _vocoder.SIZE:
        warn(f"{name}(): the clip has {len(x)} sample(s), fewer than one frame of "
             f"{_vocoder.SIZE}; what it works on is mostly the zeros around it")
    out = _each_channel(x, lambda c: fn(c) if len(c) else c, name)
    if not np.isfinite(out).all():
        raise FeatureError(f"{name}(): the samples go as high as {np.max(np.abs(x)):.3g}, and "
                           f"what comes of them goes past what {out.dtype} holds")
    return back(out)


def time_stretch(y: np.ndarray, rate: float) -> np.ndarray:
    """Speed up (``rate>1``) or slow down (``rate<1``) without changing pitch.

    A phase vocoder, in frames of 2048 samples. *n* samples come back as
    ``round(n / rate)``, the nearest whole number. Tones keep their frequency;
    a click is smeared over a frame, and noise comes back about 3 dB down.

    A ``(frames, channels)`` array is stretched channel by channel, and
    integer audio comes back in its own type, as :func:`gain` does it.

    :param y: mono, or ``(frames, channels)``.
    :returns: the stretched audio, ``len(y) / rate`` frames long.
    :raises FeatureError: for a *rate* that is not a finite number above 0, and
        for samples that are not finite.

    >>> sr = 16000
    >>> y = 0.5 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    >>> len(kudio.time_stretch(y, rate=1.25)), len(kudio.time_stretch(y, rate=0.8))
    (12800, 20000)
    """
    number = real(rate)
    if number is None or number <= 0:
        raise FeatureError(f"time_stretch(): rate has to be a finite number above 0, got {rate!r}")

    def stretch(c):
        if number == 1:
            return c
        length = len(c) / number
        if not math.isfinite(length):
            raise FeatureError(f"time_stretch(): {len(c)} sample(s) at a rate of {number:g} are "
                               f"more than there can be")
        return _vocoder.stretch(c, number, round(length))

    return _vocoded(y, 'time_stretch', stretch)


def pitch_shift(y: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    """Shift pitch by *n_steps* semitones without changing duration: the clip
    stretched as :func:`time_stretch` does it, and resampled to its length.

    A ``(frames, channels)`` array is shifted channel by channel, and integer
    audio comes back in its own type, as :func:`gain` does it.

    :param n_steps: up, or down below 0, and not necessarily whole: 0.5 is a
        quarter tone. As far as 120, ten octaves.
    :raises FeatureError: for *n_steps* that are not a number from -120 to 120, and
        for samples that are not finite.
    :raises ValueError: for an *sr* that is not a positive number.
    :param y: mono, or ``(frames, channels)``.
    :returns: the shifted audio, as long as *y*.

    >>> sr = 16000
    >>> y = 0.5 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    >>> up = kudio.pitch_shift(y, sr, n_steps=12)          # an octave up
    >>> len(up), int(np.argmax(np.abs(np.fft.rfft(up))))     # 440 Hz bin
    (16000, 440)
    """
    from kudio.core.io import _at_rate

    sr = sample_rate(sr, 'pitch_shift')
    steps = real(n_steps)
    if steps is None or abs(steps) > 120:
        raise FeatureError(f"pitch_shift(): n_steps has to be a number of semitones from -120 to "
                           f"120, got {n_steps!r}")
    rate = 2.0 ** (-steps / 12)

    def shift(c):
        if not steps:
            return c
        # up to a whole number, for the resampler to have the whole clip's worth
        stretched = _vocoder.stretch(c, rate, math.ceil(len(c) / rate))
        return _at_rate(stretched, sr / rate, sr, 'soxr_hq')[:len(c)]

    return _vocoded(y, 'pitch_shift', shift)


def gain(y: np.ndarray, db: float) -> np.ndarray:
    """Apply a fixed gain in decibels.

    Integer audio stays in its type, rounded and clipped at full scale rather
    than wrapped round, which would turn an int16 20000 at +6 dB into -25631.

    :param y: mono, or ``(frames, channels)``.
    :param db: the change in dB; above 0 is louder.
    :returns: *y* times ``10 ** (db / 20)``.

    >>> kudio.gain(np.array([0.1, -0.2]), db=6.0).round(3)
    array([ 0.2  , -0.399])
    """
    factor = _factor(db)
    if factor is None:
        raise FeatureError(f"gain(): db has to be a finite number of decibels, got {db!r}")
    x, back = _read(y, 'gain')
    return back(times(x, factor, 'gain', FeatureError))


def _factor(db, per: float = 20.0) -> Optional[float]:
    """What *db* decibels multiply an amplitude by, or at 10 *per* decade a power;
    None for what is not a finite number of them, or makes a factor past float64."""
    if real(db) is None:
        return None
    try:
        with np.errstate(over='ignore', under='ignore'):
            factor = 10.0 ** (db / per)
    except OverflowError:
        return None
    return factor if np.isfinite(factor) else None


def normalize(y: np.ndarray, peak: float = 0.99) -> np.ndarray:
    """Scale so the loudest sample sits at *peak*.

    Silence is returned unchanged rather than divided by zero — the guard
    everyone writes inline and someone eventually forgets. For integer audio
    *peak* is a fraction of the type's full scale, as it is for float, and the
    result keeps the input's type.

    :param y: mono, or ``(frames, channels)``.
    :returns: *y* scaled so that its peak is *peak*; a silent clip as it is.
    :raises FeatureError: for a clip with NaN or inf in it. One of them would be
        the peak, and the rest of the clip NaN or 0.

    >>> kudio.normalize(np.array([0.1, -0.25, 0.2]), peak=0.5)
    array([ 0.2, -0.5,  0.4])
    """
    if real(peak) is None or peak <= 0:
        raise ValueError(f"normalize(): peak must be > 0, a finite number, got {peak!r}")
    return _normalized(y, peak, 'normalize')


def _normalized(y: np.ndarray, peak: float, where: str) -> np.ndarray:
    """:func:`normalize`, its refusals in the name of *where*, the function called."""
    y = channels_last(y, where, FeatureError)
    x, back = _read(y, where)
    finite(np.asarray(x), where, FeatureError)
    current = float(np.max(np.abs(x))) if x.size else 0.0
    if current == 0.0:
        return y.copy()
    return back(times(x, peak / current, where, FeatureError))


def normalize_db(y: np.ndarray, dbfs: float = -1.0) -> np.ndarray:
    """Scale so the peak sits at *dbfs* decibels below full scale.

    ``normalize_db(y, -1.0)`` is ``normalize(y, 10 ** (-1 / 20))``; use
    whichever unit the rest of the pipeline speaks.

    :param y: mono, or ``(frames, channels)``.
    :returns: *y* scaled so that its peak is at *dbfs*.
    :raises FeatureError: for a *dbfs* above 0, and a clip with NaN or inf in
        it.

    >>> round(float(np.max(np.abs(kudio.normalize_db(np.array([0.1, -0.25]), -6.0)))), 3)
    0.501
    """
    factor = _factor(dbfs)
    if factor is None or dbfs > 0:
        raise ValueError(f"normalize_db(): dbfs must be <= 0 (full scale), a finite number, "
                         f"got {dbfs!r}")
    if factor == 0.0:
        raise ValueError(f"normalize_db(): dbfs={dbfs:g} is a peak of 0, under the "
                         f"smallest number float64 holds")
    return _normalized(y, factor, 'normalize_db')


def random_gain(y: np.ndarray, db_range: Tuple[float, float] = (-6.0, 6.0),
                seed: Optional[int] = None) -> np.ndarray:
    """Apply a random gain sampled uniformly from *db_range* dB, lowest first.

    :param y: mono, or ``(frames, channels)``.
    :param seed: seeds the draw; None, the default, draws afresh each call.
    :returns: *y* times one gain drawn evenly from *db_range* in dB.
    :raises FeatureError: for a range that is not two finite numbers, lowest
        first, and as :func:`gain` does.

    >>> a = kudio.random_gain(np.ones(4), seed=3)
    >>> bool(np.array_equal(a, kudio.random_gain(np.ones(4), seed=3)))
    True
    """
    rng = generator(seed, 'random_gain', FeatureError)
    try:
        low, high = (real(v) for v in db_range)
    except (TypeError, ValueError):
        low = high = None
    if low is None or high is None or low > high:
        raise FeatureError(f"random_gain(): db_range is two finite numbers of dB, lowest first, "
                           f"got {db_range!r}")
    with called_as('random_gain', 'gain'):
        return gain(y, rng.uniform(low, high))


#: Samples over which a noise shorter than the clip runs into its own start
#: where it loops: 10 ms at 16 kHz.
_LOOP_FADE = 160


def _looped(noise: np.ndarray, n: int, start: int, fade: int) -> np.ndarray:
    """*noise* looped to *n* samples from sample *start* of the loop, in float64,
    its mean taken out.

    The loop is ``len(noise) - fade`` samples long: its first *fade* samples
    are the noise's own first ones fading in, sin-shaped, over its last ones
    fading out, cos-shaped, so each seam is an equal-power crossfade and the
    level of a noise uncorrelated with itself holds across it. What is the
    same at both ends adds instead, so the mean goes first, as the mixing
    takes it out anyway: left in, it swelled by 3 dB over every seam and gave
    a constant noise the variation it does not have. A tone in the noise can
    still swell or dip over a seam. *fade* is cut to half the noise when the
    noise is shorter than two of it.
    """
    noise = np.asarray(noise, dtype=np.float64)
    # a constant is left nothing, rather than the rounding of its own mean
    noise = noise - noise.mean() if np.ptp(noise) > 0 else np.zeros_like(noise)
    fade = min(int(fade), len(noise) // 2)
    period = len(noise) - fade
    loop = noise[:period].copy()
    if fade:
        rise = np.sin(0.5 * np.pi * (np.arange(fade) + 0.5) / fade)
        loop[:fade] = noise[:fade] * rise + noise[period:] * np.sqrt(1.0 - rise ** 2)
    return np.tile(loop, (start + n) // period + 1)[start:start + n]


def _loop_starts(noise_length: int, fade: int) -> int:
    """How many starts a loop of a noise *noise_length* samples long has:
    one per sample of the loop, ``noise_length - fade`` with *fade* cut as
    :func:`_looped` cuts it."""
    return noise_length - min(int(fade), noise_length // 2)


def _within_reach(noise: np.ndarray, n: int) -> np.ndarray:
    """*noise*, brought down by its peak where the squares of *n* of its
    samples, or their sum, would not fit its type. Its level is set afresh
    anyway, so its scale is no part of the mix: a float32 noise peaking at
    3e38 was refused, its mean taken with an overflow and its peak given as
    nan."""
    if noise.dtype.kind != 'f' or not noise.size:
        return noise
    summed = np.float64 if noise.dtype == np.float64 else np.float32
    reach = min(math.sqrt(float(np.finfo(noise.dtype).max)),
                math.sqrt(float(np.finfo(summed).max) / max(n, 1)))
    peak = float(np.max(np.abs(noise)))
    if peak < reach:
        return noise
    return (noise / peak).astype(noise.dtype)


def add_noise_snr(y: np.ndarray, noise: np.ndarray, snr_db: float,
                  seed: Optional[int] = None) -> np.ndarray:
    """Mix *noise* into *y* at the target signal-to-noise ratio (dB).

    A *noise* longer than *y* is cropped at a random offset. A shorter one is
    looped from a random sample, each seam an equal-power crossfade over
    160 samples (10 ms at 16 kHz; half the noise, if it is
    shorter than 320): its start fades in on a quarter sine as its end fades
    out on the cosine, so the loop has no click in it. *seed* draws the offset
    either way, and the SNR is set on the noise as it comes out of the loop.
    Both are mono.

    :raises FeatureError: for noise with no variation in the stretch used --
        silence or a constant. Its mean is removed first, so nothing would be
        left to scale, and the result would be *y* back with no noise in it at
        any SNR. Synthesizer refuses the same file for the same reason. And for
        NaN or inf in either clip, or an *snr_db* that is not a finite number.

    A *y* of digital silence has no level to set an SNR against: the noise is
    scaled to nothing, the silence comes back, and a warning says so.

    :param seed: seeds where a longer noise is cropped and where a shorter
        one starts its loop; None, the default, draws afresh each call.
    :returns: *y* plus the noise scaled to *snr_db*, in *y*'s own type:
        float16, float32 or float64 as it came, and integer samples rounded
        and clipped back into theirs.

    >>> sr = 16000
    >>> y = 0.5 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    >>> noise = np.random.default_rng(0).standard_normal(3 * sr)
    >>> mix = kudio.add_noise_snr(y, noise, snr_db=5, seed=0)
    >>> round(kudio.snr(y, mix), 2)
    5.0
    """
    ratio = _factor(snr_db, per=10)
    if not ratio:
        raise FeatureError(f"add_noise_snr(): snr_db has to be a finite number of decibels, got "
                           f"{snr_db!r}")
    # the noise as the numbers it is: its mean goes and its level is set, so
    # its scale never comes into it
    y = channels_last(real_samples(y, 'add_noise_snr', FeatureError),
                      'add_noise_snr', FeatureError)
    noise = channels_last(real_samples(noise, 'add_noise_snr', FeatureError),
                          'add_noise_snr', FeatureError)
    y, noise = (a[:, 0] if a.ndim == 2 and a.shape[1] == 1 else a for a in (y, noise))
    if y.ndim != 1 or noise.ndim != 1:
        raise FeatureError(f"add_noise_snr(): mixes mono signals, got shapes "
                           f"{y.shape} and {noise.shape}")
    if not noise.size:
        raise FeatureError("add_noise_snr(): noise is empty")
    finite(y, 'add_noise_snr', FeatureError)
    finite(noise, 'add_noise_snr', FeatureError)
    if not y.size:
        return y.copy()
    rng = generator(seed, 'add_noise_snr', FeatureError)
    # before the loop: its seams add up two samples' worth
    noise = _within_reach(noise, len(y))
    if len(noise) < len(y):
        noise = _looped(noise, len(y), int(rng.integers(0, _loop_starts(len(noise), _LOOP_FADE))),
                        _LOOP_FADE)
    elif len(noise) > len(y):
        off = rng.integers(0, len(noise) - len(y) + 1)
        noise = noise[off:off + len(y)]
    # integers in float before any arithmetic: int16 squared wraps round in
    # int16, and a quarter-scale int16 tone mixed at 10 dB came out at 55.9
    if np.issubdtype(noise.dtype, np.integer):
        noise = noise.astype(np.float64)
    if not np.ptp(noise) > 0:
        raise FeatureError("add_noise_snr(): the noise has no variation (silence or a constant), "
                           "so there is nothing to mix in at any SNR")
    x, back = to_float(y, 'add_noise_snr', FeatureError)
    noise = noise - np.mean(noise)
    with np.errstate(over='ignore'):                # said below, in kudio's words
        sig_pwr = np.mean(x ** 2)
        noise_pwr = np.mean(noise ** 2) + 1e-12
    if not np.isfinite(sig_pwr):
        raise FeatureError(f"add_noise_snr(): the clip's samples go as high as "
                           f"{float(np.max(np.abs(x))):g}, and its power is past what {x.dtype} "
                           f"holds; audio runs from -1 to 1")
    if sig_pwr == 0.0:
        warn("add_noise_snr(): the clip is digital silence, so there is no level to set "
             "an SNR against, and it comes back silent with no noise in it")
    scale = np.sqrt(sig_pwr / (noise_pwr * ratio))
    return back(x + scale * noise)


def reverb(y: np.ndarray, sr: int, decay: float = 0.3,
           delay_ms: float = 50.0) -> np.ndarray:
    """Cheap synthetic reverb via an exponentially-decaying comb filter: an
    echo every *delay_ms*, each *decay* times the one before. For a room that
    behaves like a room, use :func:`kudio.rir` with :func:`kudio.apply_rir`.

    A ``(frames, channels)`` array gets the same echoes on every channel.

    :param y: mono, or ``(frames, channels)``.
    :param sr: its rate, in Hz.
    :returns: the echoed audio, as long as *y* and with its peak.
    :raises FeatureError: for a *decay* that is not a finite number, a *delay_ms*
        that is not one above 0, and a clip with NaN or inf in it.

    >>> sr = 16000
    >>> y = 0.5 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    >>> wet = kudio.reverb(y, sr)
    >>> len(wet) == len(y), bool(np.isclose(np.max(np.abs(wet)), np.max(np.abs(y))))
    (True, True)
    """
    from scipy.signal import fftconvolve

    sr = sample_rate(sr, 'reverb', FeatureError)
    if real(decay) is None:
        raise FeatureError(f"reverb(): decay has to be a finite number, got {decay!r}")
    if real(delay_ms) is None or delay_ms <= 0:
        raise FeatureError(f"reverb(): delay_ms has to be a finite number of milliseconds above 0, "
                           f"got {delay_ms!r}")
    # integer audio in float first: abs(-32768) stays -32768 in int16, so a
    # sample pinned there would be missed as the peak (20000, not 32768)
    x, back = _read(y, 'reverb')
    finite(np.asarray(x), 'reverb', FeatureError)
    if not x.size:
        return back(x)
    # an echo past the end of the clip is not heard
    longest = max(x.size, 1 << 20)
    delay = max(1, int(min(sr * delay_ms / 1000.0, longest)))
    ir_len = min(delay * 8, longest)
    impulse = np.zeros(ir_len, dtype=np.float32)
    t = 0
    amp = 1.0
    while t < ir_len:
        impulse[t] += amp
        amp *= decay
        t += delay
    wet = _each_channel(x, lambda c: fftconvolve(c, impulse)[:len(c)], 'reverb')
    peak = np.max(np.abs(wet)) + 1e-12
    return back(wet / peak * np.max(np.abs(x)))


def _mean(cells: np.ndarray) -> float:
    """The mean of *cells*, summed in float64, and taken of the cells over
    their peak where even float64's sum would not hold them; 0 for none."""
    if not cells.size:
        return 0.0
    with np.errstate(over='ignore'):
        mean = float(np.mean(cells, dtype=np.float64))
    if math.isfinite(mean) or not np.isfinite(cells).all():
        return mean
    peak = float(np.max(np.abs(cells)))
    return float(np.mean(cells / peak, dtype=np.float64)) * peak


def spec_augment(spec: np.ndarray, n_freq_masks: int = 1, n_time_masks: int = 1,
                 freq_mask_width: int = 8, time_mask_width: int = 16,
                 mask_value: Optional[float] = None,
                 seed: Optional[int] = None) -> np.ndarray:
    """SpecAugment: mask random frequency bands and time spans of a spectrogram.

    *spec* is ``(frames, bins)``, the layout every spectrogram in kudio comes
    in (or squeezable to it). Returns a masked copy.

    :param mask_value: what a masked cell becomes. ``None`` (the default) uses
        the spectrogram's mean, which is SpecAugment's choice (D. S. Park et
        al., "SpecAugment: a simple data augmentation method for automatic
        speech recognition", Proc. Interspeech 2019, pp. 2613-2617, Sec. 2,
        doi:10.21437/Interspeech.2019-2680): 0 is the mean of a standardised
        spectrogram, but on kudio's log10 power it is a power of 1, louder
        than most of the cells it would hide.
    :param n_freq_masks: bands of bins to mask, 1 by default.
    :param n_time_masks: runs of frames to mask, 1 by default.
    :param freq_mask_width: the widest band, 8 bins by default; each width is
        drawn from 0 up.
    :param time_mask_width: the longest run, 16 frames by default.
    :param seed: seeds the masks; None, the default, draws afresh each call.
    :returns: a masked copy of *spec*.
    :raises FeatureError: for a spectrogram that is not 2-D once squeezed.

    >>> spec = np.random.default_rng(0).standard_normal((100, 64))
    >>> masked = kudio.spec_augment(spec, seed=0)
    >>> masked.shape, int((masked != spec).sum()) > 0
    ((100, 64), True)
    """
    rng = generator(seed, 'spec_augment', FeatureError)
    out = np.array(spec, copy=True)
    if out.dtype.kind not in 'biuf':
        raise FeatureError(f"spec_augment(): takes real numbers, got {out.dtype}")
    work = out if out.ndim == 2 else out.squeeze()
    if work.ndim != 2:
        raise FeatureError(f"spec_augment(): spec must be 2-D after squeeze, got shape "
                           f"{np.shape(spec)}")
    n_time, n_freq = work.shape
    # an empty spectrogram comes back as it is, with no mean of nothing to fill.
    # The mean is summed in float64: float32 cells near 3e38 summed past what
    # float32 holds and masked with inf, though the mean itself fits
    fill = _mean(work) if mask_value is None else mask_value

    settings = dict(n_freq_masks=n_freq_masks, n_time_masks=n_time_masks,
                    freq_mask_width=freq_mask_width, time_mask_width=time_mask_width)
    for name, value in settings.items():
        settings[name] = whole(value)
        if settings[name] is None or settings[name] < 0:
            raise FeatureError(f"spec_augment(): {name} is a whole number, 0 or more, got "
                               f"{value!r}")
    n_freq_masks, n_time_masks, freq_mask_width, time_mask_width = settings.values()
    for _ in range(n_freq_masks):
        w = int(rng.integers(0, min(freq_mask_width, n_freq) + 1))
        if w:
            f0 = int(rng.integers(0, n_freq - w + 1))
            work[:, f0:f0 + w] = fill
    for _ in range(n_time_masks):
        w = int(rng.integers(0, min(time_mask_width, n_time) + 1))
        if w:
            t0 = int(rng.integers(0, n_time - w + 1))
            work[t0:t0 + w, :] = fill
    return work.reshape(np.shape(spec))
