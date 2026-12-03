# -*- coding: utf-8 -*-
"""STFT geometry as a value you can pass around and save.

A spectrogram and the waveform reconstructed from it must be computed with the
same ``n_fft`` / ``hop_length`` / ``win_length`` / ``window``. Passing those
four to two separate functions and keeping them in sync by hand is how a
producer and a consumer end up quietly disagreeing — the geometry belongs
*with* the data that was made from it.

>>> y = 0.1 * np.random.default_rng(0).standard_normal(16000).astype(np.float32)
>>> stft = kudio.STFT(sr=16000, n_fft=512, hop_length=256)
>>> spec = stft.forward(y)                 # (frames, bins)
>>> back = stft.inverse(y, spec)           # phase taken from y
>>> stft.to_dict()                         # store next to a model checkpoint
{'sr': 16000, 'n_fft': 512, 'hop_length': 256, 'win_length': 512, 'window': 'hamming'}

A thin wrapper: :func:`waveform_to_spectrogram` and
:func:`spectrogram_to_waveform` do the work.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from kudio._numbers import whole
from kudio.core import _spectral
from kudio.core._framing import overlapped
from kudio._samples import in_float32
from kudio.core._policy import sample_rate, warn
from kudio.exceptions import FeatureError

__all__ = ['STFT']


@dataclass(frozen=True)
class STFT:
    """Immutable STFT settings, with the two transforms attached.

    :param sr: sample rate the settings were chosen for. Carried so a stored
        geometry can be checked against the audio it is applied to; the
        transforms themselves do not resample.
    :param n_fft: FFT size in samples, 512 by default; there are
        ``n_fft // 2 + 1`` bins.
    :param hop_length: samples between frames, 256 by default.
    :param win_length: defaults to *n_fft*.
    :param window: Hamming by default; any window
        :func:`scipy.signal.get_window` takes.
    :raises ValueError: for an *sr* that is not a positive rate, for a size
        that is not a whole number of 1 or more, and, as a
        :class:`~kudio.FeatureError`, for a *window* there is not, here rather
        than at the first transform.

    >>> stft = kudio.STFT(sr=16000, n_fft=512, hop_length=256)
    >>> y = 0.1 * np.random.default_rng(0).standard_normal(16000).astype(np.float32)
    >>> stft.forward(y).shape
    (63, 257)
    >>> np.allclose(stft.inverse(y, stft.forward(y)), y, atol=1e-5)
    True
    """

    sr: int = 16000
    n_fft: int = 512
    hop_length: int = 256
    win_length: Optional[int] = None
    window: str = 'hamming'

    def __post_init__(self) -> None:
        object.__setattr__(self, 'sr', sample_rate(self.sr, 'STFT'))
        if self.win_length is None:
            object.__setattr__(self, 'win_length', self.n_fft)
        for name in ('n_fft', 'hop_length', 'win_length'):
            size = whole(getattr(self, name))
            if size is None or size < 1:
                raise ValueError(f"STFT(): {name} must be >= 1, a whole number of "
                                 f"samples, got {getattr(self, name)!r}")
            object.__setattr__(self, name, size)
        if self.win_length > self.n_fft:
            raise ValueError(f"STFT(): win_length ({self.win_length}) cannot exceed "
                             f"n_fft ({self.n_fft})")
        _spectral.window(self.window, self.win_length, 'STFT')

    # --------------------------------------------------------------- shape

    @property
    def n_bins(self) -> int:
        """Frequency bins produced by this geometry, ``n_fft // 2 + 1``.

        >>> kudio.STFT(n_fft=512).n_bins
        257
        """
        return self.n_fft // 2 + 1

    def n_frames(self, n_samples: int) -> int:
        """Frames a waveform of *n_samples* will produce (centred STFT).

        There are ``n_fft // 2`` zeros on each side of it, so an odd *n_fft* gives
        one frame fewer than ``n // hop + 1`` whenever *n* is a multiple of the
        hop.

        :param n_samples: the length of the waveform.
        :returns: the number of rows :meth:`forward` and :meth:`analyse` give.

        >>> kudio.STFT(n_fft=512, hop_length=256).n_frames(16000)
        63
        """
        padded = int(n_samples) + 2 * (self.n_fft // 2)
        return 1 + (padded - self.n_fft) // self.hop_length

    def frame_times(self, n_frames: int) -> np.ndarray:
        """Centre time, in seconds, of each frame.

        :param n_frames: how many frames.
        :returns: ``n_frames`` times, ``hop_length / sr`` apart from 0.

        >>> kudio.STFT(sr=16000, hop_length=256).frame_times(3)
        array([0.   , 0.016, 0.032])
        """
        return np.arange(n_frames) * self.hop_length / self.sr

    # ---------------------------------------------------------- transforms

    def forward(self, y: np.ndarray, *, norm: bool = False,
                sequence: bool = False, context: int = 0,
                desired_length: Optional[int] = None) -> np.ndarray:
        """Waveform -> log-power spectrogram ``(frames, bins)``, ``log10(|X|^2)``,
        as :func:`kudio.waveform_to_spectrogram` gives it with these settings.

        :param y: a mono waveform.
        :param norm: standardise each frequency bin over this clip. False by
            default.
        :param sequence: return ``(1, frames, bins)``, for a sequence model.
            False by default.
        :param context: stack this many frames of context on each side,
            zero-padded. 0 by default.
        :param desired_length: cut the waveform to this many samples first.
        :returns: ``(frames, bins)``, float32 of float32 or float16 samples and
            float64 of float64 or integer ones.
        :raises FeatureError: for anything but a mono waveform of finite
            samples, and for an empty one.

        >>> stft = kudio.STFT(sr=16000, n_fft=512, hop_length=256)
        >>> y = 0.1 * np.random.default_rng(0).standard_normal(16000).astype(np.float32)
        >>> stft.forward(y).shape, stft.forward(y, context=2).shape
        ((63, 257), (63, 1285))
        """
        from kudio.core.feature import _to_spectrogram
        return _to_spectrogram(y, sequence, context, norm, self.hop_length, self.n_fft,
                               self.win_length, self.window, desired_length,
                               'STFT.forward', context_name='context')

    def inverse(self, y_ref: np.ndarray, spec: np.ndarray, *,
                sequence: bool = False) -> np.ndarray:
        """Log-power spectrogram -> waveform, reusing the phase of *y_ref*.

        :param y_ref: the waveform the spectrogram came from, normally the
            noisy input a model cleaned; its phase is used.
        :param spec: ``(frames, bins)`` log10 power, one row per frame of
            *y_ref*, as :meth:`forward` gives it.
        :param sequence: *spec* is ``(1, frames, bins)``. False by default.
        :returns: exactly ``len(y_ref)`` samples, float64 when *spec* is
            float64 and float32 otherwise.
        :raises FeatureError: for a *spec* that is not one row per frame of
            *y_ref* (context stacked, windows padded, another geometry), and
            for a geometry whose windows leave gaps between them.

        >>> stft = kudio.STFT(sr=16000, n_fft=512, hop_length=256)
        >>> y = 0.1 * np.random.default_rng(0).standard_normal(16000).astype(np.float32)
        >>> out = stft.inverse(y, stft.forward(y))
        >>> out.shape, np.allclose(out, y, atol=1e-5)
        ((16000,), True)
        """
        from kudio.core.feature import _to_waveform
        return _to_waveform(y_ref, spec, sequence, self.hop_length, self.n_fft,
                            self.win_length, self.window, 'STFT.inverse')

    def analyse(self, y: np.ndarray) -> np.ndarray:
        """Waveform -> **complex** spectrogram ``(frames, bins)``.

        :meth:`forward` throws the phase away, which is right for a feature and
        wrong for anything that has to reconstruct the signal. Enhancement
        multiplies the complex spectrum by a real gain and inverts it, so it
        needs the phase kept — see :func:`kudio.spectral_enhance`.

        Done in float32 whatever *y* is, so the result is complex64, as
        librosa's of a float32 copy is, bit for bit.

        :param y: a mono waveform.
        :returns: complex64 ``(frames, bins)``.
        :raises FeatureError: for anything but a mono waveform of finite samples,
            and for samples so large that a frame's spectrum is past what
            complex64 holds: *n_fft* times them past 3.4e38, from about 6.6e35
            at 512.

        >>> stft = kudio.STFT(sr=16000, n_fft=512, hop_length=256)
        >>> y = 0.1 * np.random.default_rng(0).standard_normal(16000).astype(np.float32)
        >>> X = stft.analyse(y)
        >>> X.shape, X.dtype
        ((63, 257), dtype('complex64'))
        """
        return self._analyse(y, "STFT.analyse")

    def _analyse(self, y: np.ndarray, where: str) -> np.ndarray:
        """:meth:`analyse`, under the name of the function it is done for."""
        from kudio.core.feature import _clip
        y = in_float32(_clip(y, where), where, FeatureError)
        return _spectral.stft(y, self.n_fft, self.hop_length, self.win_length, self.window,
                              where).T                # (frames, bins), as kudio speaks

    def synthesise(self, spec: np.ndarray,
                   length: Optional[int] = None) -> np.ndarray:
        """Complex spectrogram -> waveform, the inverse of :meth:`analyse`.

        *length* trims (or pads) to an exact sample count. Pass the input
        length and the round trip is sample-aligned, which is what an A/B or a
        training target needs.

        In float32, like :meth:`analyse`. Where the end of the clip is covered
        by one window's tail alone, Hann or Blackman at 50% overlap, its
        rounding is divided by a window near 0: the last samples of noise with
        a standard deviation of 0.3 come back up to 1.6e-4 off with Hann at
        512/256, against 2.4e-7 at a hop of 128.

        :param spec: complex ``(frames, bins)``, as :meth:`analyse` gives it.
        :param length: the number of samples to return; None stops at the last
            whole hop.
        :returns: a float32 waveform.
        :raises FeatureError: for anything but a complex ``(frames, bins)`` of
            at least one frame and finite values, for a geometry whose hop steps
            over samples no window covers, and for a *length* that is not a whole
            number of samples.

        >>> stft = kudio.STFT(sr=16000, n_fft=512, hop_length=256)
        >>> y = 0.1 * np.random.default_rng(0).standard_normal(16000).astype(np.float32)
        >>> back = stft.synthesise(stft.analyse(y), length=len(y))
        >>> back.shape, np.allclose(back, y, atol=1e-5)
        ((16000,), True)
        """
        spec = np.asarray(spec)
        if spec.ndim != 2 or spec.shape[1] != self.n_bins or not len(spec):
            raise FeatureError(f"STFT.synthesise(): takes (frames, {self.n_bins}), the "
                               f"layout analyse() gives, and got shape {spec.shape}")
        if not np.iscomplexobj(spec):
            raise FeatureError(f"STFT.synthesise(): takes the complex spectrum analyse() "
                               f"gives, and got {spec.dtype}: a magnitude has no phase "
                               f"to rebuild a waveform from")
        _spectral.refuse_gaps(self.n_fft, self.hop_length, self.win_length, self.window,
                              "STFT.synthesise")
        if length is not None:
            samples = whole(length)
            if samples is None or samples < 0:
                raise FeatureError(f"STFT.synthesise(): length is a whole number of samples, 0 "
                                   f"or more, got {length!r}")
            length = samples
        bad = int(np.count_nonzero(~np.isfinite(spec)))
        if bad:
            raise FeatureError(f"STFT.synthesise(): got {bad} value(s) that are not finite (NaN "
                               f"or inf)")
        if length is not None and length > self._reach(len(spec)):
            short = length - self._reach(len(spec))
            warn(f"STFT.synthesise(): {short} of the {length} samples asked for lie past "
                 f"the last window of these {len(spec)} frames, so nothing is left to "
                 f"rebuild them from and they come back as zeros")
        out = _spectral.istft(spec.T, self.n_fft, self.hop_length, self.win_length, self.window,
                              length, "STFT.synthesise")
        return np.asarray(out, dtype=np.float32)

    def _reach(self, frames: int) -> int:
        """How many samples from the start *frames* centred frames lie over: up
        to the last sample the last frame's window does not leave at zero."""
        # what the inverse divides by, as in _spectral.past_reach
        last = int(np.flatnonzero(self._window_energy() > np.finfo(np.float32).tiny)[-1])
        return (int(frames) - 1) * self.hop_length - self.n_fft // 2 + last + 1

    def _window_energy(self) -> np.ndarray:
        """The window squared, centred in the frame."""
        return _spectral._centred(
            _spectral.window(self.window, self.win_length, "STFT") ** 2, self.n_fft)

    def _overlap(self) -> np.ndarray:
        """The window energy over a sample in the middle of a clip, which the
        inverse divides by."""
        return overlapped(self._window_energy(), self.hop_length)

    # ------------------------------------------------------------ storage

    def to_dict(self) -> Dict[str, Any]:
        """Plain dict, ready for JSON/YAML next to a checkpoint.

        :returns: ``sr``, ``n_fft``, ``hop_length``, ``win_length`` and
            ``window``, the keys :meth:`from_dict` needs.

        >>> kudio.STFT(sr=16000).to_dict()
        {'sr': 16000, 'n_fft': 512, 'hop_length': 256, 'win_length': 512, 'window': 'hamming'}
        """
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "STFT":
        """Rebuild the geometry :meth:`to_dict` stored.

        Every key has to be there. A missing one taking its default is how a
        stored geometry and the code reading it end up disagreeing -- a config
        without ``hop_length`` would quietly analyse at 256.

        :param values: the dict :meth:`to_dict` wrote.
        :returns: the :class:`STFT` it describes.
        :raises ValueError: for a key it does not know and for a missing one,
            and for values :class:`STFT` itself refuses.

        >>> stft = kudio.STFT(sr=16000, n_fft=1024)
        >>> kudio.STFT.from_dict(stft.to_dict()) == stft
        True
        """
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(
                f"STFT.from_dict(): unknown key(s): {', '.join(sorted(unknown))}. "
                f"Valid keys: {', '.join(sorted(known))}")
        missing = known - set(values)
        if missing:
            raise ValueError(
                f"STFT.from_dict(): key(s) missing: {', '.join(sorted(missing))}. A stored "
                f"geometry has to name all of {', '.join(sorted(known))}")
        return cls(**values)

    def matches(self, sr: int) -> bool:
        """Is *sr* the rate this geometry was configured for?

        The transforms never resample, so a False here means
        :func:`kudio.resample` first.

        :param sr: the rate of the audio, in Hz.
        :returns: True when it is the geometry's ``sr``.

        >>> kudio.STFT(sr=16000).matches(44100)
        False
        """
        return sample_rate(sr, 'STFT.matches') == self.sr
