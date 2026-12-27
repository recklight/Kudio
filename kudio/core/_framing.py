# -*- coding: utf-8 -*-
"""One home for "cut this waveform into overlapping frames", and for smoothing
what was measured on them.

Private. Two analysis modules need identical framing and, written twice, they
would eventually disagree about what frame 40 covers — the failure this
codebase keeps meeting. Not exported: callers who want framing as a feature
operation want :func:`kudio.wave_slicing` or :class:`kudio.STFT`.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ['frame_view', 'by_blocks', 'convolve_same', 'overlapped']

#: how many samples of frames :func:`by_blocks` has measured at a time, 8 MB as float64
BLOCK = 1 << 20


def frame_view(y: np.ndarray, size: int, hop: int) -> np.ndarray:
    """Non-copying ``(n_frames, size)`` view over *y*.

    A clip shorter than one frame comes back as a single frame holding all of
    it, rather than as an empty result — the caller asked a question about the
    audio it has.
    """
    if size <= 0 or len(y) < size:
        return y[np.newaxis, :]
    n = 1 + (len(y) - size) // hop
    return np.lib.stride_tricks.as_strided(
        y, shape=(n, size), strides=(y.strides[0] * hop, y.strides[0]),
        writeable=False)


def by_blocks(measure: Callable[[np.ndarray], np.ndarray], frames: np.ndarray) -> np.ndarray:
    """``measure(frames)``, whose last axis is one answer per frame, some of the
    *frames* after the others.

    Frames of 30 ms every 10 are three times the clip, and at a rate so low that
    there is one at every sample, of 16, sixteen times. All at once, an hour of
    48 kHz would take voice activity detection 12 GB, and 75 with 1 in its
    header for the rate.
    """
    # under three frames, and numpy adds the bins of each up in another order
    size = max(3, BLOCK // frames.shape[1])
    starts = range(0, max(1, len(frames) - 2), size)
    return np.concatenate([measure(frames[start:stop]) for start, stop
                           in zip(starts, [*starts[1:], len(frames)])], axis=-1)


def convolve_same(values: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """``np.convolve(values, kernel, mode='same')`` with one answer per value,
    however few values there are.

    numpy's answer is as long as the longer of the two. A kernel 41 frames
    wide over a clip of 16 gives 41 numbers, centred on the kernel, and none
    of them belongs to a frame any more. This is the same sum cut to the
    values: what lies past either end of them counts as zero, as it does near
    the ends of a long clip.
    """
    if len(kernel) <= len(values):
        return np.convolve(values, kernel, mode='same')
    start = (len(kernel) - 1) // 2
    return np.convolve(values, kernel)[start:start + len(values)]


def overlapped(energy: np.ndarray, hop: int) -> np.ndarray:
    """What a frame's *energy* adds up to over a sample in the middle of a
    clip, frames starting every *hop* samples: one value for each of the *hop*
    places the sample can have under them."""
    total = np.zeros(hop)
    for start in range(0, len(energy), hop):
        part = energy[start:start + hop]
        total[:len(part)] += part
    return total
