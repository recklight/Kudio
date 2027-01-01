# -*- coding: utf-8 -*-
"""Whether the two channels of a recording are one recording twice.

A recorder with one microphone often writes stereo all the same, and a mono take exported
as stereo looks like two microphones. Listening does not tell them apart, and nor does the
level of each channel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Iterator, Tuple

import numpy as np

from kudio._numbers import whole
from kudio._samples import fits
from kudio.core._policy import ONE_STEP
from kudio.core.blocks import Block
from kudio.core.inspection import _mono
from kudio.exceptions import FeatureError

__all__ = ['SameChannels', 'same_channels']

#: how many samples one channel may be behind the other, either way
_REACH = 512
#: samples of each channel worked on in one go, the reach at both ends in them. The same ones
#: however the samples come, or the last bit of the sums would tell
_IN_ONE_GO = 2 ** 17
#: fewer samples than this are not compared, and nor are two channels that are both under so
#: much RMS, -70 dBFS
_SHORTEST, _QUIET = 4096, 10 ** (-70 / 20)
#: the most that is left of a copy, as a share of its power: 40 dB under it
_COPY = 1e-4
#: more is left of a soft one where both were rounded to 16 bits after they were set to their
#: levels: 0.7 of a step RMS with dither. That counts as none, up to 20 dB under the copy, where
#: all of both channels is in steps of 16 bits
_ROUNDED, _OVER = ONE_STEP ** 2, 1e-2
#: the least that is told to be left, -120 dB. Under that it is the rounding of the sums
_NOTHING = 1e-12


@dataclass(frozen=True)
class SameChannels:
    """What :func:`same_channels` found.

    New in 5.5, and may still change in the next minor version.

    :param same: whether the second channel is the first one over again, at any level, upside
        down or not, and up to 512 samples earlier or later.
    :param gain_db: how much louder the second is, from the RMS of each less its mean. ``inf``
        or ``-inf`` where one of them does not move at all.
    :param delay: how many samples later the second is, where the least is left. Negative when
        it is earlier.
    :param inverted: whether it is upside down there.
    :param residual_db: what is left when the first, lined up and set to the level that leaves
        the least, is taken off the second, over the second. 0 is all of it, and -120 is the
        least told. Over -1 the two have nothing to do with each other, and *delay* and
        *inverted* say nothing.
    :param reason: why nothing can be told, ``'too short'`` or ``'too quiet'``, and ``''`` when
        the two could be compared. With a reason *same* is False and the numbers are nan and 0.
    """

    same: bool
    gain_db: float
    delay: int
    inverted: bool
    residual_db: float
    reason: str

    @classmethod
    def from_blocks(cls, blocks: Iterable[Block], *, channels: Tuple[int, int] = (0, 1)
                    ) -> SameChannels:
        """The same for a file that is read in blocks, to the bit what :func:`same_channels`
        gives for the whole of it.

        >>> t = np.arange(40000) / 16000
        >>> take = 0.3 * np.sin(2 * np.pi * 200 * t * (1 + t))
        >>> kudio.save_wave("both.wav", np.column_stack((take, 0.5 * take)), 16000)
        >>> both = kudio.SameChannels.from_blocks(kudio.file_blocks("both.wav", seconds=1))
        >>> both.same, round(both.gain_db, 1)
        (True, -6.0)

        :param blocks: what :func:`file_blocks` gives for one file, in order. They need no
            *margin*, and what is in one is not looked at.
        :param channels: the two to compare, counted from 0.
        :raises FeatureError: for blocks that do not each begin where the one before ends, as
            those of two files do not, a file that has not got these two channels, and samples
            that are not finite.
        """
        where = 'SameChannels.from_blocks'
        return _compared(_two_of(blocks, channels, where))


def same_channels(first: np.ndarray, second: np.ndarray) -> SameChannels:
    """Whether *second* is *first* over again: the same recording in both channels of a file,
    or two microphones.

    New in 5.5, and may still change in the next minor version.

    >>> rng = np.random.default_rng(0)
    >>> take = 0.1 * rng.standard_normal(16000)
    >>> both = kudio.same_channels(take[3:], -0.5 * take[:-3])      # 3 samples later
    >>> both.same, round(both.gain_db, 1), both.delay, both.inverted
    (True, -6.0, 3, True)
    >>> two = kudio.same_channels(take, take + 0.02 * rng.standard_normal(16000))
    >>> two.same, round(two.residual_db)
    (False, -14)

    The two are lined up by the delay that leaves the least, of up to 512 samples either way:
    11 ms at 48 kHz, 32 at 16. Then the first is set to the level that leaves the least, and
    taken off the second. They are the same when what is left is 40 dB or more under the second.
    Of a soft channel more is left where both were rounded to 16 bits after one was turned down.
    So where every sample of both is in steps of 16 bits, 20 dB are enough if what is left is no
    more than one step. A DC offset does not count, and nor do the first and the last 512 samples.

    Two channels that are not the same can still be close: a voice in the middle of a stereo
    mix with little around it, or two microphones side by side. ``residual_db`` says how close.
    Where a hum or a rumble that both picked up is 40 dB over all the rest, two microphones are
    told as one. In 16 bits 20 dB over it will do, where the channel is under -50 dBFS and the
    rest under one step.

    It misses a copy that went through something the other did not: an effect, an MP3, a
    resampler, or a delay that is not a whole number of samples. It misses one where the delay
    or the level changes on the way, one that is the same in a part of the file only, and the
    softer channel a recorder writes for safety where the other has clipped: compare a stretch
    in which :func:`kudio.audio_report` counts no clipped samples.

    A steady tone is the same again after each period, and upside down after half of one. Of the
    delays that leave as little as each other, the shortest is told, so one that is half a period
    late comes out as 0 samples and inverted.

    ``'too quiet'`` is the reason when both channels are under -70 dBFS RMS: two inputs with
    nothing plugged in can be alike by their rounding alone. Where only one is silent, they
    are not the same, and there is no reason. ``'too short'`` is under 4096 samples.

    For a file too long to hold there is :meth:`SameChannels.from_blocks`.

    :param first: one channel of a file, mono: ``y[:, 0]`` of what ``file_load`` gives with
        ``mono=False``.
    :param second: the other, as long.
    :returns: a :class:`SameChannels`.
    :raises FeatureError: on two of different lengths, audio that is not mono and samples that
        are not finite.
    """
    first, second = (_held(y, 'same_channels') for y in (first, second))
    if len(first) != len(second):
        raise FeatureError(f"same_channels(): the two have {len(first)} and {len(second)} "
                           f"samples; it compares two channels of one file. kudio.align() lines "
                           f"up two recordings")
    return _compared((first[at:at + _IN_ONE_GO], second[at:at + _IN_ONE_GO])
                     for at in range(0, len(first), _IN_ONE_GO))


def _held(y, where: str) -> np.ndarray:
    return fits(_mono(y, where), where, FeatureError, works='float64', power=2 * _IN_ONE_GO)


def _two_of(blocks: Iterable[Block], channels: Tuple[int, int], where: str
            ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """The samples of both *channels* in each of *blocks*, its margins aside."""
    try:
        one, other = (whole(channel) for channel in channels)
    except (TypeError, ValueError):                     # no two of anything
        one = other = None
    if one is None or other is None or min(one, other) < 0 or one == other:
        raise FeatureError(f"{where}(): channels must be two different whole numbers of 0 or "
                           f"more, got {channels!r}")
    end = None
    for block in blocks:
        y = np.asarray(block.own)
        y = y if y.ndim == 2 else y[:, None]
        if max(one, other) >= y.shape[1]:
            raise FeatureError(f"{where}(): there is no channel {max(one, other)} in a file with "
                               f"{y.shape[1]} channel(s); the first is 0")
        begin = block.offset + block.before
        if end is not None and begin != end:
            raise FeatureError(f"{where}(): a block begins at sample {begin}, and the one before "
                               f"ended at {end}; give it the blocks of one file in order, all of "
                               f"them")
        end = begin + len(y)
        yield _held(y[:, one], where), _held(y[:, other], where)


def _compared(pairs: Iterable[Tuple[np.ndarray, np.ndarray]]) -> SameChannels:
    """What the two channels of a file are to each other, from *pairs* of stretches of them."""
    sums, rest, length, start = np.zeros((5, 2 * _REACH + 1)), np.zeros((2, 0)), 0, None
    in_16_bits = True
    for pair in pairs:
        steps = np.stack(pair) / ONE_STEP
        in_16_bits = in_16_bits and np.array_equal(steps, np.round(steps))
        rest = np.concatenate((rest, np.stack(pair)), axis=1)
        length += len(pair[0])
        if start is None and length:
            # from here on they are counted from their first sample: a channel that never moves
            # is exactly 0, and a large DC offset takes no digits from the rest
            start = rest[:, :1].copy()
        while rest.shape[1] >= _IN_ONE_GO:
            sums += _sums(*(rest[:, :_IN_ONE_GO] - start))
            rest = rest[:, _IN_ONE_GO - 2 * _REACH:]
    if length < _SHORTEST:
        return SameChannels(False, math.nan, 0, False, math.nan, 'too short')
    if rest.shape[1] > 2 * _REACH:
        sums += _sums(*(rest - start))

    count = length - 2 * _REACH
    mean_one, one, mean_other, other, common = sums / count
    one = np.maximum(one - mean_one ** 2, 0.0)          # the power of each at every delay
    other = np.maximum(other - mean_other ** 2, 0.0)
    common = common - mean_one * mean_other
    if max(one[_REACH], other[_REACH]) <= _QUIET ** 2:
        return SameChannels(False, math.nan, 0, False, math.nan, 'too quiet')
    both = np.sqrt(one) * np.sqrt(other)                # the squares of large samples are inf
    left = np.clip(1.0 - np.divide(common, both, out=np.zeros_like(both), where=both > 0) ** 2,
                   _NOTHING, 1.0)
    # a tone is as good again a period later, but for its noise: the dip nearest to no delay, of
    # those within 1 dB of the deepest. Where hardly anything fits, every dip is within 1 dB
    least = float(np.min(left))
    dips = np.flatnonzero((left <= np.append(left[1:], 1.0)) & (left <= np.append(1.0, left[:-1]))
                          & (left <= (10 ** 0.1 if least <= _OVER else 1.0) * least))
    at = int(dips[np.argmin(np.abs(dips - _REACH))])
    share, softer = float(left[at]), float(min(one[at], other[at]))
    same = share <= _COPY or (in_16_bits and share <= _OVER and share * softer <= _ROUNDED)
    gain = (10.0 * math.log10(other[at] / one[at]) if softer > 0
            else math.copysign(math.inf, other[at] - one[at]))
    return SameChannels(same, gain, at - _REACH, bool(common[at] < 0), 10.0 * math.log10(share),
                        '')


def _sums(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Over the samples of *first* but the reach at either end: its sum, its squares, and at
    every delay the sum, the squares and the products of what *second* has there."""
    first = first[_REACH:len(first) - _REACH]
    n = len(first)

    def sliding(y):
        y = np.cumsum(np.append(0.0, y))
        return y[n:] - y[:-n]
    products = np.fft.irfft(np.fft.rfft(second, _IN_ONE_GO)
                            * np.conj(np.fft.rfft(first, _IN_ONE_GO)), _IN_ONE_GO)
    alone = np.ones(2 * _REACH + 1)
    return np.stack((np.sum(first) * alone, np.dot(first, first) * alone, sliding(second),
                     sliding(second ** 2), products[:2 * _REACH + 1]))
