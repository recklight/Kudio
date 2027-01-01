# -*- coding: utf-8 -*-
"""When a recording changes part of the way through: the gain is turned, or a noise starts or
stops and stays.

I look at the quiet parts for it, not at how loud somebody talks. Who talks changes all the
time in a meeting, and on a headset the next voice is 30 dB under the wearer's; what is left
between the words changes when the recording does.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np

from kudio.core._framing import by_blocks, frame_view
from kudio.core.background import _background, _dbfs, _measured, _one_channel_of, _speech
from kudio.core.blocks import Block
from kudio.core.vad import _sizes

__all__ = ['Change', 'Changes', 'find_changes']

#: In seconds: the shortest clip, and the shortest and the longest stretch on either side of a
#: moment that are compared. The background of a meeting comes and goes by itself. In 3 hours of
#: two meetings a minute on either side told 10 changes, a minute and a half 4, two minutes 1.
_SHORTEST, _LEAST, _MOST = 40, 20, 120
#: The quiet parts are the quietest tenth of 10 s, looked at every second: a talker who pauses
#: for one of the ten is enough. In frames, 100 to a second.
_WINDOW, _SECOND = 1000, 100
#: The middles of the two sides are so many dB apart at the least, and the upper fifth of the
#: quieter side is so many under the lower fifth of the louder one. Half the gain is 6 dB. With 3
#: in place of the 5 the meetings have 2 changes, with 1 in place of the 2.5 they have 3, and
#: with 6 or 4 a quarter fewer of the changes of 6 dB I put into them are found.
_APART_DB, _CLEAR_DB = 5.0, 2.5
#: Seconds between two changes, at the least. One change is over the thresholds for 55 s.
_BETWEEN = 60


@dataclass(frozen=True)
class Change:
    """One moment that :func:`find_changes` found. Each pair is from before it and from after
    it, over two minutes at the most, and no further than the next change.

    New in 5.5, and may still change in the next minor version.

    :param time: when, in seconds. Where there is digital silence between the two it is at
        one end of it, mostly when there is sound again.
    :param floor_dbfs: the level of the noise in the pauses, as :func:`kudio.background_noise`
        measures it. That is the mean of all the pauses on that side, and the change is found by
        the quietest parts alone, so the two can be less than 5 dB apart. nan where there are
        too few pauses, or where the zeros between the sounds last longer than the pauses with
        noise in them. Both are nan where that level went up and the quietest parts went down,
        or the other way round.
    :param speech_dbfs: the level of the voice while somebody talks, the noise taken off where
        it is known. nan where there is no clear speech. The noise is taken off here even where
        the two floors are nan because they went the other way.
    """

    time: float
    floor_dbfs: Tuple[float, float]
    speech_dbfs: Tuple[float, float]


@dataclass(frozen=True)
class Changes:
    """What :func:`find_changes` found.

    New in 5.5, and may still change in the next minor version.

    ``len()`` of it is how many there are, so ``if kudio.find_changes(y, sr):`` does what it
    says.

    :param found: the changes, in order; empty where none was found.
    :param reason: why it cannot be told: ``'too short'``, or ``'digital silence'`` where there
        are under 40 s of anything but zeros. ``''`` where it can.
    """

    found: Tuple[Change, ...]
    reason: str

    @classmethod
    def from_blocks(cls, blocks: Iterable[Block], *, channel: Optional[int] = None) -> Changes:
        """The changes in a file that is read in blocks, the same as :func:`find_changes` gives
        for the whole of it, their times counted from the start of the file.

        :param blocks: what :func:`file_blocks` gives for one file, in order. A *margin* is
            not looked at.
        :param channel: which channel of a file with several, counted from 0.
        :returns: one :class:`Changes` for all of them.
        :raises FeatureError: for blocks that do not go on from one another, because they are
            those of two files or in another order; for a file with several channels and no
            *channel*; and for samples that are not finite.
        """
        where = 'Changes.from_blocks'
        begins: List[int] = []

        def noted():
            for block in blocks:
                begins.append(block.offset + block.before)
                yield block

        return _changes(*_measured(_one_channel_of(noted(), channel, where), where),
                        sum(begins[:1]))

    def __len__(self) -> int:
        return len(self.found)


def find_changes(y: np.ndarray, sr: int) -> Changes:
    """When the gain or the background of *y* changes, and by how much.

    New in 5.5, and may still change in the next minor version.

    >>> rng = np.random.default_rng(0)
    >>> hiss = 0.01 * rng.standard_normal(90 * 8000)
    >>> hiss[50 * 8000:] *= 0.5                                       # turned down at 50 s
    >>> change, = kudio.find_changes(hiss, 8000).found
    >>> round(change.time), [round(level) for level in change.floor_dbfs]
    (50, [-40, -46])

    A change is told where the quiet parts of the two minutes after a moment are 5 dB or more
    above or under those of the two minutes before it, and nearly all of them are. At the ends
    of a clip 20 s are enough: a change is told there where the quieter side lasts 9 s or more
    and the louder one 17. Digital silence is left out, as if it were not there.

    Halving the gain is 6 dB, which is not far over the 5: where the background comes and goes
    by itself, as it does in the two meetings I set it with, about half of them are missed. What
    is not told:

    * a change that is taken back, or followed by another, within 100 s or so;
    * another talker, or one who walks away from the microphone, as long as there is noise in
      the pauses and it stays as it was;
    * a clip that gets louder so slowly that two minutes are less than 5 dB apart. One that
      does it faster is told once a minute or so;
    * a recording that stops and has nothing but zeros from there on, which
      :func:`kudio.find_gaps` tells.

    What is told need not be a fault. A window that is opened is a change too. Where the pauses
    are all zeros, as a noise gate leaves them, there is only the voice to go by, and one who
    talks 5 dB louder or more quietly than the one before is told. So is the end of a long talk
    with hardly a pause in it.

    For a file too long to hold there is :meth:`Changes.from_blocks`.

    :param y: mono audio, 40 s of it or more.
    :param sr: its rate, in Hz.
    :returns: a :class:`Changes`. A clip under 40 s has ``'too short'`` as its *reason*.
    :raises FeatureError: on audio that is not mono, samples that are not finite or so large
        that the power of a frame is past what float64 holds, and a rate under 1000 Hz.
    """
    return _changes(*_measured([(y, sr)], 'find_changes'))


def _changes(measured: np.ndarray, length: int, sr: float, begin: int = 0) -> Changes:
    if length < _SHORTEST * sr:
        return Changes((), 'too short')
    size, step = _sizes(sr)
    # zeros say nothing of the noise, so all that follows goes by the other frames: what is
    # before a long silence is next to what is after it. Three steps make a frame, and the two
    # on either side of one that is all zeros are so in part
    heard = np.flatnonzero(np.convolve(measured[0] == 0.0, np.ones(5), 'same') < 0.5)
    if len(heard) * step < (_SHORTEST - 1) * sr:     # 40 s have a few frames less than 40 s
        return Changes((), 'digital silence')
    sides = _sides(_quiet(20.0 * np.log10(measured[0, heard])))
    bands = measured[3:, heard]
    at = sorted((_split(bands, second), sides[second, 4] - sides[second, 1])
                for second in _moments(sides))
    ends = [0] + [now for now, _ in at] + [len(heard)]
    most = _MOST * _SECOND
    found = []
    for before, (now, by), after in zip(ends, at, ends[2:]):
        floor, speech = zip(*(_levels(measured[:, heard[a]:heard[b - 1] + 1], sr) for a, b in (
            (max(before, now - most), now), (now, min(after, now + most)))))
        if (floor[1] - floor[0]) * by < 0:       # the quietest tenth went the other way
            floor = math.nan, math.nan
        found.append(Change(float((begin + heard[now] * step + size / 2) / sr), floor, speech))
    return Changes(tuple(found), '')


def _quiet(level: np.ndarray) -> np.ndarray:
    """The level of the quietest tenth of each window."""
    tenth = _WINDOW // 10
    return by_blocks(lambda part: np.partition(part, tenth, axis=-1)[:, tenth],
                     frame_view(level, _WINDOW, _SECOND))


def _sides(quiet: np.ndarray) -> np.ndarray:
    """For each second, the lower fifth, the middle and the upper fifth of the windows before
    it and of those after it: 6 numbers, zeros where a side is too short."""
    window = _WINDOW // _SECOND
    out = np.zeros((len(quiet) + window, 6))
    for second in range(_LEAST, len(out) - _LEAST + 1):
        out[second] = np.ravel([np.percentile(side, (20, 50, 80)) for side in (
            quiet[max(0, second - _MOST):second - window + 1],
            quiet[second:second + _MOST - window + 1])])
    return out


def _moments(sides: np.ndarray) -> List[int]:
    """The seconds at which the two sides are furthest apart."""
    low, middle, high, low2, middle2, high2 = sides.T
    up = middle2 > middle
    far = np.minimum(np.abs(middle2 - middle) / _APART_DB,
                     np.where(up, low2 - high, low - high2) / _CLEAR_DB)
    found: List[int] = []
    for second in np.argsort(-far, kind='stable'):
        if far[second] < 1.0:
            break
        if all(abs(second - other) >= _BETWEEN for other in found):
            found.append(int(second))
    return found


def _split(bands: np.ndarray, second: int) -> int:
    """The frame near *second* from which on the frames are those of the side after it.

    The levels in each of the three *bands* are counted on either side, in steps of 2 dB; 1 and 4
    do as well. A frame at a level that one side has more of speaks for that side, and the split
    is where they agree best. Half a frame is added to each count, or a level that only one side
    has would decide alone. In one band or another there is noise to be seen while somebody
    talks."""
    near, most = _BETWEEN // 2 * _SECOND, _MOST * _SECOND
    here = max(0, second * _SECOND - most - near)            # all that is looked at begins here
    bands = bands[:, here:second * _SECOND + most + near]
    at = second * _SECOND - here
    first, last = max(0, at - near), min(bands.shape[1], at + near)
    for _ in range(2):                       # the sides are cleaner once the split is closer
        gain = np.zeros(last - first)
        for band in bands:
            heard = band > 0.0
            step = np.zeros(len(band), int)
            step[heard] = np.round(5.0 * np.log10(band[heard]))
            step -= step.min()
            share = [np.bincount(step[side][heard[side]], minlength=step.max() + 1) + 0.5
                     for side in (slice(max(0, at - most), at), slice(at, at + most))]
            odds = np.log(share[0] / share[0].sum()) - np.log(share[1] / share[1].sum())
            gain += odds[step[first:last]] * heard[first:last]
        at = first + 1 + int(np.argmax(np.cumsum(gain)[:-1]))
    return here + at


def _levels(measured: np.ndarray, sr: float) -> Tuple[float, float]:
    """The floor and the level of the voice in these frames."""
    size, step = _sizes(sr)
    length = (measured.shape[1] - 1) * step + size
    found = _background(measured, length, sr)
    floor, speech = found.floor_dbfs, found.floor_dbfs + found.snr_db
    if math.isnan(floor):
        talk = measured[0][_speech(measured, length, sr)]
        speech = _dbfs(float(np.mean(talk ** 2))) if len(talk) else math.nan
    return floor if math.isfinite(floor) else math.nan, speech if math.isfinite(speech) else math.nan
