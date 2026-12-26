# -*- coding: utf-8 -*-
"""What a recorder leaves in a clip: a gap where samples were lost, or a file that
does not go on where the last one ended.

:func:`kudio.audio_report` measures a clip as a whole, and half a second of nothing in
an hour moves none of its numbers. These functions look for the place itself and say
where it is. What each of them cannot find is in its docstring, because an empty
answer is easily read as a clean recording.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, List, Tuple

import numpy as np

from kudio._numbers import within
from kudio._samples import finite, fits, one_channel
from kudio.core._policy import ONE_STEP, sample_rate
from kudio.exceptions import FeatureError

if TYPE_CHECKING:
    from kudio.core.blocks import Block

# find_transients is not public yet: its docstring says why
__all__ = ['Gap', 'Gaps', 'find_gaps', 'seam_ratio']

#: how much of the clip either side of a gap says how lively it is there, in seconds
_AROUND = 0.1
#: the least samples a gap may be asked for. In a recording with noise of three steps every
#: tenth sample is that before it, and at 1 Hz, as a damaged header may have it, each of them
#: would be a gap
_FEWEST = 16
#: how much of each clip a seam is held against, in samples
_SEAM = 512
#: a transient is looked for in frames of so many seconds
_FRAME = 0.005
#: in frames: the background is taken over this many, a sound has to rise in this many, and to
#: fall again in this many
_BACKGROUND, _RISE, _FALL = 201, 2, 20
#: how far it has to rise and to fall in that time, in dB
_STEEP = 10.0
#: one step of 16 bits in dBFS. Where the noise of a clip is fainter than that, every single
#: step stands out of digital silence
_FAINTEST = 20.0 * math.log10(ONE_STEP)


@dataclass(frozen=True)
class Gap:
    """One stretch of :class:`Gaps` where every sample has the same value.

    New in 5.3, and may still change in the next minor version.

    :param start: where it begins, in seconds.
    :param end: where the next value begins, in seconds.
    :param value: the value it is held at. 0 is samples that were never written,
        another value a converter that stopped, full scale a clip driven flat.
    :param around_std: the standard deviation of the 0.1 s before it or of the 0.1 s after
        it, the lesser of the two, on the scale of the samples. A side that is cut short by
        the end of the clip, or is itself held at one value, says nothing and is left out;
        ``inf`` where that leaves neither.
    """

    start: float
    end: float
    value: float
    around_std: float


@dataclass(frozen=True)
class Gaps:
    """What :func:`find_gaps` found.

    New in 5.3, and may still change in the next minor version.

    It is true when there are ``spans``, so ``if kudio.find_gaps(y, sr):`` does not count the
    stretches that are ``unsure``.

    :param found: every stretch where the value stays the same for long enough, by time.
    :param step: the smallest difference between two samples in a row, 0 aside: one
        step of the format the clip was stored in, if it holds sounds that faint.
        ``inf`` for a clip that never moves. There is one for the whole clip. Where a part
        of it was faded or mixed after the rest had been in 16 bits, it is the finer step of
        that part, and the quiet stretches of the rest are held against one too small.
    """

    found: Tuple[Gap, ...]
    step: float

    def __bool__(self) -> bool:
        return bool(self.spans)

    @property
    def spans(self) -> Tuple[Gap, ...]:
        """The stretches with sound beside them: the 0.1 s before and the 0.1 s after both
        move by a step or more (``around_std >= step``), or say nothing (``around_std`` is
        ``inf``).

        That is all they are compared with, so a pause of pure silence between two words is
        here like samples that were lost, and a clip that was denoised or gated has many.
        In 16 bits the noise of a room does the same once it is faint enough: of
        the pauses I tried few were here at -106 dBFS, most at -110 dBFS and all from
        -112 dBFS down."""
        return tuple(gap for gap in self.found if gap.around_std >= self.step)

    @property
    def unsure(self) -> Tuple[Gap, ...]:
        """The rest, which may be gaps or may be the clip itself: it is so quiet there
        that it stays on one value for as long now and then."""
        return tuple(gap for gap in self.found if gap.around_std < self.step)

    @classmethod
    def join(cls, pieces: Iterable[Tuple[Block, Gaps]]) -> Gaps:
        """The gaps of a file that was read in blocks, the same as :func:`find_gaps` gives
        for the whole of it.

        >>> rng = np.random.default_rng(0)
        >>> take = 0.1 * rng.standard_normal(48000)
        >>> take[15000:18000] = 0
        >>> kudio.save_wave("take.wav", take, 16000)
        >>> blocks = kudio.file_blocks("take.wav", seconds=1, margin=0.15)
        >>> gaps = kudio.Gaps.join((block, kudio.find_gaps(block.samples, block.sr))
        ...                        for block in blocks)
        >>> [(gap.start, gap.end) for gap in gaps.spans]
        [(0.9375, 1.125)]

        :param pieces: each :class:`Block` of :func:`file_blocks` with the gaps found in its
            samples, or in one channel of them. The blocks need a *margin* of *min_seconds*
            and 0.1 s: with a shorter one a gap that crosses an edge can be missed or cut in
            two, and what lies beside it is not seen.
        :returns: one :class:`Gaps`, its times counted from the start of the file.
        :raises FeatureError: when the blocks do not overlap, as they do without a *margin*.
        """
        found, step, edges = [], math.inf, []
        for block, gaps in pieces:
            step = min(step, gaps.step)
            edges.append((block.offset, block.offset + len(block.samples)))
            # by the sample, or the last bit of a time would depend on where the file was cut
            found += [Gap((round(gap.start * block.sr) + block.offset) / block.sr,
                          (round(gap.end * block.sr) + block.offset) / block.sr,
                          gap.value, gap.around_std) for gap in gaps.found]
        edges.sort()                            # they may come in any order
        reach = edges[0][1] if edges else 0
        for begin, end in edges[1:]:
            if begin >= reach:
                raise FeatureError("Gaps.join(): the blocks do not overlap, and a gap across an "
                                   "edge would be missed; read them with a margin of min_seconds "
                                   "and 0.1 s")
            reach = max(reach, end)
        joined: List[Gap] = []
        for gap in sorted(found, key=lambda gap: (gap.start, gap.end)):
            last = joined[-1] if joined else None
            if last and gap.start <= last.end and gap.value == last.value:
                joined[-1] = Gap(last.start, max(last.end, gap.end), gap.value,
                                 min(last.around_std, gap.around_std))
            else:
                joined.append(gap)
        return cls(tuple(joined), step)


@dataclass(frozen=True)
class Transient:
    """One short sound :func:`find_transients` found.

    :param time: when it begins, in seconds, to 5 ms.
    :param rise_db: how far its loudest 5 ms are above the background, the median level of
        the second around it. ``inf`` over digital silence.
    """

    time: float
    rise_db: float


def _mono(y, name: str) -> np.ndarray:
    """One channel of finite floats, float32 at the least."""
    y = one_channel(y, name, FeatureError)
    if y.ndim != 1:
        raise FeatureError(f"{name}(): takes mono audio, got shape {y.shape}; give it one "
                           f"channel at a time")
    return finite(y, name, FeatureError).astype(np.result_type(y.dtype, np.float32), copy=False)


def _at_least(seconds: float, sr: float) -> int:
    """The fewest samples that last *seconds*. Rounded first: 0.28 * 100 is a hair over 28."""
    return math.ceil(round(min(seconds * sr, 1e15), 6))


def find_gaps(y: np.ndarray, sr: int, *, min_seconds: float = 0.05) -> Gaps:
    """The stretches of *y* where the value does not change for *min_seconds* or longer.

    New in 5.3, and may still change in the next minor version.

    >>> rng = np.random.default_rng(0)
    >>> take = np.round(500 * rng.standard_normal(16000)) / 32768
    >>> take[4000:5600] = 0
    >>> gaps = kudio.find_gaps(take, 16000)
    >>> [(gap.start, gap.end, gap.value) for gap in gaps.spans], gaps.unsure
    ([(0.25, 0.35, 0.0)], ())

    A microphone and its preamplifier always hiss, so a value that stays put means that
    no samples arrived, or that they were at the end of the scale. The exception is a
    quiet clip stored in 16 bits. Where its noise is under one step, it sits on one
    value for long stretches with nothing lost. So the 0.1 s on both sides are looked at
    too, and where the quieter of them moves by less than a step, the stretch is put in
    ``unsure``. The step is the clip's own, which makes this work in 24 bits and in float
    as well.

    It does not find a gap that was filled: some recorders and most calls play the last
    few milliseconds again, an MP3 decodes silence to values that are all a little
    different, and dither added when the clip was saved again does the same. Nor does it find
    samples that were dropped with nothing put in their place, as by a recorder that cannot
    keep up: the clip is only shorter. Digital silence that belongs there, before a fade or
    under a noise gate, is found like any other.

    For a file too long to hold there are :func:`file_blocks` and :meth:`Gaps.join`.

    :param y: mono audio. Load a file with several channels with ``mono=False`` and pass one
        of them at a time: :func:`file_load` averages them, and a gap in one is gone.
    :param sr: its rate, in Hz.
    :param min_seconds: how long the value has to stay the same, 16 samples or more. At
        300 Hz and below the default is fewer than that, and a longer one has to be given.
    :returns: a :class:`Gaps`.
    :raises FeatureError: on audio that is not mono, samples that are not finite, a rate
        or a *min_seconds* that is not a positive number, and a *min_seconds* under 16 samples.
    """
    sr = sample_rate(sr, 'find_gaps', FeatureError)
    seconds = within(min_seconds, 'min_seconds', 'find_gaps', FeatureError, above=0,
                     of=' of seconds')
    least = _at_least(seconds, sr)
    if least < _FEWEST:
        raise FeatureError(f"find_gaps(): min_seconds={seconds:g} is only {least} sample(s) at "
                           f"{sr:g} Hz, and a gap takes {_FEWEST} or more; unless that rate is "
                           f"wrong, set min_seconds to {_FEWEST / sr:.3g} or more")
    y = _mono(y, 'find_gaps')
    side = max(round(_AROUND * sr), 1)
    fits(y, 'find_gaps', FeatureError, squares=side)

    jumps = np.diff(y)
    np.abs(jumps, out=jumps)
    step = float(np.min(jumps, where=jumps > 0, initial=np.inf))
    still = np.concatenate(([False], jumps == 0, [False]))
    edges = np.flatnonzero(still[1:] != still[:-1])
    starts, stops = edges[::2], edges[1::2] + 1
    long = stops - starts >= least

    found = []
    for start, stop in zip(starts[long].tolist(), stops[long].tolist()):
        sides = (y[max(start - side, 0):start], y[stop:stop + side])
        around = min((float(np.std(part, dtype=np.float64)) for part in sides
                      if len(part) == side and np.any(part != part[0])), default=math.inf)
        # + 0.0, or silence turned upside down is held at -0
        found.append(Gap(start / sr, stop / sr, float(y[start]) + 0.0, around))
    return Gaps(tuple(found), step)


def seam_ratio(previous: np.ndarray, following: np.ndarray) -> float:
    """How sharply the signal bends where *following* takes over from *previous*, over
    the sharpest bend near it.

    New in 5.3, and may still change in the next minor version.

    >>> t = np.arange(32000) / 16000
    >>> take = np.sin(2 * np.pi * 200 * t) + 0.3 * np.sin(2 * np.pi * 330 * t)
    >>> round(kudio.seam_ratio(take[:16000], take[16000:]), 1)
    0.1
    >>> round(kudio.seam_ratio(take[:16000], take[16025:]), 1)     # 25 samples lost
    97.8

    A recorder that starts a new file every few minutes is meant to lose nothing between
    two of them. The last 512 samples of one file and the first 512 of the next are put
    together, and the bend at a sample is the second difference there. In a recording
    that goes on, the seam is a place like any other, and is the sharpest of the 1022
    about once in 500 times; it is twice as sharp as the rest at about four places in a
    million of speech at 16 kHz. So a ratio over 2 most likely means that samples were
    lost between these two, or that they do not belong together.

    A ratio under 2 does not say that nothing was lost. How much shows depends on how
    smooth the sound is: with 137 samples missing at 16 kHz, the ratio is over 2 in nearly
    all seams of noise below 200 Hz, in three of four below 1 kHz, in three of ten in
    speech and in none of white noise. Most of what is lost in speech does not show.

    :param previous: the clip that ends at the seam, mono; its last 512 samples will do.
    :param following: the clip that begins there, at the same rate; its first 512 will do.
    :returns: the ratio, or nan where there is nothing to go by: fewer than 512 samples on
        one side, or no bend anywhere but at the seam, as between two files of silence.
    :raises FeatureError: on audio that is not mono or samples that are not finite.
    """
    before, after = (fits(_mono(y, 'seam_ratio'), 'seam_ratio', FeatureError, spectrum=4)
                     for y in (previous, following))
    if min(len(before), len(after)) < _SEAM:
        return math.nan
    around = np.concatenate((before[-_SEAM:], after[:_SEAM])).astype(np.float64)
    bends = np.abs(np.diff(around, 2))
    seam = slice(_SEAM - 2, _SEAM)                      # the two that have samples of both
    most = np.max(np.delete(bends, seam))
    return float(np.max(bends[seam]) / most) if most > 0 else math.nan


def find_transients(y: np.ndarray, sr: int, *, min_rise_db: float = 15.0) -> List[Transient]:
    """The short sounds that stand out of a steady background: a knock, a click, a drop.

    This is not one of kudio's public names yet. I have tried it on noise I made and on speech,
    but nobody has listened to what it tells in a recording of a real room or machine.

    >>> from kudio.core.inspection import find_transients
    >>> rng = np.random.default_rng(0)
    >>> take = 0.01 * rng.standard_normal(32000)
    >>> take[16000:16400] += 0.5 * np.exp(-np.arange(400) / 80) * rng.standard_normal(400)
    >>> [(knock.time, round(knock.rise_db)) for knock in find_transients(take, 16000)]
    [(1.0, 30)]

    The level is taken in frames of 5 ms, ``round(0.005 * sr)`` samples counted from the first
    one, and the background is its median over the second around. A DC offset, the median of the
    frames' means over the same second, is taken off first. A sound is told when it is
    *min_rise_db* or more above the background, got 10 dB louder within 10 ms, and is 10 dB
    down from its loudest within 100 ms. This says that there was a sound, not what it was.

    It is meant for a recording that is steady otherwise: a machine that runs, a room at night.
    In speech the beginnings of words are told as well. In steady noise,
    knocks 20 dB above it are all found, and one in ten of those 15 dB above it, since their
    loudest 5 ms seldom fall into one frame.

    It does not find a sound that fades in or goes on for longer than 100 ms, one that begins
    in the first 10 ms of the clip or is still as loud when the clip ends, and one under a
    step of 16 bits, -90.3 dBFS. In 8 bits a step is at -42 dBFS, and where the noise is
    far under that, single steps are told as sounds. So is a gap of up to 100 ms in a clip
    with a DC offset, because the value jumps there.

    A file too long to hold can be read in pieces, with :func:`file_blocks` and a *margin* of
    1.5 s. Leave out the first ``-block.offset % round(0.005 * sr)`` samples of a block, so that
    the frames are those of the whole file, and take the sounds that begin in the block and not
    in its margins. This gives what one call on the whole file gives.

    :param y: mono audio.
    :param sr: its rate, in Hz, 1000 or more.
    :param min_rise_db: how far above the background a sound has to be, in dB.
    :returns: a list of :class:`Transient`, by time.
    :raises FeatureError: on audio that is not mono, samples that are not finite, a rate under
        1000 Hz or a *min_rise_db* that is not a positive number.
    """
    sr = sample_rate(sr, 'find_transients', FeatureError)
    if sr < 1000:
        raise FeatureError(f"find_transients(): needs a rate of 1000 Hz or more, got {sr:g}")
    least = within(min_rise_db, 'min_rise_db', 'find_transients', FeatureError, above=0,
                   of=' of dB')
    y = _mono(y, 'find_transients')
    from scipy.ndimage import median_filter

    size = round(_FRAME * sr)
    # twice as high at the most without its offset
    fits(y, 'find_transients', FeatureError, squares=4 * size)

    frames = y[:len(y) // size * size].reshape(-1, size)
    if not len(frames):
        return []

    def around(values):
        """The median of the second around each frame, the clip mirrored at its two ends. With
        the last frame repeated there instead, the background would be that one frame, and 3 in
        100 short clips of low noise have a sound in them."""
        return median_filter(values, size=min(_BACKGROUND, len(values) - 1) | 1, mode='reflect')

    # not the mean of the frame itself: 5 ms are a quarter of a period of 50 Hz, and a thump
    # would go with it
    offset = around(np.mean(frames, axis=1, dtype=np.float64)).astype(frames.dtype)
    frames = frames - offset[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):        # digital silence is -inf dB
        level = 10.0 * np.log10(np.einsum('ij,ij->i', frames, frames, dtype=np.float64) / size)
        above = level - around(level)
        rises = level[_RISE:] - level[:-_RISE]
        onsets = np.flatnonzero((above[_RISE:] >= least) & (rises >= _STEEP)
                                & (level[_RISE:] >= _FAINTEST)) + _RISE

    found = []
    # one sound may go on rising for a few frames
    for rising in np.split(onsets, np.flatnonzero(np.diff(onsets) > _RISE) + 1):
        if len(rising):
            first = int(rising[0])
            peak = first + int(np.argmax(level[first:rising[-1] + _RISE + 1]))
            if np.any(level[peak:peak + _FALL + 1] <= level[peak] - _STEEP):
                found.append(Transient(first * size / sr, float(above[peak])))
    return found
