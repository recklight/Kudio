# -*- coding: utf-8 -*-
"""What a recorder leaves in a clip: a gap where samples were lost, a file that does
not go on where the last one ended, or tops cut off flat before the level was turned down.

:func:`kudio.audio_report` measures a clip as a whole, and half a second of nothing in
an hour moves none of its numbers. These functions look for the place itself and say
where it is. What each of them cannot find is in its docstring, because an empty
answer is easily read as a clean recording.
"""
from __future__ import annotations

import math
from dataclasses import astuple, dataclass, field
from typing import TYPE_CHECKING, Iterable, List, NamedTuple, Tuple

import numpy as np

from kudio._numbers import within
from kudio._samples import finite, fits, one_channel
from kudio.core._policy import ONE_STEP, sample_rate
from kudio.core.report import _CLIP_FLATNESS, _CLIP_LEVEL
from kudio.exceptions import FeatureError

if TYPE_CHECKING:
    from kudio.core.blocks import Block

# find_transients is not public yet: its docstring says why
__all__ = ['FlatTops', 'Gap', 'Gaps', 'find_flat_tops', 'find_gaps', 'seam_ratio']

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
#: samples of a flat top are so close to the one before. Dither of 16 bits moves a level by
#: two steps at the most
_STILL = 2.5 * ONE_STEP
#: a flat top is within so much from its lowest sample to its highest: three samples that each
#: go as far as they may
_SPAN = 2 * _STILL
#: and the clip is so many steps under it within two samples of either end. A round peak that is
#: still for three samples has fallen 23 steps there at the most, and 26 once it is rounded to 16
#: bits. Dither can hold a sharper one still, which has fallen further: in tones none got to 36
_DROP = 40
#: a flat top takes so many samples, the fewest that have one in the middle with no side, and a
#: clip that was cut has more than one
_FLAT, _TOPS = 3, 2
#: a clip that stays under this, -40 dBFS, is not judged: few of its tops fall away far enough
_LOW = 0.01
#: where no two levels of a clip are closer than this, over the larger, it has few of them. In 8
#: bits two are 1/127 apart at the least, in mu-law and A-law 1/31, and in 16 bits 1/327 in a
#: clip that is as soft as _LOW. A short one may not have those two: a step that is within
#: _STILL is not large all the same
_COARSE = 1 / 256
#: levels under this are left out of that. Of a mu-law clip that was turned down far, the steps
#: near zero are moved by the rounding to 16 bits, and two come closer than any did before
_LOUD = 128 * ONE_STEP
#: from here up it is audio_report that counts them: it does not count a flat top before its
#: level is four times the flatness it asks for over the level where it begins to look
_AT_FULL_SCALE = _CLIP_LEVEL + 4 * _CLIP_FLATNESS
#: samples looked at in one go, and how many the next go has of them again
_IN_ONE_GO, _AGAIN = 2 ** 20, 8
#: one stretch that may be a flat top: its samples, 1 for a top and -1 for a bottom, the
#: highest and the lowest in it and the lower of the two before and after it, a bottom
#: turned upside down. inf where there is none before or after.
_STRETCH = np.dtype([('start', 'i8'), ('stop', 'i8'), ('side', 'i1'), ('level', 'f4'),
                     ('least', 'f4'), ('before', 'f4'), ('after', 'f4')])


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

        :param pieces: each :class:`Block` of :func:`file_blocks` for one file, in any order,
            with the gaps found in its samples, or in one channel of them. The blocks need a
            *margin* of *min_seconds* and 0.1 s: with a shorter one a gap that crosses an edge
            can be missed or cut in two, and what lies beside it is not seen. What they have of
            it before the *start* and after the *end* that :func:`file_blocks` was given does
            not count.
        :returns: one :class:`Gaps`, its times counted from the start of the file.
        :raises FeatureError: when the blocks do not overlap, as they do without a *margin*;
            when two of them have the same samples, as the blocks of two files do, or those of
            one file twice; for blocks of different rates; and, with a *start* or an *end*, for
            gaps that are not those of the block beside them.
        """
        seen, waiting, edges, parts = [], [], [], []
        low, high = math.inf, -math.inf
        for block, gaps in pieces:
            begin, end = block.offset + block.before, block.offset + block.before + len(block.own)
            edges.append((block.offset, block.offset + len(block.samples)))
            parts.append((begin, end, block.before + block.after > 0))
            waiting.append((block, gaps))
            # a block whose margins lie in what others have of their own is done with. The rest
            # wait for the end, which says where the file, or the *start* and the *end*, is
            if low > high or begin <= high and end >= low:
                low, high = min(low, begin), max(high, end)
            inside = [low <= b.offset and b.offset + len(b.samples) <= high for b, _ in waiting]
            seen += [(b.offset, b.sr, g) for (b, g), done in zip(waiting, inside) if done]
            waiting = [piece for piece, done in zip(waiting, inside) if not done]
        edges.sort()                            # they may come in any order
        reach = edges[0][1] if edges else 0
        for begin, end in edges[1:]:
            if begin >= reach:
                raise FeatureError("Gaps.join(): the blocks do not overlap, and a gap across an "
                                   "edge would be missed; read them with a margin of min_seconds "
                                   "and 0.1 s")
            reach = max(reach, end)
        parts.sort()
        if len({sr for _, sr, _ in seen} | {block.sr for block, _ in waiting}) > 1:
            raise FeatureError("Gaps.join(): the blocks are at different rates, so they are not "
                               "those of one file; join the blocks of each file by themselves")
        for (since, until, margin), (begin, _, other) in zip(parts, parts[1:]):
            # blocks made by hand may say nothing of a margin, and overlap all the same
            if begin < until and (begin == since or margin or other):
                raise FeatureError(f"Gaps.join(): two of the blocks have sample {begin} for their "
                                   f"own, so they are not those of one file, each of them once; "
                                   f"join the blocks of each file by themselves")
        first, last = (parts[0][0], max(end for _, end, _ in parts)) if parts else (0, 0)
        seen += [_gaps_between(block, gaps, first, last) for block, gaps in waiting]
        step = min((gaps.step for _, _, gaps in seen), default=math.inf)
        # by the sample, or the last bit of a time would depend on where the file was cut
        found = [Gap((round(gap.start * sr) + offset) / sr, (round(gap.end * sr) + offset) / sr,
                     gap.value, gap.around_std) for offset, sr, gaps in seen for gap in gaps.found]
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


class _Seen(NamedTuple):
    """What decides about the flat tops of a stretch of a file, whatever the rest holds."""

    stretches: np.ndarray                   # of _STRETCH
    highest: float
    lowest: float
    step: float                             # the least that one sample differs from the next
    grain: float                            # and the least over the larger of the two
    levels: np.ndarray                      # of a clip that may have few of them, those it has


@dataclass(frozen=True, eq=False)
class FlatTops:
    """The tops :func:`find_flat_tops` found cut off.

    New in 5.5, and may still change in the next minor version.

    ``len()`` is how many there are, so ``if kudio.find_flat_tops(y, sr):`` is true where
    there are any.

    :param times: when each of them begins, in seconds, by time.
    :param level_dbfs: the level they are at. Where the bottoms are cut off at another level
        than the tops, it is the one further from zero. nan when there are none.
    :param reason: why nothing can be told of the clip, ``'too quiet'`` or ``'few levels'``,
        and ``''`` when it could be judged, so that no tops and no reason means that there are
        none. There are no tops where there is a reason.
    """

    times: np.ndarray
    level_dbfs: float
    reason: str
    _seen: _Seen = field(repr=False)

    def __len__(self) -> int:
        return len(self.times)

    @classmethod
    def join(cls, pieces: Iterable[Tuple[Block, FlatTops]]) -> FlatTops:
        """The flat tops of a file that was read in blocks, the same as
        :func:`find_flat_tops` gives for the whole of it.

        >>> t = np.arange(32000) / 16000
        >>> kudio.save_wave("quiet.wav", 0.5 * np.clip(2 * np.sin(2 * np.pi * 200 * t), -1, 1), 16000)
        >>> blocks = kudio.file_blocks("quiet.wav", seconds=0.6, margin=0.01)
        >>> tops = kudio.FlatTops.join((block, kudio.find_flat_tops(block.samples, block.sr))
        ...                            for block in blocks)
        >>> len(tops), round(tops.level_dbfs, 1)
        (800, -6.0)

        Which level is the top of the file is known at its end only. A block has what is
        flat at its own top, and what is lower than the top of the file goes when they are
        joined. So the blocks by themselves can have some where the file has none.

        :param pieces: each :class:`Block` of :func:`file_blocks` for one file, in order, with
            the flat tops found in its samples, or in one channel of them. The blocks need a
            *margin* of 0.01 s, and of 4 samples at the least. What they have of it before the
            *start* and after the *end* that :func:`file_blocks` was given does not count.
        :returns: one :class:`FlatTops`, its times counted from the start of the file.
        :raises FeatureError: for blocks that do not each begin where the one before ends, as
            those of two files do not; when they do not overlap by 8 samples, as they do not
            without a *margin*; for blocks of different rates; and, with a *start* or an *end*,
            for flat tops that are not those of the block beside them.
        """
        seen, waiting, sr, first, last, since, reach = [], [], 1.0, 0, None, 0, 0
        for block, tops in pieces:
            if last is not None and block.sr != sr:
                raise FeatureError(f"FlatTops.join(): a block is at {block.sr} Hz, and the one "
                                   f"before at {sr}; give it the blocks of one file in order, all "
                                   f"of them")
            sr, begin = block.sr, block.offset + block.before
            from_, to = block.offset, block.offset + len(block.samples)
            if last is None:
                first = begin
            elif begin != last:
                raise FeatureError(f"FlatTops.join(): a block begins at sample {begin}, and the "
                                   f"one before ended at {last}; give it the blocks of one file in "
                                   f"order, all of them")
            elif to > reach and from_ > max(reach - _AGAIN, since, first):
                raise FeatureError(f"FlatTops.join(): the blocks do not overlap by {_AGAIN} "
                                   f"samples, and a top across an edge would be missed; read them "
                                   f"with a margin of {max(0.01, _AGAIN / sr):g} s")
            last = begin + len(block.own)
            if to > reach:
                since, reach = from_, to
            waiting.append((block, tops))
            # the last one says where the file, or the *end*, is. Until then the margin after a
            # block may be past it
            while waiting and waiting[0][0].offset + len(waiting[0][0].samples) <= last:
                seen.append(_between(*waiting.pop(0), first, last))
        seen += [_between(block, tops, first, last) for block, tops in waiting]
        return _flat_tops(seen, sr)


def _gaps_between(block: Block, gaps: Gaps, first: int, last: int) -> Tuple[int, int, Gaps]:
    """The gaps that *block*, in which *gaps* were found, has from sample *first* of the file up
    to *last*, which of its samples they are counted from, and its rate."""
    offset, (seconds, some) = block.offset, getattr(gaps, '_asked', (0.05, None))
    if offset >= first and offset + len(block.samples) <= last:
        return offset, block.sr, gaps
    for y in np.reshape(block.samples, (len(block.samples), -1)).T:     # which channel it was
        whole = find_gaps(y, block.sr, min_seconds=seconds)
        # not by the step and what is around: in float64 they come out a little different
        if (some in (None, whole._asked[1]) and [gap[:3] for gap in map(astuple, whole.found)]
                == [gap[:3] for gap in map(astuple, gaps.found)]):
            break
    else:
        raise FeatureError("Gaps.join(): a block reaches past the start or the end it was read "
                           "for, and the gaps beside it are not those of its samples, or of one "
                           "channel of them, so what lies outside cannot be left out")
    since = max(first, offset)
    return since, block.sr, find_gaps(y[since - offset:last - offset], block.sr,
                                      min_seconds=seconds)


def _between(block: Block, tops: FlatTops, first: int, last: int) -> _Seen:
    """What *tops*, found in *block*, have from sample *first* of the file up to *last*."""
    offset, seen = block.offset, tops._seen
    if offset < first or offset + len(block.samples) > last:
        for y in np.reshape(block.samples, (len(block.samples), -1)).T:     # which channel it was
            whole = find_flat_tops(y, block.sr)._seen
            # not by the step and the grain: in float64 they come out a little different
            if ((whole.highest, whole.lowest) == (seen.highest, seen.lowest)
                    and np.array_equal(whole.stretches, seen.stretches)):
                break
        else:
            raise FeatureError("FlatTops.join(): these are not the flat tops of the samples of the "
                               "block beside them, or of one channel of it")
        seen = find_flat_tops(y[max(first - offset, 0):last - offset], block.sr)._seen
        offset = max(first, offset)
    stretches = seen.stretches.copy()
    stretches['start'] += offset
    stretches['stop'] += offset
    return seen._replace(stretches=stretches)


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


def _stretches(still: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The first sample of each stretch and the one after its last, where *still* says of
    every sample but the last whether the next one is like it."""
    still = np.concatenate(([False], still, [False]))
    edges = np.flatnonzero(still[1:] != still[:-1])
    return edges[::2], edges[1::2] + 1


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
    starts, stops = _stretches(jumps == 0)
    long = stops - starts >= least

    found = []
    for start, stop in zip(starts[long].tolist(), stops[long].tolist()):
        sides = (y[max(start - side, 0):start], y[stop:stop + side])
        around = min((float(np.std(part, dtype=np.float64)) for part in sides
                      if len(part) == side and np.any(part != part[0])), default=math.inf)
        # + 0.0, or silence turned upside down is held at -0
        found.append(Gap(start / sr, stop / sr, float(y[start]) + 0.0, around))
    gaps = Gaps(tuple(found), step)
    # for Gaps.join, which may have to look again: what was asked for, and some samples to know
    # the channel by. No field, or it would be in == and in what asdict() gives
    object.__setattr__(gaps, '_asked', (seconds, tuple(y[::max(len(y) // 16, 1)].tolist())))
    return gaps


def find_flat_tops(y: np.ndarray, sr: int) -> FlatTops:
    """Where the tops of *y* are cut off flat below full scale: it was clipped, and turned
    down afterwards.

    New in 5.5, and may still change in the next minor version.

    >>> t = np.arange(16000) / 16000
    >>> take = np.exp(-3 * t) * np.sin(2 * np.pi * 200 * t)
    >>> tops = kudio.find_flat_tops(0.5 * np.clip(2 * take, -1, 1), 16000)
    >>> len(tops), round(float(tops.times[0]), 4), round(tops.level_dbfs, 1)
    (92, 0.0004, -6.0)
    >>> len(kudio.find_flat_tops(0.5 * take, 16000))
    0

    Turning a clipped recording down does not give back what was cut, but the samples are no
    longer at full scale, where :func:`kudio.audio_report` counts them. What is left is that
    the highest points of the clip are all at one level and flat. A flat top is three samples
    or more in a row, each within two steps of 16 bits of the one before and all of them within
    five, the highest within two of the highest sample of the clip, with the clip well below
    them, 40 steps or more, within two samples of either end. The bottoms are looked at in the
    same way, against the lowest sample. There have to be two at the least, since a single one
    can be chance.

    From 0.9994 of full scale up they are left to ``audio_report``, so neither tells what the
    other has told.

    I have tried it on speech that I cut myself, in a program, and not on recordings that are
    known to have been clipped in a recorder and turned down afterwards.

    An empty answer does not say that nothing was clipped. Resampling after the cut, a filter,
    MP3 and noise of more than a step or two leave the tops no longer flat. Plain dither on the
    way back to 16 bits, one step wide or triangular, does not hide them. A noise-shaped one
    moves the samples further, and hides some of them or nearly all. In a clip that was made
    louder in one place after it was cut, the highest sample is not at the level of the cut. A
    low sound turned down far does not fall away fast enough: a tone of 50 Hz at 48 kHz, cut at
    0.7 of its height, is found at -12 dBFS, and at -20 dBFS for about a quarter of the phases
    it can begin at.

    Of two kinds of clip nothing can be told, and ``reason`` says which it is. ``'too quiet'``
    is one that stays under -40 dBFS, silence and an empty one with it. ``'few levels'`` is one
    whose samples are far apart: 8 bits, mu-law, A-law, or a soft 16-bit clip that was turned up
    after it was stored. Its round peaks rest on one level too. So in such a clip a top is told
    only where the clip falls away from it by more levels than from any round peak. Speech that
    was cut off in 8 bits mostly has those, and is told like any other. Where there are no two
    of them, a clip in 8 bits, mu-law or A-law always gets the reason, whether it was cut or
    not. A 16-bit clip that was turned up gets it only if two of its peaks do rest on a level.
    In most speech none do, and there is no reason. A test tone that is the same again after a
    few samples has few levels too, and may get it though it was cut.

    Some sounds have flat tops though nothing was clipped: a square wave that has two values
    and no others; a low tone in 8 bits or mu-law, or in a soft 16-bit recording that was turned
    up, where a dither or a fade came after and filled in the levels; and a clip brought to a
    higher rate by writing each sample three times or more. Music that a limiter has pressed
    against one level may have them.

    For a file too long to hold there are :func:`file_blocks` and :meth:`FlatTops.join`.

    :param y: mono audio. Load a file with several channels with ``mono=False`` and pass one
        of them at a time: in the mean of two, the cut tops of one are not flat.
    :param sr: its rate, in Hz.
    :returns: a :class:`FlatTops`, empty where there are none.
    :raises FeatureError: on audio that is not mono, samples that are not finite, and a rate
        that is not a positive number.
    """
    sr = sample_rate(sr, 'find_flat_tops', FeatureError)
    y = fits(_mono(y, 'find_flat_tops'), 'find_flat_tops', FeatureError, works='float32',
             spectrum=2)
    return _flat_tops([_look_for_tops(y[at:at + _IN_ONE_GO + _AGAIN], at)
                       for at in range(0, len(y), _IN_ONE_GO)], sr)


def _look_for_tops(y: np.ndarray, offset: int) -> _Seen:
    """The stretches of *y*, which begins at sample *offset*, that are flat tops if the rest
    of the file goes no higher."""
    jumps = np.abs(np.diff(y))
    step, grain = _finest(jumps, np.abs(y))
    levels = np.zeros(0) if _is_fine(step, grain) else _ends(y)
    starts, stops = _stretches(jumps <= _STILL)
    long = stops - starts >= _FLAT
    starts, stops = starts[long], stops[long]
    starts, stops = starts + 2, stops + 2                   # two samples of nothing go in front
    cuts = np.column_stack((starts, stops)).ravel()
    found = []
    for side in (1, -1):
        z = np.pad(side * y, 2, constant_values=np.inf)
        level = np.maximum.reduceat(z, cuts)[::2] if len(cuts) else np.zeros(0, y.dtype)
        # one step to spare for the rounding of a level to float32. One that is cut by an edge of
        # y is kept whatever its level: the other half may count
        near = ((level >= max(float(np.max(z[2:-2])), _LOW) - _STILL - ONE_STEP)
                | (starts == 2) | (stops == len(y) + 2))
        start, stop, tops = starts[near], stops[near], np.zeros(np.count_nonzero(near), _STRETCH)
        tops['start'], tops['stop'], tops['side'] = start - 2 + offset, stop - 2 + offset, side
        tops['level'] = level[near]
        if len(start):
            tops['least'] = np.minimum.reduceat(z, np.column_stack((start, stop)).ravel())[::2]
        tops['before'] = np.minimum(z[start - 1], z[start - 2])
        tops['after'] = np.minimum(z[stop], z[stop + 1])
        found.append(tops)
    return _Seen(np.concatenate(found), float(np.max(y)), float(np.min(y)), step, grain, levels)


def _finest(apart: np.ndarray, size: np.ndarray) -> Tuple[float, float]:
    """The least of *apart*, how far each of a row of values of *size* is from the next, and the
    least of it over the larger of the two. inf where no two differ."""
    share = np.divide(apart, np.maximum(size[1:], size[:-1]), where=apart > 0,
                      out=np.full(len(apart), np.inf, apart.dtype))
    return (float(np.min(apart, where=apart > 0, initial=np.inf)),
            float(np.min(share, initial=np.inf)))


def _is_fine(step: float, grain: float) -> bool:
    """Whether a clip has as many levels as 16 bits. One with 8 has 1 in 256 of its level
    between two, and one that was turned up after it was stored more than one step."""
    return step <= ONE_STEP and grain <= _COARSE


def _ends(levels: np.ndarray) -> np.ndarray:
    """The different values in *levels*, by size, and of those that share a step of 16 bits the
    first and the last. What lies between makes no difference, and there are 131,072 at the
    most within full scale, however many come in."""
    levels = np.unique(levels)
    other = np.diff(np.floor(levels / ONE_STEP)) != 0
    return levels[np.append(True, other) | np.append(other, True)] if len(levels) else levels


def _flat_tops(seen: List[_Seen], sr: float) -> FlatTops:
    """The flat tops of the file that the pieces *seen* are of."""
    whole = [np.zeros(0, _STRETCH)]
    for side in (1, -1):
        parts = np.concatenate([np.zeros(0, _STRETCH)]
                               + [piece.stretches[piece.stretches['side'] == side]
                                  for piece in seen])
        if len(parts):
            # what overlaps is one stretch that two pieces have a part of
            parts = parts[np.argsort(parts['start'], kind='stable')]
            reach = np.maximum.accumulate(parts['stop'])
            first = np.flatnonzero(np.concatenate(([True], parts['start'][1:] >= reach[:-1])))
            joined = parts[first]
            for name, most in (('stop', np.maximum), ('level', np.maximum), ('least', np.minimum),
                               ('before', np.minimum), ('after', np.minimum)):
                joined[name] = most.reduceat(parts[name], first)
            whole.append(joined)
    tops = np.concatenate(whole)
    highest = max((piece.highest for piece in seen), default=0.0)
    lowest = min((piece.lowest for piece in seen), default=0.0)
    step = min((piece.step for piece in seen), default=math.inf)
    grain = min((piece.grain for piece in seen), default=math.inf)
    levels, apart, share = np.zeros(0), 0.0, 0.0
    if not _is_fine(step, grain):                           # and so is no piece
        levels = _ends(np.concatenate([levels] + [piece.levels for piece in seen]))
        # from the lowest level above zero to the highest below it is no step
        size, gaps = np.abs(levels), np.diff(levels)
        gaps[levels[1:] * levels[:-1] < 0] = 0
        apart = _finest(gaps, size)[0]
        share = _finest(np.where(np.maximum(size[1:], size[:-1]) < _LOUD, 0, gaps), size)[1]
    level = tops['level']
    beside = np.maximum(*(np.where(np.isinf(tops[name]), -np.inf, tops[name])
                          for name in ('before', 'after')))
    held = ((level >= np.where(tops['side'] > 0, highest, -lowest) - _STILL)
            & (level >= _LOW) & (level < np.float32(_AT_FULL_SCALE))
            & (level - tops['least'] <= _SPAN) & (level - beside >= _DROP * ONE_STEP))
    # where the steps of the clip are larger than that, a round peak rests on one of them. It
    # holds n samples when it falls by one step at the most from its middle to the ends of them,
    # and two samples on it has fallen ((n + 3) / (n - 1)) ** 2 steps at the most. The 4 / 3
    # leaves as much to spare as _DROP does over the 23 steps of 16 bits. In a clip of few
    # levels a step is taken for a share of the level, as it is in mu-law, and for no less than
    # the finest: in 8 bits it is as large at the bottom as at the top
    coarse = _COARSE < share < math.inf and share * max(highest, -lowest) > _STILL
    apart = apart if math.isfinite(apart) else 0.0
    steps = np.maximum(level * share, apart) if coarse else apart
    n = tops['stop'] - tops['start']
    flat = held & (level - beside >= steps * (4 / 3 * (n + 3) / (n - 1)) ** 2)
    reason = ''
    if max(highest, -lowest) < _LOW:
        reason = 'too quiet'
    elif (coarse or _enough(held)) and not _enough(flat):
        reason = 'few levels'
    if reason or not _enough(flat):
        flat[:] = False
    return FlatTops(np.sort(tops['start'][flat]) / sr,
                    20.0 * math.log10(np.max(level[flat])) if np.any(flat) else math.nan,
                    reason, _Seen(tops, highest, lowest, step, grain, levels))


def _enough(flat: np.ndarray) -> bool:
    return np.count_nonzero(flat) >= _TOPS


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
