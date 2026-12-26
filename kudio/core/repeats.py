# -*- coding: utf-8 -*-
"""The same samples twice: a file copied under another name, a take pasted into a
second one, a recorder that wrote its last buffer again.

Two recordings of the same sound are never equal sample for sample, because the noise in
them is not. So half a second that is equal was copied, and nothing has to be guessed from
how alike two clips are.
"""
from __future__ import annotations

import contextlib
import math
import os
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from kudio._numbers import within
from kudio._paths import EMPTY, empty, given_path
from kudio._samples import as_float, channels_last, finite, in_float32
from kudio.core._policy import sample_rate
from kudio.core.inspection import _at_least
from kudio.core.io import (PathLike, _nothing_to_read, _open_for_parts, _progress, _reading,
                           _source, _Unread, _unreadable, _warn_cut)
from kudio.exceptions import AudioIOError, FeatureError

__all__ = ['Repeat', 'find_repeats']

#: samples in one hash
_HASHED = 64
#: the least samples a passage may be asked for. One hash is kept every *least* - 63 of them,
#: so what is kept grows fast under this
_SHORTEST = 128
#: and the most. In a long file it takes some 450 bytes for each of them, and a header with a
#: wrong rate makes half a second any number of samples. This is 43 s at 48 kHz, and 0.9 GB
_LONGEST = 1 << 21
#: so many places are kept of the same 64 samples, the earliest ones
_MOST = 16
#: a passage has to change from one sample to the next this often. In a recording whose noise
#: stays under one step, half a second of 0 with a few steps in it is equal by chance
_CHANGES = 64
#: samples read at a time
_BLOCK = 1 << 20
#: so many pairs of places are compared between two calls of *progress*
_OFTEN = 4096
#: the hashes are told apart by this many of their bits before they are looked up
_BITS = 22

#: any odd number with its bits well spread will do: this is the multiplier of Knuth's MMIX
#: generator
_BASE = 6364136223846793005


@dataclass(frozen=True)
class Repeat:
    """A passage :func:`find_repeats` found in two places.

    New in 5.3, and may still change in the next minor version.

    :param first: which clip has it first, as its number in the list, from 0.
    :param first_start: where it begins there, in seconds.
    :param second: which clip has it again, counted from 0 as well; the same number where
        one clip repeats itself.
    :param second_start: where it begins there, in seconds.
    :param duration: how long the two are equal for, in seconds.
    """

    first: int
    first_start: float
    second: int
    second_start: float
    duration: float


class _InMemory:
    """An array, or a file whose samples depend on where the decoding began."""

    def __init__(self, y: np.ndarray, sr: float):
        self.y, self.sr, self.frames = y, sr, len(y)

    def read(self, start: int, stop: int) -> np.ndarray:
        return self.y[start:stop]

    def close(self) -> None:
        pass


class _OnDisk:
    """A file soundfile reads any part of."""

    def __init__(self, fh, path: Path):
        self.fh, self.path, self.sr, self.frames = fh, path, fh.samplerate, fh.frames

    def read(self, start: int, stop: int) -> np.ndarray:
        try:
            stop = min(stop, self.frames)
            if start >= stop:
                return np.zeros(0, np.float32)
            self.fh.seek(start)
            step, parts = max(1, _BLOCK // self.fh.channels), []
            for at in range(start, stop, step):
                parts.append(_mono(self.fh.read(min(step, stop - at), dtype='float32')))
            return parts[0] if len(parts) == 1 else np.concatenate(parts)
        except MemoryError:
            raise
        except Exception as e:
            raise _unreadable(self.path, e) from e

    def close(self) -> None:
        self.fh.close()


def _mono(y: np.ndarray) -> np.ndarray:
    """The channels of a file averaged, as file_load does it."""
    if not np.all(np.isfinite(y)):
        raise _Unread("it has samples that are not finite (NaN or inf)")
    return y.mean(axis=1) if y.ndim == 2 else y


def _opened(clips: Sequence, i: int, sr: Optional[float],
            again: bool = False) -> Union[_InMemory, _OnDisk]:
    """Clip *i* as one channel of float32, to read parts of. What is wrong with a file is not
    said *again*."""
    if sr is not None:
        try:
            y = in_float32(channels_last(as_float(clips[i], 'find_repeats', FeatureError),
                                         'find_repeats', FeatureError),
                           'find_repeats', FeatureError)
            finite(y, 'find_repeats', FeatureError)
        except FeatureError as e:
            raise FeatureError(f"find_repeats(): clips[{i}]: "
                               f"{str(e).split('(): ', 1)[-1]}") from None
        return _InMemory(y.mean(axis=1) if y.ndim == 2 else y, sr)
    path = Path(clips[i])
    fh = _open_for_parts(path)
    if fh is not None:
        return _OnDisk(fh, path)
    with _reading(path), contextlib.closing(_source(path)) as source:
        if not again:
            source.warn()
        source.go(0)
        parts = []
        while not parts or len(parts[-1]):
            parts.append(_mono(source.after(source.room(0), max(1, _BLOCK // source.channels))))
        if not again:
            source.warn_last()
        return _InMemory(np.concatenate(parts), source.rate)


def _hashes(y: np.ndarray, powers: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    """A 64-bit hash of the 64 samples from each one on, all in one pass: the rolling hash
    of Karp and Rabin (1987), as differences of one running sum."""
    # + 0, or -0 hashes to something else than the 0 it is equal to
    x = (y + np.float32(0)).view(np.uint32).astype(np.uint64) + np.uint64(1)
    total = np.concatenate((np.zeros(1, np.uint64), np.cumsum(x * powers[:len(x)])))
    h = (total[_HASHED:] - total[:-_HASHED]) * inverse[:len(x) - _HASHED + 1]
    # the lower bits of it hold next to nothing of 16-bit samples: mix the upper ones in
    h ^= h >> np.uint64(29)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    return h ^ (h >> np.uint64(32))


def _powers(base: int, n: int) -> np.ndarray:
    """1, *base*, its square and so on, modulo 2 ** 64."""
    powers = np.full(n, base, dtype=np.uint64)
    powers[0] = 1
    return np.cumprod(powers)


def _equal_before(a, at_a: int, b, at_b: int) -> int:
    """How many samples before place *at_a* of *a* are those before *at_b* of *b*."""
    same, size = 0, 4096
    while True:
        n = min(size, at_a - same, at_b - same)
        differ = np.flatnonzero(a.read(at_a - same - n, at_a - same)
                                != b.read(at_b - same - n, at_b - same))
        if len(differ) or not n:
            return same + (n - 1 - int(differ[-1]) if len(differ) else 0)
        same, size = same + n, min(4 * size, _BLOCK)


def _equal_after(a, at_a: int, b, at_b: int, most: Optional[int] = None) -> int:
    """How many samples from *at_a* of *a* on are those from *at_b* of *b* on, *most* of them
    at the most."""
    same, size = 0, 4096 if most is None else most
    while True:
        x, y = a.read(at_a + same, at_a + same + size), b.read(at_b + same, at_b + same + size)
        n = min(len(x), len(y))
        differ = np.flatnonzero(x[:n] != y[:n])
        if len(differ) or not n:
            return same + (int(differ[0]) if len(differ) else 0)
        same, size = same + n, min(4 * size, _BLOCK)
        if same == most:
            return same


def _changes_enough(clip, start: int, stop: int) -> bool:
    """Do the samples from *start* to *stop* change value :data:`_CHANGES` times?"""
    changes = 0
    for at in range(start, stop, _BLOCK):
        y = clip.read(at, min(at + _BLOCK + 1, stop))
        changes += int(np.count_nonzero(y[1:] != y[:-1]))
        if changes >= _CHANGES:
            return True
    return False


class _Tables:
    """What the indices of all rates share: 22 MB, and a folder may have as many rates as it
    has files."""

    def __init__(self) -> None:
        self.powers = self.inverse = np.zeros(0, np.uint64)
        self.marked = np.zeros(1 << _BITS, dtype=bool)

    def reach(self, n: int) -> None:
        """Have the powers up to *n*."""
        if len(self.powers) < n:
            self.powers = _powers(_BASE, n)
            self.inverse = _powers(pow(_BASE, -1, 2 ** 64), n)


class _Passages:
    """Passages ``(clip, start, start in this one, length)`` by where in this one they are. A
    long recording can have thousands, and each new one is held against those around it only."""

    def __init__(self, least: int):
        self.width = max(least, 4096)       # any less, and a long one is in very many cells
        self.cells: Dict[int, List[Tuple[int, int, int, int]]] = {}

    def add(self, passage: Tuple[int, int, int, int]) -> None:
        _, _, start, n = passage
        for cell in range(start // self.width, (start + n - 1) // self.width + 1):
            self.cells.setdefault(cell, []).append(passage)

    def near(self, place: int) -> Sequence[Tuple[int, int, int, int]]:
        """Those over *place*, and a few that are not."""
        return self.cells.get(place // self.width, ())


class _Index:
    """Hashes of the clips of one rate, and where each of them is.

    A passage of *least* samples has *step* places where 64 of its samples begin. Of every
    *step* places in a row one is kept, and in a later clip every place is looked up, so a
    passage meets a place that was kept wherever it lies in either clip. This is winnowing
    (Schleimer, Wilkerson and Aiken, 2003): the place kept is the one that ranks first by what
    it holds, so the same sound has the same places kept each time it comes round. The
    liveliest rank first here, because 64 samples of silence are those of any other silence.
    One is not kept at all where the same 64 samples are less than *least* away from it in its
    own clip: it is part of a silence, a tone or a hum.
    """

    def __init__(self, least: int, tables: _Tables):
        self.least, self.step = least, least - _HASHED + 1
        self.block = max(_BLOCK, 2 * least)
        self.tables = tables
        tables.reach(self.block + 3 * least)
        self.kept: Dict[int, List[Tuple[int, int]]] = {}        # hash: (clip, place)

    def _look_up(self, clip, tick: Callable[[], None]
                 ) -> Tuple[Dict[int, List[int]], Dict[int, array]]:
        """The places of *clip* to keep, by hash, and the places of every hash that was kept
        before that one, of it or of an earlier clip. *tick* is called after each block but the
        last."""
        own: Dict[int, List[int]] = {}
        # 8 bytes each: in noise under one step nearly every sample is one of them
        places: Dict[int, array] = {}
        marked = self.tables.marked.copy()
        # *begin* is where in the clip y begins, *last* the place kept last, *ahead* the first
        # place that was not held against it yet, and all before *done* was looked up
        y, begin, read, done = np.zeros(0, np.float32), 0, 0, 0
        last, ahead = -1, self.step - 1
        soon = False                # did a place that ranked first come round too soon?
        while True:
            block = clip.read(read, read + self.block)
            read += len(block)
            more = len(block) == self.block
            y = np.concatenate((y, block))
            n = len(y) - _HASHED + 1
            if n < 1:
                return own, places
            h = _hashes(y, self.tables.powers, self.tables.inverse)
            # how often the 64 change value, as a power of 2: told more finely, a sound that
            # begins would have a place kept for every sample of it that comes into view
            total = np.concatenate(([0], np.cumsum(y[1:] != y[:-1])))
            lively = np.frexp(total[_HASHED - 1:] - total[:n])[1].astype(np.uint64)
            rank = (lively << np.uint64(58)) | (h >> np.uint64(6))
            # a place is judged once the *least* places after it are here
            stop = begin + n - (self.least if more else 0)
            chosen = self._choose(rank, h, begin, last, ahead, stop) if not soon else None
            if chosen is None:
                soon = True
                rank[self._comes_round(h)] = 0
                chosen = self._choose(rank, None, begin, last, ahead, stop)
            kept, last, ahead = chosen
            for place in kept:
                key = h[place - begin]
                own.setdefault(int(key), []).append(place)
                marked[int(key) & (len(marked) - 1)] = True

            at = np.flatnonzero(marked[(h & np.uint64(len(marked) - 1)).astype(np.int64)])
            at = at[(at >= done - begin) & (at < stop - begin)]
            for key, place in zip(h[at].tolist(), (begin + at).tolist()):
                # the first place of a hash has none before it in this clip
                if key in self.kept or own.get(key, (place,))[0] != place:
                    places.setdefault(key, array('q')).append(place)
            if not more:
                return own, places
            tick()
            # what comes next is held against the *least* places before it
            y, begin, done = y[max(last + 1 - self.least - begin, 0):], \
                max(last + 1 - self.least, begin), stop

    def _choose(self, rank: np.ndarray, h: Optional[np.ndarray], begin: int, last: int,
                ahead: int, stop: int) -> Optional[Tuple[List[int], int, int]]:
        """The places to keep after *last*, up to *stop*, then *last* and *ahead* for the next
        time. None where one of them comes round too soon, unless *h* is None."""
        kept = []
        while True:
            # the place kept last will do until one that ranks before it comes within reach, or
            # until it is out of reach itself
            first = rank[last - begin] if last >= 0 else 0
            better = np.flatnonzero(rank[ahead - begin:min(last + self.step, stop) - begin]
                                    > first) if last >= 0 else ()
            if len(better):
                last = ahead + int(better[0])
                ahead = last + 1
            elif last + self.step < stop:
                reach = rank[last + 1 - begin:last + 1 + self.step - begin]
                ahead = last + self.step + 1
                last = ahead - 1 - int(np.argmax(reach[::-1]))
            else:
                return kept, last, max(ahead, min(last + self.step, stop))
            at = last - begin
            if rank[at]:
                if h is not None and np.count_nonzero(
                        h[max(at - self.least + 1, 0):at + self.least] == h[at]) > 1:
                    return None
                kept.append(last)

    def _comes_round(self, h: np.ndarray) -> np.ndarray:
        """Which hashes are there again less than *least* places away."""
        order = np.argsort(h, kind='stable')
        near = (h[order[1:]] == h[order[:-1]]) & (np.diff(order) < self.least)
        again = np.zeros(len(h), dtype=bool)
        again[order[1:][near]] = again[order[:-1][near]] = True
        return again

    def add(self, j: int, clip, opened: Callable, tick: Callable[[], None]
            ) -> List[Tuple[int, int, int, int]]:
        """Clip *j*'s passages that it has from an earlier clip or an earlier part of itself,
        ``(clip, start, start in j, length)``; then its own hashes are kept for the next."""
        own, places = self._look_up(clip, tick)
        for key, at in own.items():
            self.kept[key] = (self.kept.get(key, []) + [(j, q) for q in at])[:_MOST]
            self.tables.marked[key & (len(self.tables.marked) - 1)] = True
        # by the earlier place, then by the later one. One at a time: in noise under one step
        # there are 16 for nearly every sample
        firsts = sorted((i, q, key) for key in places for i, q in self.kept[key])
        matches = ((i, q, p) for i, q, key in firsts for p in places[key] if (i, q) < (j, p))
        looked: Dict[int, int] = {}                     # distance: up to where
        enough = _OFTEN
        long, around = [], _Passages(self.least)
        other, of = clip, j
        try:
            for count, (i, q, p) in enumerate(matches, 1):
                if not count % _OFTEN:
                    tick()
                if i != of:
                    if other is not clip:
                        other.close()
                    # the last one is let go of before the next is decoded
                    other, of, looked = clip, j, {}
                    if i != j:
                        other, of = opened(i), i
                if p < looked.get(p - q, 0):
                    continue
                if len(looked) > enough:                # those behind this place are done with
                    looked = {apart: end for apart, end in looked.items() if end - apart > q}
                    enough = 2 * len(looked) + _OFTEN
                start = p - _equal_before(other, q, clip, p)
                # a loop is equal to itself at every number of rounds. One that begins within a
                # passage from an earlier place and does not go on after it is part of it
                stop = next((s + n for k, f, s, n in around.near(p)
                             if s <= start and p < s + n and (k, f) <= (i, start - p + q)), None)
                if stop is None or _equal_after(other, stop - p + q, clip, stop, 1):
                    stop = p + _equal_after(other, q, clip, p)
                    if stop - start >= self.least and _changes_enough(clip, start, stop):
                        long.append((i, start - p + q, start, stop - start))
                        around.add(long[-1])
                looked[p - q] = stop
        finally:
            if other is not clip:
                other.close()

        found, around = [], _Passages(self.least)
        for passage in sorted(long):
            _, _, p, n = passage
            if not any(s <= p and p + n <= s + m for _, _, s, m in around.near(p)):
                found.append(passage)
                around.add(passage)
        return sorted(found, key=lambda passage: passage[2])


def find_repeats(clips: Sequence[Union[np.ndarray, PathLike]], sr: Optional[int] = None, *,
                 min_seconds: float = 0.5,
                 progress: Optional[Callable[[int, int, Optional[Path]], None]] = None
                 ) -> List[Repeat]:
    """The passages that are in *clips* twice, sample for sample, in one clip or in two.

    New in 5.3, and may still change in the next minor version.

    >>> rng = np.random.default_rng(0)
    >>> one, two = 0.1 * rng.standard_normal((2, 32000))
    >>> two[4000:20000] = one[8000:24000]
    >>> kudio.find_repeats([one, two], 16000)
    [Repeat(first=0, first_start=0.5, second=1, second_start=0.25, duration=1.0)]

    The clips are taken in the order given, and a passage is told where it comes round, against
    the earliest place that has it. The two places need not be lined up in any way. A recorder
    that got stuck and wrote one buffer over and over is told as one long passage.

    Two things are equal without having been copied, and are left out. One is what comes round
    sooner than *min_seconds* in the same clip: silence, a hum, a test tone. A buffer of 20 ms
    that was written over and over is left out with them, unless *min_seconds* is less than
    that. A tone a program made can take longer to come round, and then it is told: one of
    997 Hz at 48 kHz takes a second. The other is a passage that changes from one sample to the
    next fewer than 64 times, as half a second does in a recording whose noise stays under one
    16-bit step.

    It does not find a copy whose samples are other numbers: one that was resampled, made
    louder or quieter, or stored as MP3. Files of different rates are not held against each
    other. A clip shorter than *min_seconds* is not told even where all of it is a copy. The
    channels of a clip are averaged first, so neither a passage that is repeated in one of them
    only is found, nor one in channels that cancel each other out. And of 64 samples that are in
    more than 16 places, only the first 16 are looked at. A passage in which every sound is
    also in more than 16 earlier places is told in pieces, against those places, as far as the
    pieces are *min_seconds* long. Of clips whose noise is 0.13 of a 16-bit step, nearly all 0,
    even whole copies are missed. For names that are in a list twice there is
    :func:`~kudio.util.tools.find_duplicate`.

    WAV, AIFF and FLAC files are read a piece at a time, and what is kept of each is about two
    hashes every *min_seconds*, so many hours of them can be gone through. An MP3, an Ogg,
    anything that takes ffmpeg, a WAV or FLAC whose header does not say how long it is, and a
    FLAC that ends before its header says are decoded whole, one or two at a time: 0.7 GB for an
    hour at 48 kHz, and twice that while one is put together.

    :param clips: a list of arrays, ``(frames,)`` or ``(frames, channels)``, or a list of
        paths. For the files of a folder, sort them into the order they were recorded in.
    :param sr: the rate of the arrays, in Hz. A file has its own.
    :param min_seconds: the shortest passage to tell, 128 samples or more. The memory grows with
        it: at 48 kHz it is 120 MB for 0.5 s, 240 MB for 10 s and 660 MB for 30 s. What is
        kept of the clips grows as it gets shorter: 4 MB an hour at 48 kHz for 0.5 s, 190 MB
        for 0.01 s. A short one is slow on a recording whose noise stays under one 16-bit
        step: two minutes of that at 16 kHz took 19 s with 0.02 s.
    :param progress: optional ``callback(done, total, path)``: how many clips are done, and the
        path of the one that is being looked at, None for an array. It is called after each
        clip, and now and then in a long one, with the same *done*. What it raises ends the
        run, and what was found until then is lost.
    :returns: a list of :class:`Repeat`, by the clip that repeats and the place in it.
    :raises FeatureError: for *clips* that are not one list of arrays or of paths, arrays
        without *sr*, paths with it, an array with samples that are not finite, and a
        *min_seconds* under 128 samples or over 2,097,152 of them, 43 s at 48 kHz.
    :raises AudioIOError: for a file that is not there, cannot be read, or has samples that
        are not finite. It says which.
    """
    if not isinstance(clips, (list, tuple)):
        one = "one path" if isinstance(clips, (str, os.PathLike)) else type(clips).__name__
        raise FeatureError(f"find_repeats(): clips is a list of arrays or a list of paths, "
                           f"got {one}")
    seconds = within(min_seconds, 'min_seconds', 'find_repeats', FeatureError, above=0,
                     of=' of seconds')
    _progress(progress, 'find_repeats')
    paths = [isinstance(clip, (str, os.PathLike)) for clip in clips]
    if any(paths):
        if not all(paths):
            raise FeatureError("find_repeats(): clips holds both paths and arrays; load the "
                               "files first, or save the arrays")
        if sr is not None:
            raise FeatureError("find_repeats(): sr= is for arrays, a file has its own rate")
        clips = given_path(clips, 'clips', 'find_repeats')
        for path in clips:                  # before hours are spent on the ones ahead of it
            gone = EMPTY if empty(path) else _nothing_to_read(path)
            if gone:
                raise AudioIOError(f"Could not read audio file: {path} ({gone})")
    elif clips and sr is None:
        raise FeatureError("find_repeats(): arrays of samples need sr=")
    if sr is not None:
        sr = sample_rate(sr, 'find_repeats', FeatureError)

    indices: Dict[float, _Index] = {}
    tables = _Tables()
    found: List[Repeat] = []
    for j in range(len(clips)):
        path = Path(clips[j]) if paths[j] else None

        def tell(done: int) -> None:
            if progress is not None:
                progress(done, len(clips), path)

        clip = _opened(clips, j, sr)
        try:
            if isinstance(clip, _OnDisk):
                _warn_cut(clip.path, clip.frames, clip.sr)
            least = _at_least(seconds, clip.sr)
            of = f", the rate of {path}" if path else ""
            if least < _SHORTEST:
                raise FeatureError(f"find_repeats(): min_seconds={seconds:g} is only {least} "
                                   f"sample(s) at {clip.sr:g} Hz{of}, and a passage takes "
                                   f"{_SHORTEST} or more; unless that rate is wrong, set "
                                   f"min_seconds to {_SHORTEST / clip.sr:.3g} or more")
            if clip.frames >= least:
                if least > _LONGEST:
                    most = math.floor(1000 * _LONGEST / clip.sr) / 1000
                    raise FeatureError(f"find_repeats(): min_seconds={seconds:g} is {least} "
                                       f"samples at {clip.sr:g} Hz{of}, and a passage takes "
                                       f"{_LONGEST} at the most; unless that rate is wrong, set "
                                       f"min_seconds to {most:.3f} or less")
                if clip.sr not in indices:
                    indices[clip.sr] = _Index(least, tables)
                found += [Repeat(i, q / clip.sr, j, p / clip.sr, n / clip.sr) for i, q, p, n in
                          indices[clip.sr].add(j, clip, lambda i: _opened(clips, i, sr, True),
                                               lambda: tell(j))]
        finally:
            clip.close()
        del clip                            # before the next one is decoded
        tell(j + 1)
    return found
