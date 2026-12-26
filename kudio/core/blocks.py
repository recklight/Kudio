# -*- coding: utf-8 -*-
"""A file read a block at a time, for recordings too long to hold.

:func:`kudio.file_load` puts the whole file in memory: 1.4 GB for an hour of stereo at
48 kHz. A check that only looks at a second or a minute at a time does not need that.
"""
from __future__ import annotations

import contextlib
import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from kudio._numbers import within
from kudio._paths import EMPTY, empty, given_path
from kudio.core._policy import warn
from kudio.core.io import PathLike, _reading, _source
from kudio.exceptions import AudioIOError

__all__ = ['Block', 'file_blocks']


@dataclass(frozen=True, eq=False)
class Block:
    """A stretch of a file, from :func:`file_blocks`.

    New in 5.3, and may still change in the next minor version.

    :param samples: float32, ``(frames,)`` for a mono file and ``(frames, channels)`` for
        any other, as ``file_load(path, mono=False)`` gives them. The margins are in it.
    :param sr: the rate, in Hz.
    :param offset: which sample of the file ``samples[0]`` is, counted from 0.
    :param before: how many samples at the start are margin, and belong to the block before.
    :param after: how many at the end are margin, and belong to the block after.
    """

    samples: np.ndarray
    sr: int
    offset: int
    before: int
    after: int

    @property
    def own(self) -> np.ndarray:
        """The samples without the margins. ``samples[before:-after]`` is empty in the last
        block, where *after* is 0."""
        return self.samples[self.before:len(self.samples) - self.after]


def file_blocks(path: PathLike, *, seconds: float = 60.0, margin: float = 0.0,
                start: float = 0.0, end: Optional[float] = None) -> Iterator[Block]:
    """The samples of a file in blocks, at its own rate, one after the other.

    New in 5.3, and may still change in the next minor version.

    >>> tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(40000) / 16000)
    >>> kudio.save_wave("take.wav", tone, 16000)
    >>> for block in kudio.file_blocks("take.wav", seconds=1, margin=0.1):
    ...     print(block.offset, len(block.samples), block.before, block.after)
    0 14933 0 1600
    11733 16533 1600 1600
    25066 14934 1600 0

    The ``own`` samples of the blocks, joined, are what ``file_load(path, mono=False)`` gives,
    sample for sample, in every format it reads. The exception is an MP3 that does not say how
    many frames it has, or gives too few, as two files joined into one do. libsndfile then
    stops where it takes the end to be, 13.7 s into a file of 30 s; here such a file is read
    to its end. And where the header gives 0 frames, as ffmpeg leaves it when it is stopped,
    ``file_load`` also begins with what the encoder put before the sound, 529 samples of it or
    more. A place found here is then that much later in what ``file_load`` gives.

    A block takes *seconds* x rate x channels x 4 bytes: 23 MB for a minute of stereo at
    48 kHz, 737 MB for 64 channels, and with so many it is for you to ask for shorter ones.
    The block before is usually still there while the next one is read, so allow for two. An
    SDS and a 24-bit PAF, which hardly anything writes any more, are read whole before the
    first block. Of some of them libsndfile does not give the very end, fewer than 60 samples,
    and ``file_load`` does not have those either.

    Where the length is known the blocks are equally long, 50 s each in a file of 100 s, so
    that the last one is not a scrap of a few samples. Where it is not, as in a FLAC written
    to a pipe, each is *seconds* long and the last one is what is left.

    With *start* the samples are still those of the whole file, every one of them. PCM, float,
    mu-law, A-law and ADPCM are read from there. Anything else, MP3 and Ogg among them, has to
    be decoded from the beginning, because a decoder that starts in the middle gives other
    samples for a while. That took 2.3 s for an hour of MP3. So read a long one in one go
    rather than in parts that each begin at 0 again.

    A file that ends before its header says is read as far as it goes. There is a warning for
    a WAV, a FLAC, an MP3 whose header gives the number of its frames, and what is left to
    ffmpeg. There is none for an Ogg, an AIFF or any other: libsndfile takes what is there for
    the whole of it. One the decoder gives up on is an error at the block where it does; the
    blocks before it you have by then.

    The file is closed after the last block, or when you leave the loop. If you keep the
    iterator in a variable and stop early, call its ``close()``.

    :param path: the file to read, any that :func:`file_load` reads.
    :param seconds: the longest a block may be, its margins aside.
    :param margin: how many seconds more to give at either end of a block, for whatever has
        to see across its edges. There is less of it at the two ends of the file.
    :param start: where the first block begins, in seconds.
    :param end: where the last one ends, in seconds; None, the default, for the end of the
        file.
    :returns: an iterator over :class:`Block`. A file without samples gives none, and nor
        does a *start* past the end.
    :raises ValueError: for a time that is not a finite number, a *seconds* that is not above
        0, a *margin* or *start* below 0, and an *end* that is not after *start*.
    :raises AudioIOError: from the first block on, when there is no such file, it is a folder
        or empty, or it cannot be read.
    """
    path = given_path(path, 'path', 'file_blocks')
    seconds = within(seconds, 'seconds', 'file_blocks', above=0)
    margin = within(margin, 'margin', 'file_blocks', low=0)
    start = within(start, 'start', 'file_blocks', low=0)
    if end is not None:
        end = within(end, 'end', 'file_blocks', above=start)
    if empty(path):
        raise AudioIOError(f"Could not read audio file: {EMPTY}")
    return _blocks(Path(path), seconds, margin, start, end)


def _blocks(path: Path, seconds: float, margin: float, start: float,
            end: Optional[float]) -> Iterator[Block]:
    with _reading(path):
        source = _source(path)
    with contextlib.closing(source):
        source.warn()
        rate = source.rate
        # the largest float times a rate is inf, and that is no number of samples
        more, first, size = (round(min(t * rate, 2 ** 62)) for t in (margin, start, seconds))
        size = max(size, 1)
        last = math.inf if end is None or end * rate > 2 ** 62 else round(end * rate)
        span = min(last, math.inf if source.frames is None else source.frames) - first
        # so many samples in so many blocks
        span, blocks = (span, -(-span // size)) if 0 < span < math.inf else (size, 1)
        at = max(first - more, 0)             # the place in the file of the first sample held
        with _reading(path):
            source.go(at)
        held, told = source.room(0), False
        for i in itertools.count():
            begin = first + i * span // blocks
            finish = min(first + (i + 1) * span // blocks, last)
            if begin >= last:
                break
            with _reading(path):
                samples = source.after(held, finish + more - at)
            got = len(samples)
            if at + got <= begin:
                break
            new = samples[len(held):]
            # the largest and the smallest say it without an array as long as the block
            if not told and new.size and not np.all(np.isfinite((new.max(), new.min()))):
                told = True
                _warn_first_not_finite(path, samples, at, rate)
            finish = min(finish, at + got)
            keep = max(finish - more, 0)
            # a copy: whoever gets the block may write into it
            held = samples[keep - at:].copy()
            yield Block(samples, rate, at, begin - at, at + got - finish)
            at = keep
        source.warn_last()


def _warn_first_not_finite(path: Path, samples: np.ndarray, at: int, rate: int) -> None:
    bad = ~np.isfinite(samples)
    place = at + int(np.argmax(bad.any(axis=1) if bad.ndim == 2 else bad))
    warn(f"{path}: it has samples that are not finite (NaN or inf), the first at "
         f"{place / rate:.2f} s. This is a corrupt file, not a quiet one -- anything measured "
         f"from it comes back nan or -inf. Repair the clip or drop it from the set.")
