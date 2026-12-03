# -*- coding: utf-8 -*-
"""Parallel batch processing helpers."""
from __future__ import annotations

from typing import Callable, Iterable, List, Optional

from kudio._numbers import count
from kudio._progress import tqdm
from kudio._workers import Workers

__all__ = ['map_waves']


def map_waves(fn: Callable, items: Iterable, workers: int = 1,
              desc: Optional[str] = None, chunksize: int = 1) -> List:
    """Apply *fn* to every item, optionally across ``workers`` processes.

    With ``workers <= 1`` runs sequentially (easier to debug); otherwise in as
    many processes, and on Windows before Python 3.13 in 31 at most, which is as
    many as the wait for them can hold. *fn* must be top-level (picklable) for
    ``workers > 1``.

    :param fn: called with each item.
    :param items: the items.
    :param workers: how many processes; 1 (the default) runs in this one.
    :param desc: the label of the progress bar, ``map_waves`` by default.
    :param chunksize: items handed to a process at a time, a whole number
        of 1 or more; checked whichever way it runs.
    :returns: what *fn* returned for each item, in the order of *items*.
    :raises ValueError: for a *chunksize* that is not one. -1 would hand every
        process nothing and come back as an empty list.
    :raises KudioError: when one of the processes dies.

    >>> kudio.map_waves(len, ['a', 'bb', 'ccc'])
    [1, 2, 3]
    """
    chunksize = count(chunksize, 'chunksize', 'map_waves', ValueError, ' of items')
    items = list(items)
    if workers and workers > 1 and len(items) > 1:
        with Workers(min(workers, len(items)), 'map_waves') as pool:
            return list(tqdm(pool.imap(fn, items, chunksize),
                             total=len(items), desc=desc or "map_waves"))
    return [fn(x) for x in tqdm(items, desc=desc or "map_waves")]
