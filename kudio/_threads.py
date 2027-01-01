# -*- coding: utf-8 -*-
"""The threads a call of :func:`~kudio.srmr` or :func:`~kudio.ncm` spreads its bands
over, and one of :func:`~kudio.siib` with kudio-fast 0.3 or later its channels.

Each band goes through a filter and a Fourier transform of the whole clip, both of
which scipy works out with the interpreter's lock let go, so threads are enough to
run several at once. A band is the same calls in the same order on any thread, and
the score the same to the bit. siib's channels go to kudio-fast, which shares them
out among threads of its own and counts each the same on any of them.

``KUDIO_THREADS`` is the most threads one call starts. It says nothing to numpy's BLAS
library, which has variables of its own, nor to the *jobs* of a function, which are
processes. Not set, a call takes four, or as many as there are CPUs for the process
where those are fewer, and for srmr and ncm fewer yet for a long clip, by
:data:`_MORE`. In a process multiprocessing started, kudio's own workers among them,
it takes one: there are others like it, and they have the CPUs between them.
"""
from __future__ import annotations

import contextvars
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, List, Optional, Sequence

import numpy as np

__all__ = ['spread', 'told']

#: threads for a call that was not told
_USUAL = 4
#: what those may take beyond one thread's memory, in bytes: 4 threads up to 144 s at
#: 16 kHz, 3 up to 217 s and 2 up to 434 s
_MORE = 10 ** 9
#: what one thread more takes, in float64 arrays as long as the clip. The most it was at
#: 90 s, for a clip whose length is a prime, under scipy 1.18: 18.1 for the second thread,
#: 17.3 each for three more than one. Lengths an FFT likes take 4
_ARRAYS = 18


def spread(fn: Callable[[Any], Any], items: Sequence[Any], samples: int) -> List[Any]:
    """``[fn(item) for item in items]``, where each works on the whole of a clip of
    *samples*. The first item to fail raises here what it raised, and numpy's error
    state and the context are the caller's in every thread."""
    threads = min(_threads(samples), len(items))
    if threads > 1:
        errors = dict(np.geterr(), call=np.geterrcall())

        def run(item):
            with np.errstate(**errors):     # numpy 1 keeps it by thread, not in the context
                return fn(item)

        answers = []
        pool = ThreadPoolExecutor(threads)
        try:
            try:
                for item in items:
                    answers.append(pool.submit(contextvars.copy_context().run, run, item))
            except RuntimeError:            # no thread to be had, or Python is on its way out
                answers.clear()
            if answers:
                return [answer.result() for answer in answers]
        finally:
            pool.shutdown(cancel_futures=True)
            answers.clear()                 # an error holds this frame, and they hold the error
    return [fn(item) for item in items]


def told() -> Optional[int]:
    """What KUDIO_THREADS says; None where it is not set."""
    given = os.environ.get('KUDIO_THREADS', '')
    word = given.strip()
    if not word:
        return None
    if not (word.isascii() and word.isdigit() and int(word)):
        raise ValueError(f"KUDIO_THREADS={given!r}: takes a whole number of threads, "
                         f"1 or more")
    return int(word)


def _threads(samples: int = 0) -> int:
    """How many threads a call on a clip of *samples* takes; 0 for a call whose
    threads hold next to nothing of their own, siib's, which takes the same for
    any length."""
    number = told()
    if number is not None:
        return number
    from multiprocessing import parent_process
    if parent_process() is not None:
        return 1
    return min(_USUAL, _cpus(), 1 + _MORE // (_ARRAYS * 8 * max(samples, 1)))


def _cpus() -> int:
    """The CPUs this process may run on, which can be fewer than there are."""
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    if os.name == 'nt':
        import ctypes
        ours, all_of_them = ctypes.c_size_t(), ctypes.c_size_t()
        this = ctypes.c_void_p(-1)                  # what GetCurrentProcess() returns
        if ctypes.WinDLL('kernel32').GetProcessAffinityMask(this, ctypes.byref(ours),
                                                            ctypes.byref(all_of_them)):
            # 0 for a process in more than one group of 64 CPUs
            return bin(ours.value).count('1') or os.cpu_count() or 1
    return os.cpu_count() or 1
