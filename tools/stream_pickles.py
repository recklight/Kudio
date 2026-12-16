# -*- coding: utf-8 -*-
"""Streams pickled part way through by a released kudio, for
tests/test_stream_pickles.py.

Run it once with each release that is to be read back, under numpy 1.24, the
oldest kudio takes: numpy 2 pickles its arrays under ``numpy._core``, which
numpy 1.24 has not got, so a file written there would not load where kudio
still runs on numpy 1. The release can be installed, or an export of its tag
put on PYTHONPATH::

    mkdir /tmp/kudio-5.0.0
    git archive v5.0.0 | tar -x -C /tmp/kudio-5.0.0
    PYTHONPATH=/tmp/kudio-5.0.0 python tools/stream_pickles.py

A file that is already there is not written over. The tests hold the
releases to these files, and a run with another kudio on the path than the
one meant would put its own streams under the release's name. To write one
again, delete it first, or give another folder as the one argument.

Each file is one pickle, protocol 4, of a dict: the stream after ``head``,
``rest`` to feed it next, ``goes_on``, what the release itself gave for
``rest`` and ``flush()``, and how the stream was made. It goes to
tests/data/stream-<version>-<method>-<noise>[-hop<hop>].pkl. The audio is in
the file rather than drawn again from a seed, so a change in numpy's random
streams cannot change what the test feeds.
"""
from __future__ import annotations

import pickle
import platform
import sys
from pathlib import Path

import numpy as np

import kudio

SR = 16000
HEAD, REST = 2048, 1024
#: method, noise tracker, and any other StreamEnhancer settings. OM-LSA is not
#: among them: its gain is a closure, which pickle does not take.
STREAMS = [
    ('wiener', 'mcra', {}),
    ('mmse_stsa', 'minimum', {}),
    ('logmmse', 'initial', {}),
]
#: 5.0.0 only: Hann at a hop of half its length, where 5.0.1 changed the
#: normalisation. The window's squares do not add up to one number there,
#: as they do at a quarter, and 5.0.0 divided by one number.
BEFORE_5_0_1 = [('logmmse', 'mcra', {'hop_length': 256})]


def audio() -> np.ndarray:
    """A tenth of a second of noise, then a voiced syllable fading in over it,
    float32."""
    n = HEAD + REST
    t = np.arange(n) / SR
    voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) / 4
    voice *= np.clip((t - 0.1) * 20, 0, 1)
    noise = 0.05 * np.random.default_rng(5).standard_normal(n)
    return (voice + noise).astype(np.float32)


def name_of(method: str, noise: str, kwargs: dict) -> str:
    name = f"stream-{kudio.__version__}-{method}-{noise}"
    if 'hop_length' in kwargs:
        name += f"-hop{kwargs['hop_length']}"
    return name


def main(out: Path) -> None:
    streams = STREAMS + (BEFORE_5_0_1 if kudio.__version__ == '5.0.0' else [])
    there = [f"{name_of(*s)}.pkl" for s in streams if (out / f"{name_of(*s)}.pkl").exists()]
    if there:
        raise SystemExit(f"{', '.join(there)} already in {out}: the tests hold kudio "
                         f"{kudio.__version__} to them, so they are not written over. "
                         f"Delete them first to write them again, or give another folder: "
                         f"python tools/stream_pickles.py FOLDER")
    y = audio()
    head, rest = y[:HEAD], y[HEAD:]
    out.mkdir(parents=True, exist_ok=True)
    for method, noise, kwargs in streams:
        stream, twin = (kudio.StreamEnhancer(SR, method, noise=noise, **kwargs)
                        for _ in range(2))
        for s in (stream, twin):
            s.process(head)
        goes_on = np.concatenate([twin.process(rest), twin.flush()])
        record = {
            'kudio': kudio.__version__, 'numpy': np.__version__,
            'python': platform.python_version(),
            'sr': SR, 'method': method, 'noise': noise, 'kwargs': kwargs,
            'head': head, 'rest': rest, 'stream': stream, 'goes_on': goes_on,
        }
        path = out / f"{name_of(method, noise, kwargs)}.pkl"
        path.write_bytes(pickle.dumps(record, protocol=4))
        print(f"{path.name}: {path.stat().st_size} bytes")


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1
         else Path(__file__).resolve().parents[1] / 'tests' / 'data')
