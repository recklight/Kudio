# -*- coding: utf-8 -*-
"""Check kudio's STOI and ESTOI (kudio/core/_stoi.py) against pystoi as it
stands, noise and all, and what each does with a pair that has too little
speech left once its silent frames are out.

Run it from anywhere; it imports the kudio of the checkout it sits in::

    python tools/validation/stoi.py

It needs pystoi (MIT; I ran 0.4.1) and exits with 2, having compared nothing,
without it. tests/test_against_pystoi.py holds kudio to pystoi with pystoi's
noise put to zeros, where the two agree to the bit; this script keeps the
noise, which pystoi's ESTOI draws from numpy's global random state before each
of its two normalisations, and so measures how far pystoi moves from one call
to the next and how far kudio, which leaves the noise out, sits from it. The
global state is seeded once at the start, so a run gives the same numbers.

What it checks:

1. STOI and ESTOI, 20 calls of pystoi on each pair: 24 pairs whose pauses lie
   on a noise floor (8, 16, 22.05 and 48 kHz, 2, 3 and 4 s, two seeds) and 24
   whose clean side is digitally silent in its pauses (the same rates and
   lengths, float32 and float64). STOI has to be pystoi's to the bit; for
   ESTOI it prints the largest spread of pystoi's own calls and the largest
   distance from kudio's value to any of them, and holds the figures the
   validation page gives for them to the places it gives them to.
2. Half-silent pairs of 0.5 s at 8, 16, 22.05 and 48 kHz, which leave fewer
   than 30 frames: pystoi warns and gives 1e-5, kudio.score warns and gives
   nan, for STOI and ESTOI.

It prints the largest differences and exits with 1 if one is past its
tolerance. The run takes about 15 seconds.

Reference: C. H. Taal, R. C. Hendriks, R. Heusdens and J. Jensen, "An
algorithm for intelligibility prediction of time-frequency weighted noisy
speech", IEEE Trans. Audio, Speech, Lang. Process. 19(7), pp. 2125-2136, 2011;
J. Jensen and C. H. Taal, "An algorithm for predicting the intelligibility of
speech masked by modulated noise maskers", IEEE/ACM Trans. Audio, Speech, Lang.
Process. 24(11), pp. 2009-2022, 2016.
"""
from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import kudio  # noqa: E402
from kudio.core import _stoi  # noqa: E402

try:
    import pystoi
except ImportError:
    pystoi = None

RATES = (8000, 16000, 22050, 48000)
CALLS = 20

#: (check, cases, largest difference, tolerance)
RESULTS = []


def report(check, cases, diff, tolerance):
    RESULTS.append((check, cases, diff, tolerance))


def said(what, value, got):
    """A figure the validation page gives as "up to", held to its two places:
    a run may come in under it, since numpy releases round pystoi's arithmetic
    differently (the spread on a noise floor is 1.1e-16 with numpy 2.5 and
    1.4e-16 with 1.24), but not over."""
    places = 1 - int(math.floor(math.log10(value)))
    report(f'{what}: said up to {value:.1e}, got {got:.2e}', 1, max(got - value, 0.0),
           0.5 * 10.0 ** -places)


def theirs(x, y, sr, extended):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return pystoi.stoi(x, y, sr, extended=extended)


def floor_pair(sr, seconds, seed):
    """The pair of tests/test_against_pystoi.py: a tone in bursts over a floor
    40 dB down, and the same with noise 10 dB under the tone."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * np.clip(np.sin(2 * np.pi * 3 * t), 0, 1)
         + 0.01 * rng.standard_normal(t.size))
    return x, x + 0.1 * rng.standard_normal(t.size)


def silent_pairs():
    """Bursts whose pauses are digital silence, and the same under noise."""
    rng = np.random.default_rng(1)
    for sr in RATES:
        for seconds in (2.0, 3.0, 4.0):
            for dtype in (np.float32, np.float64):
                t = np.arange(int(seconds * sr)) / sr
                clean = (0.3 * np.sin(2 * np.pi * 180 * t)
                         * np.clip(np.sin(2 * np.pi * 3 * t), 0, None)).astype(dtype)
                yield sr, clean, clean + (0.05 * rng.standard_normal(t.size)).astype(dtype)


def check_calls():
    floor = [(sr,) + floor_pair(sr, seconds, seed)
             for sr in RATES for seconds in (2.0, 3.0, 4.0) for seed in (1, 2)]
    out = {}
    for name, pairs in (('noise floor', floor), ('silent pauses', list(silent_pairs()))):
        spread = apart = stoi_apart = 0.0
        for sr, x, y in pairs:
            ours = _stoi.stoi(x, y, sr, True)
            calls = [theirs(x, y, sr, True) for _ in range(CALLS)]
            spread = max(spread, max(calls) - min(calls))
            apart = max(apart, max(abs(ours - c) for c in calls))
            stoi_apart = max(stoi_apart, abs(_stoi.stoi(x, y, sr, False) - theirs(x, y, sr, False)))
        report(f'STOI vs pystoi as it is, pauses on a {name}' if name == 'noise floor'
               else 'STOI vs pystoi as it is, digitally silent pauses', len(pairs), stoi_apart, 0.0)
        out[name] = (spread, apart, len(pairs))
        print(f"ESTOI, {len(pairs)} pairs with {name}, {CALLS} calls each: pystoi's own calls "
              f"part by up to {spread:.2e}; kudio sits {apart:.2e} from the farthest")
    spread, apart, _ = out['noise floor']
    said('ESTOI, noise floor: kudio from the farthest call', 8.3e-17, apart)
    said("ESTOI, noise floor: pystoi's own spread", 1.4e-16, spread)
    spread, apart, _ = out['silent pauses']
    said('ESTOI, silent pauses: kudio from the farthest call', 1.6e-13, apart)
    said("ESTOI, silent pauses: pystoi's own spread", 2.8e-13, spread)


def check_short():
    """Half of a 0.5 s pair silent: under 30 frames once the silence is out."""
    wrong = 0
    for sr in RATES:
        n = int(0.5 * sr)
        t = np.arange(n) / sr
        x = 0.3 * np.sin(2 * np.pi * 220 * t)
        x[n // 2:] = 0.0
        y = x + 0.01 * np.random.default_rng(3).standard_normal(n)
        for extended, name in ((False, 'stoi'), (True, 'estoi')):
            with warnings.catch_warnings(record=True) as heard:
                warnings.simplefilter('always')
                p = pystoi.stoi(x, y, sr, extended=extended)
            p_warned = bool(heard)
            with warnings.catch_warnings(record=True) as heard:
                warnings.simplefilter('always')
                k = kudio.score(x, y, sr, [name])[name]
            k_warned = bool(heard)
            ok = p == 1e-5 and p_warned and math.isnan(k) and k_warned
            wrong += not ok
            print(f"  {sr:5d} Hz {name:5}: pystoi {p!r}{' with a warning' if p_warned else ''}, "
                  f"kudio {k!r}{' with a warning' if k_warned else ''}")
    report('short pairs: pystoi 1e-5 and kudio nan, both warning (cases off)', 2 * len(RATES),
           float(wrong), 0.0)


def main():
    if pystoi is None:
        print("pystoi is not installed, and every check here needs it: pip install pystoi")
        return 2
    start = time.perf_counter()
    import scipy
    from importlib.metadata import version
    print(f"kudio {kudio.__version__} from {Path(kudio.__file__).parent}; pystoi "
          f"{version('pystoi')}; numpy {np.__version__}, scipy {scipy.__version__}, "
          f"Python {sys.version.split()[0]}\n")
    np.random.seed(0)                   # the global state pystoi's ESTOI draws from
    check_calls()
    print('\nHalf-silent pairs of 0.5 s:')
    check_short()
    failed = print_table()
    print(f"\n{time.perf_counter() - start:.0f} s; "
          + ("SOME DIFFERENCES ARE PAST TOLERANCE" if failed
             else "every difference within its tolerance"))
    return 1 if failed else 0


def print_table():
    """The table of every check; True if one is past its limit."""
    width = max(len(r[0]) for r in RESULTS)
    print(f"\n{'check':<{width}} {'cases':>5} {'max |diff|':>11} {'limit':>7}")
    failed = False
    for check, cases, diff, tolerance in RESULTS:
        over = diff > tolerance
        failed |= over
        limit = '-' if math.isinf(tolerance) else f'{tolerance:.1e}'.replace('.0e', 'e')
        print(f"{check:<{width}} {cases:>5} {diff:11.2e} {limit:>7}{'  PAST' if over else ''}")
    return failed


if __name__ == '__main__':
    from _exit import run
    run(main)
