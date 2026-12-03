# -*- coding: utf-8 -*-
"""Check kudio's loudness (kudio/core/loudness.py) against ITU-R BS.1770-4
worked out from its tables, and measure how far pyloudnorm reads from it and
where that comes from.

Run it from anywhere; it imports the kudio of the checkout it sits in::

    python tools/validation/loudness.py

It needs numpy and scipy, and pyloudnorm (MIT; I ran 0.2.0) for the rows that
compare with it, which are skipped and named without it. I ran it with
pyloudnorm 0.2.0 on Python 3.9.13 (numpy 1.24.4, scipy 1.10.1) and on
Python 3.13.9 (numpy 2.5.4, scipy 1.18.1), with the same output.

What it checks:

1. kudio.loudness at 48 kHz against BS.1770-4, Annex 1, written out here with
   nothing designed: the two biquads of Tables 1 and 2, blocks of 400 ms that
   start every 100 ms and end inside the clip, the gate at -70 LKFS and the
   one 10 LU under the gated mean. On syllables of a harmonic voice with
   pauses over a floor, white noise, a 1 kHz tone at -20 dBFS and a stereo
   pair.
2. pyloudnorm's integrated_loudness against kudio on 175 clips of 3 s, 25 at
   each of 8, 11.025, 16, 22.05, 32, 44.1 and 48 kHz: white and pink noise, a
   logarithmic chirp from 80 Hz to 0.4 of the rate, a linear chirp from 50 Hz
   to 0.45 of it, a 110 Hz impulse train, a harmonic tone on 140 Hz and a
   stereo pair of noises, each from seeds 0, 1 and 2; and tones at 60 Hz,
   100 Hz, 1 kHz and 3 kHz. It prints the gap, kudio minus pyloudnorm, by
   rate and by kind of clip, and holds the figures the validation page gives
   for it to the places it gives them to.
3. Where the gap comes from: the computation of 1 with pyloudnorm's two
   filters in place of the tables' and its blocks cut as pyloudnorm cuts
   them, against pyloudnorm itself, at every rate from 8 to 96 kHz; at
   11.025 kHz, where 100 ms is 1102.5 samples, how far the standard's blocks
   move it from pyloudnorm's; pyloudnorm's blocks over a clip run through the
   tables' filters against the computation of 1, at 48 kHz; and the gain of
   Table 2's high-pass at the top of the band against that of pyloudnorm's,
   at 48 kHz.

It prints the largest differences and exits with 1 if one is past its
tolerance. The run takes about 15 seconds.

Reference: ITU-R BS.1770-4, "Algorithms to measure audio programme loudness
and true-peak audio level", Annex 1, Tables 1 and 2 (2015).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import chirp, lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import kudio  # noqa: E402

try:
    import pyloudnorm
except ImportError:
    pyloudnorm = None

#: Table 1, the high shelf, and Table 2, the high-pass, of BS.1770-4 at 48 kHz
TABLE_FILTERS = (
    ((1.53512485958697, -2.69169618940638, 1.19839281085285),
     (1.0, -1.69065929318241, 0.73248077421585)),
    ((1.0, -2.0, 1.0),
     (1.0, -1.99004745483398, 0.99007225036621)),
)
#: channel weights: left, right, centre, then the two surrounds
WEIGHTS = (1.0, 1.0, 1.0, 1.41, 1.41)

RATES = (8000, 11025, 16000, 22050, 32000, 44100, 48000)
KINDS = ('white noise', 'pink noise', 'log chirp', 'linear chirp', 'impulse train',
         'harmonic tone', 'stereo noise')
TONES = (60.0, 100.0, 1000.0, 3000.0)
SECONDS = 3.0

#: (check, cases, largest difference, tolerance)
RESULTS = []


def report(check, cases, diff, tolerance):
    RESULTS.append((check, cases, diff, tolerance))


def skipped(what):
    report(f'{what}: skipped, no pyloudnorm', 0, 0.0, math.inf)


def said(what, value, got, places):
    """A figure the validation page gives, held to the places it gives it to."""
    report(f'{what}: said {value:.{places}f}, got {got:.{places + 2}f}', 1,
           abs(got - value), 0.5 * 10.0 ** -places)


# --- the computation of BS.1770-4 ----------------------------------------------

def bs1770(y, sr, filters=TABLE_FILTERS, pyloudnorm_blocks=False):
    """Gated loudness in LUFS, as Annex 1 has it, with *filters* a sequence of
    ``(b, a)`` run one after the other.

    The blocks are 400 ms long and start every 100 ms, both rounded to whole
    samples, as many as end inside the clip. With *pyloudnorm_blocks* they are
    cut as pyloudnorm's integrated_loudness cuts them instead: block j from
    int(0.4 (0.25 j) sr) to int(0.4 (0.25 j + 1) sr), round((T - 0.4) / 0.1) + 1
    of them, each summed and scaled by 1 / (0.4 sr). The two differ only where
    100 ms is not a whole number of samples, at 11.025 kHz."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, np.newaxis]
    for b, a in filters:
        y = lfilter(b, a, y, axis=0)
    channels = range(y.shape[1])
    if pyloudnorm_blocks:
        count = int(np.round((y.shape[0] / sr - 0.4) / (0.4 * 0.25))) + 1
        z = np.array([[(1.0 / (0.4 * sr))
                       * np.sum(y[int(0.4 * (j * 0.25) * sr):int(0.4 * (j * 0.25 + 1) * sr), c]
                                ** 2) for c in channels] for j in range(count)])
    else:
        block, step = round(0.4 * sr), round(0.1 * sr)
        z = np.array([[np.mean(y[s:s + block, c] ** 2) for c in channels]
                      for s in range(0, y.shape[0] - block + 1, step)])
    g = np.array(WEIGHTS[:y.shape[1]])
    level = -0.691 + 10.0 * np.log10(z @ g)
    above = level > -70.0
    relative = -0.691 + 10.0 * np.log10(z[above].mean(axis=0) @ g) - 10.0
    kept = z[above & (level > relative)]
    return float(-0.691 + 10.0 * np.log10(kept.mean(axis=0) @ g))


def pyloudnorm_filters(sr):
    """pyloudnorm's K-weighting at *sr*, as ``(b, a)`` pairs, its passband gain
    taken into b."""
    meter = pyloudnorm.Meter(sr)
    return [(stage.passband_gain * stage.b, stage.a) for stage in meter._filters.values()]


# --- the clips -------------------------------------------------------------------

def pink(n, rng):
    """Noise whose power falls 3 dB an octave, with no DC."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum[0] = 0.0
    spectrum[1:] /= np.sqrt(np.arange(1, spectrum.size))
    return np.fft.irfft(spectrum, n)


def clip(kind, sr, seed):
    rng = np.random.default_rng([sr, seed])
    n = int(SECONDS * sr)
    t = np.arange(n) / sr
    floor = 0.002 * rng.standard_normal(n)
    if kind == 'white noise':
        return 0.3 * rng.standard_normal(n)
    if kind == 'pink noise':
        y = pink(n, rng)
        return 0.3 * y / np.std(y)
    if kind == 'log chirp':
        return 0.4 * chirp(t, 80.0, t[-1], 0.4 * sr, method='logarithmic') + floor
    if kind == 'linear chirp':
        return 0.4 * chirp(t, 50.0, t[-1], 0.45 * sr) + floor
    if kind == 'impulse train':
        y = floor.copy()
        y[::int(sr / 110)] += 0.8
        return y
    if kind == 'harmonic tone':
        phases = 2 * np.pi * rng.random(int(0.45 * sr / 140))
        y = sum(np.sin(2 * np.pi * h * 140 * t + phases[h - 1]) / h
                for h in range(1, phases.size + 1))
        return 0.2 * y * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) + floor
    if kind == 'stereo noise':
        return np.stack([0.3 * rng.standard_normal(n), 0.1 * rng.standard_normal(n)], axis=1)
    raise ValueError(kind)


def tone(hz, sr):
    t = np.arange(int(SECONDS * sr)) / sr
    return (0.1 if hz == 1000.0 else 0.3) * np.sin(2 * np.pi * hz * t)


def clips(sr):
    """The 25 clips at *sr*, as ``(name, samples)``."""
    out = [(f'{kind}, seed {seed}', clip(kind, sr, seed))
           for kind in KINDS for seed in (0, 1, 2)]
    out += [(f'{hz:g} Hz tone', tone(hz, sr)) for hz in TONES]
    return out


def voice(sr=48000, seconds=5.0, seed=0):
    """Syllables of a harmonic voice, 0.25 s on and 0.15 s off, over a floor
    60 dB under the peak, so that the gates have pauses to take out."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    f0 = 120.0 + 30.0 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    y = sum(np.sin(h * phase) / h for h in range(1, 30))
    on = (t % 0.4) < 0.25
    y = 0.5 * y / np.max(np.abs(y)) * on
    return y + 5e-4 * rng.standard_normal(n)


# --- 1: kudio against the tables ---------------------------------------------------

def check_tables():
    sr = 48000
    rng = np.random.default_rng(7)
    n = int(5.0 * sr)
    signals = {
        'voice': voice(sr),
        'white noise': 0.3 * rng.standard_normal(n),
        '1 kHz tone at -20 dBFS': 0.1 * np.sin(2 * np.pi * 1000 * np.arange(n) / sr),
        'stereo pair': np.stack([voice(sr, seed=1), 0.1 * rng.standard_normal(n)], axis=1),
    }
    worst = max(abs(kudio.loudness(y, sr) - bs1770(y, sr)) for y in signals.values())
    report('kudio vs BS.1770-4 from its tables, 48 kHz (LU)', len(signals), worst, 1e-12)
    return worst


# --- 2: kudio against pyloudnorm ---------------------------------------------------

def check_pyloudnorm():
    """The gaps, kudio minus pyloudnorm, as ``{rate: [(name, gap), ...]}``."""
    gaps = {}
    for sr in RATES:
        meter = pyloudnorm.Meter(sr)
        gaps[sr] = [(name, kudio.loudness(y, sr) - meter.integrated_loudness(y))
                    for name, y in clips(sr)]
    print('\nkudio minus pyloudnorm, LU (positive where pyloudnorm reads lower):')
    for sr, rows in gaps.items():
        low, high = min(rows, key=lambda r: r[1]), max(rows, key=lambda r: r[1])
        print(f'  {sr:6d} Hz: {low[1]:+.4f} ({low[0]}) to {high[1]:+.4f} ({high[0]})')
    for sr in (8000, 48000):
        print(f'  at {sr} Hz by kind:')
        for kind in KINDS + tuple(f'{hz:g} Hz tone' for hz in TONES):
            these = [g for name, g in gaps[sr] if name.startswith(kind)]
            print(f'    {kind:<16} {min(these):+.4f} to {max(these):+.4f}')

    every = [g for rows in gaps.values() for _, g in rows]
    report('kudio vs pyloudnorm over the 175 clips (LU)', len(every),
           max(abs(g) for g in every), math.inf)
    said('the largest gap, pyloudnorm lower (LU)', 0.043, max(every), 3)
    said('the largest gap the other way, pyloudnorm higher (LU)', 0.021, -min(every), 3)

    def pick(sr, starts):
        return [g for name, g in gaps[sr] if name.startswith(starts)]

    broad = pick(48000, KINDS + ('1000 Hz', '3000 Hz'))
    said('48 kHz, all but the low tones, lowest (LU)', 0.041, min(broad), 3)
    said('48 kHz, all but the low tones, highest (LU)', 0.043, max(broad), 3)
    said('48 kHz, 100 Hz tone (LU)', 0.038, pick(48000, '100 Hz')[0], 3)
    said('48 kHz, 60 Hz tone (LU)', 0.030, pick(48000, '60 Hz')[0], 3)
    said('8 kHz, 3 kHz tone (LU)', 0.038, pick(8000, '3000 Hz')[0], 3)
    noise = pick(8000, ('white', 'pink', 'stereo', 'impulse'))
    said('8 kHz, noise and the impulse train, lowest (LU)', 0.005, min(noise), 3)
    said('8 kHz, noise and the impulse train, highest (LU)', 0.009, max(noise), 3)
    said('8 kHz, chirps, pyloudnorm higher by up to (LU)', 0.005,
         -min(pick(8000, ('log chirp', 'linear chirp'))), 3)
    said('8 kHz, 1 kHz tone, pyloudnorm higher by (LU)', 0.021, -pick(8000, '1000 Hz')[0], 3)
    return gaps


# --- 3: where the gap comes from -------------------------------------------------

def check_filters():
    worst, cases, starts = 0.0, 0, 0.0
    for sr in RATES + (88200, 96000):
        meter = pyloudnorm.Meter(sr)
        filters = pyloudnorm_filters(sr)
        for _, y in clips(sr):
            theirs = meter.integrated_loudness(y)
            worst = max(worst, abs(bs1770(y, sr, filters, pyloudnorm_blocks=True) - theirs))
            if sr == 11025:
                starts = max(starts, abs(bs1770(y, sr, filters) - theirs))
            cases += 1
    report("the computation of 1 with pyloudnorm's filters and blocks vs pyloudnorm, "
           "8-96 kHz (LU)", cases, worst, 1e-12)
    said("11.025 kHz, the standard's blocks every 1102 samples instead of pyloudnorm's "
         "(LU)", 0.0015, starts, 4)
    print(f"\npyloudnorm's filters in the computation of 1: within {worst:.1e} LU of "
          f"pyloudnorm with its blocks; at 11.025 kHz its block starts alone move it by up "
          f"to {starts:.4f} LU")

    # pyloudnorm's blocks and gates over the clip already through the tables'
    # filters: its own filters are taken out of the meter
    meter = pyloudnorm.Meter(48000)
    meter._filters = {}
    worst = 0.0
    for _, y in clips(48000):
        weighted = y
        for b, a in TABLE_FILTERS:
            weighted = lfilter(b, a, weighted, axis=0)
        worst = max(worst, abs(meter.integrated_loudness(weighted) - bs1770(y, 48000)))
    report("pyloudnorm's blocks over the tables' filters vs the tables, 48 kHz (LU)", 25,
           worst, 1e-12)
    print(f"pyloudnorm's blocks over the tables' filters at 48 kHz: within {worst:.1e} LU "
          f"of the tables")

    def top_db(b, a):
        """Gain at half the rate, z = -1, in dB."""
        signs = (-1.0) ** np.arange(3)
        return 20.0 * math.log10(abs(np.dot(b, signs) / np.dot(a, signs)))

    table = top_db(*TABLE_FILTERS[1])
    theirs = top_db(*pyloudnorm_filters(48000)[1])
    # pyloudnorm's is 0 dB but for rounding of either sign; + 0.0 turns -0.0 into 0.0
    print(f"\nGain at 24 kHz, 48 kHz rate: Table 2's high-pass {table:+.4f} dB, "
          f"pyloudnorm's {round(theirs, 4) + 0.0:+.4f} dB")
    said("Table 2's high-pass over pyloudnorm's at the top of the band (dB)", 0.043,
         table - theirs, 3)


def main():
    start = time.perf_counter()
    import scipy
    print(f"kudio {kudio.__version__} from {Path(kudio.__file__).parent}; pyloudnorm "
          f"{'installed' if pyloudnorm else 'none'}; numpy {np.__version__}, scipy "
          f"{scipy.__version__}, Python {sys.version.split()[0]}")
    worst = check_tables()
    print(f"\nkudio against the tables at 48 kHz: within {worst:.1e} LU")
    if pyloudnorm is None:
        skipped('pyloudnorm over the 175 clips')
        skipped("pyloudnorm's filters and blocks")
    else:
        check_pyloudnorm()
        check_filters()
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
