# -*- coding: utf-8 -*-
"""Check find_gaps and seam_ratio (kudio/core/inspection.py) and find_repeats
(kudio/core/repeats.py) on noise that something was done to: a gap put in,
samples taken out at a seam, a passage copied.

Run it from anywhere; it imports the kudio of the checkout it sits in::

    python tools/validation/recording_checks.py [--speech DIR]

It needs numpy and scipy and nothing else; I ran it with numpy 2.5.5 and
scipy 1.18.1 on Python 3.13.9 and with numpy 1.24.4 and scipy 1.10.1 on
Python 3.9.13, and the counts are the same. DIR holds recordings of speech:
for me the test set of VoiceBank-DEMAND (doi:10.7488/ds/2117), its clean and
its noisy files in a folder each.

The noise is Gaussian, white or under a 4th-order Butterworth low-pass at
1 kHz or 200 Hz, and its level is given in steps of 16 bits, so noise of one
step has a standard deviation of 1/32768.

What it checks:

1. Gaps. 200 of them, 50.5 to 500 ms, in noise of 30 steps at 48 kHz: how
   many are found, and what else is told. Then six minutes of each noise at
   0.2 to 30 steps with no gap in it. Then 100 gaps of 100 ms in white noise
   of 1 step and 100 of half a step, where a gap and the noise itself look
   alike. Last, 300 files with four gaps each, 30 ms to 2.5 s long, read in
   blocks of a random length and joined, against find_gaps on the whole file:
   every start, end, value, around_std and step has to be equal.
2. Seams at 16 kHz, 6000 in each noise: the ratio where the second clip goes
   on from the first, where 1 sample is missing between them and where 137
   are. With --speech also every .wav file under DIR, at 16 kHz, folder by
   folder: the ratio at every place it can be cut and nothing left out,
   worked out all at once and held to seam_ratio at 20 of them, and the
   ratio at those 20 with 1 sample missing and with 137.
3. Repeats at 48 kHz, in white noise of 20 steps. A passage of exactly
   min_seconds put from one clip of 2 s into another, 300 each at 500, 300,
   100 and 21.3 ms; the same with up to 90 % of the passage silent; 100
   passages one sample too short; a buffer written 2, 17 and 30 times. Then
   where nothing is repeated: silence and tones, and 30 minutes of noise at
   0.1 to 0.5 steps, where most samples are 0 and long stretches are equal by
   chance.

It prints each count and exits with 1 if one is past its limit. The run
takes about two minutes, and 7 seconds more with the 1648 files of that set.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import kudio  # noqa: E402

RESULTS = []
STEP = 2.0 ** -15
#: name, and where the low-pass is in Hz
NOISES = (("white", None), ("under 1 kHz", 1000), ("under 200 Hz", 200))


def result(check, cases, wrong, allowed=0):
    RESULTS.append((check, cases, wrong, allowed))


def noise(rng, n, sr, below=None):
    x = rng.standard_normal(n)
    if below:
        x = signal.sosfilt(signal.butter(4, below, fs=sr, output='sos'), x)
    return x / x.std()


def q16(x, steps):
    return np.round(x * steps) * STEP


# ------------------------------------------------------------------- gaps

def check_gaps_found():
    rng = np.random.default_rng(1)
    sr = 48000
    found = others = cases = 0
    for k in range(20):
        x = q16(noise(rng, 30 * sr, sr, NOISES[k % 3][1]), 30)
        put = []
        for i in range(10):
            start = int((3 * i + 1 + rng.random()) * sr)
            stop = start + round(rng.uniform(0.0505, 0.5) * sr)
            x[start:stop] = 0
            put.append((start, stop))
        gaps = kudio.find_gaps(x, sr)
        got = [(round(gap.start * sr), round(gap.end * sr)) for gap in gaps.spans]
        # the noise may be 0 for a sample or two beside the gap
        hit = [any(a <= start and stop <= b and b - a <= stop - start + 8 for a, b in got)
               for start, stop in put]
        cases += len(put)
        found += sum(hit)
        others += len(gaps.found) - sum(hit)
    print(f"Gaps of 50.5-500 ms in noise of 30 steps: {found} of {cases} found, {others} others")
    result('find_gaps: gap not found', cases, cases - found)
    result('find_gaps: told besides the gaps', cases, others)


def check_no_gap():
    rng = np.random.default_rng(2)
    sr, told, cases = 48000, 0, 0
    print("Six minutes of noise without a gap: spans, unsure at each level in steps")
    for name, below in NOISES:
        x = noise(rng, 360 * sr, sr, below)
        row = []
        for steps in (0.2, 0.3, 0.5, 1, 30):
            gaps = kudio.find_gaps(q16(x, steps), sr)
            told += len(gaps.spans)
            cases += 1
            row.append(f"{steps:g}: {len(gaps.spans)}, {len(gaps.unsure)}")
        print(f"  {name}: " + "; ".join(row))
    result('find_gaps: spans in noise without a gap', cases, told)


def check_faint():
    rng = np.random.default_rng(3)
    sr = 48000
    for steps, where in ((1, 'spans'), (0.5, 'unsure')):
        right = 0
        for _ in range(100):
            x = q16(noise(rng, sr, sr), steps)
            x[20000:24800] = 0
            gaps = getattr(kudio.find_gaps(x, sr), where)
            right += any(gap.start * sr < 20000.5 and gap.end * sr > 24799.5 for gap in gaps)
        print(f"Gaps of 100 ms in noise of {steps:g} step(s): {right} of 100 in {where}")
        result(f'find_gaps: {steps:g} step(s), not in {where}', 100, 100 - right)


def check_blocks():
    rng = np.random.default_rng(4)
    sr, differ, cases, total = 48000, 0, 0, 0
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'take.wav'
        for steps in (0.2, 0.3, 0.5, 1, 30):
            for k in range(60):
                level = np.repeat(rng.uniform(0.6, 1.4, 12), sr)
                x = q16(noise(rng, 12 * sr, sr, 300 if k % 2 else None) * level, steps)
                for _ in range(4):
                    n = round(rng.uniform(0.03, 2.5) * sr)
                    at = rng.integers(0, len(x) - n)
                    x[at:at + n] = rng.choice([0, 0.25, x[at]])
                kudio.save_wave(path, x, sr)
                whole = kudio.find_gaps(kudio.file_load(path)[0], sr)
                blocks = kudio.file_blocks(path, seconds=rng.uniform(0.3, 4), margin=0.15)
                joined = kudio.Gaps.join((block, kudio.find_gaps(block.samples, block.sr))
                                         for block in blocks)
                cases += 1
                total += len(whole.found)
                differ += joined != whole
    print(f"Read in blocks and joined, against the whole file: {differ} of {cases} files differ, "
          f"{total} gaps in all")
    result('find_gaps: blocks differ from the whole', cases, differ)


# ------------------------------------------------------------------ seams

def _ratios(y, at, lost):
    return np.array([kudio.seam_ratio(y[p - 512:p], y[p + lost:p + lost + 512]) for p in at])


def _over(name, lost, got):
    over = np.count_nonzero(got > 2)
    print(f"  {name}, {lost} missing: {100 * np.mean(got > 1):.2f} %, "
          f"{100 * over / len(got):.2f} %, {np.nanmax(got):.2f}")
    return over


def check_seams():
    rng = np.random.default_rng(5)
    sr, seams = 16000, 6000
    print(f"{seams} seams each: ratios over 1 and over 2, and the largest")
    for name, below in NOISES:
        y = noise(rng, 60 * sr, sr, below)
        for lost in (0, 1, 137):
            at = rng.integers(512, len(y) - 512 - lost, seams)
            over = _over(name, lost, _ratios(y, at, lost))
            if not lost:
                result(f'seam_ratio: over 2 with nothing missing, {name}', seams, over)
            elif lost == 137 and below:
                result(f'seam_ratio: not over 2 with 137 missing, {name}', seams, seams - over,
                       round((0.01 if below == 200 else 0.3) * seams))


def _everywhere(y):
    """The ratio at every place *y* can be cut and nothing left out, all of them at once."""
    bends = np.abs(np.diff(y.astype(np.float64), 2))
    cuts = np.arange(512, len(y) - 511)
    # the largest of the 510 bends that begin at each place
    most = ndimage.maximum_filter1d(bends, 510, origin=-255, mode='constant')
    most = np.maximum(most[cuts - 512], most[cuts])
    return np.divide(np.maximum(bends[cuts - 2], bends[cuts - 1]), most,
                     out=np.full(len(cuts), np.nan), where=most > 0)


def check_speech(folder):
    rng = np.random.default_rng(9)
    for where in sorted({path.parent for path in Path(folder).rglob('*.wav')}):
        places = over = differ = 0
        most, got = 0.0, {1: [], 137: []}
        for path in sorted(where.glob('*.wav')):
            y, _ = kudio.file_load(path, sr=16000)
            if len(y) <= 512 + 137 + 512:
                continue
            whole = _everywhere(y)
            places += len(whole)
            over += np.count_nonzero(whole > 2)
            most = np.fmax.reduce(whole, initial=most)
            at = rng.integers(512, len(y) - 512 - 137, 20)
            differ += not np.array_equal(whole[at - 512], _ratios(y, at, 0), equal_nan=True)
            for lost, ratios in got.items():
                ratios.append(_ratios(y, at, lost))
        files = len(got[1])
        print(f"The recordings in {where.name}, {files} files: over 2 at {over} of the {places} "
              f"places with nothing missing, {most:.2f} at the most; at 20 places in each file")
        for lost, ratios in got.items():
            _over(where.name, lost, np.concatenate(ratios))
        result(f'seam_ratio: over 2 with nothing missing, {where.name}', places, over,
               places // 100000)
        result(f'seam_ratio: not the same worked out at once, {where.name}', files, differ)


# ---------------------------------------------------------------- repeats

def _take(rng, seconds, steps=20.0, sr=48000):
    return (np.round(rng.standard_normal(round(seconds * sr)) * steps) * STEP).astype(np.float32)


def _told(found, clips, first_at, second_at, n, sr=48000):
    """Whether a passage of *n* samples in these two *clips* is in *found*, and nothing else is."""
    if len(found) != 1 or (found[0].first, found[0].second) != clips:
        return False
    # a sample or two beside it may be equal by chance
    if round(found[0].duration * sr) > n + 8:
        return False
    first, second = round(found[0].first_start * sr), round(found[0].second_start * sr)
    return (second - first == second_at - first_at and first <= first_at
            and second + round(found[0].duration * sr) >= second_at + n)


def check_repeats():
    rng = np.random.default_rng(6)
    sr = 48000
    for n in (24000, 14400, 4800, 1024):
        wrong = 0
        for _ in range(300):
            one, two = _take(rng, 2), _take(rng, 2)
            i, k = rng.integers(0, 2 * sr - n, 2)
            two[k:k + n] = one[i:i + n]
            wrong += not _told(kudio.find_repeats([one, two], sr, min_seconds=n / sr),
                               (0, 1), i, k, n)
        print(f"Passages of exactly {1000 * n / sr:.4g} ms: {300 - wrong} of 300 told, alone")
        result(f'find_repeats: {1000 * n / sr:.4g} ms, not told or not alone', 300, wrong)
    n = sr // 2
    for part in (0.2, 0.5, 0.9):
        wrong = 0
        for _ in range(200):
            one, two = _take(rng, 2), _take(rng, 2)
            i, k = rng.integers(0, 2 * sr - n, 2)
            silent = int(part * n)
            at = i + rng.integers(0, n - silent + 1)
            one[at:at + silent] = 0
            two[k:k + n] = one[i:i + n]
            wrong += not _told(kudio.find_repeats([one, two], sr), (0, 1), i, k, n)
        print(f"  500 ms, {100 * part:.0f} % of it silent: {200 - wrong} of 200")
        result(f'find_repeats: {100 * part:.0f} % silent, not told or not alone', 200, wrong)
    told = 0
    for _ in range(100):
        one, two = _take(rng, 2), _take(rng, 2)
        i, k = rng.integers(1, 2 * sr - n, 2)
        two[k:k + n - 1] = one[i:i + n - 1]
        # or the samples beside it may be equal by chance
        two[k - 1], two[k + n - 1] = one[i - 1] + STEP, one[i + n - 1] + STEP
        told += len(kudio.find_repeats([one, two], sr))
    print(f"Passages one sample short of 500 ms: {told} of 100 told")
    result('find_repeats: a passage too short told', 100, told)


def check_stuck():
    rng = np.random.default_rng(7)
    sr, wrong, cases = 48000, 0, 0
    for seconds in (0.6, 1.0):
        n = round(seconds * sr)
        for times in (2, 17, 30):
            y = np.concatenate((_take(rng, 3), np.tile(_take(rng, seconds), times),
                                _take(rng, 3)))
            cases += 1
            wrong += not _told(kudio.find_repeats([y], sr), (0, 0), 3 * sr, 3 * sr + n,
                               (times - 1) * n)
    print(f"A buffer written 2, 17 and 30 times: {cases - wrong} of {cases} told as one passage")
    result('find_repeats: a stuck buffer, not one passage', cases, wrong)


def check_nothing_repeated():
    rng = np.random.default_rng(8)
    sr = 48000
    t = np.arange(10 * sr) / sr
    told = 0
    for hz in (0, 50, 441, 1000):
        x = (np.round(30000 * np.sin(2 * np.pi * hz * t)) * STEP).astype(np.float32)
        told += len(kudio.find_repeats([x], sr)) + len(kudio.find_repeats([x, x[1234:]], sr))
    print(f"Silence, and tones of 50, 441 and 1000 Hz, in one clip and in two: {told} told")
    result('find_repeats: told in silence or a tone', 8, told)
    row = []
    for steps in (0.1, 0.12, 0.2, 0.5):
        found = kudio.find_repeats([_take(rng, 30, steps) for _ in range(60)], sr)
        row.append(len(found))
    print(f"30 minutes of noise of 0.1, 0.12, 0.2 and 0.5 steps: {row} told")
    result('find_repeats: told in noise', 4, sum(row))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--speech', metavar='DIR',
                        help="a folder of recordings to cut and measure the seams of")
    args = parser.parse_args()
    if args.speech and not any(Path(args.speech).rglob('*.wav')):
        parser.error(f"--speech: there is no .wav file under {args.speech}")
    import scipy
    start = time.perf_counter()
    print(f"kudio {kudio.__version__} from {Path(kudio.__file__).parent}; numpy "
          f"{np.__version__}, scipy {scipy.__version__}, Python {sys.version.split()[0]}\n")
    check_gaps_found()
    check_no_gap()
    check_faint()
    check_blocks()
    print()
    check_seams()
    if args.speech:
        check_speech(args.speech)
    print()
    check_repeats()
    check_stuck()
    check_nothing_repeated()
    width = max(len(r[0]) for r in RESULTS)
    print(f"\n{'check':<{width}} {'cases':>8} {'count':>5} {'limit':>5}")
    failed = False
    for check, cases, wrong, allowed in RESULTS:
        over = wrong > allowed
        failed |= over
        print(f"{check:<{width}} {cases:>8} {wrong:>5} {allowed:>5}{'  PAST' if over else ''}")
    print(f"\n{time.perf_counter() - start:.0f} s; "
          + ("SOME COUNTS ARE PAST THEIR LIMIT" if failed else "every count within its limit"))
    return 1 if failed else 0


if __name__ == '__main__':
    from _exit import run
    run(main)
