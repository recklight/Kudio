# -*- coding: utf-8 -*-
"""find_gaps, find_flat_tops, seam_ratio and find_transients: what a recorder leaves in a
clip."""
import copy
import dataclasses
import math
import pickle

import numpy as np
import pytest

from kudio import a_law, audio_report, file_load, mu_law, save_wave
from kudio.core import inspection
from kudio.core.blocks import Block, file_blocks
from kudio.core.inspection import (
    FlatTops, Gaps, Transient, find_flat_tops, find_gaps, find_transients, seam_ratio)
from kudio.exceptions import FeatureError

SR = 16000
STEP = 2.0 ** -15


def _noise(n, steps, seed=0, step=STEP):
    """White noise of *steps* steps, stored in them."""
    return np.round(steps * np.random.default_rng(seed).standard_normal(n)) * step


def _smooth(n, below, seed=0):
    from scipy.signal import butter, sosfilt
    y = sosfilt(butter(4, below, fs=SR, output='sos'),
                np.random.default_rng(seed).standard_normal(n))
    return y / np.std(y)


def _in_samples(gaps):
    return [(round(gap.start * SR), round(gap.end * SR), gap.value) for gap in gaps]


# -- gaps ----------------------------------------------------------------------------------

def test_a_gap_is_told_with_its_place_and_the_value_it_is_held_at():
    y = _noise(3 * SR, 500)
    y[8000:9600] = 0
    y[20000:20800] = 0.25                       # exactly 50 ms
    y[30000:34000] = 1 - STEP
    y[[7999, 9600, 19999, 20800, 29999, 34000]] = 0.1      # not the gap's value by chance
    found = find_gaps(y, SR)
    assert _in_samples(found.spans) == [(8000, 9600, 0.0), (20000, 20800, 0.25),
                                        (30000, 34000, 1 - STEP)]
    assert found.unsure == () and found.step == STEP
    assert found.spans[0].around_std == pytest.approx(500 * STEP, rel=0.05)


def test_a_sample_short_of_the_least_length_is_no_gap():
    y = _noise(SR, 500)
    y[5000:5799] = 0
    y[[4999, 5799]] = 0.1
    assert find_gaps(y, SR).spans == ()
    assert _in_samples(find_gaps(y, SR, min_seconds=799 / SR).spans) == [(5000, 5799, 0.0)]
    # 1102.5 samples at this rate: 1102 of them last less than 50 ms
    y[5000:6102] = 0
    y[6102] = 0.1
    assert find_gaps(y, 22050).spans == ()
    # and 0.28 * 100 is a hair over 28
    y = np.r_[np.arange(20.0), np.zeros(28), np.arange(1.0, 20.0)] / 100
    assert len(find_gaps(y, 100, min_seconds=0.28).spans) == 1


@pytest.mark.parametrize("step", [2.0 ** -15, 2.0 ** -23, 1e-6], ids=["16 bit", "24 bit", "float"])
def test_a_stretch_the_noise_floor_could_have_left_is_unsure(step):
    """Half a step of noise stays on 0 often enough for a silence to be its own."""
    for steps, sure in ((1.0, True), (0.5, False)):
        y = _noise(SR, steps, step=step)
        y[6000:7600] = 0
        found = find_gaps(y, SR)
        told, other = (found.spans, found.unsure) if sure else (found.unsure, found.spans)
        assert len(told) == 1 and other == ()
        assert told[0].start <= 6000 / SR and told[0].end >= 7600 / SR
        assert found.step == pytest.approx(step)


def test_the_quieter_side_decides():
    y = np.concatenate((_noise(SR, 500), np.zeros(1600), _noise(SR, 0.4)))
    for clip in (y, y[::-1]):
        found = find_gaps(clip, SR)
        assert found.spans == () and max(g.end - g.start for g in found.unsure) >= 0.1


def test_a_side_the_clip_cuts_short_is_not_asked():
    """1599 near-silent samples before the gap are not the 0.1 s it takes, 1600 are."""
    for n, sure in ((1599, True), (1600, False)):
        y = np.concatenate((_noise(n, 0.4, seed=3), np.zeros(1600), _noise(SR, 500)))
        y[n - 1] = STEP                         # the gap starts at n
        found = find_gaps(y, SR)
        assert (len(found.spans), len(found.unsure)) == ((1, 0) if sure else (0, 1))


def test_a_side_that_is_a_gap_itself_is_not_asked():
    """The value jumps from 0 to 0.25 with the converter stopped at both."""
    y = np.concatenate((_noise(SR, 500), np.zeros(3200), np.full(3200, 0.25), _noise(SR, 500)))
    found = find_gaps(y, SR)
    assert [gap.value for gap in found.spans] == [0.0, 0.25] and found.unsure == ()
    assert all(gap.around_std > 400 * STEP for gap in found.spans)


@pytest.mark.parametrize("value", [0.0, -0.0, 0.5])
def test_a_clip_that_never_moves_is_one_gap(value):
    found = find_gaps(np.full(SR, value), SR)
    (gap,) = found.spans
    assert (gap.start, gap.end, gap.value, gap.around_std) == (0.0, 1.0, value, math.inf)
    assert found.step == math.inf and math.copysign(1, gap.value) == 1


@pytest.mark.parametrize("n", [0, 1, 2, 10])
def test_a_clip_too_short_for_a_gap_has_none(n):
    assert find_gaps(np.zeros(n), SR).spans == ()


def test_gaps_are_true_where_there_are_spans():
    """``if find_gaps(y, sr):`` is not to say that a clean recording has some."""
    assert not find_gaps(_noise(SR, 500), SR)
    for steps, sure in ((500, True), (0.5, False)):
        y = _noise(SR, steps)
        y[5000:7000] = 0
        found = find_gaps(y, SR)
        assert len(found.found) == 1 and bool(found) is sure


def test_integers_are_the_file_they_came_from():
    y = _noise(SR, 500)
    y[5000:7000] = 0
    assert find_gaps((y / STEP).astype(np.int16), SR) == find_gaps(y, SR)
    assert find_gaps(y.astype(np.float32), SR) == find_gaps(y, SR)


def _in_pieces(y, size, first=None, least=0.05):
    """The gaps of *y* read in blocks, cut at *first* and every *size* samples from there."""
    more = round((least + 0.1) * SR)
    cuts = [0, *range(first or size, len(y), size), len(y)]
    pieces = []
    for begin, end in zip(cuts, cuts[1:]):
        from_, to = max(begin - more, 0), min(end + more, len(y))
        block = Block(y[from_:to], SR, from_, begin - from_, to - end)
        pieces.append((block, find_gaps(block.samples, SR, min_seconds=least)))
    return Gaps.join(pieces)


@pytest.mark.parametrize("steps", [0.2, 0.5, 1.0, 30.0])
def test_a_file_in_pieces_gives_what_the_whole_file_gives(steps):
    rng = np.random.default_rng(int(10 * steps))
    unsure = 0
    for seed in range(8):
        y = _noise(12 * SR, steps, seed)
        if seed % 2:
            y = np.round(steps * _smooth(12 * SR, 300, seed)) * STEP
        for _ in range(5):
            n = round(rng.uniform(0.03, 2.5) * SR)
            start = rng.integers(0, len(y) - n)
            y[start:start + n] = rng.choice([0.0, 0.25, y[start]])
        whole = find_gaps(y, SR)
        assert _in_pieces(y, 2 * SR) == whole
        unsure += len(whole.unsure)
    assert unsure or steps >= 1                 # the quiet ones have both kinds


@pytest.mark.parametrize("steps", [0.3, 1.0, 30.0])
def test_it_does_not_matter_where_a_file_is_cut(steps):
    """Cut at every sample of a stretch as long as a piece reads more than its own: the
    gaps lie at both ends, closer than 0.1 s to each other, and over a whole piece."""
    y = _noise(3 * SR // 2, steps, seed=5)
    for start, stop, value in ((0, 900, 0.0), (4000, 4800, 0.0), (5000, 5900, 0.25),
                               (7000, 15000, 0.0), (23200, 24000, 0.0)):
        y[start:stop] = value
    whole = find_gaps(y, SR)
    assert len(whole.found) >= 5
    for first in range(2400, 4900):
        assert _in_pieces(y, 4000, first) == whole, first


def test_the_last_block_may_be_shorter_than_a_gap():
    """Down to one sample of its own, with the gap at the end of the clip or just before."""
    for stop in (3 * SR, 3 * SR - 1, 3 * SR - 1000):
        y = _noise(3 * SR, 30)
        y[stop - 900:stop] = 0
        for last in (1, 2, 700, 799, 800, 1000, 2400):
            assert _in_pieces(y, 3 * SR, first=3 * SR - last) == find_gaps(y, SR)


@pytest.mark.parametrize("sr", [11025, 16000, 44100])
def test_gaps_joined_over_the_blocks_of_a_file(tmp_path, sr):
    rng = np.random.default_rng(sr)
    y = 0.1 * rng.standard_normal((10 * sr, 2))
    for channel in (0, 1):
        for n in (0.05, 0.06, 0.3, 1.7):
            start = rng.integers(0, len(y) - round(n * sr) - 1)
            y[start:start + round(n * sr) + 1, channel] = 0
    y[-round(0.08 * sr):] = 0.25
    path = tmp_path / "a.wav"
    save_wave(path, y, sr)
    whole, _ = file_load(path, mono=False)
    for seconds in (0.5, 0.99, 3.4):
        blocks = list(file_blocks(path, seconds=seconds, margin=0.05 + 0.1))
        for channel in (0, 1):
            wanted = find_gaps(whole[:, channel], sr)
            assert len(wanted.spans) >= 4
            assert Gaps.join((block, find_gaps(block.samples[:, channel], sr))
                             for block in blocks) == wanted


def test_blocks_that_lie_within_others_change_nothing():
    y = _noise(3 * SR, 500)
    y[SR:2 * SR] = 0
    pieces = [(Block(y[begin:end], SR, begin, 0, 0), find_gaps(y[begin:end], SR))
              for begin, end in ((0, 3 * SR), (SR // 2, 3 * SR // 2), (5 * SR // 4, 7 * SR // 4))]
    assert Gaps.join(pieces) == Gaps.join(pieces[::-1]) == find_gaps(y, SR)


def _gap_pieces(path, channel=None, least=0.05, **how):
    how = {'seconds': 3, 'margin': least + 0.1, **how}
    for block in file_blocks(path, **how):
        y = block.samples if channel is None else block.samples[:, channel]
        yield block, find_gaps(y, block.sr, min_seconds=least)


def _lossy(seconds, gaps, seed):
    y = _noise(round(seconds * SR), 500, seed)
    for begin, end in gaps:
        y[round(begin * SR):round(end * SR)] = 0
    return y


def test_the_gaps_of_two_files_are_not_those_of_one(tmp_path):
    """Each counts its samples from 0, and the gaps of both would be told as if they were in one
    file. One file twice is not two either."""
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    save_wave(a, _lossy(12, [(2.6, 2.8), (9.05, 9.3)], 1), SR)
    save_wave(b, _lossy(12, [(1.0, 1.3)], 2), SR)
    some = list(_gap_pieces(a))
    for pieces in ([*some, *_gap_pieces(b)], [*some, *some],
                   [*_gap_pieces(a, seconds=60), *_gap_pieces(b, seconds=60)],
                   [*_gap_pieces(a, end=6), *_gap_pieces(b, end=6)],
                   [*_gap_pieces(a), *_gap_pieces(b, start=4)]):
        with pytest.raises(FeatureError, match="join the blocks of each file by themselves"):
            Gaps.join(pieces)
    with pytest.raises(FeatureError, match="do not overlap"):
        Gaps.join(some[:1] + some[2:])
    with pytest.raises(FeatureError, match="at different rates"):
        Gaps.join([(dataclasses.replace(block, sr=8000), gaps) for block, gaps in some[:2]] + some[2:])
    # in any order it is one file all the same, and with margins that reach over a missing block
    for pieces in (some[::-1], [some[2], some[0], some[3], some[1]]):
        assert Gaps.join(pieces) == find_gaps(file_load(a)[0], SR)
    some = list(_gap_pieces(a, margin=2))
    assert Gaps.join(some[:1] + some[2:]) == find_gaps(file_load(a)[0], SR)


@pytest.mark.parametrize("start, end", [(0, None), (0, 5.3), (2.7, None), (2.7, 9.1), (3, 4.5),
                                        (4.5, 9), (9.02, 9.2)])
@pytest.mark.parametrize("least", [0.05, 0.12])
def test_gaps_from_a_start_to_an_end_are_those_of_what_lies_between(tmp_path, start, end, least):
    """One gap lies across 2.7 s and is cut short there, one is too short once it is cut, and one
    channel has steps and gaps that the other has not."""
    gaps = [(1.5, 1.6), (2.6, 2.8), (4.0, 4.2), (4.43, 4.57), (8.96, 9.3), (11.9, 12)]
    path = tmp_path / "a.wav"
    save_wave(path, np.column_stack((0.5 * _lossy(12, [(5, 7)], 2), _lossy(12, gaps, 1))), SR,
              subtype='FLOAT')
    whole, _ = file_load(path, mono=False)
    part = find_gaps(whole[round(start * SR):None if end is None else round(end * SR), 1], SR,
                     min_seconds=least)
    wanted = [(begin + round(start * SR), stop + round(start * SR), value)
              for begin, stop, value in _in_samples(part.found)]
    for margin in (least + 0.1, 0.5, 5):
        for seconds in (0.7, 3, 60):
            pieces = list(_gap_pieces(path, 1, least, seconds=seconds, margin=margin, start=start,
                                      **({} if end is None else {'end': end})))
            for some in (pieces, pieces[::-1]):
                joined = Gaps.join(some)
                assert _in_samples(joined.found) == wanted, (margin, seconds)
                assert [gap.around_std for gap in joined.found] == [
                    gap.around_std for gap in part.found] and joined.step == part.step


def test_gaps_that_are_not_of_the_samples_beside_them_are_refused_where_it_matters(tmp_path):
    """Those of the mean of two channels, say. Over a whole file nothing lies outside, and they
    are joined as they come."""
    path = tmp_path / "a.wav"
    y = np.column_stack((_lossy(6, [(2, 3)], 1), _lossy(6, [(2.5, 4)], 2)))
    save_wave(path, y, SR, subtype='FLOAT')

    def of_the_mean(**how):
        for block in file_blocks(path, seconds=1, margin=0.15, **how):
            yield block, find_gaps(block.samples.mean(axis=1), SR)
    assert _in_samples(Gaps.join(of_the_mean()).found) == [(40000, 48000, 0.0)]
    with pytest.raises(FeatureError, match="reaches past the start or the end"):
        Gaps.join(of_the_mean(start=1))


def test_what_join_needs_is_no_part_of_the_gaps():
    """It goes with a copy and a pickle, and into no comparison and no record."""
    gaps = find_gaps(_lossy(1, [(0.4, 0.6)], 1), SR)
    assert gaps == Gaps(gaps.found, gaps.step) and '_asked' not in repr(gaps)
    assert list(dataclasses.asdict(gaps)) == ['found', 'step']
    assert pickle.loads(pickle.dumps(gaps))._asked == copy.copy(gaps)._asked == gaps._asked


@pytest.mark.parametrize("start", [0, 1.7])
def test_blocks_that_do_not_overlap_are_refused(tmp_path, start):
    """A gap of 60 ms over the edge of two blocks is 30 ms in each, and in neither long enough.
    file_blocks has no margin unless you ask for one."""
    y = _noise(round(start * SR) + 4 * SR, 500)
    edge = len(y) - 2 * SR
    y[edge - 480:edge + 480] = 0
    path = tmp_path / "a.wav"
    save_wave(path, y, SR)
    pieces = {margin: [(block, find_gaps(block.samples, SR)) for block in
                       file_blocks(path, seconds=2, margin=margin, start=start)]
              for margin in (0, 0.15)}
    assert [len(gaps.found) for _, gaps in pieces[0]] == [0, 0]
    for some in (pieces[0], pieces[0][::-1], pieces[0][:1] + pieces[0]):
        with pytest.raises(FeatureError, match=r"^Gaps\.join\(\): the blocks do not overlap, .* "
                                               r"margin of min_seconds and 0\.1 s$"):
            Gaps.join(some)
    for some in (pieces[0.15], pieces[0.15][::-1]):
        assert _in_samples(Gaps.join(some).spans) == [(edge - 480, edge + 480, 0.0)]


def test_one_block_has_no_edge_to_miss_a_gap_at(tmp_path):
    y = _noise(3 * SR, 500)
    y[SR:2 * SR] = 0
    path = tmp_path / "a.wav"
    save_wave(path, y, SR)
    for start in (0, 0.5):
        (block,) = file_blocks(path, start=start)
        assert _in_samples(Gaps.join([(block, find_gaps(block.samples, SR))]).spans) == \
            [(SR, 2 * SR, 0.0)]


def test_a_short_last_block_overlaps_as_well(tmp_path):
    """A FLAC without a length is read a second at a time, and ten samples are left over."""
    path = tmp_path / "a.flac"
    y = _noise(3 * SR + 10, 500)
    y[-900:] = 0
    save_wave(path, y, SR)
    data = path.read_bytes()
    path.write_bytes(data[:21] + bytes([data[21] & 0xF0]) + bytes(4) + data[26:])
    blocks = list(file_blocks(path, seconds=1, margin=0.15))
    assert len(blocks) == 4 and len(blocks[-1].own) == 10
    assert Gaps.join((block, find_gaps(block.samples, SR)) for block in blocks) == \
        find_gaps(y, SR)
    with pytest.raises(FeatureError, match="do not overlap"):
        Gaps.join((block, find_gaps(block.samples, SR)) for block in file_blocks(path, seconds=1))


def test_no_blocks_have_no_gaps():
    assert Gaps.join([]) == Gaps((), math.inf)


# -- flat tops -----------------------------------------------------------------------------

def _voice(seconds=3, seed=0, sr=SR):
    """Words of a voice that glides, over a little noise, its highest sample at 1."""
    rng = np.random.default_rng(seed)
    t = np.arange(round(seconds * sr)) / sr
    turns = np.cumsum(120 + 25 * np.sin(2 * np.pi * 0.7 * t + seed)) / sr
    y = sum(np.cos(2 * np.pi * k * turns + rng.uniform(0, 7)) / k for k in range(1, 30))
    y = y * np.clip(np.sin(2 * np.pi * 1.3 * t), 0, None) + 0.003 * rng.standard_normal(len(t))
    return y / np.max(np.abs(y))


def _stored(y, dither=None, seed=0):
    """*y* as 16 bits hold it, with a dither one step wide or a triangular one of two."""
    wide = {None: 0, 'one step': 1, 'triangular': 2}[dither]
    rng = np.random.default_rng(seed)
    return np.round(y / STEP + sum(rng.uniform(-0.5, 0.5, (wide, len(y))))) * STEP


def _one_by_one(y, sr=SR):
    """What the docstring says, sample by sample."""
    y = [float(v) for v in y]
    # how far apart the levels of the clip are, in any order, on one side of zero
    levels = sorted(set(y))
    near = [(b - a, max(abs(a), abs(b))) for a, b in zip(levels, levels[1:]) if a * b >= 0]
    apart = min((far for far, _ in near), default=0)
    share = min((far / top for far, top in near if top >= 128 * STEP), default=0)
    runs, start = [], 0
    for i in range(1, len(y) + 1):
        if i == len(y) or abs(y[i] - y[i - 1]) > 2.5 * STEP:
            if i - start >= 3:
                runs.append((start, i))
            start = i
    found, held = [], 0
    few = share > 1 / 256 and share * max(map(abs, y), default=0) > 2.5 * STEP
    for side in (1, -1):
        z = [side * v for v in y]
        top = max(z, default=0)
        for start, stop in runs:
            level, n = max(z[start:stop]), stop - start
            sides = [min(near) for near in (z[max(start - 2, 0):start], z[stop:stop + 2]) if near]
            if (top - 2.5 * STEP <= level < 0.9994 and level >= 0.01
                    and level - min(z[start:stop]) <= 5 * STEP
                    and all(level - low >= 40 * STEP for low in sides)):
                held += 1
                own = max(level * share, apart) if few else apart
                if all(level - low >= own * (4 / 3 * (n + 3) / (n - 1)) ** 2 for low in sides):
                    found.append((start, level))
    if max(map(abs, y), default=0) < 0.01:
        return [], math.nan, 'too quiet'
    if len(found) < 2:
        return [], math.nan, 'few levels' if few or held > 1 else ''
    return [at / sr for at, _ in sorted(found)], 20 * math.log10(max(v for _, v in found)), ''


def _told_tops(tops):
    return (tops.times.tolist(), pytest.approx(tops.level_dbfs, abs=1e-6, nan_ok=True),
            tops.reason)


@pytest.mark.parametrize("dither", [None, 'one step', 'triangular'])
@pytest.mark.parametrize("db, share", [(-6, 0.95), (-20, 0.95), (-30, 0.95), (-39.9, 0.2)])
def test_a_clipped_take_that_was_turned_down_is_told(dither, db, share):
    """Near the -40 dBFS where it stops, the clip falls away far enough at a few only."""
    whole = _voice()
    cut = np.clip(whole, -0.7, 0.7) / 0.7
    tops = find_flat_tops(_stored(10 ** (db / 20) * cut, dither), SR)
    assert tops.level_dbfs == pytest.approx(db, abs=0.05) and not tops.reason
    # each of them is a place that was cut, and the first of those is the first told
    was = np.flatnonzero(np.abs(whole) >= 0.7)
    assert np.isin(np.round(tops.times * SR), np.concatenate((was, was - 1))).all()
    places = np.split(was, np.flatnonzero(np.diff(was) > 1) + 1)
    long = [place for place in places if len(place) >= 3]
    assert len(places) >= len(tops) >= share * len(long) > 20      # no place is told twice
    assert db < -30 or abs(tops.times[0] * SR - long[0][0]) <= 1


@pytest.mark.parametrize("dither", [None, 'triangular'])
def test_a_clean_take_has_none_however_low(dither):
    for seed in range(5):
        for db in (0, -6, -20, -30, -39, -41, -60):
            for sr in (SR, 48000):
                y = _stored(10 ** (db / 20) * 0.98 * _voice(seed=seed, sr=sr), dither, seed)
                tops = find_flat_tops(y, sr)
                assert len(tops) == 0, (seed, db, sr)
                assert tops.reason == ('too quiet' if db < -40 else ''), (seed, db, sr)


@pytest.mark.parametrize("dither", ['one step', 'triangular'])
def test_silence_with_dither_is_too_quiet(dither):
    tops = find_flat_tops(_stored(np.zeros(5 * SR), dither), SR)
    assert len(tops) == 0 and tops.reason == 'too quiet'


def _peaks(*tops, n=4000, sides=0.1):
    """Silence with the samples of each of *tops* in it, 100 apart, and *sides* around them."""
    y = np.zeros(n)
    y[::2] = 7 * STEP                            # or the silence would be one long stretch
    y[1:4] = 0.05, 0.05 + STEP, 0.05 - 9 * STEP  # and the levels of the clip far apart
    for i, top in enumerate(tops):
        at = 100 * (i + 1)
        y[at - 2:at + len(top) + 2] = sides
        y[at:at + len(top)] = top
    return y


def test_it_takes_three_samples_and_two_places():
    assert find_flat_tops(_peaks([0.5] * 3, [0.5] * 3), SR).times.tolist() == [
        100 / SR, 200 / SR]
    assert len(find_flat_tops(_peaks([0.5] * 3), SR)) == 0
    assert len(find_flat_tops(_peaks([0.5] * 3, [0.5] * 2, [0.5] * 2), SR)) == 0


def test_a_top_and_a_bottom_are_two_and_the_further_level_is_given():
    tops = find_flat_tops(_peaks([0.5] * 3, [-0.25] * 4), SR)
    assert len(tops) == 2 and tops.level_dbfs == pytest.approx(20 * math.log10(0.5))
    assert find_flat_tops(_peaks([0.5] * 3, [-0.6] * 4), SR).level_dbfs == pytest.approx(
        20 * math.log10(0.6))


def test_two_steps_apart_is_flat_and_three_is_not():
    for steps, told in ((2, 2), (3, 0)):
        top = [0.5, 0.5 - steps * STEP, 0.5]
        assert len(find_flat_tops(_peaks(top, top), SR)) == told
        # and so for how far one is under the highest of the clip
        low = [0.5 - steps * STEP] * 3
        assert len(find_flat_tops(_peaks([0.5] * 3, [0.5] * 3, low), SR)) == 2 + told // 2


def test_the_clip_has_to_fall_away_within_two_samples_of_either_end():
    for steps, told in ((40, 2), (39, 0)):
        assert len(find_flat_tops(_peaks([0.5] * 3, [0.5] * 3, sides=0.5 - steps * STEP),
                                  SR)) == told


def test_one_louder_sample_hides_them():
    y = _stored(0.5 * np.clip(_voice() / 0.7, -1, 1))
    assert len(find_flat_tops(y, SR)) > 50
    y[-5:-3] = 0.6, -0.6
    assert len(find_flat_tops(y, SR)) == 0


def test_what_is_at_full_scale_is_left_to_the_report():
    """In a clip that is cut at one level one of the two tells of it, and not both."""
    cut = np.clip(_voice() / 0.7, -1, 1)
    for level, told in ((1.0, False), (0.9995, False), (0.9993, True), (0.95, True)):
        y = level * cut
        assert (len(find_flat_tops(y, SR)) > 0) is told, level
        assert (audio_report(y, SR).clipped_samples > 0) is not told, level
    # right at the level where the one leaves off, in both types a clip can have
    edge = np.float32(0.9994)
    for dtype in (np.float32, np.float64):
        for level in (edge, np.nextafter(edge, 0), np.nextafter(edge, 1), 0.9994, 0.9994 - 1e-9):
            y = (level * cut).astype(dtype)
            assert not (len(find_flat_tops(y, SR)) and audio_report(y, SR).clipped_samples), level
    # the bottoms at full scale, the tops under it
    y = np.where(cut > 0, 0.8 * cut, cut)
    tops = find_flat_tops(y, SR)
    assert tops.level_dbfs == pytest.approx(20 * math.log10(0.8))
    assert (y[np.round(tops.times * SR).astype(int) + 1] == 0.8).all()


@pytest.mark.parametrize("sr", [8000, SR, 48000])
@pytest.mark.parametrize("hz", [2, 20, 50, 60, 100, 441, 1000])
def test_a_round_peak_is_not_flat_however_slow(sr, hz):
    tone = np.sin(2 * np.pi * hz * np.arange(2 * sr) / sr + 0.1)
    for size in (0.9, 0.5, 0.1, 0.033, 0.0101):
        for dither in (None, 'triangular'):
            assert len(find_flat_tops(_stored(size * tone, dither), sr)) == 0


def test_a_low_tone_turned_down_far_is_told_for_some_phases_only():
    """50 Hz at 48 kHz, cut at 0.7 of its height: at -20 dBFS it falls by 22 steps a sample."""
    def told(db, phase):
        tone = np.sin(2 * np.pi * 50 * np.arange(24000) / 48000 + phase)
        return len(find_flat_tops(_stored(10 ** (db / 20) * np.clip(tone / 0.7, -1, 1)), 48000)) > 0
    phases = np.linspace(0, 2 * np.pi * 50 / 48000, 20, endpoint=False)
    assert all(told(-12, phase) for phase in phases)
    assert 2 < sum(told(-20, phase) for phase in phases) < 10


@pytest.mark.parametrize("size", [0.9, 0.5, 0.4])
def test_a_square_wave_has_flat_tops_though_nothing_was_clipped(size):
    y = size * np.sign(np.sin(2 * np.pi * 100 * np.arange(SR) / SR + 0.1))
    tops = find_flat_tops(y, SR)
    assert len(tops) == 200 and tops.level_dbfs == pytest.approx(20 * math.log10(size))


@pytest.mark.parametrize("hz", [50, 100, 1000])
def test_a_clipped_tone_that_was_turned_down_is_told(hz):
    """It has a few values only, as a clip of 8 bits has."""
    y = _stored(0.5 * np.clip(1.4 * np.sin(2 * np.pi * hz * np.arange(48000) / 48000 + 0.1), -1, 1))
    assert len(find_flat_tops(y, 48000)) == 2 * hz


def _of_few_levels(y):
    return [np.round(100 * y) / 128, mu_law(0.8 * y), a_law(0.8 * y),
            _stored(0.7 * mu_law(0.8 * y))]


@pytest.mark.parametrize("hz", [None, 60], ids=["voice", "60 Hz"])
def test_nothing_is_told_of_a_clip_of_few_levels(hz):
    """Its round peaks rest on one of them. The voice has hardly any that do, and it is said all
    the same that nothing can be told."""
    y = _voice() if hz is None else np.sin(2 * np.pi * hz * np.arange(SR) / SR)
    for clip in _of_few_levels(y):
        tops = find_flat_tops(clip, SR)
        assert len(tops) == 0 and tops.reason == 'few levels'


def test_a_flat_top_too_steep_for_a_round_one_is_told_in_few_levels_too():
    """In 8 bits the clip falls away from a top that was cut by more levels than from a round
    one. Mu-law has so few up there that it does at some only."""
    cut = np.clip(_voice() / 0.5, -1, 1)
    for clip in _of_few_levels(cut):
        tops = find_flat_tops(clip, SR)
        assert len(tops) > 20 and tops.reason == ''
        assert (np.abs(cut[np.round(tops.times * SR).astype(int)]) > 0.98).all()


def test_a_clip_turned_up_after_it_was_stored_is_judged_by_its_own_steps():
    """Recorded at -30 dBFS and turned up by 23 dB, a round peak rests on one value for three
    samples and has fallen by 42 steps of 16 bits two samples on, which are 3 of its own."""
    low = np.round(1000 * np.sin(2 * np.pi * 200 * np.arange(48000) / 48000)) * STEP
    assert len(find_flat_tops(low, 48000)) == 0 and find_flat_tops(low, 48000).reason == ''
    for gain in (14, 14.3, 20):
        tops = find_flat_tops(_stored(gain * low), 48000)
        assert len(tops) == 0 and tops.reason == 'few levels', gain
    for db in (-36, -30, -24):
        clean, cut = (_stored(10 ** (db / 20) * y)
                      for y in (_voice(), np.clip(_voice() / 0.7, -1, 1)))
        up = 10 ** (-(db + 3) / 20)
        clean, cut = (find_flat_tops(_stored(up * y), SR) for y in (clean, cut))
        assert len(clean) == 0 and clean.reason == '', db           # no peak of it rests
        assert len(cut) > 50 and cut.reason == '', db


@pytest.mark.parametrize("db", [-36, -38, -39.5])
def test_a_soft_clip_in_16_bits_has_levels_enough(db):
    """It has a few hundred, and a short one not every one of them."""
    for seed in range(8):
        whole = _voice(0.5, seed)
        cut = _stored(10 ** (db / 20) * np.clip(whole / 0.6, -1, 1))
        assert 200 < len(np.unique(cut)) < 1100
        tops = find_flat_tops(cut, SR)
        assert len(tops) >= 2 and tops.reason == '', seed
        for bits in (1, 2):                             # every step of 16 bits, or every other
            clean = find_flat_tops(_stored(10 ** (db / 20) * whole / bits) * bits, SR)
            assert len(clean) == 0 and clean.reason == '', (seed, bits)


def test_dither_hides_that_a_clip_had_few_levels():
    """It fills in the steps, and 60 Hz in 8 bits then has flat tops though it was not cut."""
    low = mu_law(0.8 * np.sin(2 * np.pi * 60 * np.arange(48000) / 48000))
    assert find_flat_tops(0.7 * low, 48000).reason == 'few levels'
    assert len(find_flat_tops(_stored(0.7 * low, 'triangular'), 48000)) > 100
    # so it is in 16 bits, soft and then turned up, and a fade does it as well
    at = np.arange(48000)
    low = 14 * np.round(1000 * np.sin(2 * np.pi * 200 * at / 48000)) * STEP
    assert find_flat_tops(_stored(low), 48000).reason == 'few levels'
    for y in (_stored(low, 'triangular'), _stored(low * np.minimum(at / 480, 1))):
        tops = find_flat_tops(y, 48000)
        assert len(tops) > 300 and tops.reason == ''


@pytest.mark.parametrize("offset", [0, 40])
def test_in_8_bits_a_step_is_as_large_on_the_softer_side(offset):
    """60 Hz that goes up to 120 steps and down to 40: the round bottoms rest on one step too."""
    tone = 80.3 * np.sin(2 * np.pi * 60 * np.arange(48000) / 48000 + 0.1)
    tops = find_flat_tops(np.round(offset + tone) / 128, 48000)
    assert len(tops) == 0 and tops.reason == 'few levels'


def test_clean_tones_in_mu_law_have_none_however_far_they_are_turned_down():
    """By the table of G.711, whose steps grow by twos and not smoothly. At -26 dB the rounding
    to 16 bits brings some of the faint ones closer together."""
    table = np.array([side * (((8 * m + 132) << e) - 132) / 32768
                      for side in (1, -1) for e in range(8) for m in range(16)])
    table, at = np.unique(table), np.arange(8000) / 8000
    for hz in (47, 93, 151, 223, 307, 401):
        for peak in (0.5, 0.555, 0.6, 0.65, 0.7):
            tone = peak * np.sin(2 * np.pi * hz * at + 0.1)
            near = np.searchsorted((table[1:] + table[:-1]) / 2, tone)
            for down in (0, -6, -20, -26, -30):
                tops = find_flat_tops(_stored(10 ** (down / 20) * table[near]), 8000)
                assert len(tops) == 0 and tops.reason == 'few levels', (hz, peak, down)


def test_a_cut_tone_of_few_samples_a_period_may_have_too_few_values():
    """1 kHz at 16 kHz: five on either side. At 48 kHz there are enough."""
    for sr, told in ((SR, 0), (48000, 2000)):
        tone = np.clip(1.4 * np.sin(2 * np.pi * 1000 * np.arange(sr) / sr + 0.1), -1, 1)
        tops = find_flat_tops(_stored(0.5 * tone), sr)
        assert len(tops) == told and tops.reason == ('' if told else 'few levels')
    square = 0.5 * np.sign(np.sin(2 * np.pi * 200 * np.arange(SR) / SR))    # 0 at the start
    assert find_flat_tops(square, SR).reason == 'few levels'


def test_a_clip_that_has_few_values_because_it_is_short_is_judged():
    """Seven tops held flat, four of them lower because the clip gets louder on the way. 8 bits
    have as few values, and hold them as well."""
    rng = np.random.default_rng(0)
    y = np.round(rng.uniform(-0.2, 0.2, 400), 3)
    for i, level in enumerate([0.3] * 4 + [0.5] * 3):
        y[20 + 50 * i:27 + 50 * i] = 0.1, 0.1, level, level, level, 0.1, 0.1
    y = _stored(y)
    assert len(np.unique(y)) < 300
    tops = find_flat_tops(y, SR)
    assert np.round(tops.times * SR).tolist() == [222, 272, 322] and tops.reason == ''


def test_samples_past_what_float32_holds_are_refused():
    y = _peaks([1e39] * 3, [1e39] * 3)
    with pytest.raises(FeatureError, match="float32"):
        find_flat_tops(y, SR)


def test_a_slow_rise_to_a_sudden_fall_is_no_flat_top_wherever_it_is_cut():
    """A sawtooth that goes up by two steps a sample: a piece that begins near the end of a rise
    has only its last samples, and they look flat."""
    y = 0.5 - 2 * STEP * (49 - np.arange(1000) % 50)
    assert len(find_flat_tops(y, SR)) == 0
    for first in range(1, 201):
        assert _told_tops(_tops_in_pieces(y, 200, 4, first)) == _told_tops(find_flat_tops(y, SR))


@pytest.mark.parametrize("y", [np.zeros(SR), np.full(SR, 0.5), np.full(SR, -0.5), np.zeros(0),
                               np.full(1, 0.5), np.full(3, 0.5)],
                         ids=["silence", "held high", "held low", "empty", "one", "three"])
def test_a_clip_that_never_moves_has_no_flat_tops(y):
    tops = find_flat_tops(y, SR)
    assert len(tops) == 0 and not tops and tops.times.shape == (0,)
    assert math.isnan(tops.level_dbfs) and tops.reason == ('' if y.any() else 'too quiet')


def test_flat_tops_of_integers_are_those_of_the_file():
    y = _stored(0.5 * np.clip(_voice() / 0.7, -1, 1), 'triangular')
    whole = find_flat_tops(y, SR)
    for same in (y.astype(np.float32), (y / STEP).astype(np.int16), y[:, None]):
        assert _told_tops(find_flat_tops(same, SR)) == _told_tops(whole)


def _any_clip(seed):
    """Cut or not, dithered or not, coarse or not, with long flat stretches, or steps."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(0.05, 1) * _voice(0.25, seed)
    if seed % 3:
        y = np.clip(y, -rng.uniform(0.3, 1) * y.max(), rng.uniform(0.3, 1) * y.max())
    if seed % 5 == 0:
        y[1000:1000 + rng.integers(3, 1500)] = y.max()
    if seed % 7 == 0:
        return np.round(60 * y) / 64
    if seed % 11 == 0:
        return np.repeat(np.round(rng.uniform(-1, 1, 800), 1), 5) * 0.5
    return _stored(y, [None, 'one step', 'triangular'][seed % 4 % 3], seed)


def test_flat_tops_are_what_the_docstring_says(monkeypatch):
    some = 0
    for seed in range(60):
        y = _any_clip(seed)
        times, level, reason = _one_by_one(y)
        for size in (2 ** 20, 700, 9):          # however many samples it takes in one go
            monkeypatch.setattr(inspection, '_IN_ONE_GO', size)
            assert _told_tops(find_flat_tops(y, SR)) == (
                times, pytest.approx(level, abs=1e-6, nan_ok=True), reason), (seed, size)
        some += bool(times)
    assert 20 < some < 50


def _tops_in_pieces(y, size, more, first=None):
    cuts = [0, *range(first or size, len(y), size), len(y)]
    pieces = []
    for begin, end in zip(cuts, cuts[1:]):
        from_, to = max(begin - more, 0), min(end + more, len(y))
        block = Block(y[from_:to], SR, from_, begin - from_, to - end)
        pieces.append((block, find_flat_tops(block.samples, SR)))
    return FlatTops.join(pieces)


def test_flat_tops_joined_are_those_of_the_whole():
    for seed in range(60):
        y = _any_clip(seed)
        whole = _told_tops(find_flat_tops(y, SR))
        for size, more in ((1300, 4), (97, 4), (60, 30)):
            assert _told_tops(_tops_in_pieces(y, size, more)) == whole, (seed, size)


def test_it_does_not_matter_where_a_flat_top_is_cut():
    """At every sample of a clip with long ones and short ones."""
    y = _stored(0.5 * np.clip(_voice(0.1) / 0.5, -1, 1), 'triangular')
    y[300:420] = y.max()
    whole = find_flat_tops(y, SR)
    assert len(whole) > 5
    for first in range(1, 200):
        assert _told_tops(_tops_in_pieces(y, 200, 4, first)) == _told_tops(whole), first


@pytest.mark.parametrize("sr", [8000, 44100])
def test_flat_tops_joined_over_the_blocks_of_a_file(tmp_path, sr):
    """The second half of one channel is louder: what is flat before that no longer counts."""
    cut = np.clip(_voice(8, sr=sr) / 0.7, -1, 1)
    y = np.column_stack((0.5 * cut, np.where(np.arange(len(cut)) < 5 * sr, 0.3, 0.5) * cut,
                         0.5 * 0.7 * _voice(8, sr=sr)))
    path = tmp_path / "a.wav"
    save_wave(path, y, sr)
    whole, _ = file_load(path, mono=False)
    for seconds in (0.7, 60):
        blocks = list(file_blocks(path, seconds=seconds, margin=0.01))
        for channel, first in enumerate((0, 5, None)):
            wanted = find_flat_tops(whole[:, channel], sr)
            assert (wanted.times[0] >= first) if first is not None else not wanted
            pieces = [(block, find_flat_tops(block.samples[:, channel], sr)) for block in blocks]
            assert _told_tops(FlatTops.join(pieces)) == _told_tops(wanted)
        assert seconds > 8 or sum(len(find_flat_tops(b.samples[:, 1], sr)) for b in blocks) > len(
            find_flat_tops(whole[:, 1], sr))


def test_flat_tops_of_blocks_that_do_not_overlap_are_refused():
    y = _stored(0.5 * np.clip(_voice() / 0.7, -1, 1))
    with pytest.raises(FeatureError, match=r"^FlatTops\.join\(\): the blocks do not overlap by 8 "
                                           r"samples, .* a margin of 0\.01 s$"):
        _tops_in_pieces(y, SR, 3)
    assert len(_tops_in_pieces(y, SR, 4)) > 50


def _pieces(path, channel=None, **how):
    how = {'seconds': 0.7, 'margin': 0.01, **how}
    for block in file_blocks(path, **how):
        y = block.samples if channel is None else block.samples[:, channel]
        yield block, find_flat_tops(y, block.sr)


def test_flat_tops_of_blocks_that_are_not_one_file_in_order_are_refused(tmp_path):
    """Two files would be laid over each other, and the answer would look like one."""
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    for seed, path in enumerate((a, b)):
        save_wave(path, 0.5 * np.clip(_voice(seed=seed) / 0.7, -1, 1), SR)
    some = list(_pieces(a))
    for pieces in ([*some, *_pieces(b)], [*_pieces(a, seconds=60), *_pieces(b, seconds=60)],
                   [*some, *some], [*_pieces(a, end=1.5), *_pieces(b, end=1.5)], some[::-1],
                   some[:1] + some[2:], [some[1], some[0], *some[2:]]):
        with pytest.raises(FeatureError, match="give it the blocks of one file in order"):
            FlatTops.join(pieces)
    slow = [(dataclasses.replace(block, sr=8000), tops) for block, tops in some[1:]]
    with pytest.raises(FeatureError, match="a block is at 8000 Hz, and the one before at 16000"):
        FlatTops.join([some[0], *slow])
    with pytest.raises(FeatureError, match="not the flat tops of the samples of the block"):
        FlatTops.join((block, tops) for (block, _), (_, tops) in zip(
            _pieces(a, start=1, end=2), _pieces(b, start=1, end=2)))


@pytest.mark.parametrize("start, end", [(0, None), (0, 1.3), (0.7, None), (0.7, 2.1), (1, 1.5)])
def test_flat_tops_from_a_start_to_an_end_are_those_of_what_lies_between(tmp_path, start, end):
    """The margins reach past both, and are louder there and cut higher. Nor is it the other
    channel that is looked at again without them."""
    cut = np.clip(_voice() / 0.7, -1, 1)
    at = np.arange(len(cut)) / SR
    y = np.where((at >= start) & (at < (end or 9)), 0.4, 0.6) * cut
    path = tmp_path / "a.wav"
    save_wave(path, np.column_stack((0.3 * _voice(seed=1), y)), SR)
    whole, _ = file_load(path, mono=False)
    part = whole[round(start * SR):None if end is None else round(end * SR), 1]
    wanted = find_flat_tops(part, SR)
    assert wanted
    for margin in (0.01, 0.5, 5):
        for seconds in (0.2, 0.7, 60):
            tops = FlatTops.join(_pieces(path, 1, start=start, seconds=seconds, margin=margin,
                                         **({} if end is None else {'end': end})))
            assert np.round(tops.times * SR).tolist() == (
                np.round(wanted.times * SR) + round(start * SR)).tolist(), (margin, seconds)
            assert tops.level_dbfs == wanted.level_dbfs and tops.reason == wanted.reason


@pytest.mark.parametrize("find, join", [(find_flat_tops, FlatTops.join), (find_gaps, Gaps.join)])
def test_what_was_found_in_the_same_samples_as_float64_is_taken(tmp_path, find, join):
    """Their differences are not rounded to float32, so the step, which is from just under zero
    to just over it here, is a hair off."""
    path = tmp_path / "a.wav"
    y = 0.37 * np.clip(_voice() / 0.7, -1, 1)
    y[30000:32000] = y[30000]
    y[SR:SR + 2] = -1.1e-9, 2.3e-9
    save_wave(path, y, SR, subtype='FLOAT')
    blocks = list(file_blocks(path, seconds=0.7, margin=0.15, start=1))
    assert find_gaps(blocks[0].samples, SR).step != find_gaps(
        blocks[0].samples.astype(np.float64), SR).step
    wide, narrow = (join((block, find(block.samples.astype(dtype), SR)) for block in blocks)
                    for dtype in (np.float64, np.float32))
    if find is find_gaps:
        assert _in_samples(wide.found) == _in_samples(narrow.found) == [(30000, 32000, y_at(path))]
    else:
        assert len(wide) > 20 and _told_tops(wide) == _told_tops(narrow)


def y_at(path, sample=30000):
    return float(file_load(path)[0][sample])


def test_no_pieces_have_no_flat_tops():
    tops = FlatTops.join([])
    assert len(tops) == 0 and math.isnan(tops.level_dbfs)


# -- seams ---------------------------------------------------------------------------------

def test_the_ratio_is_the_bend_at_the_seam_over_the_sharpest_elsewhere():
    """A parabola bends by 2 at every sample. Lifted by 10 from the seam on, it bends by
    12 and by -8 at the two samples there."""
    y = np.arange(-600.0, 600.0) ** 2 * 1e-6
    assert seam_ratio(y[:600], y[600:]) == pytest.approx(1.0)
    assert seam_ratio(y[:600], y[600:] + 10e-6) == pytest.approx(6.0)
    assert seam_ratio(y[:600] + 10e-6, y[600:]) == pytest.approx(6.0)


def test_only_the_512_samples_either_side_are_looked_at():
    y = np.arange(-600.0, 600.0) ** 2 * 1e-6
    y[600 - 513] += 1.0
    y[600 + 512] += 1.0
    assert seam_ratio(y[:600], y[600:]) == pytest.approx(1.0)
    y[600 - 512] += 1.0
    assert seam_ratio(y[:600], y[600:]) < 0.01


@pytest.mark.parametrize("below", [None, 1000, 200])
def test_a_recording_that_goes_on_never_reaches_two(below):
    y = _smooth(30 * SR, below, 1) if below else _noise(30 * SR, 500, 1)
    cuts = np.random.default_rng(2).integers(512, len(y) - 512, 1000)
    assert max(seam_ratio(y[:p], y[p:]) for p in cuts) < 2


@pytest.mark.parametrize("below,share", [(1000, 0.65), (200, 0.98)])
def test_lost_samples_show_in_a_smooth_sound(below, share):
    y = _smooth(30 * SR, below, 1)
    cuts = np.random.default_rng(2).integers(512, len(y) - 700, 1000)
    assert np.mean([seam_ratio(y[:p], y[p + 137:]) > 2 for p in cuts]) > share


def test_lost_samples_do_not_show_in_white_noise():
    """What the docstring warns of: under 2 is no proof that nothing is missing."""
    y = _noise(30 * SR, 500, 1)
    cuts = np.random.default_rng(2).integers(512, len(y) - 700, 1000)
    assert max(seam_ratio(y[:p], y[p + 137:]) for p in cuts) < 2


def test_nothing_to_go_by_is_nan():
    flat, y = np.zeros(1000), _noise(1000, 500)
    assert math.isnan(seam_ratio(flat, flat)) and math.isnan(seam_ratio(flat, flat + 0.5))
    assert math.isnan(seam_ratio(y[:511], y)) and math.isnan(seam_ratio(y, y[:511]))
    assert seam_ratio(y[:512], y[:512]) > 0


# -- transients ----------------------------------------------------------------------------

def _levels(sounds, seconds=2, sr=SR, floor=-60.0):
    """A clip that is at *floor* dB in every 5 ms, and at the levels of *sounds* above it in
    the frames from each one's place on."""
    level = np.full(200 * seconds, floor)
    for at, above in sounds.items():
        level[at:at + len(above)] = floor + np.asarray(above)
    frame = np.arange(seconds * sr) * 200 // sr
    return 10 ** (level[frame] / 20) * np.where(np.arange(seconds * sr) % 2, 1, -1)


def _told(y, sr=SR, **kwargs):
    return [(t.time, round(t.rise_db, 6)) for t in find_transients(y, sr, **kwargs)]


def test_a_knock_is_told_with_its_time_and_height():
    assert _told(_levels({100: [30, 25, 12], 300: [20]})) == [(0.5, 30.0), (1.5, 20.0)]


def test_it_has_to_stand_out_by_min_rise_db():
    y = _levels({100: [14.9], 200: [15.1]})
    assert _told(y) == [(1.0, 15.1)]
    assert _told(y, min_rise_db=14) == [(0.5, 14.9), (1.0, 15.1)]


def test_it_has_to_get_10_db_louder_within_10_ms():
    assert _told(_levels({100: [6, 12, 18.1, 3]})) == [(0.51, 18.1)]
    assert _told(_levels({100: [4.9, 9.8, 14.7, 19.6, 24.5]})) == []


def test_it_has_to_be_10_db_down_within_100_ms():
    assert _told(_levels({100: [20] * 20})) == [(0.5, 20.0)]
    assert _told(_levels({100: [20] * 21})) == []
    assert _told(_levels({100: [20] + [10.1] * 20})) == []
    assert _told(_levels({100: [20] + [10] * 40})) == [(0.5, 20.0)]


def test_a_sound_that_goes_on_rising_is_one():
    """Told from where it begins, with the height of its loudest."""
    assert _told(_levels({100: [15, 30, 45, 60, 60]})) == [(0.5, 60.0)]
    assert _told(_levels({100: [20, 20, 26]})) == [(0.5, 26.0)]
    assert _told(_levels({100: [15, 30, 45, 60], 106: [30]})) == [(0.5, 60.0), (0.53, 30.0)]


def test_the_background_is_that_of_the_second_around():
    """A pump comes on in the middle: not a transient, and a knock counts from its level."""
    y = np.concatenate((_levels({200: [18]}), _levels({200: [18]}, floor=-40.0)))
    assert _told(y) == [(1.0, 18.0), (3.0, 18.0)]
    # 0.3 s that are louder are not yet the background
    assert _told(_levels({200: [35] + [20] * 60})) == [(1.0, 35.0)]


def test_over_digital_silence_every_sound_is_infinitely_high():
    y = _levels({100: [30]})
    y[np.abs(y) < 0.01] = 0
    assert find_transients(y, SR) == [Transient(0.5, math.inf)]
    assert find_transients(np.zeros(SR), SR) == []


@pytest.mark.parametrize("offset", [0.005, 0.02, -0.5])
def test_an_offset_changes_nothing(offset):
    y = _levels({100: [22], 300: [40, 20]}, floor=-66.0)
    assert _told(y) == [(0.5, 22.0), (1.5, 40.0)]
    assert _told(y + offset) == _told(y)
    quiet = _levels({100: [30]})
    quiet[np.abs(quiet) < 0.01] = 0
    assert find_transients(quiet.astype(np.float32) + np.float32(offset), SR) == [
        Transient(0.5, math.inf)]


def test_the_offset_is_that_of_the_second_around():
    """It moves in the middle, and there is no sound in that but the jump."""
    y = np.concatenate((_levels({100: [22]}, floor=-66.0) + 0.02,
                        _levels({300: [22]}, floor=-66.0) - 0.03))
    assert _told(y) == [(0.5, 22.0), (3.5, 22.0)]


def test_a_low_thump_is_not_taken_for_an_offset():
    """Half a period of 30 Hz: a frame has next to nothing but its mean."""
    y = _noise(2 * SR, 30)
    y[SR:SR + 267] += 0.02 * np.sin(2 * np.pi * 30 * np.arange(267) / SR)
    (told, height), = _told(y)
    assert told == pytest.approx(1.0, abs=0.005) and height > 20


def test_it_has_to_be_as_loud_as_one_step_of_16_bits():
    for seed in range(5):
        y = _noise(10 * SR, 0.14, seed)
        assert np.count_nonzero(y) > 30 and find_transients(y, SR) == []
    assert _told(_levels({100: [30.1], 300: [29.9]}, floor=20 * math.log10(STEP) - 30)) == [
        (0.5, 30.1)]


@pytest.mark.parametrize("below", [None, 1000, 200])
def test_steady_noise_has_none(below):
    y = _smooth(60 * SR, below) if below else _noise(60 * SR, 500)
    assert find_transients(y, SR) == []


@pytest.mark.parametrize("sr", [1, 7, 60, 100, 250, 300])
def test_the_min_seconds_it_asks_for_will_do(sr):
    with pytest.raises(FeatureError) as refused:
        find_gaps(np.zeros(100), sr)
    enough = float(str(refused.value).split()[-3])
    assert len(find_gaps(np.zeros(100), sr, min_seconds=enough).found) == 1


def test_neither_have_the_ends_of_short_clips():
    y = _smooth(300 * 2 * SR, 200) * 0.0005 + 0.01
    assert [find_transients(clip, SR) for clip in y.reshape(300, -1)] == [[]] * 300


@pytest.mark.parametrize("n", [0, 1, 79, 80, 160, 400])
def test_a_clip_too_short_for_a_transient_has_none(n):
    assert find_transients(_noise(n, 500), SR) == []


def test_what_the_two_ends_hide():
    assert _told(_levels({1: [30]})) == [] and _told(_levels({2: [30]})) == [(0.01, 30.0)]
    assert _told(_levels({390: [30] * 10})) == [] and _told(_levels({390: [30] * 9})) == [
        (1.95, 30.0)]


@pytest.mark.parametrize("sr", [1000, 11025, 16000, 22050, 44100])
def test_in_blocks_it_is_the_whole_file(tmp_path, sr):
    """Read from a whole number of frames on. At 44100 Hz one is 220 samples, not 220.5."""
    rng = np.random.default_rng(sr)
    size = round(0.005 * sr)
    n = int(20.3 * sr)
    y = 0.01 * rng.standard_normal(n) + 0.05 * np.sin(2 * np.pi * 0.3 * np.arange(n) / sr)
    knock = np.exp(-np.arange(sr // 20) / (sr / 200))
    at = np.sort(rng.uniform(0.1, 20.1, 60))
    for start in (at * sr).astype(int):
        y[start:start + len(knock)] += rng.uniform(0.05, 0.9) * knock * rng.choice([-1, 1])
    path = tmp_path / "a.wav"
    save_wave(path, y, sr, subtype='FLOAT')
    whole = [(round(t.time * sr), t.rise_db) for t in find_transients(file_load(path)[0], sr)]
    assert len(whole) > 30
    assert all(begin % size == 0 and np.min(np.abs(at * sr - begin)) < 1.2 * size
               for begin, _ in whole)
    for seconds in (1, 3.0007, 0.31):
        found = []
        for block in file_blocks(path, seconds=seconds, margin=1.5):
            skip = -block.offset % size
            begins = [(block.offset + skip + round(t.time * sr), t.rise_db)
                      for t in find_transients(block.samples[skip:], sr)]
            own = range(block.offset + block.before,
                        block.offset + len(block.samples) - block.after)
            found += [(begin, rise) for begin, rise in begins if begin in own]
        assert found == whole


@pytest.mark.parametrize("call,match", [
    (lambda: find_gaps(np.zeros((100, 2)), SR), r"^find_gaps\(\): takes mono"),
    (lambda: find_gaps(np.r_[np.zeros(100), np.nan], SR), r"^find_gaps\(\): .*not finite"),
    (lambda: find_gaps(np.array([1e300, -1e300] * 2000), SR), r"^find_gaps\(\): .*as high as"),
    (lambda: find_gaps(np.zeros(100), 0), r"^find_gaps\(\): .*sample rate"),
    (lambda: find_gaps(np.zeros(100), SR, min_seconds=0), r"^find_gaps\(\): min_seconds"),
    (lambda: find_gaps(np.zeros(100), SR, min_seconds=15 / SR),
     r"^find_gaps\(\): min_seconds=0\.0009375 is only 15 sample"),
    (lambda: find_gaps(np.zeros(100), 100),
     r"^find_gaps\(\): min_seconds=0\.05 is only 5 sample\(s\) at 100 Hz, and a gap takes 16 or "
     r"more; unless that rate is wrong, set min_seconds to 0\.16 or more$"),
    (lambda: find_flat_tops(np.zeros((100, 2)), SR), r"^find_flat_tops\(\): takes mono"),
    (lambda: find_flat_tops(np.r_[np.zeros(100), np.nan], SR),
     r"^find_flat_tops\(\): .*not finite"),
    (lambda: find_flat_tops(np.zeros(100), -1), r"^find_flat_tops\(\): .*sample rate"),
    (lambda: seam_ratio(np.zeros((600, 2)), np.zeros(600)), r"^seam_ratio\(\): takes mono"),
    (lambda: seam_ratio(np.zeros(600), np.r_[np.zeros(600), np.inf]),
     r"^seam_ratio\(\): .*not finite"),
    (lambda: find_transients(np.zeros((100, 2)), SR), r"^find_transients\(\): takes mono"),
    (lambda: find_transients(np.r_[np.zeros(100), np.nan], SR),
     r"^find_transients\(\): .*not finite"),
    (lambda: find_transients(np.zeros(100), 999), r"^find_transients\(\): .*1000 Hz"),
    (lambda: find_transients(np.zeros(100), SR, min_rise_db=0),
     r"^find_transients\(\): min_rise_db"),
])
def test_bad_input_is_refused(call, match):
    with pytest.raises(FeatureError, match=match):
        call()
