# -*- coding: utf-8 -*-
"""find_gaps, seam_ratio and find_transients: what a recorder leaves in a clip."""
import math

import numpy as np
import pytest

from kudio import file_load, save_wave
from kudio.core.blocks import Block, file_blocks
from kudio.core.inspection import Gaps, Transient, find_gaps, find_transients, seam_ratio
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
