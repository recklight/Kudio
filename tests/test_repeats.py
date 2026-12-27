# -*- coding: utf-8 -*-
"""find_repeats: passages that are in the clips twice, sample for sample."""
import contextlib
import gc
import io
import struct
import tracemalloc
import warnings
import weakref

import numpy as np
import pytest
import soundfile

import kudio
from kudio.core import repeats
from kudio.core.repeats import Repeat, find_repeats
from kudio.exceptions import AudioIOError, FeatureError

SR = 8000
LEAST = 4000                                    # the 0.5 s of min_seconds


def _noise(n, seed=0, steps=300):
    """White noise of *steps* 16-bit steps."""
    y = np.round(steps * np.random.default_rng(seed).standard_normal(n)) / 32768
    return y.astype(np.float32)


def _pasted(q, p, n, seconds=3):
    """Two clips, the second with the *n* samples from *q* of the first at *p*, and no sample
    either side of them equal by chance."""
    one, two = _noise(seconds * SR, 1), _noise(seconds * SR, 2)
    two[p:p + n] = one[q:q + n]
    for at in (p - 1, p + n):
        if 0 <= at < len(two) and 0 <= at - p + q < len(one):
            two[at] = one[at - p + q] + 0.01
    return one, two


def _in_samples(found, sr=SR):
    return [(r.first, round(r.first_start * sr), r.second, round(r.second_start * sr),
             round(r.duration * sr)) for r in found]


# -- where -----------------------------------------------------------------------------------

@pytest.mark.parametrize("q,p", [(0, 0), (0, 20000), (20000, 0), (20000, 20000), (7003, 1501),
                                 (1501, 7003)])
def test_a_passage_is_told_with_both_places_and_its_length(q, p):
    assert find_repeats(_pasted(q, p, LEAST), SR) == [Repeat(0, q / SR, 1, p / SR, 0.5)]


def test_a_passage_is_told_wherever_the_blocks_end(monkeypatch):
    """128 samples, read 300 at a time, begun at each sample in turn."""
    monkeypatch.setattr(repeats, '_BLOCK', 300)
    one, two = _noise(500, 1), _noise(1000, 2)
    for p in range(200, 530):
        y = two.copy()
        y[p:p + 128] = one[100:228]
        y[p - 1], y[p + 128] = one[99] + 0.01, one[228] + 0.01
        assert _in_samples(find_repeats([one, y], 1000, min_seconds=0.128), 1000) == \
            [(0, 100, 1, p, 128)]


def test_a_sample_short_of_the_least_length_is_not_told():
    clips = _pasted(7003, 1501, LEAST - 1)
    assert find_repeats(clips, SR) == []
    assert _in_samples(find_repeats(clips, SR, min_seconds=(LEAST - 1) / SR)) == \
        [(0, 7003, 1, 1501, LEAST - 1)]


def test_a_passage_quieter_than_the_samples_around_it():
    """The two places most worth keeping are the ones just before and just after it, and its
    own are *LEAST* - 63 in a row."""
    held = np.repeat(_noise(LEAST // 4, 3), 4)
    held[:64], held[-64:] = np.repeat(_noise(32, 4), 2), np.repeat(_noise(32, 5), 2)
    held[64:68], held[-68:-64] = held[63], held[-64]
    one, two = _pasted(7003, 1501, LEAST)
    one[7003:7003 + LEAST] = two[1501:1501 + LEAST] = held
    assert _in_samples(find_repeats([one, two], SR)) == [(0, 7003, 1, 1501, LEAST)]


def test_a_clip_that_repeats_itself():
    y = _noise(3 * SR, 1)
    y[15000:20000] = y[2000:7000]
    y[[14999, 20000]] = 0.5
    assert _in_samples(find_repeats([y], SR)) == [(0, 2000, 0, 15000, 5000)]


@pytest.mark.parametrize("block", [300, 1024, 5000])
def test_every_passage_a_search_of_every_offset_finds(monkeypatch, block):
    """At all offsets, over the edges of the blocks, overlapping, with silence and tones in
    them, and in a clip that got stuck: what comes out is what comparing the clips at every
    offset gives."""
    monkeypatch.setattr(repeats, '_BLOCK', block)
    rng = np.random.default_rng(block)
    told = 0
    for seed in range(25):
        least = int(rng.integers(128, 400))
        clips = [_noise(int(rng.integers(100, 2500)), (block, seed, k), 20) for k in range(3)]
        for y in clips:
            for start in range(0, len(y), 100):
                if rng.random() < 0.3 * (seed % 3):
                    y[start:start + 100] = 0
            if seed % 2:
                start, n = int(rng.integers(0, len(y))), int(rng.integers(50, 700))
                y[start:start + n] = np.resize(_noise(16, 9), n)[:len(y) - start]
        for _ in range(rng.integers(1, 6)):
            a, b = (clips[k] for k in rng.integers(0, 3, 2))
            n = int(rng.integers(least - 3, 3 * least))
            if n < min(len(a), len(b)):
                q, p = rng.integers(0, len(a) - n), rng.integers(0, len(b) - n)
                b[p:p + n] = a[q:q + n].copy()
        if seed % 5 == 0:
            start, n = len(clips[0]) // 2, int(rng.integers(40, 700))
            clips[0][start:] = np.resize(clips[0][max(start - n, 0):start],
                                         len(clips[0]) - start)
        found = find_repeats(clips, 1000, min_seconds=least / 1000)
        assert _in_samples(found, 1000) == _at_every_offset(clips, least), seed
        told += len(found)
    assert told > 25


def _at_every_offset(clips, least):
    once = [_come_round_later(y, least) for y in clips]
    out = []
    for j, b in enumerate(clips):
        runs = []
        for i, a in enumerate(clips[:j + 1]):
            for shift in range(1 if i == j else least - len(a), len(b) - least + 1):
                q, p = max(0, -shift), max(0, shift)
                n = min(len(a) - q, len(b) - p)
                same = np.concatenate(([False], a[q:q + n] == b[p:p + n], [False]))
                edges = np.flatnonzero(same[1:] != same[:-1]).tolist()
                runs += [(i, q + s, p + s, e - s) for s, e in zip(edges[::2], edges[1::2])
                         if e - s >= least and np.any(once[i][q + s:q + e - 63])]
        found = []
        for i, q, p, n in sorted(runs):
            if np.count_nonzero(np.diff(b[p:p + n])) >= 64 and not any(
                    s <= p and p + n <= s + m for _, _, s, m in found):
                found.append((i, q, p, n))
        out += [(i, q, j, p, n) for i, q, p, n in sorted(found, key=lambda run: run[2])]
    return out


def _come_round_later(y, least):
    """Where 64 samples begin that are not all one value and are nowhere else in *y* less than
    *least* away."""
    places = {}
    for p in range(len(y) - 63):
        places.setdefault((y[p:p + 64] + np.float32(0)).tobytes(), []).append(p)
    out = np.zeros(len(y), dtype=bool)
    for at in places.values():
        gaps = np.diff(at, prepend=at[0] - least, append=at[-1] + least)
        out[np.array(at)[(gaps[:-1] >= least) & (gaps[1:] >= least)]] = np.ptp(
            y[at[0]:at[0] + 64]) > 0
    return out


# -- what is told, and against which ---------------------------------------------------------

def test_the_same_clip_over_and_over_is_told_against_the_first():
    y = _noise(SR, 1)
    assert find_repeats([y] * 20, SR) == [Repeat(0, 0.0, k, 0.0, 1.0) for k in range(1, 20)]


def test_the_order_given_says_which_came_first():
    one, two = _pasted(7003, 1501, LEAST)
    assert _in_samples(find_repeats([two, one], SR)) == [(0, 1501, 1, 7003, LEAST)]


def test_a_longer_passage_from_a_later_clip_is_told_as_well():
    first, second = _noise(SR, 1), _noise(2 * SR, 2)
    second[:SR] = first
    third = np.concatenate((_noise(100, 3), second[:3 * SR // 2], _noise(100, 4)))
    assert _in_samples(find_repeats([first, second, third], SR)) == [
        (0, 0, 1, 0, SR), (0, 0, 2, 100, SR), (1, 0, 2, 100, 3 * SR // 2)]


def test_a_copy_with_one_sample_changed():
    """The third clip is the second but for that sample, and it begins with the first. The
    part before the sample is in the first as well, the part after it goes on for longer."""
    first, rest = _noise(SR, 1), _noise(3000, 2)
    third = np.concatenate((first, rest))
    second = third.copy()
    second[3000] += 0.01
    assert _in_samples(find_repeats([first, second, third], SR)) == [
        (0, 3001, 1, 3001, 4999), (0, 0, 2, 0, SR), (1, 3001, 2, 3001, 7999)]


@pytest.mark.parametrize("elsewhere", ["in the clip", "in one before it"])
def test_what_a_passage_holds_may_be_in_other_places_as_well(elsewhere):
    """The passage is silent but for 64 samples, which an earlier place has too, with less
    silence around them."""
    burst = _noise(64, 4)
    one, other, two = np.zeros(3 * SR), np.zeros(3 * SR), _noise(3 * SR, 2)
    one[11000:11064] = burst
    one[[8999, 13000]] = 0.5
    two[1501:1501 + LEAST] = one[9000:13000]
    earlier = one if elsewhere == "in the clip" else other
    earlier[5000:5064] = burst
    earlier[[4000, 6000]] = 0.25
    clips = [one, two] if earlier is one else [other, one, two]
    assert _in_samples(find_repeats(clips, SR)) == \
        [(len(clips) - 2, 9000, len(clips) - 1, 1501, LEAST)]


@pytest.mark.parametrize("others", [16, 17])
def test_a_sound_may_be_in_16_places_before_the_passage(others):
    """And in no more. The passage is silent but for 64 samples, and so are the places before
    it, with less silence around them."""
    burst, two = _noise(64, 4), _noise(3 * SR, 2)
    one = np.zeros((others + 2) * 5000, np.float32)
    for k in range(others):
        one[5000 * k + 2500:5000 * k + 2564] = burst
        # another mark in each, so that no two of them are a passage
        one[[5000 * k + 2400 - k, 5000 * k + 2664 + k]] = 0.25
    at = 5000 * others + 500
    one[[at - 1, at + LEAST]] = 0.5
    one[at + 2000:at + 2064] = burst
    two[1501:1501 + LEAST] = one[at:at + LEAST]
    assert _in_samples(find_repeats([one, two], SR)) == \
        ([(0, at, 1, 1501, LEAST)] if others == 16 else [])


@pytest.mark.parametrize("seed", range(5))
def test_the_liveliest_part_of_a_passage_is_what_it_is_known_by(seed):
    """A click in silence is in far more than 16 places here. The 64 samples of noise next to
    it are in one."""
    one, two = np.zeros(40 * SR, np.float32), _noise(3 * SR, 2)
    one[2000::4500] = 0.5
    at = 30 * SR + 700 * seed
    one[at + 2000:at + 2064] = _noise(64, seed + 10)
    one[[at - 1, at + LEAST]] = 0.25
    two[1501:1501 + LEAST] = one[at:at + LEAST]
    assert (0, at, 1, 1501, LEAST) in _in_samples(find_repeats([one, two], SR))


@pytest.mark.parametrize("y", [
    np.zeros(5 * SR), np.full(5 * SR, 0.25), np.repeat([0.0, 0.25, 0.0], 2 * SR),
    np.tile(0.5 * np.sin(2 * np.pi * np.arange(80) / 80), 5 * SR // 80),
], ids=["silence", "one value", "a step", "tone"])
def test_silence_and_tones_are_not_told(y):
    assert find_repeats([y.astype(np.float32)] * 2, SR) == []


@pytest.mark.parametrize("rounds", [2, 3, 16, 17, 40])
def test_a_recorder_that_got_stuck_is_told_as_one_passage(rounds):
    """However often it wrote the same buffer, and with a take either side of it."""
    loop, before = _noise(5000, 1), _noise(3000, 2)
    y = np.concatenate((before, np.tile(loop, rounds), _noise(3000, 3)))
    y[[2999, 3000 + 5000 * rounds]] = 0.5
    assert _in_samples(find_repeats([y], SR)) == [(0, 3000, 0, 8000, 5000 * (rounds - 1))]


def test_a_loop_begun_at_another_point_is_told_from_where_it_first_is():
    """The second clip begins 30 samples into it. From the next round on it is also what the
    first clip has from its start, which is earlier than that."""
    n = 6000
    loop = _noise(n, 1)
    one = np.concatenate((_noise(500, 2), np.tile(loop, 4), _noise(500, 3)))
    two = np.concatenate((_noise(700, 4), np.tile(np.roll(loop, -30), 2), _noise(700, 5)))
    assert _in_samples(find_repeats([one, two], SR)) == [
        (0, 500, 0, 500 + n, 3 * n), (0, 530, 1, 700, 2 * n), (0, 500, 1, 670 + n, n + 30)]


def test_what_comes_round_sooner_than_the_least_length_is_left_out():
    """It cannot be told from a tone, unless a shorter passage is asked for."""
    for n, told in ((LEAST, [(0, 0, 0, LEAST, 9 * LEAST)]), (LEAST - 1, [])):
        y = np.tile(_noise(n, 1), 10)
        assert _in_samples(find_repeats([y], SR)) == told
    assert find_repeats([y, y], SR) == []
    assert _in_samples(find_repeats([y], SR, min_seconds=(LEAST - 1) / SR)) == \
        [(0, 0, 0, LEAST - 1, 9 * (LEAST - 1))]


@pytest.mark.parametrize("n,rounds,block", [
    (250, LEAST // 250, 2 * LEAST), (LEAST - 1, 3, 2 * LEAST), (LEAST - 1, 3, 4 * LEAST - 120)])
def test_a_loop_that_is_left_out_is_so_in_two_clips_as_well(monkeypatch, n, rounds, block):
    """Its first round has another only after it, its last round only before it. The last of the
    blocks ends just after a place that would be kept in the third round, and the next such
    place has the round before it *least* - 1 samples back."""
    monkeypatch.setattr(repeats, '_BLOCK', block)
    loop = np.tile(_noise(n, 1), rounds)
    one, two = np.concatenate((loop, _noise(SR, 2))), np.concatenate((loop, _noise(SR, 3)))
    assert find_repeats([one, two], SR) == []


@pytest.mark.parametrize("period", [16, 48, 80, 441, 1000])
def test_a_passage_that_is_mostly_a_tone_is_told(period):
    """What is left out is the tone, not what is around it."""
    one, two = _pasted(7003, 1501, LEAST)
    one[7103:10903] = two[1601:5401] = np.resize(_noise(period, 3), 3800)
    assert _in_samples(find_repeats([one, two], SR)) == [(0, 7003, 1, 1501, LEAST)]


def test_a_passage_that_goes_from_a_tone_into_silence_is_told(monkeypatch):
    """Where the tone ends is all there is to know it by. The first block is judged up to
    sample 3936, the last place where 64 samples are nothing but the tone: they rank before
    those of its end, and so do the ones that come after the passage."""
    monkeypatch.setattr(repeats, '_BLOCK', 2 * LEAST)
    one, two = _noise(3 * SR, 1), _noise(3 * SR, 2)
    one[:7850] = 0
    one[:4000] = np.resize(np.repeat([0.2, 0.1, 0.3, 0.5, 0.4, 0.6, 0.7, 0.0], 2), 4015)[15:]
    two[1501:1501 + LEAST] = one[3800:3800 + LEAST]
    two[1500] = two[1501 + LEAST] = 0.8
    assert _in_samples(find_repeats([one, two], SR)) == [(0, 3800, 1, 1501, LEAST)]


def test_a_passage_has_to_change_64_times():
    """Half a second of nearly nothing is equal by chance."""
    for changes, told in ((63, []), (64, [(0, 7003, 1, 1501, LEAST)])):
        one, two = _pasted(7003, 1501, LEAST)
        at = np.sort(np.random.default_rng(1).choice(np.arange(1, LEAST), changes, False))
        one[7003:7003 + LEAST] = two[1501:1501 + LEAST] = \
            np.searchsorted(at, np.arange(LEAST), side='right') % 2 / 32768
        assert _in_samples(find_repeats([one, two], SR)) == told


@pytest.mark.parametrize("steps", [0.1, 0.12, 0.15, 0.2])
def test_noise_under_one_step_is_not_told(steps):
    """Five minutes, mostly 0: thousands of half seconds that differ in a few samples."""
    assert find_repeats([_noise(30 * SR, k, steps) for k in range(10)], SR) == []


def test_silence_is_passed_over_a_step_at_a_time():
    """An hour of it is 173 million samples at 48 kHz."""
    looks = []

    class Counted(np.ndarray):
        def __getitem__(self, key):
            looks.append(key)
            return super().__getitem__(key)

    index = repeats._Index(LEAST, repeats._Tables())
    kept, last, ahead = index._choose(np.zeros(10 ** 6, np.uint64).view(Counted), None, 0, -1,
                                      index.step - 1, 10 ** 6)
    assert kept == [] and last >= 10 ** 6 - index.step and ahead == 10 ** 6
    assert len(looks) < 5 * (10 ** 6 / index.step + 1)


@pytest.mark.parametrize("below,steps", [(None, 0.3), (400, 1), (100, 3)])
def test_a_quiet_recording_is_searched_as_well(below, steps):
    """So quiet and smooth that most samples are equal to the one before."""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(3)
    clips = rng.standard_normal((2, 3 * SR))
    if below:
        clips = sosfilt(butter(4, below, fs=SR, output='sos'), clips)
    clips = (np.round(steps * clips / np.std(clips)) / 32768).astype(np.float32)
    for _ in range(20):
        q, p = rng.integers(0, 2 * SR, 2)
        one, two = clips[0], clips[1].copy()
        two[p:p + LEAST] = one[q:q + LEAST]
        (found,) = _in_samples(find_repeats([one, two], SR))
        assert found[1] - found[3] == q - p and found[4] >= LEAST


def test_minus_zero_is_zero():
    y = _noise(SR, 1)
    y[::3] = 0
    upside_down = -y                                # the same clip, its zeros -0
    assert np.any(np.signbit(-upside_down[::3]) != np.signbit(upside_down[::3]))
    assert find_repeats([-upside_down, np.where(y == 0, -0.0, y)], SR) == \
        [Repeat(0, 0.0, 1, 0.0, 1.0)]


def test_a_copy_with_other_numbers_is_not_found():
    y = _noise(3 * SR, 1)
    assert find_repeats([y, 0.9 * y], SR) == []
    assert find_repeats([y, kudio.resample(kudio.resample(y, SR, 16000), 16000, SR)], SR) == []


# -- files -----------------------------------------------------------------------------------

def _three():
    """The second has a passage of the first, the third is the second again."""
    one, two = _pasted(7003, 1501, LEAST)
    return [one, two, two]


#: what is in _three: the third has the passage from the first, and more from the second
THREE = [(0, 7003, 1, 1501, LEAST), (1, 0, 2, 0, 3 * SR), (0, 7003, 2, 1501, LEAST)]


@pytest.mark.parametrize("name,subtype", [("wav", "PCM_16"), ("wav", "PCM_24"), ("wav", "FLOAT"),
                                          ("flac", "PCM_16"), ("aiff", "PCM_16")])
@pytest.mark.parametrize("block", [1000, 1 << 20])
def test_files_give_what_their_samples_give(tmp_path, monkeypatch, name, subtype, block):
    """And are read a piece at a time, not whole."""
    monkeypatch.setattr(repeats, '_BLOCK', block)
    monkeypatch.setattr(repeats, '_source', None)
    clips, paths = _three(), []
    for k, y in enumerate(clips):
        paths.append(tmp_path / f"{k}.{name}")
        kudio.save_wave(paths[-1], y, SR, subtype=subtype)
    found = find_repeats(paths)
    assert found == find_repeats(clips, SR) and _in_samples(found) == THREE
    assert find_repeats([str(path) for path in paths]) == found


@pytest.mark.parametrize("name,subtype", [("sds", "PCM_16"), ("paf", "PCM_24")])
def test_a_file_in_packets_is_told_to_its_last_sample(tmp_path, monkeypatch, name, subtype):
    """After a seek into the last packet, of 40 or 10 samples, libsndfile gives nothing of it."""
    monkeypatch.setattr(repeats, '_BLOCK', 10)
    paths = [tmp_path / f"{k}.{name}" for k in range(2)]
    for path in paths:
        soundfile.write(path, _noise(2 * SR), SR, subtype, format=name.upper())
    assert _in_samples(find_repeats(paths)) == [(0, 0, 1, 0, 2 * SR)]


def test_an_mp3_is_read_past_the_length_in_its_header(tmp_path):
    """Two takes in one file, with the header of the first: libsndfile stops there."""
    data = b''
    for seed in (1, 2):
        take = io.BytesIO()
        soundfile.write(take, _noise(3 * SR, seed), SR, format='MP3')
        data += take.getvalue()
    paths = [tmp_path / "a.mp3", tmp_path / "b.mp3"]
    for path in paths:
        path.write_bytes(data)
    assert soundfile.info(str(paths[0])).frames == 3 * SR
    found, = find_repeats(paths)
    assert (found.first, found.second) == (0, 1)
    assert found.first_start == found.second_start < 0.1 and 5.9 < found.duration < 6.3


def test_channels_are_averaged_in_files_and_arrays_alike(tmp_path):
    clips = [np.stack((y, _noise(len(y), 9 + k)), axis=1) for k, y in enumerate(_three())]
    clips[1][1501:1501 + LEAST, 1] = clips[0][7003:7003 + LEAST, 1]
    clips[2] = clips[1]
    paths = [tmp_path / f"{k}.wav" for k in range(3)]
    for path, y in zip(paths, clips):
        kudio.save_wave(path, y, SR)
    found = find_repeats(paths)
    assert found == find_repeats(clips, SR)
    assert _in_samples(found) == THREE
    # in one channel of the two only, it is not in their average
    clips[1][:, 1] = _noise(len(clips[1]), 20)
    kudio.save_wave(paths[1], clips[1], SR)
    assert find_repeats(clips[:2], SR) == find_repeats(paths[:2]) == []


@pytest.mark.parametrize("name,subtype", [
    ("wav", "PCM_16"), ("wav", "PCM_U8"), ("wav", "ULAW"), ("wav", "IMA_ADPCM"),
    ("wav", "MS_ADPCM"), ("wav", "GSM610"), ("flac", "PCM_24"), ("ogg", "VORBIS"),
    ("mp3", "MPEG_LAYER_III")])
def test_a_part_of_a_file_is_that_part_of_its_samples(tmp_path, name, subtype):
    path = tmp_path / f"a.{name}"
    if subtype not in soundfile.available_subtypes(name.upper()):
        pytest.skip(f"this libsndfile has no {subtype}")
    y = np.stack((_noise(3 * SR, 1, 3000), _noise(3 * SR, 2, 3000)), axis=1)
    soundfile.write(str(path), y[:, 0] if subtype == "GSM610" else y, SR, subtype)
    whole, _ = kudio.file_load(path)
    clip = repeats._opened([path], 0, None)
    try:
        for start in np.random.default_rng(0).integers(0, 2 * SR, 40):
            assert np.array_equal(clip.read(start, start + 500), whole[start:start + 500]), start
        assert len(clip.read(len(whole) - 10, len(whole) + 500)) == 10
        assert len(clip.read(len(whole) + 5, len(whole) + 500)) == 0
    finally:
        clip.close()


@pytest.mark.parametrize("name", ["ogg", "mp3"])
def test_a_lossy_file_is_known_again(tmp_path, name):
    """The same file under two names, though a reading from its middle gives other samples."""
    y, _ = _pasted(0, 0, LEAST)
    try:
        kudio.save_wave(tmp_path / f"a.{name}", y, SR)
    except (ValueError, AudioIOError) as e:
        pytest.skip(str(e))
    (tmp_path / f"b.{name}").write_bytes((tmp_path / f"a.{name}").read_bytes())
    (found,) = find_repeats([tmp_path / f"a.{name}", tmp_path / f"b.{name}"])
    assert (found.first_start, found.second_start) == (0, 0) and found.duration >= 2.9


def test_files_of_different_rates_are_not_held_against_each_other(tmp_path):
    y = _noise(3 * SR, 1)
    for name, sr in (("a", 8000), ("b", 16000), ("c", 8000), ("d", 16000)):
        kudio.save_wave(tmp_path / f"{name}.wav", y, sr)
    found = find_repeats([tmp_path / f"{name}.wav" for name in "abcd"])
    assert found == [Repeat(0, 0.0, 2, 0.0, 3.0), Repeat(1, 0.0, 3, 0.0, 1.5)]


def test_a_wav_that_was_cut_short_is_said_once(tmp_path):
    clips = _three()
    for k, y in enumerate(clips):
        kudio.save_wave(tmp_path / f"{k}.wav", y, SR)
    whole = (tmp_path / "0.wav").read_bytes()
    (tmp_path / "0.wav").write_bytes(whole[:-8000])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = find_repeats([tmp_path / f"{k}.wav" for k in range(3)])
    assert _in_samples(found) == THREE
    assert ["cut short" in str(w.message) for w in caught] == [True]


#: where the length of the samples is behind the name of the chunk they are in, and one that is
#: none: 0 from a recorder that was stopped, the largest there is from a program that streams.
#: An AU can say 2.2 GB as well, and libsndfile reads nothing of one that says so
NO_LENGTH = {'0 in a WAV': ('wav', b'data', 4, struct.pack('<I', 0), 1),
             'all ones in a WAV': ('wav', b'data', 4, b'\xff' * 4, 0),
             '0 in an AIFF': ('aiff', b'SSND', 4, struct.pack('>I', 8), 1),
             '0 in an AU': ('au', b'.snd', 8, bytes(4), 1),
             '2.2 GB in an AU': ('au', b'.snd', 8, struct.pack('>I', 2_200_000_000), 1),
             '0 in a CAF': ('caf', b'data', 4, struct.pack('>q', 4), 1)}


@pytest.mark.parametrize("name", NO_LENGTH)
def test_a_file_whose_header_has_no_length_is_read_in_parts(tmp_path, monkeypatch, name):
    """An hour of one takes 1.4 GB decoded whole."""
    kind, chunk, at, number, notes = NO_LENGTH[name]
    monkeypatch.setattr(repeats, '_source', lambda path: pytest.fail("it is decoded whole"))
    paths = [tmp_path / f"{k}.{kind}" for k in range(3)]
    for path, y in zip(paths, _three()):
        kudio.save_wave(path, y, SR)
        data = bytearray(path.read_bytes())
        there = data.index(chunk) + at
        data[there:there + len(number)] = number
        path.write_bytes(bytes(data))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = find_repeats(paths)
    assert _in_samples(found) == THREE
    said = "the header says" if 'GB' in name else "the length of its samples as 0"
    assert [said in str(w.message) for w in caught] == [True] * 3 * notes, "once for each"


@pytest.mark.parametrize("kind", ["wav", "aiff", "au", "caf"])
def test_a_file_without_a_sample_has_no_passage(tmp_path, kind):
    path = tmp_path / f"a.{kind}"
    kudio.save_wave(path, np.zeros(0), SR)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert find_repeats([path, path]) == []
        assert repeats._opened([path], 0, None).frames == 0


def test_a_flac_with_fewer_samples_than_its_header_says(tmp_path):
    """file_load reads it. soundfile goes to no place in one, and with it the whole list was
    refused, the good files as well."""
    paths = [tmp_path / f"{k}.flac" for k in range(3)]
    for path, y in zip(paths, _three()):
        kudio.save_wave(path, y, SR)
    data = paths[0].read_bytes()
    paths[0].write_bytes(data[:22] + struct.pack('>I', 3 * SR + 100) + data[26:])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = find_repeats(paths)
    assert _in_samples(found) == THREE
    assert ["3.00 s could be read of the 3.01 s" in str(w.message) for w in caught] == [True]


def test_a_flac_that_was_cut_gives_what_file_load_gives(tmp_path):
    """What comes before the cut, or an error, by the version of libsndfile."""
    path = tmp_path / "a.flac"
    kudio.save_wave(path, _noise(20 * SR), SR)
    path.write_bytes(path.read_bytes()[:path.stat().st_size // 2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            there = kudio.file_load(path)[0]
        except AudioIOError:
            with pytest.raises(AudioIOError, match=r"a\.flac \("):
                find_repeats([path, path])
        else:
            assert _in_samples(find_repeats([path, path])) == [(0, 0, 1, 0, len(there))]


# -- progress and refusals -------------------------------------------------------------------

def test_progress_is_called_after_each_clip(tmp_path):
    paths = [tmp_path / f"{k}.wav" for k in range(3)]
    for path, y in zip(paths, _three()):
        kudio.save_wave(path, y, SR)
    calls = []
    find_repeats(paths, progress=lambda *call: calls.append(call))
    find_repeats(_three()[:1], SR, progress=lambda *call: calls.append(call))
    assert calls == [(1, 3, paths[0]), (2, 3, paths[1]), (3, 3, paths[2]), (1, 1, None)]


def test_progress_is_called_within_a_long_clip(monkeypatch, tmp_path):
    """With as many done as before it, so that a long file can be stopped half way."""
    monkeypatch.setattr(repeats, '_BLOCK', SR)
    path = tmp_path / "long.wav"
    kudio.save_wave(path, _noise(7 * SR // 2, 1), SR)
    calls = []
    find_repeats([path, path], progress=lambda *call: calls.append(call))
    assert calls == [(0, 2, path)] * 3 + [(1, 2, path)] * 4 + [(2, 2, path)]


def test_the_pairs_of_places_take_no_memory(monkeypatch):
    """In noise under one step there are 16 for nearly every sample. All of them at once are
    1 GB in two and a half minutes at 16 kHz, and how far each distance was looked at 0.1 GB."""
    one, two = (repeats._InMemory(_noise(60000, k), SR) for k in range(2))
    index = repeats._Index(LEAST, repeats._Tables())
    index.kept[1] = [(0, 0)]
    monkeypatch.setattr(index, '_look_up', lambda clip, tick: ({}, {1: range(50000)}))
    ticks = []
    tracemalloc.start()
    try:
        assert index.add(1, two, lambda i: one, lambda: ticks.append(1)) == []
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2e6 and len(ticks) == 50000 // 4096


def test_what_progress_raises_ends_the_comparing_as_well(tmp_path):
    path = tmp_path / "a.wav"
    kudio.save_wave(path, _noise(8 * SR, 1, 0.2), SR)
    calls = []

    def stop(*call):
        calls.append(call)
        if len(calls) == 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        find_repeats([path], min_seconds=0.02, progress=stop)
    assert len(calls) == 5
    path.unlink()                                   # Windows refuses it for an open file


@pytest.mark.parametrize("n, done", [(SR - 1, 1), (3 * SR, 0)])
def test_what_progress_raises_ends_the_run(tmp_path, monkeypatch, n, done):
    """After a clip, and in the middle of one."""
    monkeypatch.setattr(repeats, '_BLOCK', SR)

    class Stop(Exception):
        pass

    def stop(done, total, path):
        raise Stop(done)

    path = tmp_path / "a.wav"
    kudio.save_wave(path, _noise(n), SR)
    with pytest.raises(Stop, match=f"^{done}$") as caught:
        find_repeats([path, path], progress=stop)
    path.unlink()                                   # Windows refuses it for an open file
    assert caught.tb is not None


def test_a_file_that_cannot_be_read_is_named(tmp_path):
    good, bad = tmp_path / "good.wav", tmp_path / "bad.wav"
    kudio.save_wave(good, _noise(SR), SR)
    calls = []
    for write, why in ((None, "no such file"), (b"", "empty"), (b"no audio in here", "")):
        if write is not None:
            bad.write_bytes(write)
        with pytest.raises(AudioIOError, match=rf"bad\.wav \(.*{why}"):
            find_repeats([good, bad], progress=lambda *call: calls.append(call))
    assert len(calls) == 1                          # one that is not there is said at once
    y = _noise(SR)
    y[5] = np.nan
    soundfile.write(str(bad), y, SR, subtype="FLOAT")
    with pytest.raises(AudioIOError, match=r"bad\.wav \(.*not finite"):
        find_repeats([good, bad])
    headerless = tmp_path / "bad.raw"
    headerless.write_bytes(bytes(1000))
    with pytest.raises(AudioIOError, match=r"bad\.raw \("):
        find_repeats([good, headerless])
    slow = tmp_path / "slow.wav"
    kudio.save_wave(slow, _noise(4000), 4000)
    with pytest.raises(FeatureError, match=r"80 sample.* at 4000 Hz, the rate of .*slow\.wav"):
        find_repeats([good, slow], min_seconds=0.02)


def test_nothing_is_held_after_an_error(tmp_path, monkeypatch):
    """Every folder with a broken file in it would take 22 MB, for as long as Python likes."""
    held = []

    class Tables(repeats._Tables):
        def __init__(self):
            super().__init__()
            held.append(weakref.ref(self))

    monkeypatch.setattr(repeats, '_Tables', Tables)
    good, bad = tmp_path / "good.wav", tmp_path / "bad.wav"
    kudio.save_wave(good, _noise(SR), SR)
    bad.write_bytes(b"RIFF" + bytes(200))
    gc.disable()
    try:
        for _ in range(3):
            try:
                find_repeats([good, bad])
            except AudioIOError:
                pass
        assert [tables() for tables in held] == [None] * 3
    finally:
        gc.enable()


@pytest.mark.parametrize("n", [0, 1, 63, 64, 200, LEAST - 1])
def test_a_short_clip_has_no_passage_and_is_no_error(n):
    y = _noise(3 * SR, 1)
    assert find_repeats([y[:n], y, y[:n]], SR) == []
    assert find_repeats([], SR) == find_repeats([]) == []


def test_a_clip_shorter_than_the_least_length_takes_no_memory(monkeypatch):
    """What is held grows with *min_seconds*: 2.3 GB for ten minutes at 48 kHz."""
    monkeypatch.setattr(repeats, '_Index', None)
    calls = []
    assert find_repeats([_noise(SR)] * 2, SR, min_seconds=600,
                        progress=lambda *call: calls.append(call)) == []
    assert calls == [(1, 2, None), (2, 2, None)]


def test_a_rate_that_makes_a_passage_too_long_to_hold_is_refused(tmp_path, monkeypatch):
    """A damaged header may have any rate, and half a second is half of it in samples."""
    monkeypatch.setattr(repeats, '_LONGEST', LEAST)
    kudio.save_wave(tmp_path / "a.wav", _noise(SR), SR)
    kudio.save_wave(tmp_path / "wrong.wav", _noise(SR), SR + 2)
    assert find_repeats([tmp_path / "a.wav"]) == []
    with pytest.raises(FeatureError, match=r"4001 samples at 8002 Hz, the rate of .*wrong\.wav, "
                                           r"and a passage takes 4000 at the most; unless that "
                                           r"rate is wrong, set min_seconds to 0\.499 or less$"):
        find_repeats([tmp_path / "a.wav", tmp_path / "wrong.wav"])
    # one too short for it takes no memory, whatever its rate
    kudio.save_wave(tmp_path / "short.wav", _noise(SR // 8), SR + 2)
    assert find_repeats([tmp_path / "short.wav"]) == []


@pytest.mark.parametrize("sr", [1000, 8002, 11025, 44100, 96000])
@pytest.mark.parametrize("samples", [1, 4500])
def test_the_min_seconds_it_asks_for_will_do(monkeypatch, sr, samples):
    monkeypatch.setattr(repeats, '_LONGEST', LEAST)
    y = _noise(5000)
    with pytest.raises(FeatureError, match="set min_seconds to") as refused:
        find_repeats([y, y], sr, min_seconds=samples / sr)
    enough = float(str(refused.value).split()[-3])
    assert len(find_repeats([y, y], sr, min_seconds=enough)) == 1


def test_many_rates_take_the_memory_of_one(tmp_path):
    """Not 22 MB for each. And the clips are still held against those of their own rate only."""
    paths = []
    for k in range(10):
        paths.append(tmp_path / f"{k}.wav")
        kudio.save_wave(paths[-1], _noise(2 * SR, seed=k // 6), SR + k % 6)
    tracemalloc.start()
    try:
        found = find_repeats(paths)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert found == [] and peak < 70e6
    paths.append(tmp_path / "again.wav")
    kudio.save_wave(paths[-1], _noise(2 * SR, seed=0), SR + 3)
    (repeat,) = find_repeats(paths)
    assert (repeat.first, repeat.second, repeat.duration) == (3, 10, 2 * SR / (SR + 3))


@pytest.mark.parametrize("name", ["a.wav", "a.flac"])
def test_many_channels_take_the_memory_of_a_few(tmp_path, monkeypatch, name):
    """A block of 64 of them would be 256 MB, and what is compared is their average."""
    monkeypatch.setattr(repeats, '_BLOCK', 1 << 16)
    y = np.stack([_noise(20 * SR, seed=k) for k in range(8)], axis=1)
    y[12 * SR:15 * SR] = y[2 * SR:5 * SR]
    path = tmp_path / name
    kudio.save_wave(path, y, SR)
    clip = repeats._opened([path], 0, None)
    with contextlib.closing(clip):
        whole = clip.read(0, clip.frames)
        assert np.array_equal(whole, kudio.file_load(path)[0])
        assert np.array_equal(clip.read(777, 100000), whole[777:100000])
        assert len(clip.read(clip.frames - 5, clip.frames + 5)) == 5
        # a passage is followed back to the first sample, and then there are none to compare
        assert len(clip.read(0, 0)) == 0
        asked, read = [], soundfile.SoundFile.read
        monkeypatch.setattr(soundfile.SoundFile, "read", lambda self, frames=-1, *args, **kwargs:
                            asked.append(frames) or read(self, frames, *args, **kwargs))
        clip.read(0, 1 << 16)
        assert asked == [1 << 13] * 8
    (repeat,) = find_repeats([path])
    assert (repeat.first_start, repeat.second_start, repeat.duration) == (2, 12, 3)


def test_a_higher_rate_after_a_lower_one(tmp_path, monkeypatch):
    """It takes longer blocks than the rate before it."""
    monkeypatch.setattr(repeats, '_BLOCK', 1000)
    paths = []
    for rate, seconds in ((SR, 3), (6 * SR, 18), (SR, 3)):
        for clip in _pasted(7003, 1501, rate // 2, seconds):
            paths.append(tmp_path / f"{len(paths)}.wav")
            kudio.save_wave(paths[-1], clip if len(paths) < 5 else clip[::-1], rate)
    assert [(r.first, r.second, r.duration) for r in find_repeats(paths)] == [
        (0, 1, 0.5), (2, 3, 0.5), (4, 5, 0.5)]


def test_a_place_that_nothing_is_like_is_kept_once():
    """A short *min_seconds* makes hundreds of thousands of them in an hour."""
    y = _noise(3 * SR)
    index = repeats._Index(200, repeats._Tables())
    own, places = index._look_up(repeats._InMemory(y, SR), lambda: None)
    assert len(own) > 200 and places == {}
    twice = repeats._InMemory(np.concatenate((y, y[:SR])), SR)
    places = index._look_up(twice, lambda: None)[1]
    # as lists they would be 0.5 GB more in an hour of noise under one step
    assert len(places) > 50 and all(at.itemsize == 8 for at in places.values())


def test_no_more_than_two_clips_are_held_at_a_time(monkeypatch):
    clips = [_noise(SR, k) for k in range(4)]
    clips.append(np.concatenate(clips))
    held, most = [], []
    opened = repeats._opened

    def watched(*args):
        most.append(sum(clip() is not None for clip in held))
        clip = opened(*args)
        held.append(weakref.ref(clip))
        return clip

    monkeypatch.setattr(repeats, '_opened', watched)
    assert len(find_repeats(clips, SR)) == 4
    # the last clip while each of the four is looked at again, and nothing before
    assert most == [0] * 5 + [1] * 4


def test_what_the_docstring_says_is_left_out():
    t = np.arange(5 * 48000) / 48000
    tone = {hz: np.round(16384 * np.sin(2 * np.pi * hz * t)).astype(np.int16)
            for hz in (1000, 997)}
    assert find_repeats([tone[1000]], 48000) == []
    assert _in_samples(find_repeats([tone[997]], 48000), 48000) == [(0, 0, 0, 48000, 192000)]
    y = _noise(SR)
    assert len(find_repeats([np.stack((y, y), axis=1)] * 2, SR)) == 1
    assert find_repeats([np.stack((y, -y), axis=1)] * 2, SR) == []


@pytest.mark.parametrize("call,match", [
    (lambda: find_repeats(_noise(100), SR), "clips is a list of arrays or a list of paths"),
    (lambda: find_repeats("a.wav"), "got one path"),
    (lambda: find_repeats([_noise(100), "a.wav"], SR), "both paths and arrays"),
    (lambda: find_repeats([_noise(100)]), "need sr="),
    (lambda: find_repeats(["a.wav"], SR), "sr= is for arrays"),
    (lambda: find_repeats([_noise(100)], 0), "sample rate"),
    (lambda: find_repeats([_noise(100), np.r_[np.zeros(9), np.inf]], SR),
     r"clips\[1\]: .*not finite"),
    (lambda: find_repeats([0.1, 0.2], SR), r"clips\[0\]: "),
    (lambda: find_repeats([_noise(100)], SR, min_seconds=0), "min_seconds has to be"),
    (lambda: find_repeats([_noise(100)], SR, min_seconds=0.015), "min_seconds=0.015 is only 120 "),
])
def test_bad_input_is_refused(call, match):
    with pytest.raises(FeatureError, match=r"^find_repeats\(\): .*" + match):
        call()
