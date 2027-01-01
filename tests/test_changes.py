# -*- coding: utf-8 -*-
"""find_changes: when the gain or the background of a recording changes."""
from dataclasses import replace

import numpy as np
import pytest
from test_background import SR, _noise, _talk

import kudio
from kudio import Changes, FeatureError, file_blocks, find_changes, save_wave
from kudio.core.background import _measured
from kudio.core.changes import _changes

#: two minutes of talk with pauses, over some noise
TALK = _talk(92, 0.5)[:120 * SR]
TAKE = TALK + _noise(len(TALK), -50)


def _only(y, sr=SR):
    found = find_changes(y, sr)
    assert found.reason == '' and len(found.found) == 1, found
    return found.found[0]


def _gain(y, at, by):
    return np.where(np.arange(len(y)) < at * SR, 1.0, by) * y


@pytest.mark.parametrize("by", [0.5, 2.0, 0.25])
@pytest.mark.parametrize("at", [60.0, 25.3, 97.7])
def test_a_gain_that_is_turned(at, by):
    change = _only(_gain(TAKE, at, by))
    assert change.time == pytest.approx(at, abs=0.5)
    turned = 20 * np.log10(by)
    assert np.diff(change.floor_dbfs)[0] == pytest.approx(turned, abs=1)
    assert np.diff(change.speech_dbfs)[0] == pytest.approx(turned, abs=1)


@pytest.mark.parametrize("at", [60.0, 31.9])
def test_a_noise_that_starts_and_stays(at):
    fan = _noise(len(TAKE), -38, seed=5)
    change = _only(TAKE + _gain(fan, at, 0.0)[::-1])
    assert change.time == pytest.approx(120 - at, abs=0.5)
    assert change.floor_dbfs == pytest.approx((-50, -37.7), abs=1)
    assert change.speech_dbfs == pytest.approx((-20, -20), abs=1)


def test_a_noise_that_stops():
    change = _only(TAKE + _gain(_noise(len(TAKE), -38, seed=5), 60, 0.0))
    assert change.time == pytest.approx(60, abs=0.5)
    assert change.floor_dbfs == pytest.approx((-37.7, -50), abs=1)


def test_a_turn_of_the_gain_with_no_noise_under_the_talk():
    change = _only(_gain(TALK, 60, 0.5))
    assert change.time == pytest.approx(60, abs=1)
    assert np.isnan(change.floor_dbfs).all()                        # nothing but zeros there
    assert change.speech_dbfs == pytest.approx((-20, -26), abs=1)


def test_two_changes_are_told_in_order_and_each_once():
    y = np.concatenate((TAKE, TAKE, TAKE))
    y = _gain(_gain(y, 110, 0.4), 240, 3.0)
    first, second = find_changes(y, SR).found
    assert (first.time, second.time) == pytest.approx((110, 240), abs=0.5)
    assert first.floor_dbfs[1] == pytest.approx(second.floor_dbfs[0], abs=0.5)


def test_the_levels_are_those_between_it_and_the_next_change():
    y = np.concatenate([_noise(s * SR, level, seed) for seed, (s, level) in enumerate(
        ((110, -42), (95, -50), (110, -42)))])
    first, second = find_changes(y, SR).found
    assert (first.time, second.time) == pytest.approx((110, 205), abs=0.1)
    assert (*first.floor_dbfs, *second.floor_dbfs) == pytest.approx((-42, -50, -50, -42), abs=0.2)


def test_the_levels_are_those_of_two_minutes():
    y = np.concatenate([_noise(s * SR, level, seed) for seed, (s, level) in enumerate(
        ((100, -46), (150, -50), (150, -40), (100, -36)))])
    change = _only(y)                                            # 4 dB is no change
    assert change.time == pytest.approx(250, abs=0.1)
    assert change.floor_dbfs == pytest.approx((-50, -40), abs=0.2)


@pytest.mark.parametrize("by, told", [(4, 0), (-4, 0), (6, 1), (-6, 1)])
def test_5_db_is_a_change(by, told):
    y = np.r_[_noise(60 * SR, -50), _noise(60 * SR, -50 + by, seed=1)]
    assert len(find_changes(y, SR)) == told


@pytest.mark.parametrize("low, high, level", [(20, 250, -36), (500, 3500, -46), (4500, 7500, -46)])
def test_a_noise_in_one_band_alone(low, high, level):
    y = _noise(100 * SR, -60)
    y[40 * SR:] += kudio.bandpass(_noise(60 * SR, level, seed=1), SR, low, high)
    assert _only(y).time == pytest.approx(40, abs=0.2)


@pytest.mark.parametrize("seed", [3, 5])
def test_when_it_is_near_the_end_of_a_clip_in_noise_that_wavers(seed):
    wavers = np.repeat(np.random.default_rng(seed + 50).normal(0, 3, 42 * 5), 8000 // 5)
    y = _noise(42 * 8000, -50, seed) * 10 ** (wavers / 20)
    y[11 * 8000:] *= 10 ** (7 / 20)
    assert _only(y, 8000).time == pytest.approx(11, abs=0.5)


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("lasts, by, told", [(9.5, 6, 1), (7, 20, 0), (17.5, -6, 1), (12, -6, 0),
                                             (15, -20, 0)])
def test_how_much_there_has_to_be_at_the_ends(lasts, by, told, last):
    """9 s of the quieter side and 17 of the louder one, whichever end it is."""
    y = _noise(70 * 8000, -50)
    y[round(lasts * 8000):] *= 10 ** (by / 20)
    assert len(find_changes(y[::-1] if last else y, 8000)) == told


def test_zeros_that_outlast_the_noise_beside_them_leave_no_floor():
    y = np.r_[_noise(60 * 8000, -40), np.zeros(200 * 8000), _noise(60 * 8000, -40, 2),
              _noise(120 * 8000, -50, 3)]
    change = _only(y, 8000)
    assert change.time == pytest.approx(320, abs=0.5)
    assert np.isnan(change.floor_dbfs[0])
    assert change.floor_dbfs[1] == pytest.approx(-50, abs=0.5)


def test_the_time_is_right_an_hour_into_a_file():
    """At 11,025 Hz there are 100.2 frames in a second."""
    frames = _measured([(_noise(100 * 11025, -40), 11025)], 'here')[0]
    frames = np.tile(frames, 40)
    at = 361000
    frames[0, at:] *= 0.5
    frames[3:, at:] *= 0.25
    length = (frames.shape[1] - 1) * 110 + 331
    change, = _changes(frames, length, 11025).found
    assert change.time == pytest.approx(at * 110 / 11025, abs=0.1)


def test_a_floor_that_went_the_other_way_is_not_given():
    """The quietest tenth goes up by 6 dB, and the power of it all down by 1.5."""
    y = np.r_[_noise(60 * SR, -60), _noise(60 * SR, -54, seed=1)]
    t = np.arange(len(y)) / SR
    y[(t < 60) & (t % 2 < 0.8)] *= 10 ** (11 / 20)
    change = _only(y)
    assert change.time == pytest.approx(60, abs=0.1)
    assert np.isnan(change.floor_dbfs).all()


def test_a_knock_before_it_is_no_part_of_the_floor():
    y = np.r_[_noise(60 * SR, -60), _noise(60 * SR, -50, seed=1)]
    y[30 * SR:30 * SR + 640] += _noise(640, -6, seed=2)
    assert _only(y).floor_dbfs == pytest.approx((-60, -50), abs=0.2)


@pytest.mark.parametrize("silence", [20, 110, 400])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_change_across_digital_silence_is_told_once(seed, silence):
    y = np.r_[_noise(120 * 8000, -40, seed), np.zeros(silence * 8000),
              _noise(130 * 8000, -50, seed + 9)]
    change = _only(y, 8000)
    assert change.time == pytest.approx(120 + silence, abs=0.1)        # when there is sound again
    assert change.floor_dbfs == pytest.approx((-40, -50), abs=0.2)


def test_what_goes_to_zeros_is_left_to_find_gaps():
    y = np.r_[_noise(60 * SR, -40), np.zeros(60 * SR)]
    assert find_changes(y, SR) == Changes((), '')
    gap, = kudio.find_gaps(y, SR).spans
    assert (gap.start, gap.end) == (60, 120)


def test_how_many_there_are():
    assert len(find_changes(_gain(TAKE, 60, 0.5), SR)) == 1
    assert not find_changes(TAKE, SR)


@pytest.mark.parametrize("y", [
    TAKE,
    np.concatenate((TAKE[:50 * SR], _noise(15 * SR, -50, seed=9), TAKE[50 * SR:])),
    TAKE * np.linspace(1, 1.6, len(TAKE)),
    _noise(90 * SR, -30),
    0.1 * np.sin(2 * np.pi * 440 * np.arange(60 * SR) / SR),
], ids=["as it is", "a pause of 15 s", "4 dB louder in two minutes", "noise alone", "a tone"])
def test_nothing_is_told_where_nothing_changes_at_once(y):
    assert find_changes(y, SR) == Changes((), '')


def test_one_who_talks_louder_over_the_same_background_is_not_told():
    assert find_changes(_gain(TALK, 60, 0.5) + _noise(len(TALK), -50), SR) == Changes((), '')


def test_what_is_taken_back_within_the_minute_is_not_told():
    y = _gain(_gain(TAKE, 40, 0.3), 80, 1 / 0.3)
    assert find_changes(y, SR) == Changes((), '')


def test_a_clip_that_gets_louder_all_the_time_is_told_once_a_minute_at_the_most():
    y = np.concatenate((TAKE, TAKE)) * 10 ** np.linspace(0, 1.5, 2 * len(TAKE))     # 30 dB
    found = find_changes(y, SR).found
    assert 2 <= len(found) <= 4
    assert all(a.floor_dbfs[0] < a.floor_dbfs[1] for a in found)


@pytest.mark.parametrize("seconds, reason", [(0, 'too short'), (39.9, 'too short'), (40, '')])
def test_a_clip_under_40_s_cannot_be_told(seconds, reason):
    assert find_changes(TAKE[:int(seconds * SR)], SR) == Changes((), reason)


def test_zeros_cannot_be_told():
    assert find_changes(np.zeros(60 * SR), SR) == Changes((), 'digital silence')
    y = np.zeros(60 * SR)
    y[20 * SR:58 * SR] = _noise(38 * SR, -40)
    assert find_changes(y, SR) == Changes((), 'digital silence')


@pytest.mark.parametrize("sr", [8000, 11025, 48000])
def test_other_rates(sr):
    y = _gain(TAKE[:80 * SR], 40, 0.5)
    assert _only(kudio.resample(y, SR, sr), sr).time == pytest.approx(40, abs=0.5)


@pytest.mark.parametrize("seconds", [0.37, 7, 60])
def test_blocks_give_what_the_whole_gives(tmp_path, seconds):
    y = _gain(TAKE[:80 * SR], 40, 0.5)
    save_wave(tmp_path / 'a.wav', np.stack((TAKE[:80 * SR], y), axis=1), SR)
    both, _ = kudio.file_load(tmp_path / 'a.wav', mono=False)
    for channel in (0, 1):
        blocks = file_blocks(tmp_path / 'a.wav', seconds=seconds)
        found = Changes.from_blocks(blocks, channel=channel)
        assert repr(found) == repr(find_changes(both[:, channel], SR))
        assert len(found.found) == channel


def test_a_part_of_a_file_is_that_part(tmp_path):
    y = np.r_[TAKE[:30 * SR] / 9, _gain(TAKE[:80 * SR], 40, 0.5), TAKE[:30 * SR] / 9]
    save_wave(tmp_path / 'a.wav', y, SR)
    found = Changes.from_blocks(
        file_blocks(tmp_path / 'a.wav', seconds=15, start=30, end=110, margin=10))
    part = find_changes(kudio.file_load(tmp_path / 'a.wav')[0][30 * SR:110 * SR], SR)
    change, = part.found
    assert found == Changes((replace(change, time=pytest.approx(change.time + 30)),), '')
    assert found.found[0].time == pytest.approx(70, abs=0.5)     # from the start of the file


def test_blocks_of_two_files_or_from_the_end_are_refused(tmp_path):
    for name in 'ab':
        save_wave(tmp_path / f'{name}.wav', TAKE[:50 * SR], SR)
    a, b = ([*file_blocks(tmp_path / f'{name}.wav', seconds=60)] for name in 'ab')
    with pytest.raises(FeatureError, match=r"^Changes\.from_blocks\(\): .* begins at sample 0, "):
        Changes.from_blocks(a + b)
    with pytest.raises(FeatureError, match=r"^Changes\.from_blocks\(\): a block begins at sample "):
        Changes.from_blocks([*file_blocks(tmp_path / 'a.wav', seconds=20)][::-1])
    b[0] = replace(b[0], offset=a[-1].offset + len(a[-1].own), sr=8000)
    with pytest.raises(FeatureError, match=r"^Changes\.from_blocks\(\): the rate goes from 16000 "):
        Changes.from_blocks(a + b)


def test_what_is_refused():
    with pytest.raises(FeatureError, match=r"^find_changes\(\): .*mono"):
        find_changes(np.zeros((50 * SR, 2)), SR)
    with pytest.raises(FeatureError, match=r"^find_changes\(\): "):
        find_changes(np.full(50 * SR, np.nan), SR)
    with pytest.raises(FeatureError, match=r"^find_changes\(\): .*1000 Hz or more, got 999"):
        find_changes(np.zeros(50 * 999), 999)
