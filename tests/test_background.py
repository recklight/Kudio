# -*- coding: utf-8 -*-
"""background_noise: how loud the background is, and how far the talker stands above it."""
import tracemalloc
from dataclasses import astuple, replace

import numpy as np
import pytest

import kudio
from kudio import BackgroundNoise, FeatureError, background_noise, file_blocks, save_wave
from kudio.core.blocks import Block

SR = 16000


def _talk(words=8, pause=0.5, sr=SR, seed=0):
    """Words of four syllables, a hiss and then a gliding vowel each, with pauses between
    them. The RMS while somebody talks is 0.1."""
    rng = np.random.default_rng(seed)
    parts, n = [], round(0.2 * SR)
    t = np.arange(n) / SR
    for _ in range(words):
        for _ in range(4):
            hiss = np.diff(rng.standard_normal(n + 3), 3) * np.exp(-((t - 0.03) / 0.015) ** 2) / 20
            turns = np.cumsum(np.linspace(*rng.uniform(100, 200, 2), n)) / SR
            vowel = sum(np.sin(2 * np.pi * k * turns) / k for k in range(1, 25))
            parts.append(hiss + vowel * np.clip(np.sin(np.pi * (t - 0.05) / 0.15), 0, None))
        parts.append(np.zeros(round(pause * SR)))
    y = np.concatenate(parts)
    y = 0.1 * y / np.sqrt(np.mean(y[y != 0] ** 2))
    return y if sr == SR else kudio.resample(y, SR, sr)


def _noise(n, dbfs, seed=1):
    return 10 ** (dbfs / 20) * np.random.default_rng(seed).standard_normal(n)


def _db(*levels):
    """The level of all of *levels* together."""
    return 10 * np.log10(np.nansum(10 ** (np.array(levels) / 10)))


def _bands(noise):
    return noise.low_dbfs, noise.mid_dbfs, noise.high_dbfs


@pytest.mark.parametrize("pause", [0.4, 0.8, 1.8])
@pytest.mark.parametrize("snr", [5, 10, 15, 20])
@pytest.mark.parametrize("sr", [8000, SR, 48000])
def test_the_noise_that_was_added_is_what_is_read(sr, snr, pause):
    y = _talk(12, pause, sr)
    found = background_noise(y + _noise(len(y), -20 - snr), sr)
    assert found.floor_dbfs == pytest.approx(-20 - snr, abs=1.0)
    assert found.snr_db == pytest.approx(snr, abs=2.5)
    assert found.floor_reason == found.snr_reason == ''


def test_the_pauses_are_what_vad_leaves_and_the_noise_is_taken_off():
    """Worked out from the spans, frame by frame."""
    y = _talk(12, 0.8)
    y += _noise(len(y), -25)
    frames = np.lib.stride_tricks.sliding_window_view(y, 480)[::160]
    middle = (np.arange(len(frames)) * 160 + 240) / SR
    talking = np.zeros(len(frames), bool)
    for start, end in kudio.vad(y, SR):
        talking |= (start <= middle) & (middle < end)
    power = np.var(frames, axis=1)
    noise, both = power[~talking].mean(), power[talking].mean()
    found = background_noise(y, SR)
    assert found.floor_dbfs == pytest.approx(10 * np.log10(noise), abs=0.01)
    assert found.snr_db == pytest.approx(10 * np.log10(both / noise - 1), abs=0.01)


def _every(seconds, n, sound):
    """*sound* again and again, one every so many seconds, in *n* samples."""
    y = np.zeros(n)
    for at in range(0, n - len(sound), round(seconds * SR)):
        y[at:at + len(sound)] = sound
    return y


def _rings_off(seconds, hz=None, seed=3):
    """A click, a drum or a clap that dies away in so many seconds."""
    t = np.arange(round(5 * seconds * SR)) / SR
    wave = np.sin(2 * np.pi * hz * t) if hz else np.random.default_rng(seed).standard_normal(len(t))
    return wave * np.exp(-t / seconds)


@pytest.mark.parametrize("sound", ['one bang', 'a metronome', 'drums', 'claps'])
def test_a_knock_now_and_then_is_not_the_floor(sound):
    """Counted in, they put it 15 to 30 dB higher."""
    n = 20 * SR
    y = {'one bang': np.r_[np.zeros(9 * SR), _noise(round(0.8 * SR), -20), np.zeros(n - 9 * SR
                                                                               - round(0.8 * SR))],
         'a metronome': 0.5 * _every(0.5, n, _rings_off(0.01, 1500)),
         'drums': 0.5 * _every(1.0, n, _rings_off(0.08, 60)) + 0.2 * _every(
             0.5, n, _rings_off(0.03)),
         'claps': 0.5 * _every(0.7, n, _rings_off(0.02))}[sound]
    found = background_noise(y + _noise(n, -50), SR)
    assert found.floor_dbfs == pytest.approx(-50, abs=3)
    assert _db(*_bands(found)) == pytest.approx(found.floor_dbfs, abs=1e-9)


@pytest.mark.parametrize("share", [0.2, 0.4, 0.55])
def test_a_tap_that_is_left_running_is_noise(share):
    """It is 30 dB over the rest of the pauses, and not half of them."""
    y = _talk(20, 1.5)
    tap = np.where(np.arange(len(y)) < (1 - share) * len(y), _noise(len(y), -60),
                   _noise(len(y), -30, 2))
    true = 10 * np.log10(np.mean(tap ** 2))
    found = background_noise(y + tap, SR)
    assert found.floor_dbfs == pytest.approx(true, abs=1)
    assert found.snr_db == pytest.approx(-20 - true, abs=1)


@pytest.mark.parametrize("level", [-47, -44, -40])
@pytest.mark.parametrize("sway", [2, 4])
def test_a_noise_that_wavers_is_noise(sway, level):
    """It comes on late and sways every tenth of a second, as rain or a frying pan does, and
    now and then falls to less than 12 dB over the rest of the pauses."""
    y = _talk(20, 1.5)
    sways = np.repeat(np.random.default_rng(20).normal(0, sway, len(y) // 1600 + 1), 1600)
    rain = np.where(np.arange(len(y)) < 0.6 * len(y), _noise(len(y), -60),
                    _noise(len(y), level, 2) * 10 ** (sways[:len(y)] / 20))
    found = background_noise(y + rain, SR)
    assert found.floor_dbfs == pytest.approx(10 * np.log10(np.mean(rain ** 2)), abs=2)


def test_the_lulls_count_in_how_long_it_lasts():
    """A rattle of 1.6 s, loud for 0.7 of them."""
    y = _noise(20 * SR, -50)
    for at in np.arange(9, 10.6, 0.25):
        y[round(at * SR):round((at + 0.1) * SR)] += _noise(round(0.1 * SR), -20, 2)
    found = background_noise(y, SR)
    assert found.floor_dbfs == pytest.approx(10 * np.log10(np.mean(y ** 2)), abs=0.5)


def test_dither_before_and_after_is_not_the_floor():
    take, quiet = _talk(8, 1.8), np.zeros(6 * SR)
    y = np.r_[quiet, take + _noise(len(take), -50), quiet]
    found = background_noise(y + _noise(len(y), -96, 3), SR)
    assert found.floor_dbfs == pytest.approx(-52.5, abs=1.5)         # some of it is silence


def test_claps_between_the_words_do_not_hide_the_talker():
    y = _talk(8, 1.8)
    clap = 0.5 * np.pad(_rings_off(0.05), (round(1.3 * SR), 0))
    claps = np.resize(np.r_[clap, np.zeros(round(2.6 * SR) - len(clap))], len(y))
    found = background_noise(y + claps + _noise(len(y), -45), SR)
    assert found.floor_dbfs == pytest.approx(-45, abs=2)
    assert found.snr_db == pytest.approx(25, abs=3)


def test_more_noise_is_a_higher_floor_and_a_lower_snr():
    y = _talk()
    found = [background_noise(y + _noise(len(y), db), SR) for db in range(-60, -24, 4)]
    assert np.all(np.diff([f.floor_dbfs for f in found]) > 3)
    assert np.all(np.diff([f.snr_db for f in found]) < -2)


@pytest.mark.parametrize("cut, which", [((None, 200), 0), ((500, 3500), 1), ((4500, None), 2)])
def test_the_bands_say_where_the_noise_is(cut, which):
    noise = _noise(10 * SR, -30)
    low, high = cut
    noise = kudio.highpass(noise, SR, low) if low else noise
    noise = kudio.lowpass(noise, SR, high) if high else noise
    found = background_noise(noise, SR)
    assert _bands(found)[which] == pytest.approx(found.floor_dbfs, abs=0.2)
    assert max(b for i, b in enumerate(_bands(found)) if i != which) < found.floor_dbfs - 10


@pytest.mark.parametrize("sr", [8000, 11025, SR, 44100, 48000])
def test_the_bands_add_up_to_the_floor(sr):
    y = _talk(sr=sr)
    found = background_noise(y + _noise(len(y), -40), sr)
    assert _db(*_bands(found)) == pytest.approx(found.floor_dbfs, abs=1e-9)
    assert np.isnan(found.high_dbfs) == (sr == 8000)


def test_level_and_offset_do_not_change_the_snr():
    y = _talk() + _noise(len(_talk()), -35)
    found = background_noise(y, SR)
    quiet = background_noise(0.01 * y, SR)
    assert quiet.snr_db == pytest.approx(found.snr_db, abs=1e-6)
    assert quiet.floor_dbfs == pytest.approx(found.floor_dbfs - 40, abs=1e-6)
    assert background_noise(y + 0.2, SR).floor_dbfs == pytest.approx(found.floor_dbfs, abs=0.01)


def test_the_floor_is_on_the_scale_of_the_report():
    y = _noise(10 * SR, -33)
    assert background_noise(y, SR).floor_dbfs == pytest.approx(
        kudio.audio_report(y, SR).rms_dbfs, abs=0.05)


def test_integers_are_read_on_their_own_full_scale():
    y = np.round(32767 * np.clip(_talk() + _noise(len(_talk()), -35), -1, 1))
    assert background_noise(y.astype(np.int16), SR) == background_noise(y / 32768, SR)
    assert background_noise(y[:, None] / 32768, SR) == background_noise(y / 32768, SR)


# -- what cannot be told -------------------------------------------------------------------

def _refused(y, sr=SR):
    found = background_noise(y, sr)
    for why, values in ((found.floor_reason, (found.floor_dbfs, *_bands(found))),
                        (found.snr_reason, (found.snr_db,))):
        assert np.isnan(values).all() == bool(why)
    return found.floor_reason, found.snr_reason


def test_a_clip_that_is_too_short():
    y = _talk(1) + _noise(len(_talk(1)), -40)               # 1.3 s
    assert _refused(np.zeros(0)) == ('too short', 'too short')
    assert _refused(y[:SR - 1]) == ('too short', 'too short')
    assert _refused(y) == ('', 'too short')


def test_silence_and_pauses_that_were_muted():
    assert _refused(np.zeros(5 * SR)) == ('digital silence',) * 2
    assert _refused(np.full(5 * SR, 0.1)) == ('digital silence',) * 2
    y = _talk()
    noisy = y + _noise(len(y), -40)
    assert _refused(np.where(y == 0, 0, noisy)) == ('digital silence',) * 2


def test_zeros_before_and_after_and_one_gap_do_not_matter():
    y = _talk() + _noise(len(_talk()), -40)
    padded = np.concatenate((np.zeros(9 * SR), y, np.zeros(9 * SR)))
    assert background_noise(padded, SR).snr_db == pytest.approx(
        background_noise(y, SR).snr_db, abs=0.3)
    y[3 * SR:3 * SR + SR // 2] = 0
    assert _refused(y) == ('', '')


def test_speech_without_a_pause():
    y = _talk(12, 0.01)
    assert _refused(y + _noise(len(y), -60)) == ('no pauses', 'no pauses')


def test_a_racket_in_the_pauses_that_is_louder_than_the_talker():
    """There is less than nothing left for the voice, and no number for that."""
    y = _talk(8, 1.8)
    at = (np.arange(len(y)) % round(2.6 * SR)) / SR                     # a word and its pause
    racket = _noise(len(y), -12, 3) * np.abs(np.sin(4 * np.pi * at)) * (at > 1.0) * (at < 2.45)
    assert _refused(y + racket + _noise(len(y), -60)) == ('', 'no clear speech')


@pytest.mark.parametrize("seconds", [60, 120, 250])
def test_zeros_do_not_count(seconds):
    y = _talk() + _noise(len(_talk()), -40)
    found = background_noise(np.r_[np.zeros(seconds * SR), y], SR)
    assert found.snr_db == pytest.approx(background_noise(y, SR).snr_db, abs=0.1)


@pytest.mark.parametrize("sr", [SR, 48000])
def test_beeps_over_a_rumble_are_no_speech(sr):
    """They come as often as syllables do; that they always cross zero as often tells them."""
    t = np.arange(12 * sr) / sr
    beeps = 0.2 * np.sin(2 * np.pi * 600 * t) * (t % 0.25 < 0.12) * (t > 3) * (t < 9)
    rumble = kudio.lowpass(_noise(len(t), -40), sr, 200)
    assert _refused(beeps + rumble, sr) == ('', 'no clear speech')


def test_a_voice_without_hiss_at_48_khz():
    """It crosses zero as often a second as at 16 kHz, and so a third as often a sample."""
    y = _talk(12, 0.5) + _noise(len(_talk(12, 0.5)), -45)
    y = kudio.resample(kudio.lowpass(y, SR, 3500), SR, 48000)
    assert _refused(y, 48000) == ('', '')


@pytest.mark.parametrize("last", [False, True])
def test_a_word_at_either_end_of_a_short_clip(last):
    word, room = _talk(1, 0), np.zeros(round(2.1 * SR))
    y = np.r_[room, word] if last else np.r_[word, room]
    found = background_noise(y + _noise(len(y), -50), SR)
    assert found.snr_db == pytest.approx(30, abs=2)


@pytest.mark.parametrize("seconds", [2.0, 2.05, 2.3, 2.5, 2.8, 2.9, 3.3, 3.7])
def test_a_short_word_counts_the_same_first_and_last(seconds):
    word = _talk(1, 0)[:round((0.6 if seconds < 2.4 else 0.8 if seconds < 3 else 1.0) * SR)]
    word = np.r_[word, _talk(1, 0, seed=4)[:round((seconds > 3) * 0.2 * SR)]]
    room = np.zeros(round(seconds * SR) - len(word))
    for y in (np.r_[word, room], np.r_[room, word]):
        assert _refused(y + _noise(len(y), -50)) == ('', '')


def test_speech_in_under_a_quarter_of_a_clip():
    y = np.concatenate((_talk(2), np.zeros(20 * SR)))
    assert _refused(y + _noise(len(y), -40)) == ('', 'no clear speech')


@pytest.mark.parametrize("sound", ['white noise', 'tone', 'chord', 'hum'])
def test_a_steady_sound_is_the_background(sound):
    t = np.arange(8 * SR) / SR
    y = {'white noise': _noise(len(t), -30), 'tone': 0.05 * np.sin(2 * np.pi * 440 * t),
         'chord': 0.02 * sum(np.sin(2 * np.pi * hz * t) for hz in (220, 277, 330)),
         'hum': 0.02 * sum(np.sin(2 * np.pi * 50 * k * t) / k for k in range(1, 9))}[sound]
    found = background_noise(y, SR)
    assert (found.floor_reason, found.snr_reason) == ('', 'no clear speech')
    assert found.floor_dbfs == pytest.approx(10 * np.log10(np.mean(y ** 2)), abs=0.5)


@pytest.mark.parametrize("sound", ['notes', 'beeps', 'noise that comes and goes'])
def test_what_comes_and_goes_and_is_no_speech(sound):
    rng = np.random.default_rng(0)
    t = np.arange(12 * SR) / SR
    beat = t % 1.0
    if sound == 'notes':
        hz = rng.choice([220, 262, 330, 392], 12)[(t // 1).astype(int)]
        y = 0.2 * np.exp(-5 * beat) * sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 6))
    elif sound == 'beeps':
        y = 0.2 * np.sin(2 * np.pi * 1000 * t) * (beat < 0.4)
    else:
        y = _noise(len(t), -20) * (beat < 0.5)
    assert _refused(y + _noise(len(t), -60)) == ('', 'no clear speech')


# -- a file in blocks ----------------------------------------------------------------------

@pytest.mark.parametrize("sr", [8000, SR, 44100])
def test_blocks_give_what_the_whole_gives(tmp_path, sr):
    """To the last bit, whatever the blocks are."""
    y = _talk(30, 0.6, sr)
    assert len(y) > 20 * sr                                 # more than it takes in one go
    y = np.column_stack((y + _noise(len(y), -40), y + _noise(len(y), -30, 2)))
    path = tmp_path / "a.wav"
    save_wave(path, y, sr)
    whole = [background_noise(kudio.file_load(path, mono=False)[0][:, c], sr) for c in (0, 1)]
    assert whole[0].snr_db - whole[1].snr_db == pytest.approx(10, abs=2)
    for seconds, margin in ((0.013, 0), (0.7, 0.1), (10, 0), (13.3, 1), (60, 0)):
        for channel in (0, 1):
            found = BackgroundNoise.from_blocks(
                file_blocks(path, seconds=seconds, margin=margin), channel=channel)
            assert astuple(found) == astuple(whole[channel]), (seconds, margin, channel)


def test_blocks_of_a_mono_file_need_no_channel(tmp_path):
    y = _talk() + _noise(len(_talk()), -40)
    save_wave(tmp_path / "a.wav", y, SR)
    found = BackgroundNoise.from_blocks(file_blocks(tmp_path / "a.wav", seconds=3))
    assert found == background_noise(kudio.file_load(tmp_path / "a.wav")[0], SR)


def test_a_channel_can_be_a_whole_number_of_any_kind(tmp_path):
    save_wave(tmp_path / "a.wav", np.column_stack((_noise(SR, -20), _noise(SR, -40))), SR)
    for channel, level in ((1, -40), (1.0, -40), (np.int64(0), -20)):
        found = BackgroundNoise.from_blocks(file_blocks(tmp_path / "a.wav"), channel=channel)
        assert found.floor_dbfs == pytest.approx(level, abs=0.2)


def test_no_blocks_are_too_short():
    assert BackgroundNoise.from_blocks([]).floor_reason == 'too short'


@pytest.mark.parametrize("margin", [0, 3])
def test_a_part_of_a_file_is_that_part(tmp_path, margin):
    """What is before the start and after the end is 25 dB louder."""
    y = _noise(30 * SR, -25)
    y[10 * SR:20 * SR] = _talk()[:10 * SR] + _noise(10 * SR, -50)
    save_wave(tmp_path / "a.wav", y, SR)
    found = BackgroundNoise.from_blocks(
        file_blocks(tmp_path / "a.wav", seconds=4, start=10, end=20, margin=margin))
    whole = kudio.file_load(tmp_path / "a.wav")[0]
    assert found == background_noise(whole[10 * SR:20 * SR], SR)
    assert found.snr_db == pytest.approx(30, abs=2)


def test_a_rate_too_low_for_a_voice_is_refused():
    with pytest.raises(FeatureError, match=r"^background_noise\(\): .*1000 Hz or more, got 999"):
        background_noise(_noise(5 * 999, -40), 999)
    assert background_noise(_noise(5000, -40), 1000).floor_dbfs == pytest.approx(-40, abs=0.5)


def test_a_file_in_blocks_is_not_kept():
    """What is kept of it is 17 MB an hour: six numbers for each 10 ms."""
    one = _noise(10 * SR, -30).astype(np.float32)
    blocks = (Block(one.copy(), SR, i * len(one), 0, 0) for i in range(60))
    tracemalloc.start()
    try:
        assert BackgroundNoise.from_blocks(blocks).floor_dbfs == pytest.approx(-30, abs=0.1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 0.5 * 60 * one.nbytes


BLOCKS = [Block(np.full(SR, 0.1), SR, i * SR, 0, 0) for i in range(3)]
STEREO = [Block(np.full((SR, 2), 0.1), SR, 0, 0, 0)]


@pytest.mark.parametrize("call, says", [
    (lambda: background_noise(np.zeros((SR, 2)), SR), r"^background_noise\(\): takes mono"),
    (lambda: background_noise(np.r_[np.zeros(SR), np.nan], SR),
     r"^background_noise\(\): .*not finite"),
    (lambda: background_noise(np.zeros(SR), 0), r"^background_noise\(\): .*sample rate"),
    (lambda: BackgroundNoise.from_blocks([BLOCKS[0], BLOCKS[2]]),
     r"^BackgroundNoise\.from_blocks\(\): a block begins at sample 32000, and the one before "
     r"ended at 16000; give it the blocks of one file in order, all of them$"),
    (lambda: BackgroundNoise.from_blocks(BLOCKS[::-1]), r"begins at sample 16000, .* at 48000;"),
    (lambda: BackgroundNoise.from_blocks([BLOCKS[0], BLOCKS[0]]), r"begins at sample 0, "),
    (lambda: BackgroundNoise.from_blocks([BLOCKS[0], replace(BLOCKS[1], sr=8000)]),
     r"^BackgroundNoise\.from_blocks\(\): .* from 16000 to 8000 Hz"),
    (lambda: BackgroundNoise.from_blocks(BLOCKS, channel=3), r"there is no channel 3"),
    (lambda: BackgroundNoise.from_blocks(STEREO), r"has 2 channels; say which one"),
    (lambda: BackgroundNoise.from_blocks(STEREO, channel=2), r"there is no channel 2"),
    (lambda: BackgroundNoise.from_blocks(STEREO, channel=-1), r"channel must be a whole number"),
    (lambda: BackgroundNoise.from_blocks([replace(BLOCKS[0], samples=np.full(SR, np.inf))]),
     r"^BackgroundNoise\.from_blocks\(\): .*not finite"),
])
def test_what_is_refused(call, says):
    with pytest.raises(FeatureError, match=says):
        call()
