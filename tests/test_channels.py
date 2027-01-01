# -*- coding: utf-8 -*-
"""same_channels: one recording in both channels of a file, or two."""
import math

import numpy as np
import pytest

from kudio import apply_rir, file_blocks, rir, save_wave
from kudio.core.blocks import Block
from kudio.core.channels import SameChannels, same_channels
from kudio.exceptions import FeatureError

SR = 16000
STEP = 2.0 ** -15


def _voice(seconds=3.0, rms=0.05, seed=0):
    """Noise that falls off as speech does, in syllables with pauses between them."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    hz = np.fft.rfftfreq(n, 1 / SR)
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / (1 + (hz / 500) ** 2), n)
    y *= np.maximum(np.sin(2 * np.pi * 3 * np.arange(n) / SR + rng.uniform(0, 6)), 0.01)
    return rms * y / np.sqrt(np.mean(y ** 2))


def _in_16_bits(y, dither=None):
    if dither is not None:
        y = y + STEP * (dither.random(len(y)) - dither.random(len(y)))
    return (np.round(y / STEP) * STEP).astype(np.float32)


def _later(y, samples):
    """Both channels of a take whose second one is *samples* later."""
    return (y[samples:], y[:len(y) - samples]) if samples >= 0 else _later(y, -samples)[::-1]


# -- copies ----------------------------------------------------------------------------------

def test_a_copy_is_told_to_the_last_bit():
    y = _voice()
    got = same_channels(y, y)
    assert got == SameChannels(True, got.gain_db, 0, False, got.residual_db, '')
    assert got.gain_db == pytest.approx(0, abs=1e-9)
    assert got.residual_db == pytest.approx(-120)


@pytest.mark.parametrize('gain', [0.5, 2.0, 0.01, -1.0, -0.5])
@pytest.mark.parametrize('delay', [0, 3, -3, 512, -512])
def test_a_copy_at_another_level_upside_down_or_later(gain, delay):
    first, second = _later(_voice(), delay)
    got = same_channels(first, gain * second)
    assert got.same and (got.delay, got.inverted, got.reason) == (delay, gain < 0, '')
    assert got.gain_db == pytest.approx(20 * math.log10(abs(gain)), abs=1e-6)
    assert got.residual_db == pytest.approx(-120)


def test_a_sample_past_the_reach_is_not_found():
    first, second = _later(_voice(), 513)
    got = same_channels(first, second)
    assert not got.same and got.reason == ''
    assert abs(got.delay) <= 512


@pytest.mark.parametrize('dithered', [False, True])
@pytest.mark.parametrize('dbfs', [-20, -40, -60])
@pytest.mark.parametrize('gain,delay', [(1.0, 0), (0.5, 0), (-0.5, 3)])
def test_a_copy_that_was_rounded_to_16_bits_by_itself(dithered, dbfs, gain, delay):
    """At -60 dBFS what the rounding leaves is less than 40 dB under the softer one, but for
    two that were rounded from the same samples and are still the same."""
    rng = np.random.default_rng(1) if dithered else None
    first, second = _later(_voice(rms=10 ** (dbfs / 20)), delay)
    got = same_channels(_in_16_bits(first, rng), _in_16_bits(gain * second, rng))
    assert got.same and (got.delay, got.inverted) == (delay, gain < 0)
    assert got.gain_db == pytest.approx(20 * math.log10(abs(gain)), abs=0.1)
    if dbfs == -60 and (dithered or gain != 1):
        assert -40 < got.residual_db < -20


def test_a_dc_offset_does_not_count():
    """Not in a copy, where it is all that differs, and not in two recordings, where it is all
    that is the same."""
    y = _voice(rms=0.01)
    got = same_channels(y + 0.3, 0.5 * y - 0.1)
    assert got.same and got.gain_db == pytest.approx(-6.02, abs=0.01)
    assert not same_channels(y + 0.5, _voice(rms=0.01, seed=5) + 0.5).same


def test_a_tone_is_told_at_the_shortest_of_the_delays_that_fit():
    """400 Hz are the same again every 40 samples, and upside down every 20."""
    t = np.arange(2 * SR) / SR
    noise = np.random.default_rng(0).standard_normal((2, len(t)))
    for delay, told, inverted in ((0, 0, False), (3, 3, False), (38, -2, False), (20, 0, True)):
        first, second = (0.1 * np.sin(2 * np.pi * 400 * (t - d / SR)) + 1e-5 * n
                         for d, n in zip((0, delay), noise))
        got = same_channels(first, second)
        assert got.same and (got.delay, got.inverted) == (told, inverted), delay


# -- two recordings --------------------------------------------------------------------------

def test_two_microphones_in_one_room_are_two():
    voice, rng = _voice(4.0), np.random.default_rng(2)
    first, second = (apply_rir(voice, rir(SR, rt60=0.3, seed=seed))
                     + 1e-3 * rng.standard_normal(len(voice)) for seed in (0, 1))
    got = same_channels(first, second)
    assert not got.same and got.reason == ''
    assert got.residual_db > -20


def test_a_voice_in_the_middle_of_a_mix_is_not_one_channel_twice():
    """The sides 30 dB under the middle: what differs is twice that."""
    middle, side = _voice(), _voice(rms=0.05 * 10 ** (-30 / 20), seed=7)
    got = same_channels(middle + side, middle - side)
    assert not got.same and got.delay == 0
    assert got.residual_db == pytest.approx(-24, abs=0.5)


def test_what_is_left_has_to_be_40_db_down():
    voice, noise = _voice(), _voice(seed=3)
    noise -= voice * np.dot(voice, noise) / np.dot(voice, voice)
    for db, same in ((-38, False), (-42, True)):
        got = same_channels(voice, voice + 10 ** (db / 20) * noise)
        assert got.same is same
        assert got.residual_db == pytest.approx(db, abs=0.2)


def test_a_hum_30_db_over_the_rest_makes_one_of_two_in_16_bits_only():
    """Two inputs with a hum of 50 Hz at -65 dBFS and a noise of their own at -95: what is left
    is under one step. Louder, it is over one."""
    rng, t = np.random.default_rng(0), np.arange(4 * SR) / SR
    hum = 10 ** (-65 / 20) * math.sqrt(2) * np.sin(2 * np.pi * 50 * t)
    first, second = (hum + 10 ** (-95 / 20) * rng.standard_normal(len(t)) for _ in range(2))
    got = same_channels(first, second)
    assert not got.same and got.residual_db == pytest.approx(-27, abs=0.5)
    assert same_channels(_in_16_bits(first), _in_16_bits(second)).same
    assert not same_channels(_in_16_bits(first), second).same
    assert not same_channels(_in_16_bits(10 * first), _in_16_bits(10 * second)).same


def test_two_that_have_little_in_common_are_lined_up_where_the_least_is_left():
    """A voice 140 samples later in the second, under 3.5 dB more noise in both: every delay
    leaves nearly all of it."""
    voice, *noise = np.random.default_rng(0).standard_normal((3, 4 * SR))
    first, second = voice[140:] + 1.5 * noise[0][140:], voice[:-140] + 1.5 * noise[1][140:]
    got = same_channels(first, second)
    assert (got.same, got.delay, got.inverted) == (False, 140, False)
    assert got.residual_db == pytest.approx(-0.43, abs=0.05)
    assert same_channels(first, -second).inverted


def test_over_several_goes_it_is_what_one_sum_gives():
    """Against numpy over all the samples at once. The first sample is large, so that both have
    a mean: everything is counted from there."""
    rng = np.random.default_rng(0)
    first = 0.1 * rng.standard_normal(300000)
    second = -0.5 * np.roll(first, 7) + 0.02 * rng.standard_normal(300000)
    first[0] = second[0] = 0.5
    got = same_channels(first, second)
    a, b = first[512:-512], second[519:-505]
    assert (got.delay, got.inverted) == (7, True)
    assert got.gain_db == pytest.approx(20 * np.log10(np.std(b) / np.std(a)), abs=1e-9)
    assert got.residual_db == pytest.approx(10 * np.log10(1 - np.corrcoef(a, b)[0, 1] ** 2),
                                            abs=1e-9)


@pytest.mark.parametrize('scale', [1e80, 1e140])
def test_samples_that_are_far_past_full_scale(scale):
    y = _voice()
    assert same_channels(scale * y, 0.5 * scale * y).same
    assert not same_channels(scale * y, scale * _voice(seed=3)).same


def test_two_that_are_alike_in_half_of_the_file_are_two():
    first = _voice()
    second = first.copy()
    second[len(second) // 2:] = _voice(seed=4)[len(second) // 2:]
    assert not same_channels(first, second).same


# -- what cannot be told ---------------------------------------------------------------------

@pytest.mark.parametrize('first,second', [
    (np.zeros(SR), np.zeros(SR)), (np.full(SR, 0.25), np.zeros(SR)),
    (_in_16_bits(_voice(1.0, 2e-4)), _in_16_bits(_voice(1.0, 2e-4)))],
    ids=['digital silence', 'a DC offset', 'hiss'])
def test_two_that_are_near_silent_are_not_compared(first, second):
    got = same_channels(first, second)
    assert (got.same, got.delay, got.inverted, got.reason) == (False, 0, False, 'too quiet')
    assert math.isnan(got.gain_db) and math.isnan(got.residual_db)


def test_a_silent_channel_beside_one_that_is_not():
    for silence in (np.zeros(3 * SR), np.full(3 * SR, 0.1)):
        assert same_channels(_voice(), silence) == SameChannels(False, -math.inf, 0, False, 0.0, '')
        assert same_channels(silence, _voice()) == SameChannels(False, math.inf, 0, False, 0.0, '')


def test_the_fewest_samples():
    y = _voice()
    assert same_channels(y[:4096], y[:4096]).same
    got = same_channels(y[:4095], y[:4095])
    assert not got.same and got.reason == 'too short'
    assert same_channels(np.zeros(0), np.zeros(0)).reason == 'too short'


# -- in blocks -------------------------------------------------------------------------------

def _blocks(y, edges, margin=0):
    for start, stop in zip(edges, edges[1:]):
        begin, end = max(start - margin, 0), min(stop + margin, len(y))
        yield Block(y[begin:end], SR, begin, start - begin, end - stop)


@pytest.mark.parametrize('seconds', [2.0, 20.0], ids=['less than one go', 'three'])
@pytest.mark.parametrize('second', [lambda y: -0.5 * np.roll(y, 5),
                                    lambda y: _voice(20.0, seed=9)[:len(y)]],
                         ids=['a copy', 'another'])
def test_in_blocks_it_is_the_same_to_the_bit(seconds, second):
    first = _voice(seconds)
    y = np.column_stack((first, second(first))).astype(np.float32)
    want = same_channels(y[:, 0], y[:, 1])
    n, rng = len(y), np.random.default_rng(0)
    for edges in ([0, n], [0, 1, 700, n], [0, *np.sort(rng.integers(1, n, 9)), n],
                  [0, 2 ** 17 - 1024, 2 ** 17, n] if n > 2 ** 17 else [0, n // 2, n]):
        for margin in (0, 300):
            assert SameChannels.from_blocks(_blocks(y, edges, margin)) == want


def test_a_file_in_blocks_and_which_channels(tmp_path):
    y = _voice()
    save_wave(tmp_path / 'three.wav', np.column_stack((y, _voice(seed=8), 0.5 * y)), SR)

    def compared(*channels):
        return SameChannels.from_blocks(file_blocks(tmp_path / 'three.wav', seconds=0.7),
                                        channels=channels)
    got = compared(0, 2)
    assert got.same and got.gain_db == pytest.approx(-6.02, abs=0.01)
    assert compared(2, 0).gain_db == pytest.approx(6.02, abs=0.01)
    assert not compared(0, 1).same
    with pytest.raises(FeatureError, match=r"no channel 3 in a file with 3 channel\(s\)"):
        compared(0, 3)


def test_no_blocks_are_too_short():
    assert SameChannels.from_blocks([]).reason == 'too short'


@pytest.mark.parametrize('channels', [(0, 0), (0, -1), (0, 0.5), (0,), (0, 1, 2), 1, None, 'ab'])
def test_channels_are_two_different_numbers(channels):
    y = np.zeros((SR, 2))
    with pytest.raises(FeatureError, match=r"channels must be two different whole numbers"):
        SameChannels.from_blocks(_blocks(y, [0, SR]), channels=channels)


def test_blocks_of_one_channel_or_with_samples_missing_are_refused():
    y = np.column_stack((_voice(), _voice()))
    with pytest.raises(FeatureError, match=r"no channel 1 in a file with 1 channel\(s\)"):
        SameChannels.from_blocks(_blocks(y[:, 0], [0, SR]))
    pieces = list(_blocks(y, [0, 10000, 20000, 30000], margin=300))
    for some in (pieces[::2], pieces[::-1], [pieces[0], pieces[2], pieces[1]]):
        with pytest.raises(FeatureError, match="give it the blocks of one file in order"):
            SameChannels.from_blocks(some)


def test_the_blocks_of_two_files_are_refused(tmp_path):
    """Each file is one block that begins at 0, as those of a recorder that starts a new one
    every minute are. Only the first would be looked at."""
    y = _voice()
    save_wave(tmp_path / 'a.wav', np.column_stack((y, y)), SR)
    save_wave(tmp_path / 'b.wav', np.column_stack((y, _voice(seed=8))), SR)
    with pytest.raises(FeatureError, match="begins at sample 0, and the one before ended at 48000"):
        SameChannels.from_blocks(block for name in 'ab'
                                 for block in file_blocks(tmp_path / f'{name}.wav'))


def test_the_margins_are_not_looked_at(tmp_path):
    """file_blocks gives those before *start* and after *end* too."""
    y = np.column_stack((_voice(), _voice(seed=8)))
    save_wave(tmp_path / 'two.wav', y, SR, subtype='FLOAT')
    part = y[SR:2 * SR].astype(np.float32)
    blocks = file_blocks(tmp_path / 'two.wav', start=1, end=2, margin=0.25)
    assert SameChannels.from_blocks(blocks) == same_channels(part[:, 0], part[:, 1])


# -- what is refused -------------------------------------------------------------------------

def test_what_is_not_two_channels_of_one_file_is_refused():
    y = _voice()
    with pytest.raises(FeatureError, match=r"the two have 48000 and 47990 samples"):
        same_channels(y, y[:-10])
    with pytest.raises(FeatureError, match="give it one channel at a time"):
        same_channels(np.column_stack((y, y)), y)
    bad = y.copy()
    bad[100] = np.nan
    for pair in ((bad, y), (y, bad)):
        with pytest.raises(FeatureError, match="not finite"):
            same_channels(*pair)
