# -*- coding: utf-8 -*-
"""Voice activity detection."""
import importlib
import inspect
import re
import tracemalloc
import warnings

import numpy as np
import pytest

import kudio
from kudio.exceptions import FeatureError

SR = 16000


def test_finds_the_two_bursts(speech):
    spans = kudio.vad(speech, SR)
    assert len(spans) == 2
    (a0, a1), (b0, b1) = spans
    # the bursts sit at 1.0-2.0 and 3.5-4.8; padding widens each by 0.05
    assert a0 == pytest.approx(0.95, abs=0.12)
    assert a1 == pytest.approx(2.05, abs=0.12)
    assert b0 == pytest.approx(3.45, abs=0.12)
    assert b1 == pytest.approx(4.85, abs=0.12)


def _voice(seconds=3.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return t, sum(np.sin(2 * np.pi * 150 * h * t) / h for h in range(1, 20))


def test_an_offset_is_not_level():
    """0.03 of DC set the floor at -30 dBFS, 3 dB under a voice at -27, and
    held the waveform off zero: 0.707 of the frames were speech, and 0.0 with
    the offset. One that drifts is taken out frame by frame as well."""
    t, voiced = _voice()
    gate = np.sin(2 * np.pi * 1.5 * t) > -0.3
    y = 0.05 * voiced * gate + 1e-4 * np.random.default_rng(0).standard_normal(t.size)
    plain = kudio.vad_frames(y, SR)
    assert round(float(plain.mean()), 3) == 0.707
    for offset in (0.03, -0.5, 0.2 * np.sin(2 * np.pi * 0.3 * t)):
        assert np.array_equal(kudio.vad_frames(y + offset, SR), plain)
        assert kudio.vad(y + offset, SR) == kudio.vad(y, SR)


def test_an_offset_moves_no_span_of_the_bursts(speech):
    """The fixture's two bursts and the hiss under them, with an offset on
    top, and the zero crossings of the hiss with it."""
    for offset in (0.03, -0.1):
        assert kudio.vad(speech + offset, SR) == kudio.vad(speech, SR)


def test_an_offset_alone_is_digital_silence():
    """What taking the mean out leaves of a constant frame is rounding, 1e-17
    of 0.03, and not a level to measure a floor or a frame by."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for c in (0.03, 0.5, -0.2):
            for y in (np.full(SR, c), np.full(SR, c, dtype=np.float32)):
                assert kudio.vad(y, SR) == []
                assert not kudio.vad_frames(y, SR).any()


def test_a_voice_with_no_pause_in_it_comes_back_empty_and_says_so():
    """Nothing in it is quieter than the rest, so there is no floor to stand
    above: 2.8 dB from the loudest frame to the quietest 15%. Every frame is
    harmonic, and the warning names the way out."""
    t, voiced = _voice()
    y = 0.05 * voiced * (1 - 0.15 * (1 + np.sin(2 * np.pi * 4 * t)))
    with pytest.warns(UserWarning) as caught:
        assert kudio.vad(y, SR) == []
    message, = [str(w.message) for w in caught]
    assert message == (
        "vad(): found no speech in a clip with no quiet part to take a floor from: its "
        "loudest frame is 2.8 dB above its quietest 15%, and a frame has to stand 8 dB "
        "above them. 100% of its frames are harmonic. Speech with no pause in it, cut to "
        "the words or held as a vowel, comes out this way, and so does a steady hum or fan, "
        "which the flatness test takes for harmonic too. Leave the room tone around the "
        "speech in the clip, or pass threshold_db=-inf to judge each frame on the flatness "
        "test alone")
    for name in ("vad_frames", "vad_split", "vad_trim", "speech_ratio"):
        with pytest.warns(UserWarning, match=rf"^{name}\(\): found no speech in a clip with no "):
            getattr(kudio, name)(y, SR)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert kudio.vad(y, SR, threshold_db=-np.inf) == [(0.0, 3.0)]
        hiss = 1e-4 * np.random.default_rng(3).standard_normal(SR // 2)
        assert kudio.speech_ratio(np.concatenate([hiss, y, hiss]), SR) > 0.7
        assert kudio.vad(y, SR, threshold_db=np.inf) == []


def test_noise_alone_warns_where_the_flatness_test_takes_it_for_harmonic():
    """White noise is flat and says nothing. A fan is band-limited, which the
    flatness test reads as harmonic, and it warns as a held vowel does: the
    docstring says so."""
    rng = np.random.default_rng(5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert kudio.vad(0.05 * rng.standard_normal(5 * SR), SR) == []
    fan = 0.03 * kudio.lowpass(rng.standard_normal(5 * SR), SR, cutoff=1000)
    with pytest.warns(UserWarning, match=r"^vad\(\): found no speech in a clip with no "):
        assert kudio.vad(fan, SR) == []


def test_speech_with_pauses_gives_no_warning(speech):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(kudio.vad(speech, SR)) == 2


def test_spans_are_ordered_and_disjoint(speech):
    spans = kudio.vad(speech, SR)
    for (_, end), (start, _) in zip(spans, spans[1:]):
        assert end <= start


def test_noise_alone_is_not_speech():
    rng = np.random.default_rng(1)
    noise = (0.01 * rng.standard_normal(SR * 4)).astype(np.float32)
    assert kudio.vad(noise, SR) == []


def test_digital_silence_is_not_speech():
    assert kudio.vad(np.zeros(SR, dtype=np.float32), SR) == []


def test_empty_input_returns_nothing():
    assert kudio.vad(np.zeros(0, dtype=np.float32), SR) == []


def test_adapts_to_the_noise_floor(speech):
    """The same speech under ten times the noise is still found."""
    rng = np.random.default_rng(2)
    noisier = speech + (0.05 * rng.standard_normal(len(speech))).astype(np.float32)
    assert len(kudio.vad(noisier, SR)) >= 1


def test_min_speech_drops_short_blips():
    rng = np.random.default_rng(3)
    y = (0.005 * rng.standard_normal(SR * 3)).astype(np.float32)
    y[SR:SR + 320] += 0.5          # a 20 ms click
    assert kudio.vad(y, SR, min_speech=0.5) == []


def test_min_silence_bridges_a_short_gap(speech):
    """A pause shorter than min_silence must not split a segment."""
    y = speech.copy()
    y[int(1.4 * SR):int(1.5 * SR)] *= 0.0        # 100 ms hole inside burst one
    joined = kudio.vad(y, SR, min_silence=0.3)
    split = kudio.vad(y, SR, min_silence=0.02, pad=0.0)
    assert len(joined) < len(split)


def test_flatness_test_rejects_a_loud_noise_burst():
    """Loud broadband noise passes the level gate; it must fail on flatness."""
    rng = np.random.default_rng(4)
    y = (0.005 * rng.standard_normal(SR * 4)).astype(np.float32)
    y[SR:2 * SR] += (0.3 * rng.standard_normal(SR)).astype(np.float32)
    assert kudio.vad(y, SR) == []
    # ...and relaxing the flatness test finds it, so it *was* loud enough
    assert kudio.vad(y, SR, flatness_max=1.0) != []


def test_vad_split_returns_the_audio(speech):
    spans = kudio.vad(speech, SR)
    segments = kudio.vad_split(speech, SR)
    assert len(segments) == len(spans)
    for segment, (start, end) in zip(segments, spans):
        assert len(segment) == pytest.approx((end - start) * SR, abs=2)


def test_vad_trim_keeps_the_middle(speech):
    trimmed, (start, end) = kudio.vad_trim(speech, SR)
    assert len(trimmed) == end - start
    assert start > 0
    assert end < len(speech)


def test_vad_trim_returns_the_clip_when_nothing_is_found():
    """Deleting the audio is never the safer reading of 'no speech'."""
    noise = (0.01 * np.random.default_rng(5).standard_normal(SR)).astype(np.float32)
    trimmed, (start, end) = kudio.vad_trim(noise, SR)
    assert (start, end) == (0, len(noise))
    assert len(trimmed) == len(noise)


def test_speech_ratio_is_a_fraction(speech):
    ratio = kudio.speech_ratio(speech, SR)
    assert 0.0 < ratio < 1.0
    assert kudio.speech_ratio(np.zeros(SR, dtype=np.float32), SR) == 0.0
    assert kudio.speech_ratio(np.zeros(0, dtype=np.float32), SR) == 0.0


def test_rejects_stereo_and_bad_rates(speech):
    with pytest.raises(FeatureError):
        kudio.vad(np.stack([speech, speech], axis=1), SR)
    with pytest.raises(FeatureError):
        kudio.vad(speech, 0)


def test_clip_shorter_than_one_frame_does_not_crash():
    assert isinstance(kudio.vad(np.zeros(100, dtype=np.float32), SR), list)


# -- one decision per spectrogram frame -------------------------------------------

@pytest.mark.parametrize("hop", [128, 256, 160])
def test_vad_frames_line_up_with_the_spectrogram(speech, hop):
    mask = kudio.vad_frames(speech, SR, hop_length=hop)
    spec = kudio.waveform_to_spectrogram(speech, hop_length=hop)
    assert mask.dtype == bool and mask.shape == (spec.shape[0],)


def test_vad_frames_uncentred_are_the_frames_the_clip_holds(speech):
    mask = kudio.vad_frames(speech, SR, hop_length=256, n_fft=512, center=False)
    assert len(mask) == 1 + (len(speech) - 512) // 256


def test_vad_frames_mark_the_bursts(speech):
    mask = kudio.vad_frames(speech, SR, hop_length=160)
    t = np.arange(len(mask)) * 160 / SR
    assert mask[(t > 1.15) & (t < 1.85)].all()
    assert mask[(t > 3.65) & (t < 4.65)].all()
    assert not mask[t < 0.8].any() and not mask[(t > 2.3) & (t < 3.2)].any()


def test_vad_frames_do_not_pad_unless_asked(speech):
    """Padding protects a cut; on a frame label it calls silence speech."""
    plain = kudio.vad_frames(speech, SR)
    padded = kudio.vad_frames(speech, SR, pad=0.05)
    assert padded.sum() > plain.sum()
    assert not (plain & ~padded).any()


# -- the docstring the docs build reads -------------------------------------------

#: A line that is nothing but a bracketed phrase, which is markdown's
#: shortcut-reference syntax: mkdocstrings hands it to autorefs as an
#: identifier to resolve, and the docs build stops when it cannot.
_SHORTCUT_REFERENCE = re.compile(r'^\[.+\]$')


def _markdown_lines(doc):
    """The docstring lines the docs build parses as prose rather than code."""
    inside_a_fence = False
    for line in doc.splitlines():
        if line.lstrip().startswith('```'):
            inside_a_fence = not inside_a_fence
            continue
        if not inside_a_fence:
            yield line


def test_the_example_output_is_fenced_not_a_link():
    """vad()'s example prints a list of tuples, and the docs choke on it.

    ``[(0.02, 0.98), (2.02, 2.98)]`` alone on a line is a link to markdown,
    so building the docs tries to resolve it as a python identifier. Fencing
    the example keeps it literal. Escaping the bracket would please the docs
    build and leave a stray backslash in ``help(kudio.vad)``, which is why
    the backslash is checked here too. The output is the one the example
    gives, run here as it is written.
    """
    doc = inspect.getdoc(kudio.vad)
    assert '[(0.02, 0.98), (2.02, 2.98)]' in doc, "the example went missing"
    sr = 16000
    t = np.arange(4 * sr) / sr
    voiced = sum(np.sin(2 * np.pi * 130 * k * t) / k for k in range(1, 12)) / 6
    words = np.sin(2 * np.pi * 0.5 * t) > 0.3
    y = 0.3 * voiced * words + 0.003 * np.random.default_rng(0).standard_normal(t.size)
    assert [(round(start, 2), round(end, 2)) for start, end in kudio.vad(y, sr)] == [
        (0.02, 0.98), (2.02, 2.98)]
    assert '\\' not in doc, "an escape leaked into the docstring"
    offenders = [line for line in _markdown_lines(doc)
                 if _SHORTCUT_REFERENCE.match(line.strip())]
    assert not offenders, offenders


# -- frame counts for any n_fft, and corrupt clips -----------------------------
@pytest.mark.parametrize("n_fft", [512, 511, 400])
def test_vad_frames_has_one_label_per_spectrogram_row(n_fft):
    y = (0.1 * np.random.default_rng(0).standard_normal(32000)).astype(np.float32)
    spec = kudio.waveform_to_spectrogram(y, n_fft=n_fft, hop_length=256)
    assert len(kudio.vad_frames(y, 16000, hop_length=256, n_fft=n_fft)) == len(spec)


def test_a_corrupt_clip_is_refused():
    y = 0.1 * np.random.default_rng(0).standard_normal(16000)
    y[100] = np.nan
    with pytest.raises(kudio.FeatureError, match="not finite"):
        kudio.vad(y, 16000)


# -- judging the frames on a band ----------------------------------------------
def _under_an_ultrasonic_floor(seed=1):
    """make_speech at a tenth of its level in a 192 kHz file, over a floor
    above 20 kHz that holds most of each frame's energy."""
    from conftest import make_speech
    voice = kudio.resample(make_speech(), SR, 192000).astype(np.float64)
    floor = kudio.highpass(np.random.default_rng(seed).standard_normal(len(voice)),
                           192000, cutoff=20000)
    return 0.1 * voice + 0.02 * floor, 0.02 * floor


def test_a_band_finds_speech_that_an_ultrasonic_floor_hides(speech):
    y, _ = _under_an_ultrasonic_floor()
    with pytest.warns(UserWarning, match=r"^vad\(\): found no speech in a clip with no "):
        assert kudio.vad(y, 192000) == [], "the floor outweighs the voice"
    found = kudio.vad(y, 192000, band=(100, 4000))
    expected = kudio.vad(speech, SR)
    assert len(found) == len(expected) == 2
    assert np.ravel(found) == pytest.approx(np.ravel(expected), abs=0.02)


def test_a_band_does_not_find_speech_in_the_floor_alone():
    _, floor = _under_an_ultrasonic_floor()
    white = 0.01 * np.random.default_rng(2).standard_normal(len(floor))
    assert kudio.vad(floor + white, 192000, band=(100, 4000)) == []


@pytest.mark.parametrize("band", [(0, 4000), (100, 8000), (100, 4000)])
def test_a_band_on_a_16_khz_clip_finds_the_same_bursts(speech, band):
    found = kudio.vad(speech, SR, band=band)
    assert np.ravel(found) == pytest.approx(np.ravel(kudio.vad(speech, SR)), abs=0.02)


@pytest.mark.parametrize("band", [(4000, 100), (-1, 100), (9000, 10000), (1005, 1020)])
def test_a_band_that_is_not_one_is_refused(speech, band):
    """(1005, 1020) holds no bin of a 30 ms frame, 33.3 Hz apart, and would come
    back as no speech with a numpy warning about an empty mean."""
    with pytest.raises(FeatureError, match="band"):
        kudio.vad(speech, SR, band=band)


def test_a_band_past_half_the_rate_is_refused(speech):
    """(100, 9000) at 16 kHz was taken, and the message held low alone to 8000 Hz."""
    with pytest.raises(FeatureError) as caught:
        kudio.vad(speech, SR, band=(100, 9000))
    assert str(caught.value) == ("vad(): needs a band with 0 <= low < high <= 8000 Hz, half "
                                 "the rate, got (100, 9000)")


# -- short clips ------------------------------------------------------------------
def _hiss(seconds, sr=SR, seed=7):
    return 0.001 * np.random.default_rng(seed).standard_normal(int(round(seconds * sr)))


def _word(seconds, sr=SR):
    t = np.arange(int(round(seconds * sr))) / sr
    return 0.4 * np.sin(2 * np.pi * 220 * t + 0.3)


@pytest.mark.parametrize("sr", [8000, 16000, 44100, 48000])
@pytest.mark.parametrize("band", [None, (100, 3500)])
def test_a_clip_of_any_length_is_judged(sr, band):
    """The reach of a fricative, 41 frames of 10 ms, is wider than a clip
    under 0.43 s, and np.convolve answers with the longer of the two."""
    word = _word(0.5, sr)
    for seconds in (0.19, 0.0, 2.0 / sr, 0.001, 0.01, 0.0299, 0.03, 0.0399, 0.04, 0.05,
                    0.1, 0.3, 0.42, 0.43, 0.44, 0.5):
        y = word[:int(round(seconds * sr))]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert kudio.vad(y, sr, band=band) == [], "nothing in it is quieter than the rest"
            assert kudio.vad_split(y, sr, band=band) == []
            trimmed, span = kudio.vad_trim(y, sr, band=band)
            assert span == (0, len(y)) and len(trimmed) == len(y)
            assert kudio.speech_ratio(y, sr, band=band) == 0.0
            mask = kudio.vad_frames(y, sr, band=band)
            assert mask.dtype == bool and len(mask) == 1 + len(y) // 256 and not mask.any()
        # and where there are frames to judge, it says why
        assert all("(): found no speech in a clip with no quiet part" in str(w.message)
                   for w in caught), [str(w.message) for w in caught]


@pytest.mark.parametrize("lead, word", [(0.1, 0.1), (0.1, 0.2), (0.1, 0.3), (0.05, 0.15)])
def test_a_word_in_a_short_clip_is_found(lead, word):
    """What it takes is room tone for the floor: 15% of the frames."""
    y = np.concatenate([_hiss(lead), _word(word) + _hiss(word, seed=8)])
    (start, end), = kudio.vad(y, SR, pad=0.0)
    # a frame that holds the first 10 ms of the word is loud already
    assert start == pytest.approx(lead - 0.02, abs=0.0101)
    assert end == pytest.approx(lead + word, abs=0.0101)
    assert kudio.speech_ratio(y, SR, pad=0.0) == pytest.approx((end - start) / (lead + word))
    piece, = kudio.vad_split(y, SR, pad=0.0)
    assert len(piece) == pytest.approx((end - start) * SR, abs=1)


def test_a_fricative_joins_a_vowel_in_a_short_clip():
    """Every frame of a clip this short is in reach of every other."""
    vowel = _word(0.1)
    hiss = 0.2 * np.random.default_rng(9).standard_normal(int(0.1 * SR))
    clip = np.concatenate([_hiss(0.08), vowel, hiss])
    assert len(clip) / SR < 0.43
    (start, end), = kudio.vad(clip, SR, pad=0.0)
    assert end == pytest.approx(len(clip) / SR, abs=0.0101), "the hiss is part of the word"
    alone = np.concatenate([_hiss(0.08), np.zeros(len(vowel)), hiss]) + _hiss(0.28, seed=10)
    assert kudio.vad(alone, SR, pad=0.0) == [], "and on its own it is not"


def test_a_frame_of_its_own_is_its_own_floor():
    """Under 40 ms there is one frame, and it is never above itself, unless
    the threshold says it need not be."""
    for seconds in (0.001, 0.02, 0.0399):
        y = _word(seconds)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert kudio.vad(y, SR, min_speech=0.0, pad=0.0) == []
        assert all("(): found no speech in a clip with no quiet part" in str(w.message)
                   for w in caught)
        found = kudio.vad(y, SR, threshold_db=-1.0, min_speech=0.0, pad=0.0)
        assert found == [(0.0, len(y) / SR)]
        assert kudio.vad(y, SR, threshold_db=-1.0, min_speech=0.0, pad=0.0,
                         band=(100, 4000)) == found


def test_one_sample_has_no_spectrum(recwarn):
    for y in (np.array([0.3]), np.array([[0.3]]), [0.3]):
        assert kudio.vad(y, SR) == []
        assert kudio.vad(y, SR, band=(100, 4000)) == []
        assert kudio.vad_frames(y, SR).tolist() == [False]
        assert kudio.vad_frames(y, SR, center=False).tolist() == []
    assert not recwarn.list


@pytest.mark.parametrize("m", [1, 2, 3, 6, 40, 41, 62])
def test_the_smoothing_has_one_answer_per_frame(m):
    """Against the sum written out, for a kernel shorter than the values and
    for one longer."""
    from kudio.core._framing import convolve_same
    rng = np.random.default_rng(m)
    kernel = rng.integers(0, 5, m).astype(float)
    reach = (m - 1) // 2
    for n in (1, 2, 3, 5, 16, 41, 60):
        values = rng.integers(0, 5, n).astype(float)
        by_hand = [sum(values[j] * kernel[i + reach - j]
                       for j in range(n) if 0 <= i + reach - j < m) for i in range(n)]
        out = convolve_same(values, kernel)
        assert out.tolist() == by_hand
        if m <= n:
            assert out.tolist() == np.convolve(values, kernel, mode='same').tolist()


# -- what comes back is the caller's to write into --------------------------------
def test_the_cuts_are_copies(speech):
    """As trim_silence's and split_on_silence's are: silencing a cut must not
    silence the recording it came from."""
    before = speech.copy()
    trimmed, _ = kudio.vad_trim(speech, SR)
    untouched, _ = kudio.vad_trim(np.zeros(SR, dtype=np.float32), SR)
    for piece in [trimmed, untouched] + kudio.vad_split(speech, SR):
        assert not np.shares_memory(piece, speech)
        piece[:] = 0.0
    assert np.array_equal(speech, before)


@pytest.mark.parametrize("kind", [np.int16, np.float32, np.float64])
def test_a_cut_keeps_its_type_and_its_channel_axis(speech, kind):
    y = (speech * 30000).astype(kind) if kind is np.int16 else speech.astype(kind)
    assert kudio.vad_trim(y, SR)[0].dtype == kind
    assert all(piece.dtype == kind for piece in kudio.vad_split(y, SR))
    assert kudio.vad_trim(y[:, None], SR)[0].shape[1:] == (1,)


def test_the_fixture_is_made_at_11025_hz():
    """Its second burst was a sample short of its slice there."""
    from conftest import make_speech
    assert len(make_speech(11025)) == 6 * 11025


# -- the memory ------------------------------------------------------------------

@pytest.mark.parametrize("band", [None, (0, 3000), (100, 4000)], ids=str)
@pytest.mark.parametrize("size, hop", [(16, 1), (16, 7), (240, 80), (661, 221), (1440, 480)])
def test_frames_measured_a_block_at_a_time_measure_the_same(monkeypatch, band, size, hop):
    """To the bit, whatever number of them is left for the last block."""
    from kudio.core import _framing
    module = importlib.import_module("kudio.core.vad")       # kudio.core.vad is the function
    y = np.random.default_rng(0).standard_normal(200 * hop + size)
    y[50 * hop:90 * hop] = 0.0
    y[90 * hop:120 * hop] = 0.03
    keep = None if band is None else module._band_bins(size, 16000, *band)[0]
    if keep is not None and np.count_nonzero(keep) < 2:
        keep[:4] = True
    seen = []

    def measure(part):
        seen.append(len(part))
        return module._measured(part, keep)

    for frames in (_framing.frame_view(y[:n * hop + size], size, hop) for n in range(180, 200)):
        whole = module._measured(frames, keep)
        for at_a_time in (1, 3, 10, 64, 1000):
            seen.clear()
            monkeypatch.setattr(_framing, "BLOCK", at_a_time * size)
            assert np.array_equal(_framing.by_blocks(measure, frames), whole)
            assert sum(seen) == len(frames) and min(seen) >= 3
            assert max(seen) <= max(3, at_a_time) + 2


def test_no_block_is_under_three_frames_where_there_are_as_many(monkeypatch):
    from kudio.core import _framing
    monkeypatch.setattr(_framing, "BLOCK", 1)
    blocks = [_framing.by_blocks(lambda part: np.full(len(part), len(part)),
                                 np.zeros((n, 16))).tolist() for n in range(1, 8)]
    assert blocks == [[1], [2] * 2, [3] * 3, [4] * 4, [5] * 5, [3] * 6, [3] * 3 + [4] * 4]


@pytest.mark.parametrize("call, sr, most", [
    (kudio.vad, 16000, 40), (kudio.vad, 1, 90), (kudio.audio_report, 1, 90)],
    ids=["vad", "vad at 1 Hz", "audio_report at 1 Hz"])
def test_the_frames_are_not_all_spread_out_at_once(call, sr, most):
    """In bytes for each sample of the clip, itself not counted. All of its frames, 480 samples
    every 160, are 24 as float64, and at 1 Hz, 16 at every sample, 128; and it takes them three
    times over. An hour of 48 kHz is 173 million samples."""
    y = 0.1 * np.random.default_rng(0).standard_normal(1000000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call(y[:20000], sr)                         # what it imports is not counted
        tracemalloc.start()
        try:
            call(y, sr)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak < most * len(y), round(peak / len(y))


def _sentence(sr, seed):
    """Words of a gliding voice, every other one with a hiss before it, over some noise."""
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(6):
        t = np.arange(round(rng.uniform(0.08, 0.5) * sr)) / sr
        turns = 2 * np.pi * np.cumsum(np.linspace(*rng.uniform(100, 220, 2), len(t))) / sr
        hiss = np.diff(rng.standard_normal(round(0.08 * sr) + 1))
        parts += [0.05 * hiss * (i % 2), sum(np.sin(k * turns) / k for k in range(1, 9)),
                  np.zeros(round(rng.uniform(0.05, 0.6) * sr))]
    y = 0.1 * np.concatenate(parts)
    return y + rng.uniform(0.001, 0.02) * rng.standard_normal(len(y))


@pytest.mark.parametrize("sr, seed, settings, spans", [
    (8000, 0, dict(), [(0.009999999999999995, 0.5), (0.9099999999999999, 1.34),
        (1.5799999999999998, 1.96), (2.14, 2.4299999999999997), (2.5100000000000002, 3.01),
        (3.24, 3.48)]),
    (16000, 1, dict(), [(0.009999999999999995, 0.44), (0.84, 1.46),
        (1.5899999999999999, 1.9000000000000001), (2.31, 2.65), (2.99, 3.23),
        (3.6700000000000004, 4.2299999999999995)]),
    (44100, 2, dict(), [(0.009999999999999995, 0.33999999999999997), (0.5499999999999999, 1.04),
        (1.24, 1.6300000000000001), (1.8399999999999999, 2.3099999999999996),
        (2.8400000000000003, 3.15), (3.4400000000000004, 4.0200000000000005)]),
    (16000, 3, dict(pad=0, min_silence=0.05), [(0.06, 0.22), (0.78, 1.32), (1.71, 1.92),
        (2.18, 2.46), (2.92, 3.23), (3.47, 3.69)]),
    (16000, 4, dict(threshold_db=3.0, flatness_max=0.6), [(0.009999999999999995, 0.63),
        (1.0899999999999999, 1.5), (1.63, 2.71), (3.22, 3.4699999999999998),
        (3.5500000000000003, 4.16)]),
    (48000, 5, dict(band=(100, 4000), frame=0.02, hop=0.007), [
        (0.012999999999999998, 0.5670000000000001), (1.014, 1.526), (1.833, 2.429),
        (2.8200000000000003, 3.0799999999999996), (3.632, 3.941), (4.388, 4.710999999999999)]),
])
def test_the_spans_are_these_to_the_last_bit(sr, seed, settings, spans):
    assert kudio.vad(_sentence(sr, seed), sr, **settings) == spans
