# -*- coding: utf-8 -*-
"""What goes in, the same way everywhere: the rate, the layout, the integers.

A rate that is not a positive number, channels first and 64-bit integers are
each refused by one function of kudio's, and everything here is a function
that has to go through it. The metrics have the same tests of their own in
test_metric_input.py.
"""
import importlib
import inspect
import os
import pathlib
import pkgutil
import re
import tempfile
import warnings

import numpy as np
import pytest
import soundfile as sf

import kudio
from kudio import cli
from kudio.core.stream import wave_encode

SR = 16000


def _take(seconds=1.2, level=0.4):
    """Hiss, a tone, hiss."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    y = 0.001 * np.random.default_rng(0).standard_normal(n)
    y[n // 4:3 * n // 4] += level * np.sin(2 * np.pi * 220 * t[n // 4:3 * n // 4])
    return y.astype(np.float32)


Y = _take()
OTHER = _take(level=0.2)
LONG = np.tile(Y, 3)
IR = kudio.rir(SR, rt60=0.3, drr_db=3.0, seed=0)
NOISE = (0.05 * np.random.default_rng(1).standard_normal(4000)).astype(np.float32)
SPEC = kudio.waveform_to_spectrogram(Y)


def _turned_down(y):
    """*y* again and again for 41 s, and for 41 more at a quarter of the level."""
    times, along = 41 * SR // max(y.shape), int(np.argmax(y.shape))
    middle = 2.0 ** (8 * y.itemsize - 1) if y.dtype.kind == 'u' else 0.0
    quieter = ((y - middle) / 4 + middle).astype(y.dtype)
    return np.concatenate([y] * times + [quieter] * times, axis=along)


def _manager(**kwargs):
    manager = kudio.AudioDataManager()
    manager.add_new_file("take", wave=[Y], **kwargs)
    return manager.get_sample("take")


def _added(sr):
    manager = kudio.AudioDataManager()
    manager.add_name("take")
    manager.add_sr("take", sr)
    return manager.get_sample("take")


def _set(sr):
    manager = kudio.AudioDataManager()
    manager.set_params(sr, 1)
    return manager.rate_


def _written(y, **kwargs):
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "a.wav"
        kudio.save_wave(path, y, SR, **kwargs)
        return sf.read(str(path), dtype='int16')[0]


def _info(y, **kwargs):
    info = kudio.audio_info(y, sr=SR, **kwargs)
    return [x for x in (info.frames, info.channels, info.duration, info.peak) if x is not None]


def _three(y):
    return np.concatenate([y, y, y], axis=-1 if y.shape[0] <= 2 else 0)


#: every function that takes a rate, as one of the rate alone
RATED = {
    'vad': lambda r: kudio.vad(Y, r),
    'vad_split': lambda r: kudio.vad_split(Y, r),
    'vad_trim': lambda r: kudio.vad_trim(Y, r),
    'vad_frames': lambda r: kudio.vad_frames(Y, r),
    'speech_ratio': lambda r: kudio.speech_ratio(Y, r),
    'rir': lambda r: kudio.rir(r, rt60=0.3, seed=0),
    'rt60': lambda r: kudio.rt60(IR, r).summary(),
    'loudness': lambda r: kudio.loudness(Y, r),
    'loudness_over_time': lambda r: kudio.loudness_over_time(Y, r, window=0.4).lufs,
    'loudness_range': lambda r: kudio.loudness_range(LONG, r),
    'true_peak': lambda r: kudio.true_peak(Y, r),
    'normalize_lufs': lambda r: kudio.normalize_lufs(Y, r, -30.0),
    'match_loudness': lambda r: kudio.match_loudness(Y, OTHER, r),
    'match_loudness(reference_sr)':
        lambda r: kudio.match_loudness(Y, OTHER, SR, reference_sr=r),
    'audio_report': lambda r: vars(kudio.audio_report(Y, r)),
    'tonal_lines': lambda r: [line.hz for line in kudio.tonal_lines(Y, r).lines],
    'f0': lambda r: kudio.f0(Y, r).f0,
    'find_delay': lambda r: vars(kudio.find_delay(Y, Y[100:], r, max_seconds=0.1)),
    'align': lambda r: kudio.align(Y, Y[100:], r),
    'fade_in': lambda r: kudio.fade_in(Y, r),
    'fade_out': lambda r: kudio.fade_out(Y, r),
    'fade': lambda r: kudio.fade(Y, r),
    'crossfade': lambda r: kudio.crossfade(Y, OTHER, r),
    'crossfade(0)': lambda r: kudio.crossfade(Y, OTHER, r, 0.0),
    'splice': lambda r: kudio.splice([Y, OTHER], r),
    'highpass': lambda r: kudio.highpass(Y, r),
    'lowpass': lambda r: kudio.lowpass(Y, r, cutoff=3000),
    'lowpass(default)': lambda r: kudio.lowpass(Y, r),
    'bandpass': lambda r: kudio.bandpass(Y, r),
    'bandstop': lambda r: kudio.bandstop(Y, r),
    'band_filter': lambda r: kudio.band_filter(Y, r, 500.0, 'lowpass'),
    'pitch_shift': lambda r: kudio.pitch_shift(Y, r, 2),
    'reverb': lambda r: kudio.reverb(Y, r),
    'mfcc': lambda r: kudio.mfcc(Y, r),
    'melspectrogram': lambda r: kudio.melspectrogram(Y, sr=r),
    'STFT': lambda r: kudio.STFT(sr=r).frame_times(4),
    'STFT.matches': lambda r: kudio.STFT(sr=SR).matches(r),
    'dropouts': lambda r: kudio.dropouts(Y, r, loss=0.1, seed=0),
    'telephone': lambda r: kudio.telephone(Y, r),
    'apply_channel': lambda r: kudio.apply_channel(Y, r, 'voip', seed=0),
    'apply_channel(None)': lambda r: kudio.apply_channel(Y, r, None),
    'SpectrogramStream': lambda r: kudio.SpectrogramStream(r, seconds=0.5).push(Y),
    'StreamEnhancer': lambda r: kudio.StreamEnhancer(r).process(Y),
    'spectral_enhance': lambda r: kudio.spectral_enhance(Y, r),
    'compare_enhancers': lambda r: kudio.compare_enhancers(Y, r, ['wiener'])[0].audio,
    'trad_enhance': lambda r: kudio.trad_enhance(Y, r),
    'AudioDataManager.set_params': _set,
    'AudioDataManager.add_new_file': lambda r: _manager(sr=r),
    'AudioDataManager.add_sr': _added,
}
#: where None is "not given" rather than a rate
OPTIONAL = {'match_loudness(reference_sr)', 'AudioDataManager.add_new_file', 'melspectrogram'}

NO_RATE = ['16000', b'16000', None, [SR], np.array([SR]), 16000 + 0j, float('nan'),
           np.float32('nan'), float('inf'), float('-inf'), 0, 0.0, -1, -16000.0, False, True,
           np.True_, 10 ** 400]


@pytest.mark.parametrize("name", RATED)
def test_what_is_not_a_rate_is_refused(name):
    """True is 1 to Python, and a rate of 1 Hz makes two seconds of audio two
    samples: rt60 reads 6424 s off a room of 0.4."""
    for value in NO_RATE:
        if value is None and name in OPTIONAL:
            continue
        with pytest.raises(ValueError) as refused:
            RATED[name](value)
        said = str(refused.value)
        assert "positive sample rate" in said and said.endswith(f"got {value!r}"), (value, said)
        assert re.match(r"[A-Za-z_0-9.]+\(\): ", said), said


def _flat(value):
    if isinstance(value, dict):
        return [x for v in value.values() for x in _flat(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _flat(v)]
    if isinstance(value, np.ndarray):
        return value.astype(np.float64).ravel().tolist()
    return [value]


def _as_text(value):
    """What str() writes of every number _flat gives, in a form compared at once: the
    samples of an array as their float64 bits, every NaN the same one, the rest as str()
    writes them. Two that are the same here write the same there, and writing out 19 200
    samples seven times was most of what the test took."""
    if isinstance(value, dict):
        return tuple(_as_text(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return tuple(_as_text(v) for v in value)
    if isinstance(value, np.ndarray):
        x = value.astype(np.float64).ravel()
        x[np.isnan(x)] = np.nan
        return ('samples', x.tobytes())
    return str(value)


@pytest.mark.parametrize("name", RATED)
def test_one_rate_of_any_type_is_the_same_answer(name):
    """Headers, configs and numpy hand it out as all of these."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = RATED[name](SR)
        expected, text = _flat(out), _as_text(out)
        for value in (16000.0, np.int32(SR), np.uint16(SR), np.float32(SR), np.float64(SR),
                      np.array(SR)):
            got = RATED[name](value)
            if _as_text(got) == text:
                continue
            np.testing.assert_array_equal(np.array(_flat(got), dtype=object).astype(str),
                                          np.array(expected, dtype=object).astype(str), repr(value))


@pytest.mark.parametrize("name", ['vad', 'f0', 'loudness', 'true_peak', 'audio_report',
                                  'tonal_lines', 'rir', 'rt60', 'find_delay', 'dropouts',
                                  'telephone', 'highpass', 'SpectrogramStream',
                                  'StreamEnhancer', 'spectral_enhance'])
def test_a_rate_is_refused_with_the_error_its_module_raises(name):
    with pytest.raises(kudio.FeatureError):
        RATED[name](-1)


def test_a_rate_need_not_be_whole():
    assert kudio.STFT(sr=22254.5).sr == 22254.5
    assert not kudio.STFT(sr=16000).matches(16000.9)
    assert len(kudio.fade_in(Y, 22254.5)) == len(Y)


def test_one_place_checks_rates():
    """io.py has its own, for a file's rate, which has to be whole."""
    root = pathlib.Path(kudio.__file__).parent
    own = [f"{path.name}:{n}" for path in sorted(root.rglob("*.py")) if path.name != "io.py"
           for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
           if re.search(r"\bsr\b *<= *0|sr\) *<= *0", line)]
    assert own == []


# -- the layout -----------------------------------------------------------------------
#: functions of one channel, as one of the audio alone
MONO = {
    'vad': lambda y: kudio.vad(y, SR),
    'vad_frames': lambda y: kudio.vad_frames(y, SR),
    'speech_ratio': lambda y: kudio.speech_ratio(y, SR),
    'f0': lambda y: kudio.f0(y, SR).f0,
    'tonal_lines': lambda y: [line.hz for line in kudio.tonal_lines(y, SR).lines],
    'audio_report': lambda y: vars(kudio.audio_report(y, SR)),
    'apply_rir': lambda y: kudio.apply_rir(y, IR),
    'apply_rir(ir)': lambda y: kudio.apply_rir(Y, _room_of(y)),
    'schroeder_curve': kudio.schroeder_curve,
    'rt60': lambda y: kudio.rt60(y, SR).summary(),
    'find_delay(ref)': lambda y: vars(kudio.find_delay(y, Y[100:], SR)),
    'find_delay(deg)': lambda y: vars(kudio.find_delay(Y, y, SR)),
    'align(ref)': lambda y: kudio.align(y, Y[100:], SR),
    'align(deg)': lambda y: kudio.align(Y, y, SR),
    'find_gaps': lambda y: kudio.find_gaps(y, SR).step,
    'find_flat_tops': lambda y: kudio.find_flat_tops(y, SR).times,
    'background_noise': lambda y: kudio.background_noise(y, SR).floor_dbfs,
    'find_changes': lambda y: round(kudio.find_changes(_turned_down(y), SR).found[0].time),
    'seam_ratio(previous)': lambda y: kudio.seam_ratio(y, Y),
    'seam_ratio(following)': lambda y: kudio.seam_ratio(Y, y),
    'same_channels(first)': lambda y: kudio.same_channels(y, OTHER).residual_db,
    'same_channels(second)': lambda y: kudio.same_channels(OTHER, y).residual_db,
    'mu_law': kudio.mu_law,
    'a_law': kudio.a_law,
    'bit_depth': kudio.bit_depth,
    'dropouts': lambda y: kudio.dropouts(y, SR, seed=0),
    'telephone': lambda y: kudio.telephone(y, SR),
    'apply_channel': lambda y: kudio.apply_channel(y, SR, 'voip', seed=0),
    'waveform_to_spectrogram': kudio.waveform_to_spectrogram,
    'spectrogram_to_waveform': lambda y: kudio.spectrogram_to_waveform(y, SPEC),
    'mfcc': lambda y: kudio.mfcc(y, SR),
    'melspectrogram': lambda y: kudio.melspectrogram(y, sr=SR),
    'denoise_wav2spec': lambda y: kudio.denoise_wav2spec(y)[0],
    'STFT.analyse': lambda y: np.abs(kudio.STFT().analyse(y)),
    'STFT.forward': lambda y: kudio.STFT().forward(y),
    'STFT.inverse': lambda y: kudio.STFT().inverse(y, SPEC),
    'SpectrogramStream': lambda y: kudio.SpectrogramStream(SR).push(y),
    'StreamEnhancer': lambda y: kudio.StreamEnhancer(SR).process(y),
    'spectral_enhance': lambda y: kudio.spectral_enhance(y, SR),
    'compare_enhancers': lambda y: kudio.compare_enhancers(y, SR, ['wiener'])[0].audio,
    'trad_enhance': lambda y: kudio.trad_enhance(y, SR),
    'wavelet_low_pass_filter': kudio.wavelet_low_pass_filter,
    'add_noise_snr': lambda y: kudio.add_noise_snr(y, NOISE, 10, seed=0),
    'add_noise_snr(noise)': lambda y: kudio.add_noise_snr(Y, y, 10, seed=0),
}
#: functions that keep the channels
MULTI = {
    'vad_split': lambda y: kudio.vad_split(y, SR),
    'vad_trim': lambda y: kudio.vad_trim(y, SR),
    'loudness': lambda y: kudio.loudness(y, SR),
    'loudness_over_time': lambda y: kudio.loudness_over_time(y, SR, window=0.4).lufs,
    'loudness_range': lambda y: kudio.loudness_range(_three(y), SR),
    'true_peak': lambda y: kudio.true_peak(y, SR),
    'normalize_lufs': lambda y: kudio.normalize_lufs(y, SR, -30.0),
    'match_loudness': lambda y: kudio.match_loudness(y, OTHER, SR),
    'match_loudness(reference)': lambda y: kudio.match_loudness(OTHER, y, SR),
    'fade_in': lambda y: kudio.fade_in(y, SR),
    'fade_out': lambda y: kudio.fade_out(y, SR),
    'fade': lambda y: kudio.fade(y, SR),
    'crossfade': lambda y: kudio.crossfade(y, y, SR),
    'crossfade(second)': lambda y: kudio.crossfade(Y, y, SR),
    'splice': lambda y: kudio.splice([y, y], SR),
    'splice(second)': lambda y: kudio.splice([Y, y], SR),
    'reverse': kudio.reverse,
    'remove_dc': kudio.remove_dc,
    'highpass': lambda y: kudio.highpass(y, SR),
    'lowpass': lambda y: kudio.lowpass(y, SR, cutoff=2000),
    'lowpass(default)': lambda y: kudio.lowpass(y, SR),
    'bandpass': lambda y: kudio.bandpass(y, SR),
    'bandstop': lambda y: kudio.bandstop(y, SR),
    'band_filter': lambda y: kudio.band_filter(y, SR, 500.0, 'lowpass'),
    'time_stretch': lambda y: kudio.time_stretch(y, 1.25),
    'pitch_shift': lambda y: kudio.pitch_shift(y, SR, 2),
    'gain': lambda y: kudio.gain(y, 3.0),
    'random_gain': lambda y: kudio.random_gain(y, seed=0),
    'normalize': kudio.normalize,
    'normalize_db': kudio.normalize_db,
    'reverb': lambda y: kudio.reverb(y, SR),
    'trim_silence': kudio.trim_silence,
    'split_on_silence': kudio.split_on_silence,
    'Alignment.apply': lambda y: kudio.find_delay(Y, Y[100:], SR).apply(y, y),
    'wave_slicing': kudio.wave_slicing,
    'resample': lambda y: kudio.resample(y, SR, 8000),
    'resample(same)': lambda y: kudio.resample(y, SR, SR),
    'save_wave': _written,
    'save_wave(d_sample)': lambda y: _written(y, d_sample=8000),
    'audio_info': _info,
    'audio_info(peak=False)': lambda y: _info(y, peak=False),
}
EVERY = {**MONO, **MULTI}

#: the modules whose functions have their tests in test_metric_input.py and
#: files of their own
METRICS = {'evaluator', 'quality', 'intelligibility', 'siib', 'srmr', 'wada', 'dnsmos',
           'melcepstrum', 'separation', 'stats'}
#: what takes an array that is not audio, or that is audio of another layout
ELSEWHERE = {
    # spectra and feature matrices
    'DecisionDirected.update', 'NoiseTracker.update', 'STFT.synthesise', 'Standardizer.fit',
    'Standardizer.fit_transform', 'Standardizer.inverse', 'Standardizer.transform',
    'denoise_spec2wav', 'estimate_noise_psd', 'features2matrix', 'frame_windows',
    'save_spectrogram_as_wave', 'spec_augment', 'stack_context',
    # interleaved channels, blocks handed on, the caller's own function
    'AudioBuffer.add', 'AudioDataManager.add_new_file', 'AudioDataManager.add_wave',
    'CustomEnhancer.__call__', 'wave_encode', 'wave_separate',
    # a list of clips, or of files
    'find_repeats',
    # returns what is wrong
    'play_audio',
}


def _takes_an_array():
    """Every public function and method with a parameter annotated as an array,
    and the module it is in."""
    for info in pkgutil.walk_packages(kudio.__path__, 'kudio.'):
        if any(part.startswith('_') for part in info.name.split('.')):
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError:                          # the plots need matplotlib
            continue
        for name in getattr(module, '__all__', []):
            found = getattr(module, name)
            if inspect.isclass(found):
                members = [(f"{found.__name__}.{k}", getattr(v, '__func__', v))
                           for k, v in vars(found).items() if k == '__call__' or k[0] != '_']
            else:
                members = [(name, found)]
            for called, function in members:
                # a wrapper is left out
                if inspect.isfunction(function) and not hasattr(function, '__wrapped__') and any(
                        'ndarray' in str(p.annotation)
                        for p in inspect.signature(function).parameters.values()):
                    yield called, function.__module__.split('.')[-1]


def test_every_function_that_takes_an_array_is_here():
    listed = {name.split('(')[0] for name in EVERY} | {
        'SpectrogramStream.push', 'StreamEnhancer.process'}
    found = set(_takes_an_array())
    assert len(found) > 100
    assert sorted(name for name, module in found
                  if module not in METRICS and name not in listed | ELSEWHERE) == []


@pytest.mark.parametrize("name", EVERY)
def test_channels_first_is_refused(name):
    """librosa's layout. A filter run along its first axis filters across the
    channels, and remove_dc takes half the difference of the two."""
    stereo = np.stack([Y, OTHER])
    with pytest.raises(ValueError, match=r"^[A-Za-z_0-9.]+\(\): an array of shape \(2, \d+\) is "
                                         r"channels first, and kudio takes \(frames, channels\); "
                                         r"transpose it"):
        EVERY[name](stereo)


@pytest.mark.parametrize("name", EVERY)
def test_a_row_is_one_channel(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _assert_close(_flat(EVERY[name](Y[None])), _flat(EVERY[name](Y)), nan_ok=True,
                      abs=0, rel=0)


@pytest.mark.parametrize("name", MONO)
def test_a_column_is_one_channel(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _assert_close(_flat(MONO[name](Y[:, None])), _flat(MONO[name](Y)), nan_ok=True,
                      abs=0, rel=0)


def test_what_is_taken_for_channels_first():
    from kudio._samples import channels_last
    for shape in ((2, 3), (2, 16000), (8, 9), (100, 101)):
        with pytest.raises(ValueError, match="channels first"):
            channels_last(np.zeros(shape), 'f')
    for shape in ((2, 2), (3, 2), (16000, 2), (16, 16), (0, 2), (0,), (5,), (5, 1)):
        assert channels_last(np.zeros(shape), 'f').shape == shape
    # a number, three axes and no channel are no clip
    for shape in ((), (2, 3, 4), (5, 0)):
        with pytest.raises(ValueError, match=r"f\(\): takes \(frames,\) or \(frames, channels\)"):
            channels_last(np.zeros(shape), 'f')
    for shape in ((1, 1), (1, 2), (1, 16000), (1, 0)):
        assert channels_last(np.zeros(shape), 'f').shape == (shape[1],)


def test_the_bytes_of_an_array_are_interleaved():
    """Flattened channels first, an array is one channel after the other."""
    stereo = np.arange(8, dtype=np.int16).reshape(4, 2)
    assert np.frombuffer(wave_encode(stereo), dtype=np.int16).tolist() == list(range(8))
    for one in (np.arange(8), np.arange(8)[None], np.arange(8)[:, None]):
        assert wave_encode(one) == np.arange(8, dtype=np.int16).tobytes()
    with pytest.raises(ValueError, match=r"^wave_encode\(\): an array of shape \(2, 4\) is "
                                         r"channels first"):
        wave_encode(stereo.T)


def test_a_row_is_split_as_the_waveform_it_holds():
    """Every second row of it is none."""
    wave = np.arange(8, dtype=np.int16)
    left, right = kudio.wave_separate(wave[None], 2)
    assert (left.tolist(), right.tolist()) == ([0, 2, 4, 6], [1, 3, 5, 7])
    assert np.shares_memory(left, wave)
    with pytest.raises(kudio.FeatureError, match="wave_separate.*channels first"):
        kudio.wave_separate(np.zeros((2, 100)), 2)
    manager = kudio.AudioDataManager()
    with pytest.raises(ValueError, match="channels first"):
        manager.add_new_file("take", wave=[np.zeros((2, 100))], sr=SR, ch=1)
    assert len(manager) == 0


# -- a file's own channels ---------------------------------------------------------------
TINY = [(1, 2), (1, 6), (2, 3), (2, 6), (3, 4)]


def _tiny(folder, shape):
    """A file of fewer frames than channels."""
    x = np.round(np.random.default_rng(0).uniform(-0.5, 0.5, shape) * 32768) / 32768
    folder.mkdir()
    sf.write(str(folder / "a.wav"), x, SR, subtype='PCM_16')
    return x.astype(np.float32)


@pytest.mark.parametrize("shape", TINY, ids=repr)
def test_a_file_with_fewer_frames_than_channels_keeps_them(tmp_path, shape):
    """A file says how many channels it has, so nothing about it is guessed."""
    x = _tiny(tmp_path / "in", shape)
    y, _ = kudio.file_load(tmp_path / "in" / "a.wav", mono=False)
    assert np.array_equal(y, x)
    assert kudio.file_load(tmp_path / "in" / "a.wav", sr=8000, mono=False)[0].shape == (
        (shape[0] + 1) // 2, shape[1])
    info = kudio.audio_info(tmp_path / "in" / "a.wav")
    assert (info.frames, info.channels) == shape
    for n, (settings, expected) in enumerate([
            ({}, x), ({'trim_db': 200.0}, x), ({'peak': 0.9}, x / np.abs(x).max() * 0.9)]):
        out = tmp_path / str(n)
        result = kudio.convert_folder(tmp_path / "in", out, mono=False, **settings)
        assert result.failed == []
        assert sf.read(str(out / "a.wav"))[0] == pytest.approx(expected, abs=1 / 32768)
    result = kudio.convert_folder(tmp_path / "in", tmp_path / "lufs", mono=False, lufs=-23.0)
    said = result.failed[0][1]
    assert "normalize_lufs(): " in said and "channels first" not in said


@pytest.mark.parametrize("shape", TINY, ids=repr)
def test_the_command_line_keeps_them_too(tmp_path, capsys, shape):
    x = _tiny(tmp_path / "in", shape)
    path, out = str(tmp_path / "in" / "a.wav"), tmp_path / "out.wav"
    assert cli.main(["normalize", path, str(out), "--peak", "0.9"]) == 0
    assert sf.read(str(out))[0] == pytest.approx(x / np.abs(x).max() * 0.9, abs=1 / 32768)
    assert cli.main(["loudness", path]) == 2
    assert "channels first" not in capsys.readouterr().err
    with pytest.raises(ValueError, match="channels first"):      # until it is over
        kudio.normalize(np.zeros((2, 3)))


def test_a_callback_of_convert_folder_is_held_to_the_layout(tmp_path):
    _tiny(tmp_path / "in", (2, 3))
    refused = []

    def progress(done, total, path):
        with pytest.raises(ValueError, match="channels first"):
            kudio.reverse(np.zeros((2, 100)))
        refused.append(path)
    kudio.convert_folder(tmp_path / "in", tmp_path / "out", mono=False, progress=progress)
    assert len(refused) == 1


# -- integers -----------------------------------------------------------------------
@pytest.mark.parametrize("name", [n for n in EVERY if n not in (
    'reverse', 'Alignment.apply', 'wave_slicing')])          # they only move samples about
def test_64_bit_integers_are_refused(name):
    """astype(int) and a list of ints give them, and 16-bit samples read on
    their scale are 288 dB down: vad would find no speech in them, loudness
    would measure -inf, and mu_law would return zeros."""
    for kind in (np.int64, np.uint64):
        with pytest.raises(ValueError, match=r"^[A-Za-z_0-9.]+\(\): the samples are u?int64, and "
                                             r"no audio file holds 64-bit integers"):
            EVERY[name](np.abs(np.round(Y * 32767)).astype(kind))


def test_a_list_of_ints_is_what_numpy_makes_of_it():
    samples = np.round(Y * 32767).astype(int).tolist()
    if np.asarray(samples).dtype != np.int64:
        pytest.skip("numpy makes 32-bit integers of it here")
    with pytest.raises(ValueError, match="int64"):
        kudio.loudness(samples, SR)
    with pytest.raises(ValueError, match="int64"):
        kudio.gain(samples, 3.0)


def test_every_other_integer_is_read_on_its_own_scale():
    from kudio._samples import as_float
    for kind in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32):
        limits = np.iinfo(kind)
        ends = as_float(np.array([limits.min, limits.max], dtype=kind))
        assert ends[0] == -1.0 and 0.99 < ends[1] < 1.0


def _room_of(y):
    """800 samples of *y* from inside the tone, as an impulse response. The
    hiss in front of it is all 128 as 8-bit samples, a room of zeros, which
    apply_rir refuses; channels first is passed on whole, to be refused."""
    if y.ndim == 2 and y.shape[0] == 1:
        return y[:, 4800:5600]
    return y[4800:5600] if len(y) > 2 else y


def _u8(y):
    return np.clip(np.round(y * 128 + 128), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("name", EVERY)
def test_unsigned_audio_is_read_around_its_midpoint(name):
    """128 is silence in an 8-bit file. Faded as a number it goes to 0, which
    is full scale the other way."""
    as_int = _u8(Y)
    as_float = (as_int.astype(np.float64) - 128.0) / 128.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _same_audio(EVERY[name](as_int), EVERY[name](as_float))


@pytest.mark.parametrize("kind", [np.uint8, np.uint16, np.uint32])
def test_unsigned_silence_is_resampled_to_silence(kind):
    """Taken as a number, a silence of 128 swings a quarter of full scale at
    both ends, where the filter runs past the clip."""
    middle = (int(np.iinfo(kind).max) + 1) // 2
    out = kudio.resample(np.full(1600, middle, dtype=kind), SR, 22050)
    assert out.dtype == kind and len(out) == 2205 and (out == middle).all()


@pytest.mark.parametrize("kind", [np.int8, np.int16, np.int32, np.uint8, np.uint16, np.uint32])
def test_full_scale_is_held_to_the_type_when_it_is_resampled(kind):
    """The largest int32 is not a float32, and held to it as one, a square wave
    changes the sign of every peak."""
    limits = np.iinfo(kind)
    middle = (int(limits.max) + 1) // 2 if limits.min == 0 else 0
    full = middle or int(limits.max) + 1
    square = np.sin(2 * np.pi * 50 * np.arange(SR) / SR + 0.1) > 0
    out = kudio.resample(np.where(square, limits.max, limits.min).astype(kind), SR, 22050)
    plain = kudio.resample(np.where(square, 1.0, -1.0).astype(np.float32), SR, 22050)
    assert out.dtype == kind
    _assert_close((out.astype(np.float64) - middle) / full, np.clip(plain, -1.0, 1.0),
                  abs=3 * 2.0 ** -7 if limits.bits == 8 else 1e-3)


def _floats(value):
    """*value* as float64, if it is an array of floats or a list of nothing but floats."""
    if isinstance(value, np.ndarray):
        return value.astype(np.float64) if value.dtype.kind == 'f' else None
    if isinstance(value, list) and all(type(x) is float for x in value):
        return np.array(value, dtype=np.float64)
    return None


def _assert_close(got, expected, rel=None, abs=None, nan_ok=False):
    """``assert got == pytest.approx(expected, rel=rel, abs=abs, nan_ok=nan_ok)``. approx
    goes one number at a time in Python, 0.09 s for the 38 400 samples of a seam, so numpy
    looks first, with approx's tolerance: where every number is within it, approx would say
    so too. Whatever else is left to approx, and so is the message."""
    a, e = _floats(got), _floats(expected)
    if a is not None and e is not None and type(got) is type(expected) and a.shape == e.shape:
        with np.errstate(invalid='ignore', over='ignore'):
            if rel is None and abs is not None:
                tolerance = abs
            else:
                tolerance = np.maximum((1e-6 if rel is None else rel) * np.abs(e),
                                       1e-12 if abs is None else abs)
            near = (a == e) | (np.isfinite(e) & (np.abs(e - a) <= tolerance))
        if nan_ok:
            near |= np.isnan(a) & np.isnan(e)
        if near.all():
            return
    assert got == pytest.approx(expected, rel=rel, abs=abs, nan_ok=nan_ok)


def _same_audio(got, expected):
    if isinstance(got, (list, tuple)):
        assert len(got) == len(expected)
        for a, b in zip(got, expected):
            _same_audio(a, b)
    elif isinstance(got, np.ndarray) and got.dtype == np.uint8:
        # rounded to a step of 1/128 and held to the type's range
        _assert_close((got.astype(np.float64) - 128.0) / 128.0,
                      np.clip(expected, -1.0, 127 / 128), abs=2 / 128)
    else:
        _assert_close(_flat(got), _flat(expected), rel=1e-4, abs=2e-5, nan_ok=True)


SEAM_TYPES = {
    'int16': lambda y: np.round(y * 32767).astype(np.int16),
    'int32': lambda y: np.round(y * 2147483000).astype(np.int32),
    'uint8': _u8,
    'float32': lambda y: y.astype(np.float32),
    'float64': lambda y: y.astype(np.float64),
}


@pytest.mark.parametrize("duration", [0.005, 0.0])
@pytest.mark.parametrize("first", SEAM_TYPES)
@pytest.mark.parametrize("second", SEAM_TYPES)
def test_a_seam_joins_two_types_at_the_level_each_was_recorded_at(first, second, duration):
    """A recorder gives int16 and a file float: end to end as numbers, the
    second half of that is either silence or 32767 times too loud."""
    a, b = SEAM_TYPES[first](Y), SEAM_TYPES[second](OTHER)
    plain = kudio.crossfade(Y.astype(np.float64), OTHER.astype(np.float64), SR, duration)
    for joined in (kudio.crossfade(a, b, SR, duration),
                   kudio.splice([a, b], SR, duration, shape='equal_power')):
        assert joined.dtype == a.dtype
        scale = {'int16': 32768.0, 'int32': 2.0 ** 31, 'uint8': 128.0}.get(first, 1.0)
        heard = (joined.astype(np.float64) - (128 if first == 'uint8' else 0)) / scale
        _assert_close(heard, plain, abs=2 / 128)


def _refusal_of(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            call()
        except (ValueError, TypeError, TimeoutError, kudio.KudioError) as e:
            return str(e)
    raise AssertionError("it was taken")


def _two_rates(folder):
    sf.write(str(folder / "a.wav"), Y, SR)
    sf.write(str(folder / "b.wav"), Y, 22050)
    return folder


STEREO = np.stack([Y, Y], axis=1)
#: each refusal and the function its message names, the one that was called
NAMED_BY_THE_CALL = {
    'normalize': lambda d: kudio.normalize(Y, 0.0),
    'normalize_db': lambda d: kudio.normalize_db(Y, 6.0),
    'normalize_db of a clip with NaN in it': (
        'normalize_db', lambda d: kudio.normalize_db(np.r_[Y, np.nan], -1.0)),
    'split_pairs': lambda d: kudio.split_pairs(
        [kudio.Pair(noisy=f"n{i}.wav", clean=f"c{i}.wav") for i in range(4)], 1.5),
    'load_waves': lambda d: kudio.load_waves(_two_rates(d), std_len=True),
    'load_waves of an empty folder': ('load_waves', lambda d: kudio.load_waves(d, std_len=True)),
    'Synthesizer.syn': lambda d: kudio.Synthesizer(
        _two_rates(d), d, out_path=d / "o", snr_ratio=(5,)).syn(mode="bogus"),
    'STFT.forward': lambda d: kudio.STFT().forward(STEREO),
    'STFT.inverse': lambda d: kudio.STFT().inverse(Y, np.zeros((3, 257))),
    'speech_ratio': lambda d: kudio.speech_ratio(STEREO, SR),
    'vad_trim': lambda d: kudio.vad_trim(STEREO, SR),
    'vad_split': lambda d: kudio.vad_split(Y, SR, hop=-1.0),
    'vad_frames': lambda d: kudio.vad_frames(Y, SR, threshold=3.0),
    'fade': lambda d: kudio.fade(Y[:1], SR),
    'fade of an unknown shape': ('fade', lambda d: kudio.fade(Y, SR, 0.0, 0.0, shape='sine')),
    'fade_in': lambda d: kudio.fade_in(Y[:1], SR),
    # what a function that does the work for another one refuses, in the name
    # of the one that was called
    'spectral_enhance window': ('spectral_enhance',
                                lambda d: kudio.spectral_enhance(Y, SR, window='bogus')),
    'spectral_enhance hop': ('spectral_enhance',
                             lambda d: kudio.spectral_enhance(Y, SR, hop_length=-3)),
    'align rate': ('align', lambda d: kudio.align(Y, Y, 0)),
    'align empty': ('align', lambda d: kudio.align(Y, Y[:0], SR)),
    'telephone NaN': ('telephone', lambda d: kudio.telephone(np.r_[Y, np.nan], SR)),
    'apply_channel NaN': ('apply_channel',
                          lambda d: kudio.apply_channel(np.r_[Y, np.nan], SR, 'telephone')),
    'band_filter NaN': ('band_filter', lambda d: kudio.band_filter(np.r_[Y, np.nan], SR, 300)),
    'band_filter rate': ('band_filter', lambda d: kudio.band_filter(Y, 0, 300)),
    'normalize_lufs short': ('normalize_lufs', lambda d: kudio.normalize_lufs(Y[:3200], SR)),
    'match_loudness short': ('match_loudness',
                             lambda d: kudio.match_loudness(Y[:3200], Y, SR)),
    'dnsmos without the model': ('dnsmos', lambda d: kudio.dnsmos(Y, SR, model_dir=d)),
    # and what had no name at all
    'resample rate': ('resample', lambda d: kudio.resample(Y, 0, 16000)),
    'save_wave rate': ('save_wave', lambda d: kudio.save_wave(d / 'a.wav', Y, 0)),
    'audio_info rate': ('audio_info', lambda d: kudio.audio_info(Y, sr=0)),
    'highpass cutoff': ('highpass', lambda d: kudio.highpass(Y, SR, cutoff=8000)),
    'highpass short': ('highpass', lambda d: kudio.highpass(Y[:1], SR)),
    'spectral_enhance short': ('spectral_enhance', lambda d: kudio.spectral_enhance(Y[:10], SR)),
    'spectral_enhance method': ('spectral_enhance',
                                lambda d: kudio.spectral_enhance(Y, SR, 'bogus')),
    'spectral_enhance noise': ('spectral_enhance',
                               lambda d: kudio.spectral_enhance(Y, SR, noise='bogus')),
    'spectral_enhance keyword': ('spectral_enhance',
                                 lambda d: kudio.spectral_enhance(Y, SR, bogus=1)),
    'f0 range': ('f0', lambda d: kudio.f0(Y, SR, fmin=400, fmax=100)),
    'add_noise_snr no noise': ('add_noise_snr', lambda d: kudio.add_noise_snr(Y, Y[:0], 10)),
    'add_noise_snr flat noise': ('add_noise_snr',
                                 lambda d: kudio.add_noise_snr(Y, np.zeros(100), 10)),
    'channel_spec': ('channel_spec', lambda d: kudio.channel_spec('bogus')),
    'estimate_noise_psd': ('estimate_noise_psd',
                           lambda d: kudio.estimate_noise_psd(np.ones((10, 5)), 'bogus')),
    'stack_context': ('stack_context', lambda d: kudio.stack_context(np.ones(10), 2)),
    'Synthesizer snr': ('Synthesizer', lambda d: kudio.Synthesizer(
        _two_rates(d), d, out_path=d / "o", snr_ratio=(5000,))),
    'score stoi': ('score', lambda d: kudio.score(Y, Y, 16000.5, ['stoi'])),
    'score is': ('score', lambda d: kudio.score(Y, OTHER, 44100, ['is'])),
    'score ncm': ('score', lambda d: kudio.score(Y, OTHER, 44100, ['ncm'])),
    'score siib': ('score', lambda d: kudio.score(Y, OTHER, 16000.5, ['siib'])),
    'compare_enhancers length': ('compare_enhancers', lambda d: kudio.compare_enhancers(
        Y, SR, ['wiener'], reference=Y[:4000])),
    'AudioEvaluate pesq_mode': ('AudioEvaluate', lambda d: kudio.AudioEvaluate(
        [d / 'a.wav'], [d / 'a.wav'], pesq_mode='xx')),
    'FetchBuffer': ('FetchBuffer', lambda d: kudio.FetchBuffer('not a buffer')),
    'convert_folder peak and lufs': ('convert_folder', lambda d: kudio.convert_folder(
        _two_rates(d), d / 'o', peak=0.9, lufs=-23)),
    'convert_folder on_error': ('convert_folder', lambda d: kudio.convert_folder(
        _two_rates(d), d / 'o', on_error='ignore')),
    'convert_folder root': ('convert_folder', lambda d: (
        (d / 'elsewhere').mkdir(), (d / 'in').mkdir(), _two_rates(d / 'in'),
        kudio.convert_folder(d / 'in', d / 'o', root=d / 'elsewhere'))),
    'Synthesizer root': ('Synthesizer', lambda d: (
        (d / 'elsewhere').mkdir(), (d / 'in').mkdir(), _two_rates(d / 'in'),
        kudio.Synthesizer(d / 'in', d / 'in', out_path=d / 'o', snr_ratio=(5,),
                          root=d / 'elsewhere'))),
    'rir drr_db': ('rir', lambda d: kudio.rir(SR, 0.5, drr_db=-200, seed=0)),
    'f0 frame': ('f0', lambda d: kudio.f0(Y, SR, frame_length=256, fmin=65)),
    'load_labels row': ('load_labels', lambda d: (
        (d / "l.json").write_text('[1]'), kudio.load_labels(d / "l.json"))),
    'load_labels line': ('load_labels', lambda d: (
        (d / "l.txt").write_text("one\ttwo\tx\n"), kudio.load_labels(d / "l.txt"))),
    'save_labels format': ('save_labels', lambda d: kudio.save_labels(d / "l.json", [],
                                                                  fmt='bogus')),
    # a window there is not, when the object is made
    'SpectrogramStream window': ('SpectrogramStream',
                                 lambda d: kudio.SpectrogramStream(SR, window='bogus')),
    'StreamEnhancer window': ('StreamEnhancer',
                              lambda d: kudio.StreamEnhancer(SR, window='bogus')),
    # those that named none, or a function inside the one called
    'f0 stereo': ('f0', lambda d: kudio.f0(STEREO, SR)),
    'SpectrogramStream.push stereo': ('SpectrogramStream.push',
                                      lambda d: kudio.SpectrogramStream(SR).push(STEREO)),
    'StreamEnhancer specsub': ('StreamEnhancer', lambda d: kudio.StreamEnhancer(SR, 'specsub')),
    'StreamEnhancer.process stereo': ('StreamEnhancer.process',
                                      lambda d: kudio.StreamEnhancer(SR).process(STEREO)),
    'spectral_enhance omlsa q': ('spectral_enhance',
                                 lambda d: kudio.spectral_enhance(Y, SR, 'omlsa', q=2)),
    'compare_enhancers noise and noises': ('compare_enhancers', lambda d: kudio.compare_enhancers(
        Y, SR, ['wiener'], noise='mcra', noises=['mcra'])),
    'compare_enhancers stray': ('compare_enhancers',
                                lambda d: kudio.compare_enhancers(Y, SR, ['wiener'], colour=1)),
    'Synthesizer rt60': ('Synthesizer', lambda d: kudio.Synthesizer(
        _two_rates(d), d, out_path=d / "o", snr_ratio=(5,), rt60=[-1])),
    'Synthesizer channel': ('Synthesizer', lambda d: kudio.Synthesizer(
        _two_rates(d), d, out_path=d / "o", snr_ratio=(5,), channel=5)),
    'Synthesizer an array': ('Synthesizer', lambda d: kudio.Synthesizer(
        np.zeros(3), _two_rates(d), out_path=d / "o")),
    'Synthesizer.syn flat noise': ('Synthesizer.syn', lambda d: (
        (d / "c").mkdir(), (d / "n").mkdir(), sf.write(str(d / "c" / "a.wav"), Y, SR),
        sf.write(str(d / "n" / "z.wav"), np.zeros(SR), SR),
        kudio.Synthesizer(d / "c", d / "n", out_path=d / "o", snr_ratio=(5,)).syn(seed=0))),
    'Synthesizer.syn room': ('Synthesizer.syn', lambda d: kudio.Synthesizer(
        _two_rates(d), _two_rates(d), out_path=d / "o", snr_ratio=(5,), rt60=[0.5],
        drr_db=-200).syn(seed=0)),
    'AudioBuffer.get': ('AudioBuffer.get', lambda d: kudio.AudioBuffer().get(timeout=0.01)),
    'apply_channel NaN through mu_law': ('apply_channel', lambda d: kudio.apply_channel(
        np.r_[Y, np.nan], SR, 'mu_law')),
    'Standardizer.transform unfitted': ('Standardizer.transform',
                                        lambda d: kudio.Standardizer().transform(np.ones((3, 2)))),
    'STFT.from_dict': ('STFT.from_dict', lambda d: kudio.STFT.from_dict({'bogus': 1})),
    'convert_folder an array': ('convert_folder',
                                lambda d: kudio.convert_folder(np.zeros(3), d / "o")),
    'pesq mode': ('pesq', lambda d: kudio.pesq(Y, Y, SR, mode='xx')),
    'composite mode': ('composite', lambda d: kudio.composite(Y, Y, SR, mode='xx')),
    'vad band past half the rate': ('vad', lambda d: kudio.vad(Y, SR, band=(100, 9000))),
}


@pytest.mark.parametrize("case", NAMED_BY_THE_CALL)
def test_a_refusal_names_the_function_that_was_called(case, tmp_path):
    entry = NAMED_BY_THE_CALL[case]
    named, call = entry if isinstance(entry, tuple) else (case, entry)
    said = _refusal_of(lambda: call(tmp_path))
    assert said.startswith(f"{named}(): "), said


@pytest.mark.parametrize("metric, sr", [("is", 44100), ("cep", 44100), ("ncm", 44100),
                                        ("stoi", 16000.5), ("siib", 16000.5)])
def test_score_says_which_metric_it_cannot_run(metric, sr):
    """score(..., ['is']) said itakura_saito():, and stoi() is no function
    there is to call."""
    said = _refusal_of(lambda: kudio.score(Y, OTHER, sr, [metric]))
    assert said.startswith(f"score(): {metric} cannot score this pair: "), said
    assert "()" not in said.split(": ", 1)[1], said


def test_a_fade_longer_than_a_clip_of_one_sample_says_one_sample():
    assert _refusal_of(lambda: kudio.fade(Y[:1], SR)) == (
        "fade(): fade_in_s=0.01 s is longer than the clip, 1 sample(s), 6.25e-05 s")


# -- an integer where a path goes -----------------------------------------------------------
def _path_entries():
    """Every public entry that takes a path, each with the parameter it takes
    it in: (call given the value, the name the refusal goes out in, the
    parameter, what it is said to be)."""
    from kudio.config import KudioConfig
    from kudio.core.dataset import Label, Pair
    from kudio.core.feature import Standardizer
    from kudio.core.io import LoadAudio, check_file, check_path, copy_waves
    from kudio.core.manager import AudioDataManager
    from kudio.core.stream import Recorder

    path, paths = "a path, a str or os.PathLike", "a path, a str or os.PathLike, or a list of them"
    source = "a path, a str or os.PathLike, or an array of samples"
    folder_set = "a folder, a list file, or a dict from id to path"
    y = 0.1 * np.ones(1600)
    spec = np.zeros((5, 257))

    def manager():
        m = AudioDataManager()
        m.add_new_file(name="take", wave=[y])
        return m

    def synth(**given):
        return kudio.Synthesizer(**{**dict(clean="src", noise="src", out_path="mixed"), **given})

    return {
        'file_load': (lambda v: kudio.file_load(v), 'file_load', 'wav_dir', path),
        'load_wave': (lambda v: kudio.load_wave(v), 'load_wave', 'wave', paths),
        'load_waves': (lambda v: kudio.load_waves(v), 'load_waves', 'wave', paths),
        'check_input': (lambda v: kudio.check_input(v), 'check_input', 'input', paths),
        'check_file': (lambda v: check_file(v), 'check_file', 'file_dir', path),
        'check_path': (lambda v: check_path(v), 'check_path', 'path', path),
        'copy_waves path': (lambda v: copy_waves(v, "src"), 'copy_waves', 'path', path),
        'copy_waves wave_': (lambda v: copy_waves("copied", v), 'copy_waves', 'wave_', paths),
        'audio_info': (lambda v: kudio.audio_info(v), 'audio_info', 'source', source),
        'save_wave': (lambda v: kudio.save_wave(v, y, SR), 'save_wave', 'path', path),
        'convert_folder src': (lambda v: kudio.convert_folder(v, "o"), 'convert_folder', 'src',
                               paths),
        'convert_folder dst': (lambda v: kudio.convert_folder("src", v), 'convert_folder', 'dst',
                               path),
        'convert_folder root': (lambda v: kudio.convert_folder("src", "o", root=v),
                                'convert_folder', 'root', path),
        'enhance_folder src': (lambda v: kudio.enhance_folder(v, "o"), 'enhance_folder', 'src',
                               paths),
        'enhance_folder dst': (lambda v: kudio.enhance_folder("src", v), 'enhance_folder', 'dst',
                               path),
        'file_to_spectrogram': (lambda v: kudio.file_to_spectrogram(v), 'file_to_spectrogram',
                                'file', path),
        'logspec_from_files': (lambda v: kudio.logspec_from_files([v], False, 0, False),
                               'logspec_from_files', 'wav_list[0]', path),
        'mfcc_from_files': (lambda v: kudio.mfcc_from_files([v]), 'mfcc_from_files',
                            'wav_list[0]', path),
        'save_spectrogram_as_wave out': (lambda v: kudio.save_spectrogram_as_wave(
            v, "src/a.wav", spec), 'save_spectrogram_as_wave', 'wave_out_dir', path),
        'save_spectrogram_as_wave noisy': (lambda v: kudio.save_spectrogram_as_wave(
            "o.wav", v, spec), 'save_spectrogram_as_wave', 'noisy_file', path),
        'melspectrogram': (lambda v: kudio.melspectrogram(v), 'melspectrogram', 'source', source),
        'Standardizer.save': (lambda v: Standardizer().fit(spec).save(v), 'Standardizer.save',
                              'path', path),
        'Standardizer.load': (lambda v: Standardizer.load(v), 'Standardizer.load', 'path', path),
        'save_manifest': (lambda v: kudio.save_manifest(v, [Pair("a.wav", "b.wav")]),
                          'save_manifest', 'path', path),
        'load_manifest': (lambda v: kudio.load_manifest(v), 'load_manifest', 'path', path),
        'save_labels': (lambda v: kudio.save_labels(v, [Label(0.0, 1.0, "x")]), 'save_labels',
                        'path', path),
        'load_labels': (lambda v: kudio.load_labels(v), 'load_labels', 'path', path),
        'load_rttm': (lambda v: kudio.load_rttm(v), 'load_rttm', 'path', path),
        'KudioConfig.write_config': (lambda v: KudioConfig().write_config(v),
                                     'KudioConfig.write_config', 'file', path),
        'KudioConfig.load_config': (lambda v: KudioConfig.load_config(v),
                                    'KudioConfig.load_config', 'cfg_dir', path),
        'find_dnsmos_model': (lambda v: kudio.find_dnsmos_model(v), 'find_dnsmos_model',
                              'model_dir', path),
        'dnsmos': (lambda v: kudio.dnsmos(y, SR, model_dir=v), 'dnsmos', 'model_dir', path),
        'dnsmos_p808': (lambda v: kudio.dnsmos_p808(y, SR, model_dir=v), 'dnsmos_p808',
                        'model_dir', path),
        'Synthesizer clean': (lambda v: synth(clean=v), 'Synthesizer', 'clean', paths),
        'Synthesizer noise': (lambda v: synth(noise=v), 'Synthesizer', 'noise', paths),
        'Synthesizer out_path': (lambda v: synth(out_path=v), 'Synthesizer', 'out_path', path),
        'Synthesizer root': (lambda v: synth(root=v), 'Synthesizer', 'root', path),
        'Synthesizer.syn_extra_mode': (lambda v: synth().syn_extra_mode(v),
                                       'Synthesizer.syn_extra_mode', 'background_path', paths),
        'score_dataset deg': (lambda v: kudio.score_dataset(v), 'score_dataset', 'deg',
                              folder_set),
        'score_dataset reference': (lambda v: kudio.score_dataset("src", reference=v),
                                    'score_dataset', 'reference', folder_set),
        'score_dataset baseline': (lambda v: kudio.score_dataset("src", reference="src",
                                                                 baseline=v),
                                   'score_dataset', 'baseline', folder_set),
        'score_dataset dnsmos_dir': (lambda v: kudio.score_dataset("src", dnsmos_dir=v),
                                     'score_dataset', 'dnsmos_dir', path),
        'DatasetScore.save_rows': (lambda v: kudio.DatasetScore.save_rows(None, v),
                                   'DatasetScore.save_rows', 'path', path),
        'AudioDataManager.add_dir': (lambda v: manager().add_dir("take", v),
                                     'AudioDataManager.add_dir', 'dir', path),
        'AudioDataManager.add_local_file': (lambda v: manager().add_local_file(v),
                                            'AudioDataManager.add_local_file', 'dir', path),
        'AudioDataManager.add_new_file': (lambda v: manager().add_new_file(dir=v),
                                          'AudioDataManager.add_new_file', 'dir', path),
        'AudioDataManager.del_from_path': (lambda v: manager().del_from_path(v),
                                           'AudioDataManager.del_from_path', 'pth', path),
        'AudioDataManager.save_': (lambda v: manager().save_("take", dst_path=v),
                                   'AudioDataManager.save_', 'dst_path', path),
        'AudioDataManager.save_all': (lambda v: manager().save_all(dst_path=v),
                                      'AudioDataManager.save_all', 'dst_path', path),
        'LoadAudio': (lambda v: LoadAudio(v), 'LoadAudio', 'waves_dirs', paths),
        'play_audio': (lambda v: kudio.play_audio(v), 'play_audio', 'wav',
                       "a path, a wave.Wave_read or an array of samples"),
        'Recorder.save': (lambda v: Recorder.save(None, v), 'Recorder.save', 'file_dir', path),
    }


@pytest.mark.parametrize("entry", sorted(_path_entries()))
def test_an_integer_where_a_path_goes_is_refused_and_the_callers_file_left_open(
        tmp_path, monkeypatch, entry):
    """open() and soundfile take an integer for a file descriptor:
    load_manifest(3) read the file the caller had open on 3 as a manifest and
    closed it under them. The others refused it each in its own way, or took
    it as a name that is not there."""
    monkeypatch.chdir(tmp_path)
    kudio.save_wave("src/a.wav", 0.1 * np.ones(1600), SR)
    call, where, name, what = _path_entries()[entry]
    with open(tmp_path / "callers.txt", "w+") as mine:
        for value in (mine.fileno(), True):
            with pytest.raises(TypeError) as caught:
                call(value)
            assert str(caught.value) == (f"{where}(): {name} is {what}, got "
                                         f"{type(value).__name__} {value}")
        mine.write("still mine\n")
        mine.flush()
    assert (tmp_path / "callers.txt").read_text() == "still mine\n"


def test_an_integer_in_a_list_of_paths_is_refused_in_the_callers_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kudio.save_wave("src/a.wav", 0.1 * np.ones(1600), SR)
    for call, said in (
            (lambda: kudio.check_input(["src", 3]), "check_input(): a list of paths holds int 3"),
            (lambda: kudio.convert_folder(["src/a.wav", 3], "o"),
             "convert_folder(): a list of paths holds int 3"),
            (lambda: kudio.Synthesizer(["src/a.wav", np.int64(4)], "src", "mixed"),
             "Synthesizer(): a list of paths holds int64 4")):
        with pytest.raises(TypeError) as caught:
            call()
        assert str(caught.value) == said


@pytest.mark.parametrize("entry", ["data2xlsx", "history_plot", "Common.save",
                                   "Common.plot_stft_w_2mfe", "WaveVisualizer.save",
                                   "WaveVisualizer.copy_wave"])
def test_an_integer_where_a_path_goes_is_refused_in_the_plotting_and_table_helpers(entry):
    """The helpers behind extras: refused before anything of the extra is used."""
    if entry == "data2xlsx":
        from kudio.util import conv
        call = lambda v: conv.data2xlsx({"a": [1]}, v, "s")    # noqa: E731
        name = "xlsx_dir"
    else:
        pytest.importorskip("matplotlib")
        from kudio.util import visual
        owner, _, method = entry.partition(".")
        target = getattr(visual, method or owner) if not method else \
            getattr(getattr(visual, owner), method)
        name = {"history_plot": "save_fig", "Common.save": "dir", "Common.plot_stft_w_2mfe": "f",
                "WaveVisualizer.save": "path", "WaveVisualizer.copy_wave": "path"}[entry]
        if entry == "history_plot":
            call = lambda v: target(None, save_fig=v)      # noqa: E731
        elif entry == "Common.plot_stft_w_2mfe":
            call = lambda v: target(v)                     # noqa: E731
        elif entry == "WaveVisualizer.copy_wave":
            call = lambda v: target(None, v, [])           # noqa: E731
        else:
            call = lambda v: target(None, v)               # noqa: E731
    with pytest.raises(TypeError) as caught:
        call(7)
    assert str(caught.value) == (f"{entry}(): {name} is a path, a str or os.PathLike, got int 7")



# -- memory that runs out ---------------------------------------------------------------------
def _out_of_memory(*args, **kwargs):
    raise MemoryError("Unable to allocate 1.00 GiB for an array with shape (134217728,) and "
                      "data type float64")


#: what is made to run out of memory: where in soundfile, kudio or numpy
_EXHAUSTED = {
    'read': ('soundfile.SoundFile.__init__', None),
    'samples': ('soundfile.SoundFile.read', None),
    'header': ('soundfile.info', None),
    'write': ('soundfile.write', None),
    'read back': ('soundfile.read', None),
    'compute': ('kudio.core.evaluator._compute', None),
    'enhance': ('kudio.enhance.spectral.spectral_enhance', None),
    'report': ('kudio.core.report.audio_report', None),
    'snr': ('kudio.core.evaluator.snr', None),
}


def _manager_of(path):
    m = kudio.AudioDataManager()
    m.add_local_file(path)
    return m


#: every entry that reads, writes, scores or enhances, and what runs out of
#: memory under it
_RUNS_OUT = {
    'file_load': ('read', lambda: kudio.file_load('src/a.wav')),
    'load_wave': ('read', lambda: kudio.load_wave('src/a.wav')),
    'load_waves': ('read', lambda: kudio.load_waves('src')),
    'audio_info': ('read', lambda: kudio.audio_info('src/a.wav')),
    'audio_info(peak)': ('samples', lambda: kudio.audio_info('src/a.wav')),
    'file_to_spectrogram': ('read', lambda: kudio.file_to_spectrogram('src/a.wav')),
    'melspectrogram': ('read', lambda: kudio.melspectrogram('src/a.wav')),
    'mfcc_from_files': ('read', lambda: kudio.mfcc_from_files(['src/a.wav'])),
    'logspec_from_files': ('read', lambda: kudio.logspec_from_files(['src/a.wav'], False, 0,
                                                                     False)),
    'save_spectrogram_as_wave': ('read', lambda: kudio.save_spectrogram_as_wave(
        'o.wav', 'src/a.wav', SPEC)),
    'convert_folder': ('read', lambda: kudio.convert_folder('src', 'o')),
    'convert_folder(write)': ('write', lambda: kudio.convert_folder('src', 'o')),
    'enhance_folder': ('read', lambda: kudio.enhance_folder('src', 'o')),
    'enhance_folder(write)': ('write', lambda: kudio.enhance_folder('src', 'o')),
    'Synthesizer.syn': ('read', lambda: kudio.Synthesizer('src', 'src', 'mixed').syn(seed=0)),
    'Synthesizer.syn(samples)': ('samples', lambda: kudio.Synthesizer(
        'src', 'src', 'mixed').syn(seed=0)),
    'save_wave': ('write', lambda: kudio.save_wave('o.wav', Y, SR)),
    'save_wave(read back)': ('header', lambda: kudio.save_wave('o.wav', Y, SR)),
    'save_wave(ALAC read back)': ('read back', lambda: kudio.save_wave(
        'o.caf', Y, SR, subtype='ALAC_16')),
    'AudioDataManager.add_local_file': ('read', lambda: _manager_of('src/a.wav')),
    'AudioDataManager.save_all': ('write', lambda: _manager_of('src/a.wav').save_all('o')),
    'play_audio(path)': ('read', lambda: kudio.play_audio('src/a.wav')),
    'score_dataset': ('read', lambda: kudio.score_dataset('src', reference='src',
                                                          metrics=['snr'])),
    'score_dataset(scoring)': ('compute', lambda: kudio.score_dataset(
        'src', reference='src', metrics=['snr'])),
    'eval_metrics': ('compute', lambda: kudio.eval_metrics(SR, Y, Y)),
    'AudioEvaluate.eval': ('compute', lambda: kudio.AudioEvaluate(
        ['src/a.wav'], ['src/b.wav']).eval('m', ['src/b.wav'])),
    'AudioEvaluate.eval(read)': ('read', lambda: kudio.AudioEvaluate(
        ['src/a.wav'], ['src/b.wav']).eval('m', ['src/b.wav'])),
    'compare_enhancers': ('enhance', lambda: kudio.compare_enhancers(Y, SR, ['wiener'])),
    'compare_enhancers(report)': ('report', lambda: kudio.compare_enhancers(Y, SR, ['wiener'])),
    'compare_enhancers(snr)': ('snr', lambda: kudio.compare_enhancers(
        Y, SR, ['wiener'], reference=Y)),
    'compare_enhancers(pesq and stoi)': ('compute', lambda: kudio.compare_enhancers(
        Y, SR, ['wiener'], reference=Y, metrics=True)),
}


@pytest.mark.parametrize("entry", _RUNS_OUT)
def test_memory_that_runs_out_is_said_as_memory(tmp_path, monkeypatch, entry):
    """file_load said Could not load audio file of a MemoryError, and the
    command line could not give its out-of-memory line; convert_folder listed
    it as a file that failed, score_dataset as a pair it could not score, and
    compare_enhancers as a method that did not work."""
    monkeypatch.chdir(tmp_path)
    t = np.arange(SR) / SR
    kudio.save_wave("src/a.wav", 0.3 * np.sin(2 * np.pi * 220 * t), SR)
    kudio.save_wave("src/b.wav", 0.2 * np.sin(2 * np.pi * 330 * t), SR)
    what, call = _RUNS_OUT[entry]
    monkeypatch.setattr(_EXHAUSTED[what][0], _out_of_memory)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(MemoryError, match="^Unable to allocate 1.00 GiB"):
            call()



# -- an os.PathLike other than a pathlib path -----------------------------------------------
class _Fs:
    """os.PathLike, and no pathlib path."""

    def __init__(self, path):
        self.path = path

    def __fspath__(self):
        return self.path


#: a path each entry of _path_entries does its work with; the folder holds
#: src/a.wav, src/b.wav, m.json, labels.txt and ref.rttm
_GIVEN = {
    'file_load': 'src/a.wav', 'load_wave': 'src/a.wav', 'load_waves': 'src',
    'check_input': 'src', 'check_file': 'src/a.wav', 'check_path': 'src',
    'copy_waves path': 'copied', 'copy_waves wave_': 'src', 'audio_info': 'src/a.wav',
    'save_wave': 'out/b.wav', 'convert_folder src': 'src', 'convert_folder dst': 'o',
    'convert_folder root': '.', 'enhance_folder src': 'src', 'enhance_folder dst': 'o',
    'file_to_spectrogram': 'src/a.wav', 'logspec_from_files': 'src/a.wav',
    'mfcc_from_files': 'src/a.wav', 'save_spectrogram_as_wave out': 'o.wav',
    'save_spectrogram_as_wave noisy': 'src/a.wav', 'melspectrogram': 'src/a.wav',
    'Standardizer.save': 'std.npz', 'Standardizer.load': 'std.npz', 'save_manifest': 'n.json',
    'load_manifest': 'm.json', 'save_labels': 'l.txt', 'load_labels': 'labels.txt',
    'load_rttm': 'ref.rttm', 'KudioConfig.write_config': 'cfg.yaml',
    'KudioConfig.load_config': 'cfg.yaml', 'find_dnsmos_model': 'models', 'dnsmos': 'models',
    'dnsmos_p808': 'models', 'Synthesizer clean': 'src', 'Synthesizer noise': 'src',
    'Synthesizer out_path': 'mixed', 'Synthesizer root': '.',
    'Synthesizer.syn_extra_mode': 'src', 'score_dataset deg': 'src',
    'score_dataset reference': 'src', 'score_dataset baseline': 'src',
    'score_dataset dnsmos_dir': 'models', 'DatasetScore.save_rows': 'rows.csv',
    'AudioDataManager.add_dir': 'src/a.wav', 'AudioDataManager.add_local_file': 'src/a.wav',
    'AudioDataManager.add_new_file': 'src/a.wav', 'AudioDataManager.del_from_path': 'src',
    'AudioDataManager.save_': 'o', 'AudioDataManager.save_all': 'o', 'LoadAudio': 'src',
    'play_audio': 'gone.wav', 'Recorder.save': 'take.wav',
}


def _made_afresh(folder):
    """*folder*, emptied and made again as every run of a call finds it."""
    import shutil

    from kudio.core.dataset import Label, Pair
    folder.mkdir(exist_ok=True)
    for made in folder.iterdir():             # the folder itself is where the test runs
        shutil.rmtree(made) if made.is_dir() else made.unlink()
    (folder / "src").mkdir()
    t = np.arange(16000) / SR
    kudio.save_wave(str(folder / "src" / "a.wav"), 0.3 * np.sin(2 * np.pi * 220 * t), SR)
    kudio.save_wave(str(folder / "src" / "b.wav"), 0.2 * np.sin(2 * np.pi * 330 * t), SR)
    kudio.save_manifest(str(folder / "m.json"),
                        [Pair(str(folder / "src" / "a.wav"), str(folder / "src" / "b.wav"))])
    kudio.save_labels(str(folder / "labels.txt"), [Label(0.0, 0.5, "a")])
    (folder / "ref.rttm").write_text("SPEAKER rec 1 0.0 0.5 <NA> <NA> A <NA> <NA>\n",
                                     encoding="utf-8")


def _plain(value):
    """*value* as plain data to compare: what comes back from a call."""
    if value is None or isinstance(value, (str, bytes, bool, int)):
        return value
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, np.ndarray):
        return ('array', value.shape, value.dtype.str, value.tobytes())
    if isinstance(value, np.generic):
        return repr(value)
    if isinstance(value, dict):
        return sorted((str(k), _plain(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, '__dict__'):
        return (type(value).__name__, _plain(vars(value)))
    said = repr(value)
    return type(value).__name__ if ' at 0x' in said else said


def _outcome(folder, call, value):
    """What *call* of *value* gives in *folder* made afresh: its result or its
    refusal, and the files it leaves."""
    import warnings
    _made_afresh(folder)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            got = ('returned', _plain(call(value)))
        except Exception as e:                   # noqa: BLE001 -- compared below
            got = (type(e).__name__, str(e))
    files = sorted((p.relative_to(folder).as_posix(), p.stat().st_size)
                   for p in folder.rglob('*') if p.is_file())
    return got, files, sorted(str(w.message) for w in said)


def _entry_of(folder, given):
    """The os.scandir entry of *given*, the way a caller walking the folder
    has it, or None for a path that is not there yet."""
    parent, _, name = given.rpartition('/')
    with os.scandir(parent or '.') as them:
        for entry in them:
            if entry.name == name:
                return entry
    return None


@pytest.mark.parametrize("entry", sorted(_GIVEN))
def test_an_os_pathlike_is_taken_as_the_path_it_gives(tmp_path, monkeypatch, entry):
    """Nine entries took one for text: file_load of an os.scandir entry looked
    for a file named <DirEntry 'a.wav'>, load_waves of a folder's entry found
    no audio in it, and KudioConfig.write_config said Invalid argument."""
    assert sorted(_GIVEN) == sorted(_path_entries())
    call = _path_entries()[entry][0]
    if entry == 'Synthesizer.syn_extra_mode':       # its noise drawn the same each time
        call = lambda v: kudio.Synthesizer("src", "src", "mixed").syn_extra_mode(  # noqa: E731
            v, seed=0)
    folder = tmp_path / "run"
    _made_afresh(folder)
    monkeypatch.chdir(folder)
    given = _GIVEN[entry]
    as_text = _outcome(folder, call, given)
    assert _outcome(folder, call, given) == as_text
    assert _outcome(folder, call, _Fs(given)) == as_text
    found = _entry_of(folder, given) if given != '.' else None
    if found is not None:
        by_entry = _outcome(folder, call, found)
        assert by_entry == _outcome(folder, call, os.fspath(found))


@pytest.mark.parametrize("call", [
    lambda paths: kudio.load_wave(paths),
    lambda paths: kudio.load_waves(paths),
    lambda paths: kudio.check_input(paths),
    lambda paths: kudio.convert_folder(paths, "o"),
    lambda paths: kudio.enhance_folder(paths, "o"),
    lambda paths: kudio.mfcc_from_files(paths),
    lambda paths: kudio.Synthesizer(paths, paths, "mixed").cleanWaves,
], ids=["load_wave", "load_waves", "check_input", "convert_folder", "enhance_folder",
        "mfcc_from_files", "Synthesizer"])
def test_a_list_of_os_pathlike_is_taken_as_the_paths_they_give(tmp_path, monkeypatch, call):
    folder = tmp_path / "run"
    _made_afresh(folder)
    monkeypatch.chdir(folder)
    given = ['src/a.wav', 'src/b.wav']
    as_text = _outcome(folder, call, given)
    assert _outcome(folder, call, [_Fs(p) for p in given]) == as_text
    assert _outcome(folder, call, tuple(_Fs(p) for p in given)) == _outcome(
        folder, call, tuple(given))



# -- samples far past full scale --------------------------------------------------------------
@pytest.mark.parametrize("name", EVERY)
def test_samples_far_past_full_scale_come_out_right_or_are_refused_for_their_size(name):
    """float64 samples past float32's largest were cast first and then called
    not finite, or came back as inf; past the root of float64's, what was
    squared came back as inf or NaN, or as a quiet answer -- no speech in
    vad, the clip as it was in normalize_lufs."""
    from conftest import far_past_full_scale
    head = name.split('(')[0]
    head = {'SpectrogramStream': 'SpectrogramStream.push',
            'StreamEnhancer': 'StreamEnhancer.process'}.get(head, head)
    call = EVERY[name]
    assert far_past_full_scale(head, lambda s: call(Y.astype(np.float64) * s)) == []


@pytest.mark.parametrize("call, where", [
    (lambda y: kudio.gain(y, 800.0), "gain"),
    (lambda y: kudio.random_gain(y, (790.0, 800.0), seed=0), "random_gain"),
    (lambda y: kudio.normalize(y, peak=1e40), "normalize"),
    (lambda y: kudio.normalize_lufs(y, SR, 800.0), "normalize_lufs"),
    (lambda y: kudio.match_loudness(y, Y.astype(np.float64) * 1e39, SR), "match_loudness"),
    (lambda y: kudio.crossfade(y, Y.astype(np.float64) * 1e39, SR), "crossfade"),
], ids=["gain", "random_gain", "normalize", "normalize_lufs", "match_loudness", "crossfade"])
def test_a_float32_clip_is_not_given_back_past_what_float32_holds(call, where):
    """The gain was cast to float32 before it was applied: 800 dB was inf,
    and every sample came back inf or NaN, with numpy's warnings alone."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(kudio.FeatureError) as caught:
            call(Y)
    assert re.match(rf"^{where}\(\): the samples that come out go as high as \S+, and "
                    rf"float32, which it gives them back in, holds 3\.4e\+38 at most; audio "
                    rf"runs from -1 to 1$", str(caught.value)), str(caught.value)
