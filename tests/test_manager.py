# -*- coding: utf-8 -*-
import logging

import numpy as np
import pytest

import kudio
from kudio import AudioDataManager, file_load

from conftest import make_sine


def test_add_local_file_and_lookup(wav_file):
    mgr = AudioDataManager()
    mgr.add_local_file(wav_file)
    assert len(mgr) == 1
    assert 'sine' in mgr.get_names()
    assert mgr.get_sample('sine') == 16000
    assert len(mgr.get_wave('sine')[0]) == 16000
    # int and call access
    assert mgr[0] is mgr('sine')


def test_missing_item_returns_none():
    mgr = AudioDataManager()
    assert mgr.get_item('nope') is None
    assert mgr.get_wave('nope') is None


def test_add_new_file_and_save(tmp_path, sine):
    mgr = AudioDataManager()
    mgr.set_params(sr=16000, ch=1)
    mgr.add_new_file(name='tone', wave=[sine])
    assert len(mgr) == 1

    assert mgr.save_all(dst_path=tmp_path) is True
    y, sr = file_load(tmp_path / "tone.wav")
    assert sr == 16000
    assert np.corrcoef(y, sine)[0, 1] > 0.999


def test_duplicate_name_ignored(wav_file):
    mgr = AudioDataManager()
    mgr.add_local_file(wav_file)
    mgr.add_local_file(wav_file)  # ignored, no exception
    assert len(mgr) == 1


def test_del_element(wav_file):
    mgr = AudioDataManager()
    mgr.add_local_file(wav_file)
    mgr.del_element('sine')
    assert len(mgr) == 0
    mgr.del_element('sine')  # no-op


# -- one clip, one file ---------------------------------------------------------

def test_clips_with_dotted_names_keep_their_own_files(tmp_path):
    """'take' and 'take.v2' are two recordings, and they need two files.

    ``with_suffix`` would read the dot as the start of an extension and send
    both to 'take.wav': one clip's audio would be gone, ``save_all`` would say
    True, and nothing in the log would mention it.
    """
    mgr = AudioDataManager()
    mgr.set_params(sr=16000, ch=1)
    take, take_v2 = make_sine(freq=220.0), make_sine(freq=880.0)
    mgr.add_new_file(name='take', wave=[take])
    mgr.add_new_file(name='take.v2', wave=[take_v2])

    assert mgr.save_all(dst_path=tmp_path) is True

    written = sorted(p.name for p in tmp_path.glob("*.wav"))
    assert written == ["take.v2.wav", "take.wav"]
    y, _ = file_load(tmp_path / "take.wav")
    assert np.corrcoef(y, take)[0, 1] > 0.999
    y_v2, _ = file_load(tmp_path / "take.v2.wav")
    assert np.corrcoef(y_v2, take_v2)[0, 1] > 0.999


def test_both_channels_of_a_dotted_name_survive(tmp_path):
    """'take.v2_ch0' and 'take.v2_ch1' both came out as 'take.wav', so channel
    one landed on channel zero under a name identifying neither."""
    mgr = AudioDataManager()
    mgr.set_params(sr=16000, ch=2)
    left, right = make_sine(freq=220.0), make_sine(freq=880.0)
    interleaved = np.empty(len(left) + len(right), dtype=np.float32)
    interleaved[0::2], interleaved[1::2] = left, right
    mgr.add_new_file(name='take.v2', wave=[interleaved])

    assert mgr.save_(name='take.v2', dst_path=tmp_path) is True

    written = sorted(p.name for p in tmp_path.glob("*.wav"))
    assert written == ["take.v2_ch0.wav", "take.v2_ch1.wav"]
    ch0, _ = file_load(tmp_path / "take.v2_ch0.wav")
    assert np.corrcoef(ch0, left)[0, 1] > 0.999
    ch1, _ = file_load(tmp_path / "take.v2_ch1.wav")
    assert np.corrcoef(ch1, right)[0, 1] > 0.999


def test_two_clips_that_want_one_file_are_refused_before_anything_is_written(
        tmp_path, caplog):
    """A clip called 'take' and one called 'take.wav' ask for the same file.
    Which of them is renamed is not a decision to make quietly."""
    mgr = AudioDataManager()
    mgr.set_params(sr=16000, ch=1)
    mgr.add_new_file(name='take', wave=[make_sine(freq=220.0)])
    mgr.add_new_file(name='take.wav', wave=[make_sine(freq=880.0)])

    with caplog.at_level(logging.ERROR, logger="kudio.core.manager"):
        saved = mgr.save_all(dst_path=tmp_path)

    assert saved is False
    assert list(tmp_path.glob("*.wav")) == [], "not one of them was written"
    assert "take.wav" in caplog.text and "rename" in caplog.text


# -- a clip's own channel count ------------------------------------------------
def test_a_mono_clip_goes_back_to_its_own_file_when_the_manager_is_stereo(tmp_path):
    path = tmp_path / "take.wav"
    kudio.save_wave(path, 0.1 * np.ones(1600), 16000)
    manager = AudioDataManager()
    manager.set_params(16000, 2)
    manager.add_local_file(path)
    assert manager.save_all()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["take.wav"]


# -- volume on integer audio ------------------------------------------------------
def test_play_volume_clips_integer_audio_rather_than_wrapping(monkeypatch):
    played = {}
    monkeypatch.setattr("kudio.core.manager.play_audio",
                        lambda wav, rate: played.update(wav=wav, rate=rate))
    m = AudioDataManager()
    m.add_new_file("take", wave=[np.array([20000, -20000, 1000], np.int16)],
                   sr=16000, ch=1)
    m.play_audio("take", volume=2.0)
    assert played["wav"].dtype == np.int16
    assert played["wav"].tolist() == [32767, -32768, 2000]


def test_a_volume_whose_samples_float32_cannot_hold_is_refused(monkeypatch):
    """The volume was cast to float32 before it was applied, as gain's was:
    1e40 was inf, and the clip went to be played as inf."""
    played = {}
    monkeypatch.setattr("kudio.core.manager.play_audio",
                        lambda wav, rate: played.update(wav=wav, rate=rate))
    m = AudioDataManager()
    m.add_new_file("take", wave=[np.full(4, 0.5, np.float32)], sr=16000, ch=1)
    with pytest.raises(ValueError) as caught:
        m.play_audio("take", volume=1e40)
    assert str(caught.value) == (
        "AudioDataManager.play_audio(): the samples that come out go as high as 5e+39, and "
        "float32, which it gives them back in, holds 3.4e+38 at most; audio runs from -1 to 1")
    assert not played


# -- override replaces a clip with a clip ----------------------------------------
@pytest.mark.parametrize("wave, said", [
    (np.zeros(1600, dtype=np.float32), r"^AudioDataManager\.add_new_file\(\): wave has to be a "
                                       r"list holding one waveform, got an array of shape \(1600,\)"),
    (np.zeros(1, dtype=np.float32), r"got an array of shape \(1,\)"),
    ([], r"got list \[\]"),
    ([np.zeros(8), np.zeros(8)], r"got list "),
    (0.5, r"got float 0\.5"),
])
def test_a_refused_override_keeps_the_clip_that_was_there(sine, wave, said):
    """A bare array is the likely slip, and the clip it was to replace may be
    the only copy of a take that was just recorded."""
    mgr = AudioDataManager()
    mgr.add_new_file("take", wave=[sine], sr=16000, ch=1)
    with pytest.raises(ValueError, match=said):
        mgr.add_new_file("take", wave=wave, sr=8000, ch=1, override=True)
    assert mgr.get_wave("take")[0] is not None and len(mgr.get_wave("take")[0]) == len(sine)
    assert mgr.get_sample("take") == 16000
    with pytest.raises(ValueError):
        mgr.add_new_file("new", wave=wave, sr=8000, ch=1)
    assert list(mgr.get_names()) == ["take"]


def test_a_channel_count_of_zero_keeps_the_clip_too(sine):
    mgr = AudioDataManager()
    mgr.add_new_file("take", wave=[sine], sr=16000, ch=1)
    with pytest.raises(ValueError, match="channels must be >= 1"):
        mgr.add_new_file("take", wave=[sine], sr=16000, ch=0, override=True)
    assert len(mgr.get_wave("take")[0]) == len(sine)


def test_override_replaces_the_clip(sine):
    mgr = AudioDataManager()
    mgr.add_new_file("take", wave=[sine], sr=16000, ch=1)
    mgr.add_new_file("take", wave=[sine[:100]], sr=8000, ch=1)          # without override
    assert len(mgr.get_wave("take")[0]) == len(sine)
    mgr.add_new_file("take", wave=[sine[:100]], sr=8000, ch=2, override=True)
    assert [len(w) for w in mgr.get_wave("take")] == [50, 50]
    assert mgr.get_sample("take") == 8000
    mgr.add_new_file("row", wave=sine[None, :64], sr=16000, ch=1)       # a list of one, as (1, n)
    assert [len(w) for w in mgr.get_wave("row")] == [64]


# -- a file that cannot be read --------------------------------------------------------
def test_a_file_that_cannot_be_read_leaves_no_clip(tmp_path):
    """An empty clip under its name would turn the next call away as one that
    is already there."""
    bad = tmp_path / "take.wav"
    bad.write_bytes(b"not a wave file")
    mgr = AudioDataManager()
    with pytest.raises(kudio.AudioIOError):
        mgr.add_local_file(bad)
    assert len(mgr) == 0
    kudio.save_wave(bad, 0.1 * np.ones(1600), 16000)
    mgr.add_local_file(bad)
    assert len(mgr.get_wave("take")[0]) == 1600


def test_every_refusal_of_the_manager_is_said_in_the_classs_name(tmp_path):
    """set_params said its rate as set_params(); add_sr, add_ch and add_dir
    raised KeyError: 'nope'; add_local_file said File not found, and Could not
    load audio file for one that does not read; save_ and save_all of a clip
    with no rate said save_wave(); play_audio of volume 'x' was numpy's
    UFuncTypeError, and an index past the clips list's own IndexError."""
    mgr = AudioDataManager()
    mgr.add_new_file(name="take", wave=[np.zeros(16, np.float32)])     # no rate
    (tmp_path / "noise.wav").write_bytes(b"not audio at all" * 10)
    calls = {
        'set_params': [lambda: mgr.set_params(None, 1), lambda: mgr.set_params(-1, 1),
                       lambda: mgr.set_params(16000, 3)],
        'add_new_file': [lambda: mgr.add_new_file(name="x", wave=np.zeros(4)),
                         lambda: mgr.add_new_file(name="x", override="yes"),
                         lambda: mgr.add_new_file(name="x", sr=-1),
                         lambda: mgr.add_new_file(dir=3),
                         lambda: mgr.add_new_file(name="x", wave=[np.zeros((8, 2))], ch=3)],
        'add_wave': [lambda: mgr.add_wave("nope", np.zeros(4)),
                     lambda: mgr.add_wave("take", np.zeros((2, 2, 2))),
                     lambda: mgr.add_wave("take", None)],
        'add_sr': [lambda: mgr.add_sr("nope", 16000), lambda: mgr.add_sr("take", -1)],
        'add_ch': [lambda: mgr.add_ch("nope", 1)],
        'add_dir': [lambda: mgr.add_dir("nope", "x.wav"), lambda: mgr.add_dir("take", 3)],
        'add_local_file': [lambda: mgr.add_local_file(tmp_path / "missing.wav"),
                           lambda: mgr.add_local_file(tmp_path / "noise.wav"),
                           lambda: mgr.add_local_file(3)],
        'del_from_path': [lambda: mgr.del_from_path(3)],
        'save_': [lambda: mgr.save_("take", down_sample=-1), lambda: mgr.save_("take", 3),
                  lambda: mgr.save_("take", tmp_path)],
        'save_all': [lambda: mgr.save_all(down_sample=-1), lambda: mgr.save_all(3),
                     lambda: mgr.save_all(tmp_path)],
        'play_audio': [lambda: mgr.play_audio("take", volume="x"),
                       lambda: mgr.play_audio("take", volume=float("nan"))],
        '__getitem__': [lambda: mgr[5]],
    }
    for method, refused in calls.items():
        for call in refused:
            with pytest.raises(Exception) as caught:
                call()
            said = caught.value.args[0]
            assert said.startswith(f"AudioDataManager.{method}(): "), said
    assert list(mgr.get_names()) == ["take"] and len(mgr.get_wave("take")) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["noise.wav"]


@pytest.mark.parametrize("wave, said", [
    (np.float64(0.5), r"takes \(frames,\) or \(frames, channels\), got shape \(\)"),
    (np.zeros((2, 2, 2)), r"got shape \(2, 2, 2\)"),
    (np.arange(8, dtype=np.int64), r"the samples are int64"),
    ("text", r"not real numbers"),
    (np.zeros((16, 2)), r"wave is one channel of the clip, got 2"),
], ids=["a number", "3-D", "int64", "text", "two channels"])
def test_add_wave_takes_one_channel_as_add_new_file_does(wave, said):
    """It took anything, and save_all refused it later in save_wave's name,
    after the clips before it had been written."""
    mgr = AudioDataManager()
    mgr.add_new_file(name="take", wave=[np.zeros(16, np.float32)])
    with pytest.raises(ValueError, match=r"^AudioDataManager\.add_wave\(\): .*" + said):
        mgr.add_wave("take", wave)
    assert len(mgr.get_wave("take")) == 1
    with pytest.raises(KeyError, match="no clip named 'nope'"):
        mgr.add_wave("nope", np.zeros(16))
    mgr.add_wave("take", np.zeros((16, 1), np.int16))
    assert [w.shape for w in mgr.get_wave("take")] == [(16,), (16,)]
    assert mgr.get_wave("take")[1].dtype == np.int16
