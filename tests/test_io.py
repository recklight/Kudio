# -*- coding: utf-8 -*-
import contextlib
import io
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
import types
import warnings
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import kudio
from kudio import check_input, file_load, load_waves, save_wave
from kudio.core import io as audio_io
from kudio.core.blocks import file_blocks
from kudio.core.io import check_file, check_path, copy_waves, LoadAudio
from kudio.exceptions import AudioIOError


def test_file_load_roundtrip(wav_file):
    y, sr = file_load(wav_file)
    assert sr == 16000
    assert len(y) == 16000
    assert y.dtype == np.float32


def test_file_load_missing(tmp_path):
    with pytest.raises(Exception):
        file_load(tmp_path / "nope.wav")


def test_save_wave_roundtrip(tmp_path, sine):
    out = tmp_path / "out.wav"
    save_wave(out, sine, 16000)
    y, sr = file_load(out)
    assert sr == 16000
    assert np.corrcoef(y, sine)[0, 1] > 0.999


@pytest.mark.parametrize("name", ["out.aif", "out.AIF", "out.aiff"])
def test_save_wave_writes_aiff_under_either_extension(tmp_path, sine, name):
    # soundfile reads the container from ".aiff" and not from ".aif"
    out = tmp_path / name
    save_wave(out, sine, 16000)
    assert sf.info(str(out)).format == "AIFF"
    y, sr = file_load(out)
    assert sr == 16000 and np.corrcoef(y, sine)[0, 1] > 0.999


def test_save_wave_resample(tmp_path, sine):
    out = tmp_path / "out8k.wav"
    save_wave(out, sine, 16000, d_sample=8000)
    y, sr = file_load(out)
    assert sr == 8000
    assert len(y) == 8000


def test_check_input_dir(wav_dir):
    right, wrong = check_input(wav_dir)
    assert len(right) == 3 and not wrong


def test_check_input_txt_manifest(wav_dir, tmp_path):
    manifest = tmp_path / "list.txt"
    files = sorted(wav_dir.glob("*.wav"))
    manifest.write_text("\n".join(str(f) for f in files[:2]))
    right, wrong = check_input(manifest)
    assert len(right) == 2 and not wrong


def test_check_input_mixed_list(wav_dir, tmp_path):
    bogus = tmp_path / "not_here.wav"
    right, wrong = check_input([wav_dir, str(bogus)])
    assert len(right) == 3
    assert wrong == [str(bogus)]


def test_check_path_increments(tmp_path):
    p = tmp_path / "exp"
    assert check_path(p) == str(p)
    p.mkdir()
    assert check_path(p, exist_ok=True) == str(p)
    assert check_path(p) == f"{p}2"
    (tmp_path / "exp5").mkdir()
    assert check_path(p) == f"{p}6"


def test_check_file_renames(tmp_path, sine):
    target = tmp_path / "rec.wav"
    save_wave(target, sine, 16000)
    renamed = check_file(target, rename=True)
    assert renamed.endswith("rec2.wav")


def test_load_waves_std_len(wav_dir):
    w2d, sr, min_len = load_waves(wav_dir, std_len=True)
    assert sr == 16000
    assert all(len(w) == min_len for w in w2d)


def test_load_wave_takes_a_path_for_one_file_and_says_what_it_refuses(wav_dir, tmp_path):
    one = wav_dir / "tone_0.wav"
    flac = tmp_path / "take.flac"
    sf.write(str(flac), np.zeros(1600), 16000)
    y, sr = kudio.load_wave(str(one))
    assert sr == 16000 and y.size > 0
    assert kudio.load_wave([one, one], 1)[1] == 16000
    assert [sr for _, sr in kudio.load_wave([one, one])] == [16000, 16000]
    refused = [
        ((str(one), 2), (ValueError, f"load_wave(): num picks one file of a list, and "
                                    f"{str(one)!r} is a single path; leave num out")),
        (((str(one), str(one)), 5), (IndexError, "load_wave(): num=5 is out of range for a "
                                                "list of 2 file(s)")),
        ((str(flac), None), (ValueError, f"load_wave(): reads .wav files and {str(flac)!r} "
                                        f"is not one; file_load() reads the other formats")),
        ((str(wav_dir), None), (ValueError, f"load_wave(): {str(wav_dir)!r} is a folder; "
                                           f"load_waves() reads one")),
        ((str(tmp_path / "gone.wav"), None), (
            ValueError, f"load_wave(): there is no file {str(tmp_path / 'gone.wav')!r}")),
        ((np.zeros(3), None), (ValueError, "load_wave(): expects a .wav path or a list of "
                                          "them, got ndarray")),
    ]
    for (wave, num), (error, said) in refused:
        with pytest.raises(error) as caught:
            kudio.load_wave(wave, num)
        assert str(caught.value) == said


def test_copy_waves_and_load_audio(wav_dir, tmp_path):
    dst = tmp_path / "copied"
    copy_waves(dst, sorted(wav_dir.glob("*.wav")))
    la = LoadAudio(dst)
    assert len(la) == 3


# -- in-memory resampling -------------------------------------------------------

def test_resample_changes_the_length_proportionally():
    from kudio import resample
    from conftest import make_sine

    y = make_sine(seconds=1.0, sr=8000)
    up = resample(y, 8000, 16000)

    assert abs(len(up) - 2 * len(y)) <= 1


def test_resample_is_a_noop_at_the_same_rate():
    from kudio import resample
    from conftest import make_sine

    y = make_sine(seconds=0.1)
    assert resample(y, 16000, 16000) is y


def test_resample_preserves_the_tone():
    """A 440 Hz sine stays 440 Hz after a rate change."""
    import numpy as np
    from kudio import resample
    from conftest import make_sine

    y = make_sine(freq=440.0, seconds=0.5, sr=16000)
    out = resample(y, 16000, 8000)

    spectrum = np.abs(np.fft.rfft(out))
    peak_hz = np.fft.rfftfreq(len(out), 1 / 8000)[int(np.argmax(spectrum))]
    assert abs(peak_hz - 440.0) < 10.0


def test_resample_matches_load_time_resampling(tmp_path):
    import numpy as np
    from kudio import file_load, resample
    from conftest import make_sine, write_wav

    p = tmp_path / "tone.wav"
    write_wav(p, make_sine(seconds=0.5, sr=16000), sr=16000)

    native, sr = file_load(p)
    on_load, _ = file_load(p, sr=8000)
    in_memory = resample(native, sr, 8000)

    n = min(len(on_load), len(in_memory))
    assert np.corrcoef(on_load[:n], in_memory[:n])[0, 1] > 0.99


def test_resample_rejects_bad_rates():
    import numpy as np
    import pytest
    from kudio import resample

    with pytest.raises(ValueError, match="orig_sr must be a positive rate"):
        resample(np.zeros(10, dtype=np.float32), 0, 16000)


def test_stereo_comes_back_channels_last_on_both_paths(tmp_path):
    """The two branches of file_load must not disagree about the layout.

    ``sr=None`` reads the file, a requested rate resamples what was read, and a
    resampler can just as well be one for (channels, frames). Picking the branch
    by an unrelated argument must not transpose the audio.
    """
    import numpy as np
    import soundfile as sf
    from kudio import file_load

    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    left = 0.5 * np.sin(2 * np.pi * 220 * t)
    right = 0.5 * np.sin(2 * np.pi * 880 * t)          # a different tone
    path = tmp_path / "stereo.wav"
    sf.write(str(path), np.stack([left, right], axis=1), sr)

    native, native_sr = file_load(path, mono=False)
    resampled, out_sr = file_load(path, sr=8000, mono=False)

    assert native.shape == (sr, 2)
    assert resampled.shape == (8000, 2)
    assert native_sr == sr and out_sr == 8000

    # and the channels really are in the same order, not swapped by the
    # transpose: channel 0 is the low tone on both paths
    for data, rate in ((native, native_sr), (resampled, out_sr)):
        spectrum = np.abs(np.fft.rfft(data, axis=0))
        peaks = np.fft.rfftfreq(data.shape[0], 1 / rate)[np.argmax(spectrum, axis=0)]
        assert peaks[0] < peaks[1]
        assert abs(peaks[0] - 220) < 5


def test_mono_downmix_does_not_depend_on_the_layout(tmp_path):
    import numpy as np
    import soundfile as sf
    from kudio import file_load

    sr = 16000
    data = np.stack([np.ones(sr, dtype=np.float32) * 0.5,
                     np.ones(sr, dtype=np.float32) * 0.1], axis=1)
    path = tmp_path / "stereo.wav"
    sf.write(str(path), data, sr)

    for kwargs in ({}, {"sr": 8000}):
        y, _ = file_load(path, mono=True, **kwargs)
        assert y.ndim == 1
        assert np.allclose(y.mean(), 0.3, atol=0.01)


# --------------------------------------------------------------- audio_info

def test_audio_info_reads_the_header(wav_file):
    info = kudio.audio_info(wav_file)
    assert info.sr == 16000
    assert info.channels == 1
    assert info.frames == 16000
    assert info.duration == pytest.approx(1.0)
    assert info.format == "WAV"
    assert info.subtype == "PCM_16"
    assert info.path == wav_file


def test_audio_info_measures_the_peak(wav_file):
    assert kudio.audio_info(wav_file).peak == pytest.approx(0.5, abs=0.01)


def test_audio_info_can_skip_the_samples(wav_file):
    """peak=False never touches the data, so it stays instant on a big file.
    The peak it did not measure is None: a 0.0 there read as digital silence."""
    info = kudio.audio_info(wav_file, peak=False)
    assert info.peak is None
    assert "not measured" in str(info)
    assert info.duration == pytest.approx(1.0)


def test_audio_info_agrees_with_file_load(wav_file):
    y, sr = file_load(wav_file, sr=None)
    info = kudio.audio_info(wav_file)
    assert (info.sr, info.frames) == (sr, len(y))
    assert info.peak == pytest.approx(float(np.max(np.abs(y))), abs=1e-4)


def test_audio_info_accepts_an_array(sine):
    info = kudio.audio_info(sine, sr=16000)
    assert info.channels == 1 and info.frames == len(sine)
    assert info.path is None and info.subtype is None
    stereo = np.stack([sine, sine], axis=1)
    assert kudio.audio_info(stereo, sr=16000).channels == 2


def test_audio_info_on_an_array_needs_a_rate(sine):
    with pytest.raises(ValueError, match="needs sr"):
        kudio.audio_info(sine)


def test_audio_info_on_a_missing_file(tmp_path):
    from kudio.exceptions import AudioIOError
    with pytest.raises(AudioIOError):
        kudio.audio_info(tmp_path / "nope.wav")


# ------------------------------------------------------------ convert_folder

def test_convert_folder_writes_every_file(wav_dir, tmp_path):
    result = kudio.convert_folder(wav_dir, tmp_path / "out", sr=8000)
    assert (result.written, result.total) == (3, 3)
    assert not result.failed and bool(result) is True
    for path in result.outputs:
        assert kudio.audio_info(path, peak=False).sr == 8000


def test_convert_folder_mirrors_subdirectories(wav_dir, tmp_path, sine):
    nested = wav_dir / "deep" / "deeper"
    nested.mkdir(parents=True)
    save_wave(nested / "tone_0.wav", sine, 16000)     # same name as a top-level file
    result = kudio.convert_folder(wav_dir, tmp_path / "out")
    written = {p.relative_to(tmp_path / "out").as_posix() for p in result.outputs}
    assert "tone_0.wav" in written
    assert "deep/deeper/tone_0.wav" in written        # not renamed, not clobbered


def test_convert_folder_normalizes_loudness(wav_dir, tmp_path):
    result = kudio.convert_folder(wav_dir, tmp_path / "out", lufs=-23.0)
    for path in result.outputs:
        y, sr = file_load(path, sr=None)
        assert kudio.loudness(y, sr) == pytest.approx(-23.0, abs=0.5)


def test_convert_folder_peak_and_lufs_are_exclusive(wav_dir, tmp_path):
    with pytest.raises(ValueError, match="not both"):
        kudio.convert_folder(wav_dir, tmp_path / "out", peak=0.99, lufs=-23.0)


def test_convert_folder_collects_failures(wav_dir, tmp_path):
    (wav_dir / "broken.wav").write_bytes(b"this is not a wave file")
    result = kudio.convert_folder(wav_dir, tmp_path / "out")
    assert result.written == 3
    assert [p.name for p, _ in result.failed] == ["broken.wav"]
    assert bool(result) is False


def test_convert_folder_can_stop_at_the_first_failure(wav_dir, tmp_path):
    from kudio.exceptions import AudioIOError
    (wav_dir / "aaa_broken.wav").write_bytes(b"nope")
    with pytest.raises(AudioIOError):
        kudio.convert_folder(wav_dir, tmp_path / "out", on_error="raise")


def test_convert_folder_reports_progress(wav_dir, tmp_path):
    seen = []
    kudio.convert_folder(wav_dir, tmp_path / "out",
                         progress=lambda n, total, path: seen.append((n, total)))
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_convert_folder_on_an_empty_folder(tmp_path):
    from kudio.exceptions import AudioIOError
    (tmp_path / "empty").mkdir()
    with pytest.raises(AudioIOError, match="no audio files"):
        kudio.convert_folder(tmp_path / "empty", tmp_path / "out")


def test_convert_folder_does_not_overwrite_by_default(wav_dir, tmp_path):
    out = tmp_path / "out"
    kudio.convert_folder(wav_dir, out)
    kudio.convert_folder(wav_dir, out)
    assert len(list(out.glob("*.wav"))) == 6      # renamed, not replaced


def test_convert_folder_can_overwrite(wav_dir, tmp_path):
    out = tmp_path / "out"
    kudio.convert_folder(wav_dir, out)
    kudio.convert_folder(wav_dir, out, overwrite=True)
    assert len(list(out.glob("*.wav"))) == 3


# -- what a fixed-point file cannot hold ---------------------------------------

def test_save_wave_clips_past_full_scale_instead_of_wrapping(tmp_path):
    """And says how many samples it clipped, which it did without a word."""
    out = tmp_path / "hot.wav"
    with pytest.warns(UserWarning) as caught:
        save_wave(out, np.array([1.2, -1.3, 1.0, -1.0, 0.5], np.float32), 16000)
    assert [str(w.message) for w in caught] == [
        f"save_wave(): 2 of the 5 samples are past full scale, the highest at 1.3, and are "
        f"clipped to it in {out} (PCM_16)"]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_wave(tmp_path / "float.wav", np.array([1.2, -1.3]), 16000, subtype="FLOAT")
        save_wave(tmp_path / "full.wav", np.array([1.0, -1.0, 0.5]), 16000)
    import soundfile as sf
    assert sf.read(out, dtype="int16")[0].tolist() == [32767, -32768, 32767,
                                                       -32768, 16384]


def test_convert_folder_says_what_it_clipped_in_its_own_name(tmp_path):
    (tmp_path / "in").mkdir()
    save_wave(tmp_path / "in" / "hot.wav", np.array([1.2, 0.5, -0.5]), 16000, subtype="FLOAT")
    with pytest.warns(UserWarning) as caught:
        result = kudio.convert_folder(tmp_path / "in", tmp_path / "out")
    target = tmp_path / "out" / "hot.wav"
    assert result.written == 1
    assert [str(w.message) for w in caught] == [
        f"convert_folder(): 1 of the 3 samples are past full scale, the highest at 1.2, and "
        f"are clipped to it in {target} (PCM_16)"]


def test_save_wave_rounds_to_the_nearest_step(tmp_path):
    """libsndfile floors, which leaves every sample half a step low."""
    import soundfile as sf
    x = np.random.default_rng(0).uniform(-0.99, 0.99, 20000).astype(np.float32)
    out = tmp_path / "r.wav"
    save_wave(out, x, 16000)
    err = (sf.read(out, dtype="float64")[0] - x) * 32768
    assert np.abs(err).max() <= 0.5 + 1e-6
    assert abs(err.mean()) < 0.02


def test_pcm_32_keeps_all_32_bits(tmp_path):
    """int32 samples, and float64 ones on the same grid, come back bit for bit:
    through float32 they would keep 24 of the 32 bits."""
    import soundfile as sf
    ints = np.random.default_rng(0).integers(-2**31, 2**31, 4000).astype(np.int32)
    ints[:2] = (-2**31, 2**31 - 1)
    for name, given in (("int32.wav", ints), ("float64.wav", ints / 2.0**31)):
        save_wave(tmp_path / name, given, 16000, subtype="PCM_32")
        back, _ = sf.read(str(tmp_path / name), dtype="int32")
        assert np.array_equal(back, ints), name


def test_save_wave_writes_int16_unchanged(tmp_path):
    import soundfile as sf
    v = np.random.default_rng(1).integers(-32768, 32768, 5000).astype(np.int16)
    out = tmp_path / "i.wav"
    save_wave(out, v, 16000)
    assert np.array_equal(sf.read(out, dtype="int16")[0], v)


def test_save_wave_float_keeps_what_is_past_full_scale(tmp_path):
    out = tmp_path / "f.wav"
    save_wave(out, np.array([1.5, -2.0], np.float32), 16000, subtype="FLOAT")
    y, _ = file_load(out)
    assert y.tolist() == [1.5, -2.0]


# -- convert_folder on a list --------------------------------------------------

def _two_talkers(tmp_path, sine):
    for folder in ("dr1/fcjf0", "dr2/fdml0"):
        (tmp_path / "timit" / folder).mkdir(parents=True)
        save_wave(tmp_path / "timit" / folder / "sx133.wav", sine, 16000)
    return sorted((tmp_path / "timit").rglob("*.wav"))


def test_convert_folder_mirrors_a_list_below_what_it_shares(tmp_path, sine):
    """A list landing flat would make two talkers' sx133 collide and the second
    come out as sx1332 -- which reads like another sentence."""
    files = _two_talkers(tmp_path, sine)
    result = kudio.convert_folder(files, tmp_path / "out")
    assert sorted(p.relative_to(tmp_path / "out").as_posix()
                  for p in result.outputs) == ["dr1/fcjf0/sx133.wav",
                                               "dr2/fdml0/sx133.wav"]


def test_convert_folder_takes_a_root(tmp_path, sine):
    files = _two_talkers(tmp_path, sine)
    result = kudio.convert_folder(files, tmp_path / "out",
                                  root=tmp_path / "timit" / "dr1" / "..")
    assert sorted(p.relative_to(tmp_path / "out").as_posix()
                  for p in result.outputs) == ["dr1/fcjf0/sx133.wav",
                                               "dr2/fdml0/sx133.wav"]
    with pytest.raises(ValueError, match="not inside root"):
        kudio.convert_folder(files, tmp_path / "out2",
                             root=tmp_path / "timit" / "dr1")


def test_convert_folder_of_files_in_one_folder_stays_flat(wav_dir, tmp_path):
    result = kudio.convert_folder(sorted(wav_dir.glob("*.wav")), tmp_path / "o")
    assert all(p.parent == tmp_path / "o" for p in result.outputs)


# -- names that are free, and names that only look free -------------------------

def test_check_file_never_hands_back_an_occupied_name(tmp_path, sine):
    """A dotted name is a name, not a name plus an extension.

    Numbered through ``with_suffix``, 'take.v2.wav' would become 'take.wav' --
    the file belonging to the take next to it -- and the caller would write over
    it in the one mode that exists to leave existing files alone.
    """
    save_wave(tmp_path / "take.wav", sine, 16000)
    save_wave(tmp_path / "take.v2.wav", sine, 16000)

    chosen = Path(check_file(tmp_path / "take.v2.wav", rename=True))

    assert not chosen.exists(), "the name handed back has to be free"
    assert chosen != tmp_path / "take.wav", "that file is another recording"
    assert chosen.name.startswith("take.v2"), "and it has to be this one's name"


def test_check_file_logs_the_name_it_actually_chose(tmp_path, sine, caplog):
    """The INFO line is the only record of the rename, so it has to be true."""
    save_wave(tmp_path / "take.wav", sine, 16000)
    save_wave(tmp_path / "take.v2.wav", sine, 16000)

    with caplog.at_level(logging.INFO, logger="kudio.core.io"):
        chosen = check_file(tmp_path / "take.v2.wav", rename=True)

    renamed_to = [m.split("Renamed to: ")[1] for m in caplog.messages
                  if m.startswith("Renamed to: ")]
    assert renamed_to == [chosen]
    assert not Path(renamed_to[0]).exists()


def test_check_file_keeps_a_dotted_name_when_it_adds_the_suffix(tmp_path):
    """'take.v2' with no suffix is the clip's whole name; '.flac' is not."""
    assert check_file(tmp_path / "take.v2") == str(tmp_path / "take.v2.wav")
    assert check_file(tmp_path / "take.flac") == str(tmp_path / "take.wav")


def test_convert_folder_without_overwrite_leaves_the_existing_files_alone(tmp_path):
    """The whole point of ``overwrite=False``: nothing already there is lost.

    Two takes whose names differ only by a dotted part, converted into a
    folder that already holds both, must not end with the second one's
    audio under the first one's name.
    """
    from conftest import make_sine

    src = tmp_path / "raw"
    src.mkdir()
    out = tmp_path / "16k"
    out.mkdir()
    take, take_v2 = make_sine(freq=220.0), make_sine(freq=880.0)
    for folder in (src, out):                   # out/ is left over from a run
        save_wave(folder / "take.wav", take, 16000)
        save_wave(folder / "take.v2.wav", take_v2, 16000)

    result = kudio.convert_folder(src, out, overwrite=False)

    assert result.written == 2 and not result.failed
    kept, _ = file_load(out / "take.wav")
    assert np.corrcoef(kept, take)[0, 1] > 0.999, "take.wav is still take"
    kept_v2, _ = file_load(out / "take.v2.wav")
    assert np.corrcoef(kept_v2, take_v2)[0, 1] > 0.999
    assert len(list(out.glob("*.wav"))) == 4, "both conversions were written too"


# -- samples that are not numbers -----------------------------------------------

def _write_non_finite(path, bad=np.nan, count=10, sr=16000):
    """A one-second 220 Hz tone at 0.3 with *count* samples replaced by *bad*.

    Written straight through soundfile: ``save_wave`` refuses it, which is the
    point, and such files are on disks all the same.
    """
    y = 0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    y[1000:1000 + count] = bad
    sf.write(str(path), y.astype(np.float32), sr, subtype='FLOAT')
    return y


def test_save_wave_refuses_to_write_non_finite_samples(tmp_path, sine):
    """FLOAT keeps a NaN and an integer subtype turns it into a zero, which
    reads back as silence. Neither is a file anybody can use."""
    broken = sine.copy()
    broken[1000:1010] = np.nan
    broken[2000] = np.inf

    for subtype in ('FLOAT', 'PCM_16'):
        out = tmp_path / f"broken_{subtype}.wav"
        with pytest.raises(AudioIOError, match="not finite"):
            save_wave(out, broken, 16000, subtype=subtype)
        assert not out.exists(), "and nothing is left behind"


def test_save_wave_names_the_file_and_the_count(tmp_path, sine):
    broken = sine.copy()
    broken[:3] = np.nan

    with pytest.raises(AudioIOError) as excinfo:
        save_wave(tmp_path / "mix.wav", broken, 16000, subtype='FLOAT')

    message = str(excinfo.value)
    assert "mix.wav" in message
    assert "3 of" in message


def test_file_load_says_so_when_a_file_holds_nan(tmp_path):
    """Loading one is allowed -- you may be reading it to repair it -- but it
    is the last place anything can be said about it, so it is a warning that
    shows without any logging set up."""
    path = tmp_path / "take.wav"
    _write_non_finite(path)

    with pytest.warns(UserWarning, match="not finite") as caught:
        y, _ = file_load(path)

    assert np.count_nonzero(~np.isfinite(y)) == 10, "the samples come back as they are"
    assert "take.wav" in str(caught[0].message)


def test_audio_info_does_not_report_a_nan_file_as_silent(tmp_path):
    """``max(0.0, nan)`` keeps the 0.0, so the peak of a 0.3 tone with ten NaN
    samples in it would read as digital silence."""
    path = tmp_path / "take.wav"
    _write_non_finite(path)

    with pytest.warns(UserWarning, match="not finite"):
        info = kudio.audio_info(path)

    assert not np.isfinite(info.peak), "there is no largest sample here"
    assert info.frames == 16000, "the header is still readable"


# -- channels last, integer types, every PCM width -----------------------------

def _stereo(sr=16000, seconds=1.0):
    t = np.arange(int(sr * seconds)) / sr
    return np.stack([0.5 * np.sin(2 * np.pi * 220 * t),
                     0.25 * np.sin(2 * np.pi * 330 * t)], axis=1).astype(np.float32)


def test_resample_runs_along_the_frames_of_a_stereo_clip():
    """Along the last axis, where a resampler for (channels, frames) works, a
    (16000, 2) clip comes back (16000, 1)."""
    out = kudio.resample(_stereo(), 16000, 8000)
    assert out.shape == (8000, 2)
    assert np.max(np.abs(out[:, 1])) == pytest.approx(0.25, abs=0.01), "channels kept apart"


def test_resample_rounds_integer_audio_instead_of_truncating():
    y = np.round(10000 * np.sin(2 * np.pi * 50 * np.arange(800) / 8000)).astype(np.int16)
    out = kudio.resample(y, 8000, 16000)
    assert out.dtype == np.int16
    exact = kudio.resample(y.astype(np.float32), 8000, 16000)
    assert np.array_equal(out, np.round(exact).astype(np.int16))
    assert not np.array_equal(out, exact.astype(np.int16)), "nothing here to round"


#: what resample's res_type can name: soxr's five settings and scipy's two
#: resamplers, one of them under two names
RESAMPLERS = ('soxr_vhq', 'soxr_hq', 'soxr_mq', 'soxr_lq', 'soxr_qq', 'fft', 'scipy',
              'polyphase')


@pytest.mark.parametrize("res_type, floor_db", [
    ('soxr_vhq', -140), ('soxr_hq', -130), ('soxr_mq', -108), ('soxr_lq', -106),
    ('soxr_qq', -64), ('fft', -128), ('scipy', -128), ('polyphase', -57)])
@pytest.mark.parametrize("orig_sr, target_sr", [(16000, 44100), (48000, 16000), (44100, 16000)])
def test_a_resampled_sine_is_the_sine_at_the_other_rate(res_type, floor_db, orig_sr, target_sr):
    """Sample for sample, with the phase it had: one sample late, a 1 kHz sine
    differs from itself by -17 dB at 44.1 kHz and by -8 dB at 16 kHz. Away from
    the ends, which a filter runs past."""
    tone = {sr: (0.5 * np.sin(2 * np.pi * 1000.0 * np.arange(sr) / sr + 0.3)).astype(np.float32)
            for sr in (orig_sr, target_sr)}
    out = kudio.resample(tone[orig_sr], orig_sr, target_sr, res_type=res_type)
    inside = slice(target_sr // 10, -target_sr // 10)
    error = (out[:target_sr].astype(np.float64) - tone[target_sr])[inside]
    assert 10 * np.log10(np.mean(error ** 2) / 0.125 + 1e-30) < floor_db


@pytest.mark.parametrize("res_type", RESAMPLERS)
def test_every_resampler_gives_the_length_the_rates_give(res_type):
    for orig_sr, target_sr in ((16000, 8000), (8000, 16000), (44100, 16000), (48000, 8000)):
        for n in (1, 2, 5, 6, 7, 441, 1000, 1001):
            out = kudio.resample(np.ones(n, np.float32), orig_sr, target_sr, res_type=res_type)
            assert out.shape == (-(-n * target_sr // orig_sr),), (orig_sr, target_sr, n)
            assert out.dtype == np.float32 and np.isfinite(out).all()


#: from a rate of the 11025 Hz family to one of the 48 kHz family, n * (b / a)
#: in floating point comes out a hair over a whole number: 147 samples at 44.1
#: kHz are 160.00000000000003 at 48 kHz, where they are 160
ONE_TOO_MANY = [(a, b) for a in (11025, 22050, 44100, 88200, 176400)
                for b in (12000, 24000, 48000, 96000, 192000)]
NEVER = [(8000, 16000), (16000, 8000), (48000, 44100), (44100, 16000), (16000, 44100),
         (44100, 32000), (48000, 22050), (11025, 8000), (96000, 88200), (192000, 11025)]


@pytest.mark.parametrize("orig_sr, target_sr", ONE_TOO_MANY + NEVER)
@pytest.mark.parametrize("res_type", ['soxr_hq', 'soxr_qq', 'fft', 'polyphase'])
def test_a_second_is_a_second_at_the_other_rate(res_type, orig_sr, target_sr):
    """A second of 44.1 kHz is 48000 samples at 48 kHz, not 48001 with the last
    one zero, or with the Fourier method the whole second drawn out by one."""
    y = (0.5 * np.sin(2 * np.pi * 1000.0 * np.arange(orig_sr) / orig_sr)).astype(np.float32)
    out = kudio.resample(y, orig_sr, target_sr, res_type=res_type)
    assert out.shape == (target_sr,)
    want = 0.5 * np.sin(2 * np.pi * 1000.0 * np.arange(target_sr) / target_sr)
    inside = slice(target_sr // 10, -target_sr // 10)
    error_db = 10 * np.log10(np.mean((out - want)[inside] ** 2) / 0.125 + 1e-30)
    assert error_db < {'soxr_hq': -125, 'soxr_qq': -42, 'fft': -120, 'polyphase': -55}[res_type]


@pytest.mark.parametrize("orig_sr, target_sr", ONE_TOO_MANY + NEVER)
def test_a_length_is_the_one_the_rates_give_for_any_number_of_samples(orig_sr, target_sr):
    for n in list(range(2, 40)) + [146, 147, 148, 294, 441, 1470, 4410, 4411]:
        y = np.ones((n, 2), np.float32)
        wanted = (n * target_sr + orig_sr - 1) // orig_sr
        assert kudio.resample(y, orig_sr, target_sr).shape == (wanted, 2), n
        assert len(kudio.resample(y, orig_sr, target_sr, res_type='polyphase')) == wanted, n


#: what files come at, and the rates of 48 kHz and 44.1 kHz doubled and halved
RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000,
         176400, 192000, 352800, 384000)


@pytest.mark.parametrize("orig_sr", RATES + (22254.5,))
def test_the_length_a_clip_comes_to_is_known_before(orig_sr):
    """What a run is checked by before anything is written, from a header alone,
    is the length that comes out: from every rate to every other, in whole numbers
    however they are given and in others."""
    from kudio.core.io import _resampled_length
    for target_sr in RATES + (22254.5,):
        for n in (1, 2, 3, 100, 146, 147, 148, 160, 441, 999, 1000, 1001, 4410):
            got = _resampled_length(n, orig_sr, target_sr)
            assert isinstance(got, int)
            for kind in (float, np.int64, np.float64):
                if float(orig_sr).is_integer() and float(target_sr).is_integer():
                    assert _resampled_length(n, kind(orig_sr), kind(target_sr)) == got
            for res_type in ('soxr_hq', 'soxr_qq'):
                out = kudio.resample(np.ones(n, np.float32), orig_sr, target_sr,
                                     res_type=res_type)
                assert len(out) == got, (orig_sr, target_sr, n, res_type)


TOO_MANY = (r"17000 samples from 1 to 16000 Hz would be 272000000, 16000 times as many and 1\.1 GB "
            r"as 32-bit floats\. Rates that far apart mostly mean that one is in kHz or that a "
            r"file's header is damaged\. If both are right, resample a part at a time")


@pytest.mark.parametrize("res_type", RESAMPLERS)
def test_a_clip_is_not_taken_up_to_more_than_there_can_be_a_use_for(monkeypatch, res_type):
    """A minute whose header has 16 for 16000 came to 3.8 GB, and an hour to 230."""
    monkeypatch.setattr(audio_io, "_at_rate", lambda *args: pytest.fail("it was begun"))
    for y in (np.zeros(17000), np.zeros((8500, 2), np.int16)):
        with pytest.raises(ValueError, match=rf"^resample\(\): {TOO_MANY}$"):
            kudio.resample(y, 1, 16000, res_type=res_type)


def test_what_goes_far_up_or_is_long_is_resampled(monkeypatch):
    """It takes both: sensor data goes 160 times up, and a day at 8 kHz is four thousand
    million samples at 48 kHz."""
    assert len(kudio.resample(np.zeros(1000), 100, 16000)) == 160000
    audio_io._check_growth(24 * 3600 * 8000, 8000, 48000)
    monkeypatch.setattr(audio_io, "_MOST_SAMPLES", 49 * 100)
    assert len(kudio.resample(np.zeros(100), 1000, 49000)) == 4900
    assert len(kudio.resample(np.zeros(200), 1000, 48000)) == 9600
    with pytest.raises(ValueError, match="4949, 49 times as many"):
        kudio.resample(np.zeros(101), 1000, 49000)


def test_a_file_whose_header_has_another_rate_is_named(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(str(path), np.zeros(17000), 1)
    refused = rf"a\.wav \({TOO_MANY}\)$"
    with pytest.raises(kudio.AudioIOError, match=refused):
        file_load(path, sr=16000)
    result = kudio.convert_folder(str(tmp_path), tmp_path / "out", sr=16000)
    assert not result.written and len(result.failed) == 1
    with pytest.raises(ValueError, match=rf"^save_wave\(\): {TOO_MANY}$"):
        save_wave(tmp_path / "b.wav", np.zeros(17000), 1, d_sample=16000)
    assert not (tmp_path / "b.wav").exists()


def test_rates_that_share_nothing_take_no_polyphase_filter(monkeypatch):
    """1000003 and 16000 Hz: 20 million samples of filter, 1.3 GB, for a clip of any length."""
    y = np.zeros(1000)
    with pytest.raises(ValueError, match=r"^resample\(\): res_type='polyphase' from 1000003 to "
                                         r"16000 Hz takes a filter of 20000061 samples, because "
                                         r"the two rates have no larger common measure than 1 Hz"):
        kudio.resample(y, 1000003, 16000, res_type='polyphase')
    assert len(kudio.resample(y, 1000003, 16000)) == 16
    monkeypatch.setattr(audio_io, "_MOST_POLYPHASE", 441)
    assert len(kudio.resample(y, 44100, 16000, res_type='polyphase')) == 363
    with pytest.raises(ValueError, match="filter of 8841 samples"):
        kudio.resample(y, 44200, 16000 + 100, res_type='polyphase')


@pytest.mark.parametrize("res_type", ['kaiser_best', 'kaiser_fast', 'sinc_best', 'linear',
                                      'soxr', 'SOXR_HQ', '', None, 3, ['soxr_hq']], ids=repr)
@pytest.mark.parametrize("target_sr", [8000, 16000])
def test_a_resampler_there_is_not_is_refused_by_name(sine, res_type, target_sr):
    """At the rate the clip is at too, where nothing would have been resampled
    and the name never looked at."""
    with pytest.raises(ValueError) as caught:
        kudio.resample(sine, 16000, target_sr, res_type=res_type)
    assert str(caught.value) == (f"resample(): res_type has to be one of "
                                 f"{', '.join(RESAMPLERS)}, got {res_type!r}")


def test_polyphase_needs_whole_rates(sine):
    with pytest.raises(ValueError) as caught:
        kudio.resample(sine, 22254.5, 16000, res_type='polyphase')
    assert str(caught.value) == ("resample(): res_type='polyphase' takes whole rates, got "
                                 "22254.5 and 16000")
    assert len(kudio.resample(sine, 16000.0, 8000.0, res_type='polyphase')) == 8000


@pytest.mark.parametrize("res_type", ['soxr_hq', 'fft', 'polyphase'])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e39])
def test_samples_that_are_not_finite_are_not_resampled(res_type, bad):
    """One of them becomes a whole filter length of them, or with the Fourier
    method every sample there is. 1e39 is finite in float64 and inf in the
    float32 the work is done in: it is refused for its size, not called NaN or
    inf."""
    y = np.full((1000, 2), 0.25)
    y[10:13, 1] = bad
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # the error says it all
        with pytest.raises(ValueError) as caught:
            kudio.resample(y, 16000, 8000, res_type=res_type)
    assert str(caught.value) == (
        "resample(): the samples go as high as 1e+39, and float32, which it works in, holds "
        "3.4e+38 at most; audio runs from -1 to 1" if bad == 1e39 else
        "resample(): 3 of 2000 sample(s) are not finite (NaN or inf); repair the clip first")


@pytest.mark.parametrize("y, shape", [(np.zeros((4, 4, 4)), "(4, 4, 4)"), (0.5, "()"),
                                      (np.float32(1), "()")], ids=repr)
def test_what_is_neither_a_clip_nor_channels_is_not_resampled(y, shape):
    with pytest.raises(ValueError) as caught:
        kudio.resample(y, 16000, 8000)
    assert str(caught.value) == (f"resample(): expected (frames,) or (frames, channels), got "
                                 f"shape {shape}")


def test_resampling_leaves_its_input_alone(sine):
    for y in (sine, np.stack([sine, sine], axis=1), np.asfortranarray(np.stack([sine, sine], 1)),
              (sine * 20000).astype(np.int16)):
        before = y.copy()
        for res_type in RESAMPLERS:
            out = kudio.resample(y, 16000, 8000, res_type=res_type)
            assert np.array_equal(y, before) and not np.shares_memory(out, y)


def test_save_wave_resamples_a_stereo_clip_along_its_frames(tmp_path):
    path = tmp_path / "st.wav"
    save_wave(path, _stereo(), 16000, d_sample=8000)
    info = sf.info(str(path))
    assert (info.channels, info.frames, info.samplerate) == (2, 8000, 8000)


@pytest.mark.parametrize("dtype, value, expected", [
    (np.int16, 16384, 0.5),
    (np.int32, 2 ** 30, 0.5),
    (np.uint8, 192, 0.5),
    (np.uint8, 128, 0.0),
])
def test_save_wave_scales_each_integer_type_by_its_own_full_scale(tmp_path, dtype, value, expected):
    """Divided by 32768 whatever its type, half-scale int32 would come out
    clipped at full scale and uint8 200 as 0.006."""
    path = tmp_path / "int.wav"
    save_wave(path, np.full(100, value, dtype=dtype), 16000, subtype='FLOAT')
    y, _ = sf.read(str(path))
    assert y[0] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("subtype, bits", [("PCM_24", 24), ("PCM_U8", 8), ("PCM_32", 32)])
def test_every_pcm_width_is_rounded_not_floored(tmp_path, subtype, bits):
    """Left to libsndfile's flooring, PCM_24 and PCM_U8 would average a third
    and a half of a step low."""
    # float32, which is what save_wave works in below DOUBLE
    y = np.random.default_rng(0).uniform(-0.9, 0.9, 20000).astype(np.float32)
    path = tmp_path / f"{subtype}.wav"
    save_wave(path, y, 16000, subtype=subtype)
    back, _ = sf.read(str(path), dtype='float64')
    step = 2.0 ** -(bits - 1)
    error = back - y.astype(np.float64)
    assert abs(np.mean(error)) < 0.05 * step
    assert np.max(np.abs(error)) <= 0.5 * step + 1e-12


def test_double_keeps_float64(tmp_path):
    path = tmp_path / "d.wav"
    save_wave(path, np.full(10, 0.1, dtype=np.float64), 16000, subtype='DOUBLE')
    y, _ = sf.read(str(path), dtype='float64')
    assert y[0] == 0.1


def test_a_refused_write_leaves_no_folder_behind(tmp_path):
    target = tmp_path / "new" / "sub" / "x.wav"
    with pytest.raises(AudioIOError):
        save_wave(target, np.array([0.0, np.nan]), 16000)
    assert not (tmp_path / "new").exists()


def test_a_bad_rate_is_a_bad_call_not_a_bad_file(wav_file):
    with pytest.raises(ValueError, match="positive whole rate"):
        file_load(wav_file, sr=0)


def test_check_input_ignores_the_case_of_the_suffix(tmp_path, sine):
    folder = tmp_path / "rec"
    folder.mkdir()
    sf.write(str(folder / "ZOOM0001.WAV"), sine, 16000)
    sf.write(str(folder / "b.wav"), sine, 16000)
    found, _ = check_input(folder)
    assert sorted(p.name for p in found) == ["ZOOM0001.WAV", "b.wav"]
    found, rejected = check_input(str(folder / "ZOOM0001.WAV"))
    assert len(found) == 1 and not rejected
    # and what check_input finds, load_waves loads
    assert len(load_waves(folder)) == 2


def test_a_list_is_read_as_utf8(tmp_path, sine):
    folder = tmp_path / "錄音"
    folder.mkdir()
    sf.write(str(folder / "一.wav"), sine, 16000)
    listing = tmp_path / "list.txt"
    listing.write_bytes(("﻿" + str(folder / "一.wav") + "\n").encode("utf-8"))
    found, rejected = check_input(listing)
    assert [p.name for p in found] == ["一.wav"] and not rejected


def test_check_file_takes_a_trailing_separator_as_a_folder(tmp_path):
    out = check_file(str(tmp_path / "newdir") + "/")
    assert Path(out) == tmp_path / "newdir" / "unknown.wav"


def test_convert_folder_counts_what_it_could_not_use(tmp_path, sine):
    good = tmp_path / "a.wav"
    sf.write(str(good), sine, 16000)
    result = kudio.convert_folder([good, tmp_path / "typo.wav"], tmp_path / "out")
    assert (result.written, result.total, len(result.failed)) == (1, 2, 1)
    assert "not an existing .wav file" in result.failed[0][1]


def test_convert_folder_does_not_feed_on_its_own_output(tmp_path, sine):
    src = tmp_path / "src"
    src.mkdir()
    sf.write(str(src / "a.wav"), sine, 16000)
    for _ in range(2):
        result = kudio.convert_folder(src, src / "out", overwrite=True)
        assert result.total == 1
    assert not (src / "out" / "out").exists()


def test_an_empty_file_is_not_blamed_on_trimming(tmp_path):
    empty = tmp_path / "empty.wav"
    sf.write(str(empty), np.zeros(0), 16000)
    result = kudio.convert_folder(empty, tmp_path / "out")
    assert "no samples" in result.failed[0][1]


def test_copy_waves_keeps_two_files_of_one_name(tmp_path, sine):
    for talker in ("a", "b"):
        (tmp_path / talker).mkdir()
        sf.write(str(tmp_path / talker / "sx133.wav"), sine, 16000)
    copied = copy_waves(tmp_path / "flat", [tmp_path / "a", tmp_path / "b"])
    assert sorted(p.name for p in copied) == ["sx133.wav", "sx1332.wav"]


def test_load_waves_says_when_there_was_nothing_to_load(tmp_path):
    with pytest.raises(AudioIOError, match="no audio files"):
        load_waves(tmp_path, std_len=True)


def test_audio_info_treats_an_array_like_a_file():
    y = 0.3 * np.ones(100)
    assert kudio.audio_info(y, sr=16000, peak=False).peak is None
    y[5] = np.inf
    with pytest.warns(UserWarning, match="not finite"):
        assert np.isnan(kudio.audio_info(y, sr=16000).peak)


# -- names with brackets, and every folder reader alike ------------------------
def test_check_path_lists_rather_than_globs(tmp_path):
    """[1] is a glob character class: globbed, runs/exp[1] would not see its own
    runs/exp[1]2 and would hand that folder back as if it were free."""
    (tmp_path / "exp[1]").mkdir()
    (tmp_path / "exp[1]2").mkdir()
    free = Path(check_path(tmp_path / "exp[1]"))
    assert free.name == "exp[1]3" and not free.exists()


def test_load_audio_collects_what_check_input_collects(tmp_path, sine):
    sf.write(str(tmp_path / "ZOOM0001.WAV"), sine, 16000)
    sf.write(str(tmp_path / "b.wav"), sine, 16000)
    assert list(kudio.LoadAudio(tmp_path)) == check_input(tmp_path)[0]


# -- a rate is a positive number, and a file's a whole one -----------------------

#: everything in kudio.core.io that is given a rate: the call, with *f* a 1 s
#: 16 kHz file, *y* its samples and *out* a folder that is not there yet; the
#: argument; whether None is one of its values; and whether it has to be whole
RATED = {
    'file_load': (lambda f, y, out, sr: file_load(f, sr=sr), 'sr', True, True),
    # a short one: taken as 1 Hz it would come back 8000 times as long
    'resample from': (lambda f, y, out, sr: kudio.resample(y[:160], sr, 8000),
                      'orig_sr', False, False),
    'resample to': (lambda f, y, out, sr: kudio.resample(y, 8000, sr),
                    'target_sr', False, False),
    'audio_info': (lambda f, y, out, sr: kudio.audio_info(y, sr=sr), 'sr', False, True),
    'save_wave': (lambda f, y, out, sr: save_wave(out / "a.wav", y, sr), 'sr', False, True),
    'save_wave resampling': (
        lambda f, y, out, sr: save_wave(out / "a.wav", y, 8000, d_sample=sr),
        'd_sample', True, True),
    'convert_folder': (lambda f, y, out, sr: kudio.convert_folder(f, out, sr=sr),
                       'sr', True, True),
    'enhance_folder': (lambda f, y, out, sr: kudio.enhance_folder(f, out, sr=sr),
                       'sr', True, True),
}

NOT_A_RATE = [True, False, np.True_, np.array(True), '16000', b'16000', bytearray(b'16000'),
              float('nan'), float('inf'), float('-inf'), 0, 0.0, -1, 16000 + 0j,
              np.complex128(16000), [16000], np.array([16000])]

REFUSED = [(name, value) for name, (_, _, optional, whole) in RATED.items()
           for value in NOT_A_RATE + [16000.5] * whole + [None] * (not optional)]


@pytest.mark.parametrize("name, value", [
    pytest.param(n, v, id=f"{n}-{v!r}") for n, v in REFUSED])
def test_what_is_not_a_rate_is_refused(wav_file, sine, tmp_path, name, value):
    """Unchecked, True would go in as 1 Hz and come back as 1 sample a second,
    16000.5 would come back labelled 16000, and nan and inf would be blamed on
    the file."""
    call, argument, optional, whole = RATED[name]
    out = tmp_path / "out"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as caught:
            call(wav_file, sine, out, value)
    if name == 'audio_info' and value is None:
        assert str(caught.value) == "audio_info(): an array of samples needs sr="
    else:
        assert str(caught.value) == (f"{name.split()[0]}(): {argument} must be a positive "
                                     f"{'whole ' * whole}rate{' or None' * optional}, "
                                     f"got {value!r}")
    assert not out.exists(), "a mistake in the call leaves nothing behind"


@pytest.mark.parametrize("value", [16000.0, np.int32(16000), np.float64(16000.0),
                                   np.array(16000), Fraction(16000), Decimal(16000)], ids=repr)
@pytest.mark.parametrize("name", RATED)
def test_a_whole_rate_of_any_type_is_that_rate(wav_file, sine, tmp_path, name, value):
    call = RATED[name][0]

    def outcome(sr, folder):
        result = call(wav_file, sine, tmp_path / folder, sr)
        written = {p.name: p.read_bytes() for p in (tmp_path / folder).glob("*.wav")}
        if isinstance(result, tuple):                            # file_load
            return result[0].tolist(), result[1], type(result[1])
        if isinstance(result, np.ndarray):                       # resample
            return result.tolist()
        if isinstance(result, kudio.AudioInfo):
            return result, type(result.sr)
        return written

    assert outcome(value, "given") == outcome(16000, "int")


@pytest.mark.parametrize("value", [22254.5, np.float32(22254.5), Fraction(244800, 11),
                                   Decimal("22254.5")], ids=repr)
def test_an_array_can_be_at_a_rate_that_is_not_whole(sine, value):
    """The sound chip of the first Macintosh ran at 22254.5 Hz. No file can be
    at such a rate; what was recorded at it still has to be resampled from it."""
    out = kudio.resample(sine, value, 8000)
    assert len(out) == int(np.ceil(len(sine) * 8000 / float(value)))
    assert len(kudio.resample(out, 8000, value)) == pytest.approx(len(sine), abs=2)


# -- a shape no file can hold --------------------------------------------------

@pytest.mark.parametrize("shape", [(), (10, 2, 2), (1, 1, 16000), (100, 0), (1025, 1025)], ids=repr)
@pytest.mark.parametrize("d_sample", [None, 8000])
def test_a_shape_no_file_can_hold_leaves_the_file_alone(tmp_path, sine, shape, d_sample):
    """libsndfile opened the file first, which empties it, and looked at the
    samples then."""
    path = tmp_path / "a.wav"
    save_wave(path, sine, 16000)
    before = path.read_bytes()
    with pytest.raises(ValueError) as caught:
        save_wave(path, np.zeros(shape), 16000, d_sample=d_sample)
    assert str(caught.value) == (f"save_wave(): writes (frames,) or (frames, channels) with 1 to "
                                 f"1024 channels, got shape {shape}")
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        save_wave(tmp_path / "new" / "a.wav", np.zeros(shape), 16000)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("shape", [(0,), (0, 2), (4, 1), (1024, 1024)], ids=repr)
def test_every_shape_a_file_can_hold_is_written(tmp_path, shape):
    save_wave(tmp_path / "a.wav", np.zeros(shape), 16000)
    info = sf.info(str(tmp_path / "a.wav"))
    assert (info.frames, info.channels) == (shape[0], 1 if len(shape) == 1 else shape[1])


@contextlib.contextmanager
def _held(path, share):
    """*path* open to another program on Windows, which shares it with nobody
    (0) or lets it be read (1)."""
    import ctypes
    from ctypes import wintypes
    create = ctypes.windll.kernel32.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    # read access, and the file has to exist
    handle = create(str(path), 0x80000000, share, None, 3, 0x80, None)
    try:
        yield
    finally:
        ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(handle))


# -- a write that fails --------------------------------------------------------

#: a file of each kind, and what cannot be written in its place: the extension,
#: the subtype, then the shape and the rate
REFUSED_BY_LIBSNDFILE = {
    'nine channels of FLAC': ('flac', 'PCM_16', (100, 9), 16000),
    'three channels of MP3': ('mp3', 'MPEG_LAYER_III', (100, 3), 16000),
    'FLAC at 1 MHz': ('flac', 'PCM_16', (100,), 1000000),
    'Vorbis in a WAV': ('wav', 'VORBIS', (100,), 16000),
    'float in a FLAC': ('flac', 'FLOAT', (100,), 16000),
    # written where they go, under their own name, these left the file at 0 bytes
    'two channels of SVX': ('svx', 'PCM_16', (100, 2), 16000),
    'SVX at 96 kHz': ('svx', 'PCM_16', (100,), 96000),
    'DWVW in an AIFF': ('aiff', 'DWVW_16', (100,), 8000),
}


def _there(tmp_path, sine, extension):
    """A file worth keeping, alone in its folder."""
    path = tmp_path / f"take.{extension}"
    save_wave(path, sine, 16000, subtype='MPEG_LAYER_III' if extension == 'mp3' else 'PCM_16')
    return path, path.read_bytes()


@pytest.mark.parametrize("extension, container", [("ogg", "OGG"), ("mp3", "MP3")])
def test_a_format_without_pcm_16_is_written_in_its_own_subtype(tmp_path, sine, extension,
                                                               container):
    if container not in sf.available_formats():
        pytest.skip(f"this libsndfile writes no {container}")
    path = tmp_path / f"take.{extension}"
    save_wave(path, sine, 16000)
    assert sf.info(str(path)).subtype == sf.default_subtype(container)


@pytest.mark.parametrize("extension, container, sr, held", [
    ("wve", "WVE", 16000, 8000), ("xi", "XI", 16000, 44100), ("htk", "HTK", 44100, 44247),
    ("sds", "SDS", 44100, 44101), ("svx", "SVX", 96000, 30464)])
def test_a_format_that_cannot_hold_the_rate_is_refused_and_the_file_kept(tmp_path, extension,
                                                                       container, sr, held):
    """A 16 kHz clip written as .wve got a header of 8 kHz and played at half
    its speed, with nothing said."""
    if container not in sf.available_formats():
        pytest.skip(f"this libsndfile writes no {container}")
    path = tmp_path / f"tone.{extension}"
    path.write_bytes(b"what was there")
    tone = 0.1 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    with pytest.raises(AudioIOError) as caught:
        save_wave(path, tone, sr)
    assert str(caught.value) == (
        f"Could not write audio file: {path} ({container} holds the rate as {held} Hz, not "
        f"the {sr} Hz of the clip, which would play at {held} Hz; "
        f"resample it to a rate {container} holds or write another format)")
    assert path.read_bytes() == b"what was there"
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


@pytest.mark.parametrize("extension", ["au", "snd", "AU"])
def test_a_text_file_named_au_is_no_audio(tmp_path, extension):
    """libsndfile read it as 8 kHz mu-law without a header, and it came back
    as noise with nothing said."""
    path = tmp_path / f"notes.{extension}"
    path.write_text("this is not audio, only text\n" * 20)
    why = (f"there is no AU header at its start, so it is not a valid .{extension.lower()} "
           f"file; libsndfile would read it as 8 kHz mu-law without one")
    with pytest.raises(AudioIOError) as caught:
        kudio.file_load(path)
    assert str(caught.value) == f"Could not load audio file: {path} ({why})"
    with pytest.raises(AudioIOError) as caught:
        kudio.audio_info(path)
    assert str(caught.value) == f"Could not read audio header: {path} ({why})"
    real = tmp_path / "real.au"
    save_wave(real, np.zeros(100), 8000)
    real = real.rename(tmp_path / f"real.{extension}")      # save_wave writes no .snd
    assert kudio.file_load(real, sr=None)[1] == 8000


@pytest.mark.parametrize("extension, subtype, channels, sr, n", [
    ("sds", None, 1, 22050, 5512), ("sds", "PCM_24", 1, 16000, 4000),
    ("paf", "PCM_24", 6, 8000, 2000), ("paf", "PCM_24", 3, 8000, 2000)])
def test_samples_libsndfile_writes_wrong_are_refused(tmp_path, extension, subtype, channels,
                                                    sr, n):
    """libsndfile 1.2.2 writes these off by up to 0.8 and says nothing."""
    path = tmp_path / f"take.{extension}"
    path.write_bytes(b"what was there")
    y = np.stack([0.4 * np.sin(2 * np.pi * (300 + 50 * c) * np.arange(n) / sr)
                  for c in range(channels)], 1)
    with pytest.raises(AudioIOError, match=r"with samples off by up to "):
        save_wave(path, y if channels > 1 else y[:, 0], sr, subtype=subtype)
    assert path.read_bytes() == b"what was there"
    save_wave(tmp_path / "fine.paf", y, sr)                 # 16 bits it gets right


def test_a_container_written_by_name_lands_whole_and_alone(tmp_path):
    """SD2 writes its resource fork beside it, ._name; both arrive."""
    if "SD2" not in sf.available_formats():
        pytest.skip("this libsndfile writes no SD2")
    path = tmp_path / "take.sd2"
    path.write_bytes(b"what was there")
    save_wave(path, 0.1 * np.ones(100), 44100)
    assert sf.info(str(path)).samplerate == 44100
    assert sorted(p.name for p in tmp_path.iterdir()) == ["._take.sd2", "take.sd2"]


#: what libsndfile 1.2 refuses to write and says no more of than "Format not
#: recognised.": the extension, the subtype, the channels, the rate, and what
#: is said instead
NOT_WRITTEN = [
    ("svx", None, 2, 16000, "SVX PCM_16 with 2 channels; it writes it with 1 channel"),
    ("sds", "PCM_24", 2, 16000, "SDS PCM_24 with 2 channels; it writes it with 1 channel"),
    ("htk", None, 2, 16000, "HTK PCM_16 with 2 channels; it writes it with 1 channel"),
    ("wve", None, 2, 8000, "WVE ALAW with 2 channels; it writes it with 1 channel"),
    ("xi", None, 2, 44100, "XI DPCM_16 with 2 channels; it writes it with 1 channel"),
    ("wav", "GSM610", 2, 8000, "WAV GSM610 with 2 channels; it writes it with 1 channel"),
    ("au", "G721_32", 2, 8000, "AU G721_32 with 2 channels; it writes it with 1 channel"),
    # DWVW in any format is refused before this: test_dwvw_is_refused_in_any_format
    ("wav", "NMS_ADPCM_16", 2, 8000,
     "WAV NMS_ADPCM_16 with 2 channels; it writes it with 1 channel"),
    ("raw", "vox_adpcm", 2, 8000, "RAW VOX_ADPCM with 2 channels; it writes it with 1 channel"),
    ("wav", "IMA_ADPCM", 3, 16000,
     "WAV IMA_ADPCM with 3 channels; it writes it with up to 2 channels"),
    ("w64", "MS_ADPCM", 3, 16000,
     "W64 MS_ADPCM with 3 channels; it writes it with up to 2 channels"),
    ("voc", None, 3, 16000, "VOC PCM_16 with 3 channels; it writes it with up to 2 channels"),
    ("avr", None, 3, 16000, "AVR PCM_16 with 3 channels; it writes it with up to 2 channels"),
    ("mpc2k", None, 3, 16000,
     "MPC2K PCM_16 with 3 channels; it writes it with up to 2 channels"),
    ("mp3", "MPEG_LAYER_III", 3, 16000,
     "MP3 MPEG_LAYER_III with 3 channels; it writes it with up to 2 channels"),
    ("flac", None, 9, 16000, "FLAC PCM_16 with 9 channels; it writes it with up to 8 channels"),
    ("ogg", "OPUS", 256, 48000,
     "OGG OPUS with 256 channels; it writes it with up to 255 channels"),
    ("ircam", None, 257, 16000,
     "IRCAM PCM_16 with 257 channels; it writes it with up to 256 channels"),
]


@pytest.mark.parametrize("extension, subtype, channels, sr, said", NOT_WRITTEN,
                         ids=[f"{c} of {e} {s or ''}".strip()
                              for e, s, c, _, _ in NOT_WRITTEN])
def test_what_libsndfile_does_not_write_is_said(tmp_path, extension, subtype, channels, sr,
                                                said):
    """All libsndfile says is "Format not recognised.", of SVX among them."""
    if said.split()[0] not in sf.available_formats():
        pytest.skip(f"this libsndfile writes no {said.split()[0]}")
    path = tmp_path / f"take.{extension}"
    path.write_bytes(b"what was there")
    with pytest.raises(AudioIOError) as caught:
        save_wave(path, np.zeros((channels + 100, channels)), sr, subtype=subtype)
    assert str(caught.value) == (f"Could not write audio file: {path} (libsndfile does "
                                 f"not write {said})")
    assert path.read_bytes() == b"what was there"
    assert list(tmp_path.iterdir()) == [path]


def test_a_format_written_with_no_count_of_channels_is_said_with_its_rate(tmp_path,
                                                                         monkeypatch):
    import kudio.core.io as io
    monkeypatch.setattr(io, "_channels_written", lambda *a: 0)
    with pytest.raises(AudioIOError, match=r"\(libsndfile does not write SVX PCM_16 with 2 "
                                           r"channels at 16000 Hz\)$"):
        save_wave(tmp_path / "take.svx", np.zeros((100, 2)), 16000)


@pytest.mark.parametrize("channels, sr, d_sample, said", [
    (256, 16000, None, "with 256 channels; it writes it with up to 255 channels"),
    (1, 200001, None, "at 200001 Hz; it writes it at up to 200000 Hz"),
    (1, 16000, 384000, "at 384000 Hz; it writes it at up to 200000 Hz"),
], ids=["256 channels", "200001 Hz", "resampled to 384 kHz"])
def test_vorbis_that_crashes_libsndfile_is_refused_before_it(tmp_path, channels, sr,
                                                             d_sample, said):
    """libsndfile 1.2.0 and 1.2.2 stop the program on either, instead of an
    error. Run in a process of its own, so that on a tree without the check it
    is that process that ends."""
    path = tmp_path / "take.ogg"
    path.write_bytes(b"what was there")
    code = ("import numpy as np; from kudio import save_wave\n"
            f"save_wave({str(path)!r}, np.zeros(({channels} + 100, {channels})), {sr}, "
            f"d_sample={d_sample})")
    here = os.path.dirname(os.path.dirname(kudio.__file__))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": here})
    assert done.returncode == 1, done.stderr[-500:]
    assert done.stderr.rstrip().splitlines()[-1] == (
        f"kudio.exceptions.AudioIOError: Could not write audio file: {path} (libsndfile "
        f"does not write OGG VORBIS {said})")
    assert path.read_bytes() == b"what was there"


def test_long_vorbis_is_written(tmp_path):
    """libvorbis puts all it is given at first on the stack, and 30 s end the program on
    Windows. In a process of its own, for that is the one that would end."""
    path = tmp_path / "take.ogg"
    code = ("import numpy as np; import kudio\n"
            f"kudio.save_wave({str(path)!r}, 0.1 * np.random.rand(30 * 44100, 2), 44100)")
    here = os.path.dirname(os.path.dirname(kudio.__file__))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": here})
    assert done.returncode == 0, (done.returncode, done.stderr[-500:])
    info = kudio.audio_info(path)
    assert (info.frames, info.channels, info.subtype) == (30 * 44100, 2, 'VORBIS')


def test_short_vorbis_is_written_at_once(tmp_path):
    """In parts its first 256 samples may come out a little different."""
    y = 0.1 * np.random.default_rng(0).standard_normal((400000, 2)).astype(np.float32)
    path, plain = tmp_path / "take.ogg", tmp_path / "plain.ogg"
    for n in (2 ** 18, len(y)):
        save_wave(path, y[:n], 44100)
        sf.write(str(plain), y[:n], 44100, 'VORBIS')
        got, expected = file_load(path, mono=False)[0], file_load(plain, mono=False)[0]
        first = 0 if n == 2 ** 18 else 256
        assert len(got) == n and np.array_equal(got[first:], expected[first:])


def test_vorbis_at_the_most_it_takes_is_written(tmp_path):
    save_wave(tmp_path / "many.ogg", 0.1 * np.ones((1000, 255)), 16000)
    save_wave(tmp_path / "fast.ogg", 0.1 * np.ones(4000), 200000)
    assert sf.info(str(tmp_path / "many.ogg")).channels == 255
    assert sf.info(str(tmp_path / "fast.ogg")).samplerate == 200000


def _sd2():
    if "SD2" not in sf.available_formats():
        pytest.skip("this libsndfile writes no SD2")


def _failing(monkeypatch, *which):
    """io._replace, failing on the calls counted in *which* from 1."""
    import kudio.core.io as io
    replace, calls = io._replace, []

    def counted(source, target):
        calls.append(target)
        if len(calls) in which:
            raise OSError(5, "Input/output error")
        replace(source, target)
    monkeypatch.setattr(io, "_replace", counted)
    return calls


@pytest.mark.parametrize("there", [True, False], ids=["over a pair", "where none was"])
def test_sd2_whose_second_file_cannot_go_puts_the_first_back(tmp_path, sine, monkeypatch,
                                                             there):
    _sd2()
    path = tmp_path / "take.sd2"
    before = {}
    if there:
        save_wave(path, sine, 16000)
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
        assert sorted(before) == ["._take.sd2", "take.sd2"]
    _failing(monkeypatch, 2)
    with pytest.raises(AudioIOError, match=r"\(Input/output error\)$"):
        save_wave(path, -sine, 22050)       # ._take.sd2 holds the rate, not the samples
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_sd2_whose_first_file_cannot_be_put_back_says_so(tmp_path, sine, monkeypatch):
    _sd2()
    path = tmp_path / "take.sd2"
    save_wave(path, sine, 16000)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    calls = _failing(monkeypatch, 2, 3)
    with pytest.raises(AudioIOError) as caught:
        save_wave(path, -sine, 22050)
    first = calls[0]
    assert str(caught.value) == (
        f"Could not write audio file: {path} ([Errno 5] Input/output error; {first} stays "
        f"the new file, since putting it back failed as well ([Errno 5] Input/output error))")
    after = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    name = os.path.basename(first)
    (other,) = set(before) - {name}
    assert after[name] != before[name] and after[other] == before[other]


@pytest.mark.parametrize("extension", ["svx", "sd2"])
def test_a_file_written_by_name_keeps_the_permissions_there(tmp_path, sine, monkeypatch,
                                                            extension):
    """On Windows a file that may not be written is not replaced at all, and
    the mode is otherwise the same for every file, so it is the call to chmod
    that is looked for there."""
    if extension == "sd2":
        _sd2()
    path, _ = _there(tmp_path, sine, extension)
    if os.name != 'nt':
        path.chmod(0o640)
    mode = path.stat().st_mode & 0o7777
    given, chmod = [], os.chmod

    def seen(name, m, *args, **kwargs):
        given.append((os.path.basename(name), m))
        return chmod(name, m, *args, **kwargs)
    monkeypatch.setattr(os, "chmod", seen)
    save_wave(path, -sine, 16000)
    assert (path.name, mode) in given
    assert path.stat().st_mode & 0o7777 == mode


@pytest.mark.skipif(os.name != 'nt', reason="only Windows keeps a file that is open")
@pytest.mark.parametrize("extension", ["svx", "sd2"])
def test_a_file_written_by_name_that_is_open_elsewhere_is_overwritten(tmp_path, sine,
                                                                      extension):
    if extension == "sd2":
        _sd2()
    path, before = _there(tmp_path, sine, extension)
    apart = tmp_path / "apart" / path.name
    apart.parent.mkdir()
    save_wave(apart, -sine, 16000)
    with open(path, 'rb'):
        save_wave(path, -sine, 16000)
    assert path.read_bytes() == apart.read_bytes() != before
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == sorted(
        p.name for p in apart.parent.iterdir())


def test_an_empty_path_is_not_the_folder_this_runs_in(capsys):
    """kudio info \"\" said: Could not read audio header: . (it is a folder)."""
    with pytest.raises(AudioIOError) as refused:
        kudio.audio_info("")
    assert str(refused.value) == "Could not read audio header: '' (the path is empty)"
    from kudio.cli import main
    assert main(["info", ""]) == 2
    assert capsys.readouterr().err == ("kudio info: Could not read audio header: '' "
                                       "(the path is empty)\n")


# -- a path given as '' --------------------------------------------------------

#: '' is '.' to Path, the folder this runs in; every call that takes a path
#: refuses it in the words it has for a file that is not there. The call, run
#: in a folder holding src/a.wav and noise/n.wav, the error and what it says
NOT_FILE = "[Errno 2] No such file or directory: '' (the path is empty)"
EMPTY_PATHS = {
    'file_load': (lambda: file_load(''), AudioIOError,
                  "Could not load audio file: '' (the path is empty)"),
    'audio_info': (lambda: kudio.audio_info(''), AudioIOError,
                   "Could not read audio header: '' (the path is empty)"),
    'save_wave': (lambda: save_wave('', np.zeros(100), 16000), AudioIOError,
                  "Could not write audio file: '' (the path is empty)"),
    'load_wave': (lambda: kudio.load_wave(''), ValueError,
                  "load_wave(): there is no file '' (the path is empty)"),
    'load_waves': (lambda: load_waves(''), AudioIOError,
                   "load_waves(): no audio files found in '' (the path is empty)"),
    'LoadAudio': (lambda: LoadAudio(''), NotADirectoryError,
                  "Folder not found: '' (the path is empty)"),
    'check_path': (lambda: check_path(''), ValueError,
                   "check_path(): path='' (the path is empty)"),
    'check_file': (lambda: check_file(''), ValueError,
                   "check_file(): file_dir='' (the path is empty)"),
    'copy_waves(path)': (lambda: copy_waves('', ['src/a.wav']), ValueError,
                         "copy_waves(): path='' (the path is empty)"),
    'copy_waves(wave_)': (lambda: copy_waves('copies', ''), ValueError,
                          "copy_waves(): wave_='' (the path is empty)"),
    'melspectrogram': (lambda: kudio.melspectrogram(''), AudioIOError,
                       "Could not load audio file: '' (the path is empty)"),
    'file_to_spectrogram': (lambda: kudio.file_to_spectrogram(''), AudioIOError,
                            "Could not load audio file: '' (the path is empty)"),
    'save_spectrogram_as_wave(wave_out_dir)': (
        lambda: kudio.save_spectrogram_as_wave('', 'src/a.wav', np.zeros((10, 257))),
        AudioIOError, "Could not write audio file: '' (the path is empty)"),
    'save_spectrogram_as_wave(noisy_file)': (
        lambda: kudio.save_spectrogram_as_wave('out.wav', '', np.zeros((10, 257))),
        AudioIOError, "Could not load audio file: '' (the path is empty)"),
    'convert_folder(src)': (lambda: kudio.convert_folder('', 'out'), AudioIOError,
                            "convert_folder(): no audio files found in '' (the path is empty)"),
    'convert_folder(dst)': (lambda: kudio.convert_folder('src', ''), ValueError,
                            "convert_folder(): dst='' (the path is empty)"),
    'convert_folder(root)': (lambda: kudio.convert_folder('src', 'out', root=''), ValueError,
                             "convert_folder(): root='' (the path is empty)"),
    'enhance_folder(src)': (lambda: kudio.enhance_folder('', 'out'), AudioIOError,
                            "enhance_folder(): no audio files found in '' (the path is empty)"),
    'enhance_folder(dst)': (lambda: kudio.enhance_folder('src', ''), ValueError,
                            "enhance_folder(): dst='' (the path is empty)"),
    'Synthesizer(clean)': (lambda: kudio.Synthesizer('', 'noise', 'mixed'), ValueError,
                           "No wave files found in clean path: '' (the path is empty)"),
    'Synthesizer(noise)': (lambda: kudio.Synthesizer('src', '', 'mixed'), ValueError,
                           "No wave files found in noise path: '' (the path is empty)"),
    'Synthesizer(root)': (lambda: kudio.Synthesizer('src', 'noise', 'mixed', root=''),
                          ValueError, "Synthesizer(): root='' (the path is empty)"),
    'load_manifest': (lambda: kudio.load_manifest(''), FileNotFoundError, NOT_FILE),
    'save_manifest': (lambda: kudio.save_manifest('', [kudio.Pair('src/a.wav', 'src/a.wav')]),
                      FileNotFoundError, NOT_FILE),
    'load_labels': (lambda: kudio.load_labels(''), FileNotFoundError, NOT_FILE),
    'save_labels': (lambda: kudio.save_labels('', [kudio.Label(0.0, 1.0, 'a')]),
                    FileNotFoundError, NOT_FILE),
    'load_rttm': (lambda: kudio.load_rttm(''), FileNotFoundError, NOT_FILE),
    'score_dataset(deg)': (lambda: kudio.score_dataset('', reference='src', metrics='snr'),
                           ValueError,
                           "score_dataset(): deg='' (the path is empty)"),
    'score_dataset(reference)': (lambda: kudio.score_dataset('src', reference='', metrics='snr'),
                                 ValueError,
                                 "score_dataset(): reference='' (the path is empty)"),
    'score_dataset(baseline)': (
        lambda: kudio.score_dataset('src', reference='src', baseline='', metrics='snr'),
        ValueError,
        "score_dataset(): baseline='' (the path is empty)"),
    'score_dataset(groups)': (
        lambda: kudio.score_dataset('src', metrics='wada_snr', groups=''), ValueError,
        "score_dataset(): groups='' (the path is empty)"),
    'DatasetScore.save_rows': (
        lambda: kudio.score_dataset('src', metrics='wada_snr').save_rows(''), ValueError,
        "save_rows(): path='' (the path is empty)"),
}


@pytest.fixture
def a_folder_to_run_in(tmp_path, monkeypatch):
    """tmp_path as the working folder, with src/a.wav and noise/n.wav in it."""
    rng = np.random.default_rng(0)
    for name in ("src/a.wav", "noise/n.wav"):
        (tmp_path / name).parent.mkdir()
        save_wave(tmp_path / name, 0.1 * rng.standard_normal(16000), 16000)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("name", EMPTY_PATHS)
def test_a_path_given_as_empty_is_refused(a_folder_to_run_in, name):
    call, error, said = EMPTY_PATHS[name]
    there = sorted(p.as_posix() for p in a_folder_to_run_in.rglob("*"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(error) as caught:
            call()
    assert type(caught.value) is error
    assert str(caught.value) == said
    assert sorted(p.as_posix() for p in a_folder_to_run_in.rglob("*")) == there


def test_an_empty_out_path_is_still_the_folder_mixed(a_folder_to_run_in):
    """out_path='' is the default, and the default is "mixed"."""
    assert kudio.Synthesizer("src", "noise").noisyDir == Path("mixed")
    assert kudio.Synthesizer("src", "noise", "").noisyDir == Path("mixed")


@pytest.mark.parametrize("extension, container, subtype, sr", [
    ("wav", "WAV", "GSM610", 8000), ("wav", "WAV", "NMS_ADPCM_16", 8000),
    ("au", "AU", "G721_32", 8000), ("xi", "XI", "DPCM_16", 44100)])
def test_audio_info_reads_what_file_load_reads_where_libsndfile_cannot_seek(
        tmp_path, capsys, extension, container, subtype, sr):
    """blocks() asks for a frame count first in these, and audio_info and
    kudio info refused files file_load reads."""
    if not sf.check_format(container, subtype):
        pytest.skip(f"this libsndfile writes no {container} {subtype}")
    path = tmp_path / f"take.{extension}"
    sf.write(str(path), 0.3 * np.sin(np.arange(8000) / 7), sr, format=container,
             subtype=subtype)
    y, _ = file_load(path, sr=None)
    info = kudio.audio_info(path)
    assert info.frames == len(y) and info.peak == pytest.approx(float(np.max(np.abs(y))))
    from kudio.cli import main
    assert main(["info", str(path)]) == 0


@pytest.mark.parametrize("run", [kudio.convert_folder, kudio.enhance_folder],
                         ids=["convert_folder", "enhance_folder"])
def test_a_folder_is_not_written_into_itself(tmp_path, run):
    """convert_folder(src, src) said there were no audio files in src, every
    one being left out as one the run writes."""
    save_wave(tmp_path / "a.wav", np.zeros(800), 16000)
    before = (tmp_path / "a.wav").read_bytes()
    for dst in (tmp_path, tmp_path / "." / ""):
        with pytest.raises(ValueError, match=rf"^{run.__name__}\(\): dst is src itself"):
            run(tmp_path, dst)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.wav"]
    assert (tmp_path / "a.wav").read_bytes() == before


def _another_way_to(target, name, kind):
    """*name*, a junction or a symbolic link to the folder *target*, or *target*
    itself for "spelled"; skips where this system cannot make the link."""
    if kind == "spelled":
        return target
    if kind == "junction":
        if os.name != "nt":
            pytest.skip("junctions are made on Windows")
        import _winapi
        _winapi.CreateJunction(str(target), str(name))
        return name
    try:
        name.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"no symbolic links here: {e}")
    return name


def _takes(folder):
    """Two takes at 44.1 kHz in 24 bits, one in each of two subfolders."""
    t = np.arange(4410) / 44100
    for i in range(2):
        save_wave(folder / f"s{i}" / f"t{i}.wav",
                  0.2 * np.sin(2 * np.pi * (150 + 20 * i) * t), 44100, subtype="PCM_24")
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*.wav")}


@pytest.mark.parametrize("kind", ["junction", "symlink"])
@pytest.mark.parametrize("run", [kudio.convert_folder, kudio.enhance_folder],
                         ids=["convert_folder", "enhance_folder"])
def test_a_folder_is_not_written_into_itself_through_a_link(tmp_path, run, kind):
    """dst was compared with src as it is spelled, so a junction back to src got
    the outputs written beside the files read, and with overwrite=True each
    44.1 kHz original was replaced by its 8 kHz copy."""
    src = tmp_path / "raw"
    before = _takes(src)
    link = _another_way_to(src, tmp_path / "raw_link", kind)
    for a, b in ((src, link), (link, src)):
        with pytest.raises(ValueError) as caught:
            run(a, b, sr=8000, overwrite=True)
        assert str(caught.value).startswith(f"{run.__name__}(): dst is src itself, {b} "
                                            f"leads to ")
    assert {p.relative_to(src).as_posix(): p.read_bytes()
            for p in src.rglob("*.wav")} == before


@pytest.mark.parametrize("kind", ["spelled", "junction", "symlink"])
@pytest.mark.parametrize("run", [kudio.convert_folder, kudio.enhance_folder],
                         ids=["convert_folder", "enhance_folder"])
def test_what_a_run_writes_inside_src_is_not_read_by_the_next(tmp_path, run, kind):
    """Written into src/out, by that name or through a link to it, the outputs
    were collected by the next run and processed again (enhance_folder did so
    even with dst spelled src/out)."""
    src = tmp_path / "raw"
    before = _takes(src)
    (src / "out").mkdir()
    dst = _another_way_to(src / "out", tmp_path / "out_link", kind)
    for _ in range(2):
        assert run(src, dst, sr=8000, overwrite=True).total == 2
    assert sorted(p.relative_to(src).as_posix() for p in src.rglob("*.wav")) == [
        "out/s0/t0.wav", "out/s1/t1.wav", "s0/t0.wav", "s1/t1.wav"]
    assert {name: (src / name).read_bytes() for name in before} == before


def test_files_that_all_lie_in_dst_through_a_link_are_refused_by_convert_folder(tmp_path):
    """A list of files whose folder dst leads to: each would be replaced by its
    8 kHz copy. convert_folder refused it as spelled, not through a link."""
    src = tmp_path / "raw"
    before = _takes(src)
    link = _another_way_to(src, tmp_path / "raw_link", "junction" if os.name == "nt"
                           else "symlink")
    files = sorted(src.rglob("*.wav"))
    with pytest.raises(AudioIOError, match=r"^convert_folder\(\): the 2 file\(s\) of .* all "
                                           r"lie in dst, "):
        kudio.convert_folder(files, link, sr=8000, overwrite=True)
    assert {p.relative_to(src).as_posix(): p.read_bytes()
            for p in src.rglob("*.wav")} == before


@pytest.mark.parametrize("kind", ["spelled", "junction"])
def test_a_list_of_files_is_denoised_in_place_with_their_folder_as_dst(tmp_path, kind):
    """Named one by one, files are taken as named: a conversion's outputs get a
    denoise pass of their own this way, each written back where it was."""
    src = tmp_path / "out"
    before = _takes(src)
    if kind == "junction" and os.name != "nt":
        pytest.skip("junctions are made on Windows")
    dst = _another_way_to(src, tmp_path / "out_link", kind)
    files = sorted(src.rglob("*.wav"))
    result = kudio.enhance_folder(files, dst, overwrite=True)
    assert (result.written, result.total, result.failed) == (2, 2, [])
    after = {p.relative_to(src).as_posix(): p.read_bytes() for p in src.rglob("*.wav")}
    assert sorted(after) == sorted(before)
    assert all(after[name] != before[name] for name in before)


def test_a_format_with_a_rate_of_its_own_writes_at_that_rate(tmp_path):
    if "WVE" not in sf.available_formats():
        pytest.skip("this libsndfile writes no WVE")
    save_wave(tmp_path / "tone.wve", np.zeros(800), 8000)
    assert sf.info(str(tmp_path / "tone.wve")).samplerate == 8000


def test_a_subtype_the_format_does_not_hold_is_refused_with_the_ones_it_does(tmp_path, sine):
    path = tmp_path / "take.flac"
    held = ", ".join(sorted(sf.available_subtypes("FLAC")))
    with pytest.raises(AudioIOError) as caught:
        save_wave(path, sine, 16000, subtype="FLOAT")
    assert str(caught.value) == (f"Could not write audio file: {path} (FLAC does not hold "
                                 f"subtype 'FLOAT'; it holds {held})")
    assert not path.exists()


@pytest.mark.parametrize("name", REFUSED_BY_LIBSNDFILE)
def test_what_libsndfile_refuses_leaves_the_file_there_as_it_was(tmp_path, sine, name):
    """It empties the file first and refuses then: 9 channels of FLAC, 3 of MP3
    and FLAC at 1 MHz each left 0 bytes."""
    extension, subtype, shape, sr = REFUSED_BY_LIBSNDFILE[name]
    path, before = _there(tmp_path, sine, extension)
    with pytest.raises(AudioIOError) as caught:
        save_wave(path, np.zeros(shape), sr, subtype=subtype)
    assert str(caught.value).startswith(f"Could not write audio file: {path} (")
    assert ".tmp" not in str(caught.value)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path], "and nothing is left beside it"


@pytest.mark.parametrize("error, raised, said", [
    (OSError(28, "No space left on device"), AudioIOError, "No space left on device"),
    (RuntimeError("the disk was pulled out"), AudioIOError, "the disk was pulled out"),
    (MemoryError(), MemoryError, None),          # memory, not the file: it goes on as it is
    (KeyboardInterrupt(), KeyboardInterrupt, None),
], ids=["disk full", "an error", "no text", "Ctrl-C"])
def test_a_write_that_breaks_off_half_way_leaves_the_file_there(tmp_path, sine, monkeypatch,
                                                                error, raised, said):
    path, before = _there(tmp_path, sine, "wav")
    write, beside = sf.SoundFile.write, []

    def half(self, data):
        write(self, data[:len(data) // 2])
        self.flush()
        beside.extend(p for p in tmp_path.iterdir() if p != path)
        raise error

    with monkeypatch.context() as patched:
        patched.setattr(sf.SoundFile, "write", half)
        with pytest.raises(raised, match=said):
            save_wave(path, -sine, 16000)
        with pytest.raises(raised):
            save_wave(tmp_path / "new.wav", -sine, 16000)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
    assert len(beside) == 2 and {p.suffix for p in beside} == {".tmp"}, (
        "half a file is not one a folder tool would collect")


def test_a_file_that_is_replaced_is_the_new_one(tmp_path, sine):
    path, before = _there(tmp_path, sine, "wav")
    save_wave(path, 0.5 * sine, 8000)
    assert path.read_bytes() != before
    info = kudio.audio_info(path)
    assert (info.sr, info.format) == (8000, "WAV") and info.peak == pytest.approx(0.25, abs=0.01)
    assert list(tmp_path.iterdir()) == [path]


def test_a_relative_name_is_written_where_it_says(tmp_path, sine, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_wave("take.wav", sine, 16000)
    save_wave(os.path.join("sub", "take.flac"), sine, 16000)
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.*")) == [
        "sub/take.flac", "take.wav"]


@pytest.mark.parametrize("name", ["take", "take.xyz", "take.m4a"])
def test_an_extension_that_is_no_format_writes_nothing(tmp_path, sine, name):
    with pytest.raises(AudioIOError, match="there is no format to take from the extension"):
        save_wave(tmp_path / name, sine, 16000)
    assert not list(tmp_path.iterdir())


def _apple_double(path):
    """What macOS writes beside a file it copies to a drive of another kind:
    the AppleDouble header and Finder's data, 4 KB."""
    path.write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00" + b"Mac OS X        "
                     + bytes(4096 - 24))


def test_a_folder_leaves_out_what_macos_writes_beside_each_file(tmp_path, sine):
    """check_input took ._s0.wav as a recording, so convert_folder counted a
    failure for each and Synthesizer refused the whole folder; score_dataset
    leaves out every name that starts with a dot."""
    raw = tmp_path / "raw"
    for name in ("s0.wav", "sub/s1.wav"):
        save_wave(raw / name, sine, 16000)
        _apple_double((raw / name).parent / f"._{Path(name).name}")
    save_wave(raw / ".hidden.wav", sine, 16000)
    assert check_input(raw) == ([raw / "s0.wav", raw / "sub" / "s1.wav"], [])
    assert check_input([raw / "._s0.wav"]) == ([raw / "._s0.wav"], [])
    result = kudio.convert_folder(raw, tmp_path / "out")
    assert (result.written, result.total, result.failed) == (2, 2, [])
    assert len(load_waves(raw)) == 2
    syn = kudio.Synthesizer(raw, raw / "s0.wav", tmp_path / "mixed", snr_ratio=0)
    assert syn.wave_input()[0] == [raw / "s0.wav", raw / "sub" / "s1.wav"]


def _temporary_names(monkeypatch):
    """The temporary files save_wave puts in place, as they are put."""
    import kudio.core.io as io_module
    seen, settle = [], io_module._settle
    monkeypatch.setattr(io_module, "_settle",
                        lambda made, target: (seen.append(os.path.basename(made)),
                                              settle(made, target))[1])
    return seen


def test_the_file_written_before_it_takes_its_place_says_whose_it_is(tmp_path, sine,
                                                                       monkeypatch):
    """A write killed half-way left .d5f7851a.tmp beside the file, a name that
    says nothing of where it came from or whether it may go."""
    import re
    seen = _temporary_names(monkeypatch)
    save_wave(tmp_path / "take.flac", sine, 16000)
    assert len(seen) == 1 and re.fullmatch(r"\.kudio-take\.flac\.[0-9a-f]{8}\.tmp", seen[0])
    assert [p.name for p in tmp_path.iterdir()] == ["take.flac"]


@pytest.mark.skipif(os.name != "nt", reason="the 259-character path is Windows'")
@pytest.mark.parametrize("length", [250, 256, 257])
def test_a_short_name_near_the_longest_path_is_written(tmp_path, sine, monkeypatch, length):
    """The temporary file beside it took 14 characters, so abcde.wav on a path
    of 256 or 257 characters failed with 'System error.' where soundfile
    wrote it."""
    name = "abcde.wav"
    folder = tmp_path / ("d" * (length - len(str(tmp_path)) - 2 - len(name)))
    folder.mkdir()
    path = folder / name
    assert len(str(path)) == length
    seen = _temporary_names(monkeypatch)
    save_wave(path, sine, 16000)
    assert sf.info(str(path)).frames == len(sine)
    assert len(seen) == 1 and len(seen[0]) <= len(name)
    assert [p.name for p in folder.iterdir()] == [name]


@pytest.mark.skipif(os.name == "nt", reason="the name, not the path, runs out first here")
def test_a_name_of_250_bytes_is_written(tmp_path, sine):
    """.kudio-<name>.<8>.tmp is 20 bytes longer than the name, past 255."""
    path = tmp_path / ("a" * 246 + ".wav")
    save_wave(path, sine, 16000)
    assert sf.info(str(path)).frames == len(sine)
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_a_link_stays_a_link(tmp_path, sine):
    real = tmp_path / "real"
    real.mkdir()
    path, _ = _there(real, sine, "wav")
    link = tmp_path / "link.wav"
    try:
        link.symlink_to(path)
    except OSError as e:
        pytest.skip(f"no links here: {e}")
    save_wave(link, 0.5 * sine, 8000)
    assert link.is_symlink() and not path.is_symlink()
    assert kudio.audio_info(path).sr == 8000
    assert [p.name for p in real.iterdir()] == ["take.wav"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["link.wav", "real"]


def test_the_file_behind_a_link_is_the_one_replaced(tmp_path, sine, monkeypatch):
    """The same where links take an administrator."""
    path, _ = _there(tmp_path, sine, "wav")
    name = tmp_path / "other" / "link.wav"
    name.parent.mkdir()
    monkeypatch.setattr(os.path, "islink", lambda p: str(p) == str(name))
    monkeypatch.setattr(os.path, "realpath", lambda p, **k: str(path))
    save_wave(name, 0.5 * sine, 8000)
    assert kudio.audio_info(path).sr == 8000
    assert not list(name.parent.iterdir())


def test_what_is_no_ordinary_file_is_not_replaced():
    from kudio.core.io import _put_in_place
    seen = []
    _put_in_place(Path(os.devnull), 'WAV', seen.append)
    assert seen == [str(Path(os.devnull))]


@pytest.mark.skipif(os.name == 'nt', reason="Windows has no permission bits")
def test_the_permissions_of_the_file_are_kept(tmp_path, sine):
    path, _ = _there(tmp_path, sine, "wav")
    path.chmod(0o640)
    save_wave(path, -sine, 16000)
    assert path.stat().st_mode & 0o777 == 0o640


def test_a_file_that_may_not_be_written_is_not_replaced(tmp_path, sine):
    """Replacing a file asks for the folder's permission alone."""
    path, before = _there(tmp_path, sine, "wav")
    path.chmod(0o444)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("root writes every file")
        with pytest.raises(AudioIOError, match="Permission denied"):
            save_wave(path, -sine, 16000)
    finally:
        path.chmod(0o644)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


windows = pytest.mark.skipif(os.name != 'nt', reason="only Windows keeps a file that is open")


def _as_written(folder, wave, sr):
    """What save_wave makes of *wave*, byte for byte."""
    folder.mkdir()
    save_wave(folder / "a.wav", wave, sr)
    return (folder / "a.wav").read_bytes()


@windows
@pytest.mark.parametrize("seconds", [0.25, 1.0, 3.0], ids=["shorter", "as long", "longer"])
@pytest.mark.parametrize("held", [lambda p: open(p, 'rb'), lambda p: sf.SoundFile(str(p))],
                         ids=["by Python", "by soundfile"])
def test_a_file_that_is_open_elsewhere_is_overwritten(tmp_path, sine, held, seconds):
    """Windows replaces no file that is open, and lets it be written to."""
    path, before = _there(tmp_path, sine, "wav")
    new = 0.5 * np.sin(np.arange(int(16000 * seconds)) / 3)
    with held(path):
        save_wave(path, new, 16000)
    assert path.read_bytes() == _as_written(tmp_path / "apart", new, 16000) != before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["apart", "take.wav"]


@windows
@pytest.mark.parametrize("share", [0, 1], ids=["shared with nobody", "to be read"])
def test_a_file_that_is_closed_to_writing_is_left_as_it_was(tmp_path, sine, share):
    path, before = _there(tmp_path, sine, "wav")
    with _held(path, share):
        with pytest.raises(AudioIOError, match="may be open in another program"):
            save_wave(path, -sine, 16000)
        assert [p.name for p in tmp_path.iterdir()] == ["take.wav"]
    assert path.read_bytes() == before


@windows
def test_a_file_in_another_programs_memory_is_not_cut_short(tmp_path, sine):
    """Windows does not shorten it, and the new samples on top of the old
    would be neither recording."""
    path, before = _there(tmp_path, sine, "wav")
    mapped = np.memmap(path, dtype=np.uint8, mode='r')
    try:
        with pytest.raises(AudioIOError, match="may be open in another program"):
            save_wave(path, sine[:4000], 16000)
        assert bytes(mapped) == before
        assert [p.name for p in tmp_path.iterdir()] == ["take.wav"]
    finally:
        mapped._mmap.close()


@windows
def test_no_other_error_is_answered_by_overwriting(tmp_path, sine, monkeypatch):
    path, before = _there(tmp_path, sine, "wav")

    def broken(source, target):
        raise OSError(5, "Input/output error")
    with monkeypatch.context() as patched:
        patched.setattr(os, "replace", broken)
        with pytest.raises(AudioIOError, match="Input/output error"):
            save_wave(path, -sine, 16000)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("old, new", [(b"a long one", b"short"), (b"short", b"a long one"),
                                      (b"same", b"size")])
def test_a_file_is_overwritten_to_its_new_length(tmp_path, old, new):
    from kudio.core.io import _overwrite
    (tmp_path / "old").write_bytes(old)
    (tmp_path / "new").write_bytes(new)
    assert _overwrite(str(tmp_path / "new"), str(tmp_path / "old")) is True
    assert (tmp_path / "old").read_bytes() == new


# -- files that cannot be read, and what is said about them --------------------

#: every way a file is read: the call, the error, and the words before the path
READS = {
    'file_load': (lambda p: file_load(p), AudioIOError, "Could not load audio file: "),
    'file_load at its rate': (lambda p: file_load(p, sr=16000), AudioIOError,
                              "Could not load audio file: "),
    'file_load at a rate': (lambda p: file_load(p, sr=8000), AudioIOError,
                            "Could not load audio file: "),
    'file_load in stereo': (lambda p: file_load(p, sr=8000, mono=False), AudioIOError,
                            "Could not load audio file: "),
    'audio_info': (lambda p: kudio.audio_info(p), AudioIOError,
                   "Could not read audio header: "),
    'audio_info of the header': (lambda p: kudio.audio_info(p, peak=False), AudioIOError,
                                 "Could not read audio header: "),
    'Synthesizer': (lambda p: kudio.core.synth._load(p, None, "clean"), kudio.SynthesisError,
                    "could not read clean file "),
    'Synthesizer at a rate': (lambda p: kudio.core.synth._load(p, 8000, "noise"),
                              kudio.SynthesisError, "could not read noise file "),
    'save_spectrogram_as_wave': (
        lambda p: kudio.save_spectrogram_as_wave(Path(p).parent / "out.wav", p,
                                                 np.zeros((63, 257))),
        AudioIOError, "Could not load audio file: "),
}


def _unreadable(folder, what):
    path = folder / "take.wav"
    if what == "folder":
        path.mkdir()
    elif what == "empty":
        path.write_bytes(b"")
    return path


@pytest.mark.parametrize("spelled", [str, Path])
@pytest.mark.parametrize("what, said", [("missing", "no such file"),
                                        ("folder", "it is a folder, not a file"),
                                        ("empty", "the file is empty, 0 bytes")])
@pytest.mark.parametrize("name", READS)
def test_a_path_with_nothing_to_read_is_told_apart(tmp_path, name, what, said, spelled):
    """libsndfile says "System error" for a missing file and a folder alike,
    and librosa 0.11 warns about audioread on the way to each of them."""
    call, error, words = READS[name]
    path = _unreadable(tmp_path, what)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(error) as caught:
            call(spelled(path))
    assert type(caught.value) is error, "and no second base to catch it by"
    message = str(caught.value)
    assert message.startswith(f"{words}{path}") and said in message


def test_a_null_in_the_name_is_no_file(tmp_path):
    with pytest.raises(AudioIOError, match="no such file"):
        file_load(str(tmp_path / "a.wav") + "\0")


def test_a_path_that_may_not_be_looked_at_is_not_called_missing(wav_file, monkeypatch):
    def refuse(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", refuse)
        with pytest.raises(AudioIOError) as caught:
            file_load(wav_file)
    assert str(caught.value).endswith("(Permission denied)")


def test_only_a_regular_file_is_empty_at_zero_bytes():
    """A pipe has a size of 0 as well, and can still hold audio."""
    from kudio.core.io import _nothing_to_read
    assert os.stat(os.devnull).st_size == 0
    assert _nothing_to_read(os.devnull) is None


@contextlib.contextmanager
def _closed_to_us(path):
    """*path* as it is while another program holds it, or under somebody
    else's permissions."""
    if os.name == 'nt':
        with _held(path, 0):
            yield
    else:
        path.chmod(0)
        if os.access(path, os.R_OK):
            pytest.skip("root reads every file")
        try:
            yield
        finally:
            path.chmod(0o600)


@pytest.mark.parametrize("name", READS)
def test_a_file_that_will_not_open_says_what_the_system_says(wav_file, name):
    call, error, words = READS[name]
    with _closed_to_us(wav_file):
        with pytest.raises(error) as caught:
            call(wav_file)
    assert str(caught.value).startswith(f"{words}{wav_file}")
    assert "Permission denied" in str(caught.value)
    assert "System error" not in str(caught.value)


@pytest.fixture
def failing(monkeypatch):
    """Make soundfile raise what it is handed, however it is asked to read."""
    def install(error):
        def fail(*args, **kwargs):
            raise error
        monkeypatch.setattr(sf.SoundFile, "__init__", fail)
    return install


@pytest.mark.parametrize("error, said", [(EOFError(), "EOFError"),
                                         (RuntimeError("the disk was pulled out"),
                                          "the disk was pulled out")], ids=repr)
@pytest.mark.parametrize("name", READS)
def test_an_error_without_text_is_named_by_its_type(wav_file, failing, name, error, said):
    """An error with a text keeps it."""
    failing(error)
    call, expected, words = READS[name]
    with pytest.raises(expected) as caught:
        call(wav_file)
    message = str(caught.value)
    assert message in (f"{words}{wav_file} ({said})", f"{words}{wav_file}: {said}")


def test_importing_kudio_and_reading_a_wav_need_no_audioread(wav_file):
    code = ("import sys, kudio; kudio.file_load(sys.argv[1]); kudio.audio_info(sys.argv[1]); "
            "kudio.file_load(sys.argv[1], sr=16000); kudio.file_load(sys.argv[1], sr=8000); "
            "kudio.core.synth._load(sys.argv[1], None, 'clean'); "
            "print([m for m in ('audioread', 'librosa', 'numba') if m in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code, str(wav_file)], capture_output=True,
                          text=True, cwd=str(Path(kudio.__file__).parents[1]), timeout=300)
    assert done.stdout.strip() == "[]", done.stdout + done.stderr


# -- NaN and inf ---------------------------------------------------------------

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("sr, mono", [(None, True), (16000, True), (16000, False),
                                      (16000.0, True)])
def test_a_file_with_nan_is_read_at_its_own_rate(tmp_path, bad, sr, mono):
    """Asking for the rate the file is at is no resampling, and repairing a
    clip starts with reading it."""
    path = tmp_path / "take.wav"
    written = _write_non_finite(path, bad=bad)
    with pytest.warns(UserWarning, match=r"take\.wav: 10 of 16000 sample\(s\)") as caught:
        y, rate = file_load(path, sr=sr, mono=mono)
    assert rate == 16000
    assert np.array_equal(y, written.astype(np.float32), equal_nan=True)
    assert caught[0].filename == __file__


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("mono", [True, False])
def test_a_file_with_nan_is_not_resampled(tmp_path, bad, mono):
    """soxr's filter is hundreds of samples long, and would make that many NaN
    of each one."""
    path = tmp_path / "take.wav"
    _write_non_finite(path, bad=bad)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # the error says it all
        with pytest.raises(AudioIOError) as caught:
            file_load(path, sr=8000, mono=mono)
    message = str(caught.value)
    assert message.startswith(f"Could not load audio file: {path} (10 of 16000 sample(s) are "
                              f"not finite (NaN or inf), so it cannot be resampled from 16000 "
                              f"to 8000 Hz")
    assert "sr=None" in message


def test_nan_in_one_channel_is_counted_where_it_is(tmp_path):
    path = tmp_path / "st.wav"
    y = np.full((1000, 2), 0.25, np.float32)
    y[10:13, 1] = np.nan
    sf.write(str(path), y, 16000, subtype="FLOAT")
    with pytest.warns(UserWarning, match=r"3 of 2000 sample\(s\)"):
        kept, _ = file_load(path, sr=16000, mono=False)
    assert np.array_equal(kept, y, equal_nan=True)
    with pytest.warns(UserWarning, match=r"3 of 1000 sample\(s\)"):
        mixed, _ = file_load(path, sr=16000)
    assert np.flatnonzero(np.isnan(mixed)).tolist() == [10, 11, 12]


def test_convert_folder_names_the_file_it_could_not_resample(tmp_path, sine):
    _write_non_finite(tmp_path / "bad.wav")
    save_wave(tmp_path / "good.wav", sine, 16000)
    result = kudio.convert_folder(tmp_path, tmp_path / "out", sr=8000)
    assert result.written == 1
    assert [p.name for p, _ in result.failed] == ["bad.wav"]
    assert "cannot be resampled from 16000 to 8000 Hz" in result.failed[0][1]


@pytest.mark.parametrize("sr", [None, 16000, 8000])
def test_a_synthesis_input_with_nan_is_named_with_the_count(tmp_path, sr):
    path = tmp_path / "take.wav"
    _write_non_finite(path)
    with pytest.raises(kudio.SynthesisError) as caught:
        kudio.core.synth._load(path, sr, "noise")
    assert str(caught.value) == (f"could not read noise file {path}: 10 of 16000 sample(s) are "
                                 f"not finite (NaN or inf)")


def test_there_is_no_phase_in_a_file_with_nan(tmp_path, sine):
    path = tmp_path / "take.wav"
    _write_non_finite(path)
    spec = kudio.waveform_to_spectrogram(sine)
    with pytest.raises(AudioIOError) as caught:
        kudio.save_spectrogram_as_wave(tmp_path / "out.wav", path, spec)
    assert str(caught.value) == (f"Could not load audio file: {path} (10 of 16000 sample(s) are "
                                 f"not finite (NaN or inf))")
    assert not (tmp_path / "out.wav").exists()


# -- a WAV that ends before its header says ------------------------------------

#: the ways a file is read, all of which have to say so
CUT_READS = {
    'file_load': lambda p: file_load(p),
    'file_load at its rate': lambda p: file_load(p, sr=16000),
    'file_load in stereo': lambda p: file_load(p, sr=16000, mono=False),
    'audio_info': lambda p: kudio.audio_info(p),
    'audio_info of the header': lambda p: kudio.audio_info(p, peak=False),
    'Synthesizer': lambda p: kudio.core.synth._load(p, None, "clean"),
    'play_audio': lambda p: kudio.play_audio(str(p)),
}


@pytest.fixture
def quiet_card(monkeypatch):
    """play_audio plays to nothing."""
    monkeypatch.setitem(sys.modules, "sounddevice",
                        types.SimpleNamespace(play=lambda y, rate: None))


def _cut(path, keep):
    """*path* with the first *keep* of its bytes, or that share of them."""
    whole = path.read_bytes()
    path.write_bytes(whole[:int(len(whole) * keep) if isinstance(keep, float) else keep])
    return path


def _riff(*chunks, form=b'WAVE', riff=b'RIFF'):
    body = b''.join(name + length.to_bytes(4, 'little') + content
                    for name, length, content in chunks)
    return riff + (4 + len(body)).to_bytes(4, 'little') + form + body


def _fmt(average=32000):
    """16 kHz, 16 bits, one channel."""
    return b'fmt ', 16, struct.pack('<HHIIHH', 1, 1, 16000, average, 2, 16)


FMT = _fmt()


def _data(length, held):
    return b'data', length, bytes(held)


def _listed(path, *chunks, **kwargs):
    path.write_bytes(_riff(*chunks, **kwargs))
    return path


def _in_silence(read, path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return read(path)


@pytest.mark.parametrize("name", CUT_READS)
def test_a_wav_that_was_cut_short_is_said_to_be(tmp_path, sine, quiet_card, name):
    """libsndfile reads what there is, so half of a take is a shorter take."""
    path = tmp_path / "take.wav"
    save_wave(path, sine, 16000)
    _cut(path, 44 + 16000)                                # of 44 + 32000
    with pytest.warns(UserWarning) as caught:
        CUT_READS[name](path)
    assert [str(w.message) for w in caught] == [
        f"{path}: the header says 1.00 s and 0.50 s are there, 16000 bytes fewer. "
        f"The file may have been cut short."]
    assert caught[0].filename == __file__


def test_what_is_read_of_it_is_what_soundfile_reads(tmp_path, sine):
    path = tmp_path / "take.wav"
    save_wave(path, np.stack([sine, -sine], axis=1), 16000)
    _cut(path, 0.6)
    expected, _ = sf.read(str(path), dtype='float32')
    with pytest.warns(UserWarning, match="cut short"):
        y, _ = file_load(path, mono=False)
    assert np.array_equal(y, expected)
    with pytest.warns(UserWarning, match="cut short"):
        info = kudio.audio_info(path, peak=False)
    assert (info.frames, info.channels, info.peak) == (len(expected), 2, None)


@pytest.mark.parametrize("subtype, channels", [("GSM610", 1)] + [
    (subtype, channels) for channels in (1, 2) for subtype in (
        "PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE", "ULAW", "ALAW",
        "IMA_ADPCM", "MS_ADPCM")])
def test_every_kind_of_wav_is_held_to_its_header(tmp_path, subtype, channels):
    path = tmp_path / "take.wav"
    y = 0.3 * np.sin(np.arange(16001 * channels) / 9).reshape(-1, channels)
    sf.write(str(path), y, 16000, subtype=subtype)
    _in_silence(file_load, path)                          # 16001 frames: an odd length
    _cut(path, 0.5)
    for sr in (None, 16000, 8000):
        with pytest.warns(UserWarning,
                          match=r"the header says 1\.0\d s and 0\.[45]\d s are there"):
            file_load(path, sr=sr)


@pytest.mark.parametrize("name", CUT_READS)
def test_a_whole_wav_is_read_without_a_word(tmp_path, quiet_card, name):
    for frames in (0, 1, 999, 1000):
        for subtype in ("PCM_U8", "PCM_16", "PCM_24", "FLOAT"):
            path = tmp_path / f"{frames}_{subtype}.wav"
            save_wave(path, 0.1 * np.ones(frames), 16000, subtype=subtype)
            _in_silence(CUT_READS[name], path)


@pytest.mark.parametrize("short, said", [(0, False), (1, False), (2, False), (3, True),
                                         (4, True)])
def test_a_block_is_not_counted_for_a_cut(tmp_path, short, said):
    """A frame that is missing is not a copy that broke off."""
    path = _listed(tmp_path / "a.wav", FMT, _data(32000, 32000 - short))
    if said:
        with pytest.warns(UserWarning, match=f"{short} bytes fewer"):
            kudio.audio_info(path, peak=False)
    else:
        _in_silence(lambda p: kudio.audio_info(p, peak=False), path)


# 0 is read to the end with a warning: test_a_wav_whose_header_says_0_samples_is_read_to_its_end
@pytest.mark.parametrize("length", [0x7FFFF000, 0x7FFFFFFF, 0x80000000, 0x80000FFF, 0xFFFFF000,
                                    0xFFFFFFFF], ids=hex)
@pytest.mark.parametrize("name", ['file_load', 'audio_info', 'audio_info of the header'])
def test_a_length_left_by_a_program_that_streams_is_none(tmp_path, name, length):
    path = _listed(tmp_path / "a.wav", FMT, _data(length, 32000))
    _in_silence(CUT_READS[name], path)


class _Vast(io.RawIOBase):
    """A file of *size* bytes that begins with *head* and ends with *tail*, all 0 between."""

    def __init__(self, head, size, tail=b''):
        self.head, self.size, self.tail, self.at = head, size, tail, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=os.SEEK_SET):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, out):
        n = max(0, min(len(out), self.size - self.at))
        part = bytearray(n)
        for place, held in ((0, self.head), (self.size - len(self.tail), self.tail)):
            first, last = max(place, self.at), min(place + len(held), self.at + n)
            if first < last:
                part[first - self.at:last - self.at] = held[first - place:last - place]
        out[:n] = part
        self.at += n
        return n


@pytest.mark.parametrize("container, length, there", [
    ('WAV', 0, 3 * 10 ** 9), ('WAV', 0, 5 * 10 ** 9), ('WAV', 0xFFFFFFFF, 5 * 10 ** 9),
    ('WAV', 0x7FFFF000, 3 * 10 ** 9), ('WAV', 0x7FFFF000, 5 * 10 ** 9),
    ('AIFF', 0x7F000008, 3 * 10 ** 9), ('AIFF', 0xFFFFFFFF, 5 * 10 ** 9)])
def test_the_header_made_for_gigabytes_reaches_their_end(monkeypatch, container, length, there):
    """No WAV can say that it has more than 4 GB, and an RF64 can."""
    monkeypatch.setattr(audio_io, "_left", lambda f: f.size - f.tell())
    if container == 'WAV':
        head, read = _riff(FMT, (b'data', length, b'')), audio_io._riff_samples
    else:
        out = io.BytesIO()
        sf.write(out, np.zeros(0), 16000, 'PCM_16', format=container)
        head, read = out.getvalue(), audio_io._aiff_samples
        at = head.index(b'SSND')
        head = head[:at + 4] + struct.pack('>I', length) + bytes(8)
    f = _Vast(head, len(head) + there)
    with sf.SoundFile(f) as plain:
        assert plain.frames < there // 2, "read to its end, or this tests nothing"
    f.seek(12)
    samples = read(f, head[8:12] if container == 'AIFF' else b'RIFF')
    assert (samples.told, samples.there) == (None if length else 0, there)
    assert samples.skip == len(head)
    with sf.SoundFile(_Vast(samples.head, len(samples.head) + there, b'\1\1')) as whole:
        assert (whole.frames, whole.samplerate, whole.channels) == (there // 2, 16000, 1)
        assert whole.format == ('RF64' if there > 2 ** 32 and container == 'WAV' else container)
        whole.seek(-2, os.SEEK_END)
        assert whole.read(5, dtype='int16').tolist() == [0, 257]


@pytest.mark.parametrize("length", [0x7FFFF000, 0x80000FFE])
def test_a_wav_of_2_gb_ends_where_its_samples_do(monkeypatch, length):
    """Some recorders begin a new file there, and what they put behind the samples is no sound."""
    monkeypatch.setattr(audio_io, "_left", lambda f: f.size - f.tell())
    head = _riff(FMT, (b'data', length, b''))
    f = _Vast(head, len(head) + length + len(AFTER['<4sI']), AFTER['<4sI'])
    f.seek(12)
    assert audio_io._riff_samples(f, b'RIFF').head is None


@pytest.mark.parametrize("container, layout", [('WAV', '<I'), ('AIFF', '>I')])
def test_sound_behind_a_length_that_is_none_is_read(tmp_path, monkeypatch, container, layout):
    """That is 2 GB from sox, which is why another number stands for it here."""
    monkeypatch.setattr(audio_io, "_STREAMED", ((8000, 8000),))
    path = tmp_path / "take"
    noise = 0.1 * np.random.default_rng(0).standard_normal(16000)
    sf.write(str(path), np.concatenate([noise, noise]), 16000, 'PCM_16', format=container)
    data = path.read_bytes()
    at = data.index(b'data' if container == 'WAV' else b'SSND') + 4
    path.write_bytes(data[:at] + struct.pack(layout, 8000 if container == 'WAV' else 8008)
                     + data[at + 4:])
    assert sf.info(str(path)).frames == 4000, "read to its end, or this tests nothing"
    y, _ = _in_silence(file_load, path)
    assert len(y) == 32000 and np.max(np.abs(y[16000:] - noise)) < 1e-4
    info = _in_silence(kudio.audio_info, path)
    assert (info.frames, info.missing_seconds) == (32000, None)
    assert _in_silence(lambda p: sum(len(b.own) for b in file_blocks(p)), path) == 32000
    again, = _in_silence(lambda p: kudio.find_repeats([p]), path)
    assert (again.first_start, again.second_start, again.duration) == (0, 1, 1)


@pytest.mark.parametrize("length", [0x7FFFEFFE, 0x80001000, 3000000000, 0xFFFFEFFE], ids=hex)
def test_a_long_length_that_is_one_is_held_to(tmp_path, length):
    path = _listed(tmp_path / "a.wav", FMT, _data(length, 32000))
    with pytest.warns(UserWarning, match=rf"says {length / 32000:.2f} s and 1\.00 s are there"):
        kudio.audio_info(path, peak=False)


@pytest.mark.parametrize("container, first", [('WAV', 0x7FFFF000), ('AIFF', 0x7F000000)])
@pytest.mark.parametrize("subtype, channels", [("PCM_16", 1), ("PCM_24", 1), ("PCM_24", 2),
                                               ("PCM_16", 6)])
def test_what_sox_leaves_is_whole_blocks(tmp_path, container, first, subtype, channels):
    """Its source, 14.4.2, rounds *first* down to that for the header of a pipe. Frames of
    three or six bytes do not go into it, and a file that is whole was taken for a cut one."""
    path = tmp_path / "take"
    sf.write(str(path), np.zeros((16000, channels)), 16000, subtype, format=container)
    block = channels * (3 if subtype == "PCM_24" else 2)
    data = bytearray(path.read_bytes())
    at = data.index(b'data' if container == 'WAV' else b'SSND') + 4
    length = first // block * block
    data[at:at + 4] = (struct.pack('<I', length) if container == 'WAV'
                       else struct.pack('>I', length + 8))
    path.write_bytes(bytes(data))
    assert len(_in_silence(file_load, path)[0]) == 16000
    _in_silence(kudio.audio_info, path)


LIST = (b'LIST', 26, b'INFOISFT' + (14).to_bytes(4, 'little') + b'Lavf62.0.100\x00\x00')


@pytest.mark.parametrize("chunks", [
    (FMT, _data(32000, 32000), LIST),
    (LIST, FMT, _data(32000, 32000)),
    (FMT, LIST, (b'JUNK', 7, bytes(8)), _data(32000, 32000), LIST),
    (FMT, _data(31999, 32000)),                       # odd, with the byte that fills it up
    (FMT, _data(31999, 31999)),                       # and without
    (FMT, _data(31999, 32000), LIST),
    (FMT, _data(32000, 32000), (b'LIST', 5000, bytes(20))),      # cut in what comes after
], ids=["a list after", "a list before", "chunks all round", "odd", "odd, not filled up",
        "odd, a list after", "cut after the samples"])
def test_what_surrounds_the_samples_is_no_cut(tmp_path, chunks):
    path = _listed(tmp_path / "a.wav", *chunks)
    for name in ('file_load', 'audio_info', 'audio_info of the header'):
        _in_silence(CUT_READS[name], path)


@pytest.mark.parametrize("chunks", [
    (LIST, FMT, (b'JUNK', 7, bytes(8)), _data(32000, 16000)),
    (FMT, (b'bext', 602, bytes(602)), _data(32000, 16000)),
], ids=["an odd chunk before", "a broadcast wave"])
def test_the_samples_are_found_behind_other_chunks(tmp_path, chunks):
    path = _listed(tmp_path / "a.wav", *chunks)
    with pytest.warns(UserWarning, match=r"says 1\.00 s and 0\.50 s are there, 16000 bytes"):
        kudio.audio_info(path, peak=False)


@pytest.mark.parametrize("container, kwargs", [
    ('W64', {}), ('CAF', {}), ('WAV', {'endian': 'BIG'}), ('AIFF', {'subtype': 'IMA_ADPCM'}),
    ('AIFF', {'subtype': 'GSM610'}), ('AU', {'subtype': 'G721_32'})], ids=str)
def test_what_is_not_held_to_its_header(tmp_path, sine, container, kwargs):
    path = tmp_path / "take.wav"
    sf.write(str(path), sine, 16000, format=container, **{'subtype': 'PCM_16', **kwargs})
    _cut(path, 0.5)
    try:
        expected = len(sf.read(str(path))[0])
    except sf.SoundFileError:
        return                                        # refused, so nothing is read short
    y, _ = _in_silence(file_load, path)
    assert len(y) == expected
    _in_silence(kudio.audio_info, path)


@pytest.mark.parametrize("container, subtype, endian", [
    (container, subtype, endian) for container, endian in (
        ('RF64', 'FILE'), ('AIFF', 'FILE'), ('AIFF', 'LITTLE'), ('AU', 'FILE'), ('AU', 'LITTLE'))
    for subtype in ('PCM_S8', 'PCM_U8', 'PCM_16', 'PCM_24', 'PCM_32', 'FLOAT', 'DOUBLE', 'ULAW',
                    'ALAW') if sf.check_format(container, subtype, endian)])
@pytest.mark.parametrize("channels", [1, 2])
def test_an_rf64_an_aiff_and_an_au_are_held_to_their_headers(tmp_path, container, subtype, endian,
                                                             channels):
    path = tmp_path / "take"
    y = 0.3 * np.sin(np.arange(16001 * channels) / 9).reshape(-1, channels)
    sf.write(str(path), y, 16000, subtype, endian, container)
    for read in (file_load, kudio.audio_info):
        _in_silence(read, path)
    _cut(path, 0.5)
    expected, _ = sf.read(str(path), dtype='float32', always_2d=True)
    for name in ('file_load in stereo', 'audio_info', 'audio_info of the header'):
        with pytest.warns(UserWarning) as caught:
            got = CUT_READS[name](path)
        assert len(caught) == 1
        assert re.search(r": the header says 1\.00 s and 0\.(49|50) s are there, \d+ bytes fewer",
                         str(caught[0].message)), caught[0].message
        if name == 'file_load in stereo':
            assert np.array_equal(got[0].reshape(-1, channels), expected)


@pytest.mark.parametrize("container, subtype", [
    ('WAV', 'PCM_U8'), ('RF64', 'PCM_U8'), ('RF64', 'PCM_24'), ('AIFF', 'PCM_S8'),
    ('AIFF', 'PCM_24'), ('AIFF', 'ULAW')])
def test_the_byte_that_fills_up_is_not_missed(tmp_path, container, subtype):
    """Samples of an odd length have one more behind them, and not every program writes it."""
    path = tmp_path / "take"
    sf.write(str(path), 0.3 * np.sin(np.arange(16001) / 9), 16000, subtype, format=container)
    whole = path.read_bytes()
    name = b'SSND' if container == 'AIFF' else b'data'
    odd = whole[:whole.index(name) + (16 if container == 'AIFF' else 8)
                + 16001 * (3 if subtype == 'PCM_24' else 1)]
    assert len(odd) % 2 and len(whole) - len(odd) in (0, 1)
    for data in (odd, odd + b'\0'):
        path.write_bytes(data)
        # in an AIFF libsndfile counts it for a sample of 8 bits
        frames = len(sf.read(str(path))[0])
        assert frames in (16001, 16002)
        assert len(_in_silence(file_load, path)[0]) == frames
        assert _in_silence(kudio.audio_info, path).frames == frames


@pytest.mark.parametrize("container, codecs", [
    ('wav', ['pcm_u8', 'pcm_s16le', 'pcm_s24le', 'pcm_f32le', 'pcm_mulaw', 'adpcm_ima_wav',
             'adpcm_ms']),
    ('rf64', ['pcm_u8', 'pcm_s16le', 'pcm_s24le', 'pcm_f32le']),
    ('aiff', ['pcm_s8', 'pcm_s16be', 'pcm_s16le', 'pcm_s24be', 'pcm_f32be', 'pcm_alaw']),
    ('au', ['pcm_s8', 'pcm_s16be', 'pcm_s24be', 'pcm_f32be', 'pcm_mulaw']),
    ('caf', ['pcm_s16le', 'pcm_s24le', 'pcm_f32le']), ('w64', ['pcm_s16le'])])
def test_what_ffmpeg_writes_is_not_taken_for_a_cut_file(tmp_path, container, codecs):
    """Into a file, with its name and more behind the samples, and into a pipe, where it does
    not know their length."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if os.environ.get("KUDIO_REQUIRE_FFMPEG") == "1":
            pytest.fail("ffmpeg not installed, and KUDIO_REQUIRE_FFMPEG=1")
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "take"
    y = np.round(9000 * np.sin(np.arange(4001 * 2) / 9)).astype('<i2').tobytes()
    form = ['-rf64', 'always', '-f', 'wav'] if container == 'rf64' else ['-f', container]
    for codec in codecs:
        for out in (str(path), 'pipe:1'):
            done = subprocess.run(
                [ffmpeg, '-y', '-loglevel', 'error', '-f', 's16le', '-ar', '16000', '-ac', '2',
                 '-i', '-', '-metadata', 'title=abc', '-c:a', codec, *form, out],
                input=y, stdout=subprocess.PIPE, check=True)
            if out == 'pipe:1':
                path.write_bytes(done.stdout)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                frames = len(file_load(path)[0]), kudio.audio_info(path).frames
            assert frames[0] == frames[1] and 4001 <= frames[0] < 4001 + 2048, (codec, out)
            # of an RF64 in a pipe it leaves the length as 0
            said = {str(w.message).split(": ")[1] for w in caught}
            zero = container == 'rf64' and out == 'pipe:1'
            assert said == ({"its header gives the length of its samples as 0, which a recorder "
                             "that stopped before it could go back to its header leaves; the "
                             "0.25 s after the header were read"} if zero else set()), codec


def test_an_rf64_of_more_than_4_gb_is_held_to_its_header(tmp_path, sine):
    path = tmp_path / "take.wav"
    sf.write(str(path), sine, 16000, 'PCM_16', format='RF64')
    data = bytearray(path.read_bytes())
    at = data.index(b'ds64') + 8
    data[at:at + 24] = struct.pack('<QQQ', 5000000100, 5000000000, 2500000000)
    data[data.index(b'data') + 4:][:4] = b'\xff' * 4
    path.write_bytes(bytes(data))
    with pytest.warns(UserWarning, match=r"says 156250\.00 s and 1\.00 s are there"):
        assert len(file_load(path)[0]) == 16000


@pytest.mark.parametrize("head", [{'riff': b'RF64'}, {'riff': b'RIFX'}, {'riff': b'FORM'},
                                  {'form': b'AVI '}], ids=str)
def test_the_same_chunks_in_another_container_are_not_judged(tmp_path, head):
    from kudio.core.io import _samples, _shortfall
    path = _listed(tmp_path / "a.wav", FMT, _data(32000, 16000))
    assert _shortfall(_samples(path)) == (1.0, 16000)
    assert _shortfall(_samples(_listed(path, FMT, _data(32000, 16000), **head))) is None


@pytest.mark.parametrize("average", [0, 1, 0xFFFFFFFF])
def test_the_seconds_of_samples_are_counted(tmp_path, average):
    """Not every writer fills in the bytes a second that a player goes by."""
    path = _listed(tmp_path / "a.wav", _fmt(average), _data(32000, 16000))
    with pytest.warns(UserWarning, match=r"says 1\.00 s and 0\.50 s are there"):
        kudio.audio_info(path, peak=False)


class _OnACard(io.FileIO):
    """A file on a disk that cannot have a larger one. On Linux a seek past that is an error,
    from 4 GB on with FAT32; Windows goes there and reads nothing."""

    def seek(self, offset, whence=os.SEEK_SET):
        end = os.fstat(self.fileno()).st_size
        if offset + (0, self.tell(), end)[whence] > end:
            raise OSError(22, "Invalid argument")
        return super().seek(offset, whence)


def _sent_on(container, length):
    """500 samples, where a header or what looks like one sends whoever reads it *length* bytes
    on: from the samples, from what is in front of them, or from the sound itself, which begins
    like a chunk and has no length."""
    out = io.BytesIO()
    noise = np.random.default_rng(0).integers(-9000, 9000, 500).astype(np.int16)
    sf.write(out, noise, 16000, 'PCM_16', format=container)
    data = out.getvalue()
    if container == 'AU':
        told = struct.pack('>I', length)
        return {'samples': data[:8] + told + data[12:], 'before': data[:4] + told + data[8:]}
    layout, name, lead = {'AIFF': ('>4sI', b'SSND', 8), 'CAF': ('>4sq', b'data', 4)}.get(
        container, ('<4sI', b'data', 0))
    at, size = data.index(name), struct.calcsize(layout)
    head, body, long = data[:at], data[at + size:], length
    if container == 'RF64':
        length = min(length, 0xFFFFFFFF)

    def file(told, long, before=b'', sound=body):
        first = head
        if container == 'RF64':
            place = head.index(b'ds64') + 16
            first = head[:place] + struct.pack('<Q', long) + head[place + 8:]
        return first + before + struct.pack(layout, name, told) + sound

    like = struct.pack(layout, b'take', length)
    return {'samples': file(length, long), 'before': file(len(body), len(body), like),
            'sound': file(lead, 0, b'', body[:lead] + like + body[lead + size:])}


@pytest.mark.parametrize("container, length", [
    *((container, 0xFFFFFFFF) for container in ('WAV', 'RF64', 'AIFF', 'AU', 'CAF')),
    *((container, length) for container in ('RF64', 'CAF') for length in (1 << 45, (1 << 62) - 1))])
def test_no_header_sends_it_past_the_end_of_a_card(tmp_path, monkeypatch, container, length):
    def heard(read, path):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            try:
                return read(path), [str(w.message) for w in said]
            except AudioIOError as e:
                return str(e)

    reads = (audio_io._samples, lambda p: file_load(p)[0].tolist(), kudio.audio_info,
             lambda p: kudio.audio_info(p, peak=False),
             lambda p: [block.own.tolist() for block in file_blocks(p, seconds=0.01)],
             lambda p: kudio.find_repeats([p], min_seconds=0.01))
    for where, data in _sent_on(container, length).items():
        path = tmp_path / where
        path.write_bytes(data)
        expected = [heard(read, path) for read in reads]
        with monkeypatch.context() as patch:
            patch.setattr(audio_io, "open", lambda path, mode: _OnACard(path), raising=False)
            assert [heard(read, path) for read in reads] == expected, where
        if where == 'sound':
            assert len(expected[1][0]) == 500


def test_a_header_put_right_ends_where_its_file_does(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_io, "open", lambda path, mode: _OnACard(path), raising=False)
    path = tmp_path / "take"
    path.write_bytes(b'0123456789')
    with contextlib.closing(audio_io._Headed(path, b'ab', 7)) as f:
        assert f.read() == b'ab789'
        for place in (5, 6, 1 << 45):
            f.seek(place)
            assert f.read(4) == b''
        f.seek(1)
        assert f.read(3) == b'b78'


@pytest.mark.parametrize("container", ['WAV', 'RF64', 'AIFF', 'AU', 'CAF'])
def test_no_header_is_too_broken_for_its_samples_to_be_looked_for(tmp_path, monkeypatch, sine,
                                                                  container):
    from kudio.core.io import _samples
    monkeypatch.setattr(audio_io, "open", lambda path, mode: _OnACard(path), raising=False)
    path = tmp_path / "take"
    sf.write(str(path), sine[:500], 16000, 'PCM_16', format=container)
    whole = path.read_bytes()
    begin = len(whole) - 1000                         # a CAF has 4 kB before its samples
    places = [*range(4, min(100, begin)), *range(begin - 16, begin + 16)]
    rng = np.random.default_rng(0)
    cut = [whole[:keep] for keep in (*range(120), *range(begin - 20, begin + 20))]
    for _ in range(300):
        broken = bytearray(whole[:int(rng.integers(begin + 16, len(whole)))])
        for _ in range(int(rng.integers(1, 6))):
            broken[int(rng.choice(places))] = int(rng.integers(0, 256))
        cut.append(bytes(broken))
    known = 0
    for content in cut:
        path.write_bytes(content)
        samples = _samples(path)
        if samples is not None:
            known += 1
            assert 0 <= samples.there <= len(content) and 0 <= samples.skip <= len(content)
            assert samples.told is None or samples.told >= 0
    assert known > 100


def test_no_header_is_too_broken_to_be_looked_at(tmp_path, sine):
    """Whatever is in it, the answer is a number of bytes or none."""
    from kudio.core.io import _samples, _shortfall
    path = tmp_path / "take.wav"
    save_wave(path, sine[:500], 16000)
    whole = path.read_bytes()
    rng = np.random.default_rng(0)
    cut = [whole[:keep] for keep in range(60)]
    for _ in range(300):
        broken = bytearray(whole[:int(rng.integers(60, len(whole)))])
        for _ in range(int(rng.integers(1, 6))):
            broken[int(rng.integers(0, 60))] = int(rng.integers(0, 256))
        cut.append(bytes(broken))
    for content in cut:
        path.write_bytes(content)
        short = _shortfall(_samples(path))
        assert short is None or (short[0] > 0 and short[1] > 0)
    path.write_bytes(_riff(*[(b'JUNK', 0, b'')] * 10000, FMT, _data(32000, 10)))
    assert _shortfall(_samples(path)) is None, "given up after so many"


def test_a_cut_file_can_be_made_one_that_is_not_read(tmp_path, sine):
    """The way out for a sweep over a corpus, as inspection.md gives it."""
    save_wave(tmp_path / "take.wav", sine, 16000)
    whole, _ = file_load(tmp_path / "take.wav")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*cut short")
        assert np.array_equal(file_load(tmp_path / "take.wav")[0], whole)
        _cut(tmp_path / "take.wav", 0.5)
        with pytest.raises(AudioIOError, match="may have been cut short"):
            file_load(tmp_path / "take.wav")


def test_a_folder_of_takes_names_the_one_that_was_cut(tmp_path, sine):
    for name in ("a", "b"):
        save_wave(tmp_path / f"{name}.wav", sine, 16000)
    _cut(tmp_path / "b.wav", 0.5)
    with pytest.warns(UserWarning) as caught:
        result = kudio.convert_folder(tmp_path, tmp_path / "out")
    assert result.written == 2
    said = [str(w.message) for w in caught]
    assert len(said) == 1 and said[0].startswith(f"{tmp_path / 'b.wav'}: the header says")


def test_a_set_that_is_scored_says_it_with_the_item(tmp_path, sine):
    """The rate of the set is read from the headers of its items before that,
    which is no place to say it as well."""
    for side in ("ref", "deg"):
        for name in ("a", "b"):
            save_wave(tmp_path / side / f"{name}.wav", 0.5 * sine + 0.01, 16000)
        _cut(tmp_path / side / "a.wav", 0.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = kudio.score_dataset(tmp_path / "deg", reference=tmp_path / "ref",
                                     metrics=["snr"])
    said = [str(w.message) for w in caught if "cut short" in str(w.message)]
    assert len(said) == 1 and said[0].startswith("score_dataset(): 1 of 2 items")
    notes = {row['id']: row['notes'] for row in result.rows}
    assert [note.split(": the header says")[0] for note in notes['a']] == [
        str(tmp_path / side / "a.wav") for side in ("ref", "deg")]
    assert not notes['b']


# -- 5.0.1j: inputs that are not there, a header that says 0, DWVW, ALAC_32 ------

def test_a_src_that_is_not_there_is_said_to_be_missing(tmp_path):
    """Not 'no audio files found in', which sounds like a folder without
    audio, when it is a name that is wrong."""
    for call, where in ((kudio.convert_folder, "convert_folder"),
                        (kudio.enhance_folder, "enhance_folder")):
        with pytest.raises(kudio.AudioIOError,
                           match=rf"^{where}\(\): src '.*claen' does not exist$"):
            call(str(tmp_path / "claen"), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_whole_input_that_finds_nothing_is_refused(tmp_path):
    """load_waves gave [] and copy_waves made its folder and gave [], a log
    line nobody sees beside them: one folder named wrong was 0 examples."""
    missing = str(tmp_path / "claen")
    with pytest.raises(kudio.AudioIOError, match=r"^load_waves\(\): wave '.*claen' does not exist"):
        kudio.load_waves(missing)
    with pytest.raises(kudio.AudioIOError, match=r"^copy_waves\(\): wave_ '.*claen' does not exist"):
        kudio.copy_waves(tmp_path / "picked", missing)
    assert not (tmp_path / "picked").exists()
    (tmp_path / "none").mkdir()
    with pytest.raises(kudio.AudioIOError, match=r"^load_waves\(\): no audio files found in"):
        kudio.load_waves(str(tmp_path / "none"))
    # one missing entry of a list is skipped, as it was
    save_wave(tmp_path / "a.wav", np.zeros(160), 16000)
    assert len(kudio.load_waves([str(tmp_path / "a.wav"), missing])) == 1


def _zero_length(path, sr=16000, seconds=6):
    y = (0.3 * np.sin(2 * np.pi * 220 * np.arange(seconds * sr) / sr)).astype(np.float32)
    save_wave(path, y, sr)
    data = bytearray(path.read_bytes())
    at = data.index(b'data') + 4
    struct.pack_into('<I', data, at, 0)
    struct.pack_into('<I', data, 4, 0)
    path.write_bytes(bytes(data))
    return seconds * sr


def test_a_wav_whose_header_says_0_samples_is_read_to_its_end(tmp_path):
    """A recorder that stopped before it could go back to its header leaves
    0 there; libsndfile read the six seconds after it as none."""
    path = tmp_path / "take.wav"
    n = _zero_length(path)
    with pytest.warns(UserWarning, match=r"its header gives the length of its samples as 0"):
        y, sr = file_load(path)
    assert len(y) == n and sr == 16000
    with pytest.warns(UserWarning, match=r"its header gives the length of its samples as 0"):
        info = kudio.audio_info(path)
    assert info.frames == n and info.duration == 6.0 and info.peak > 0.29
    with pytest.warns(UserWarning, match=r"its header gives the length of its samples as 0"):
        assert kudio.audio_info(path, peak=False).frames == n
    with pytest.warns(UserWarning, match=r"its header gives the length"):
        result = kudio.convert_folder(str(tmp_path), tmp_path / "out")
    assert result.written == 1 and not result.failed


#: a container, and in it the numbers a program that is stopped has not come back to: the
#: name of a chunk, how far behind it they are, what is there
STOPPED = {
    'RF64': [(b'ds64', 8, bytes(24)), (b'data', 4, b'\xff' * 4)],
    'AIFF': [(b'SSND', 4, struct.pack('>I', 8)), (b'COMM', 10, bytes(4))],
    'AU': [(b'.snd', 8, bytes(4))],
    'CAF': [(b'data', 4, struct.pack('>q', 4))],
}


def _stopped(path, container, y, subtype='PCM_16'):
    """*path* as soundfile leaves it to a program that is stopped, and its samples."""
    sf.write(str(path), y, 16000, subtype, format=container)
    whole, _ = sf.read(str(path), dtype='float32')
    data = bytearray(path.read_bytes())
    for name, at, number in STOPPED[container]:
        at += data.index(name)
        data[at:at + len(number)] = number
    path.write_bytes(bytes(data))
    assert len(sf.read(str(path))[0]) == 0, "read as it is, or this tests nothing"
    return whole


@pytest.mark.parametrize("container, subtype", [
    (container, subtype) for container in STOPPED
    for subtype in ('PCM_16', 'PCM_24', 'FLOAT', 'DOUBLE', 'ULAW')])
@pytest.mark.parametrize("channels", [1, 2])
def test_a_file_its_program_did_not_finish_is_read(tmp_path, sine, container, subtype, channels):
    path = tmp_path / "take"
    whole = _stopped(path, container, np.stack([sine, -sine], axis=1)[:, :channels], subtype)
    assert len(whole) == len(sine)
    for read in (lambda: file_load(path, mono=False)[0],
                 lambda: np.concatenate([b.own for b in file_blocks(path, seconds=0.3)])):
        with pytest.warns(UserWarning) as caught:
            assert np.array_equal(read(), whole)
        assert [str(w.message) for w in caught] == [
            f"{path}: its header gives the length of its samples as 0, which a recorder that "
            f"stopped before it could go back to its header leaves; the 1.00 s after the header "
            f"were read"]
    for peak in (True, False):
        with pytest.warns(UserWarning, match="the length of its samples as 0"):
            info = kudio.audio_info(path, peak=peak)
        assert (info.frames, info.channels, info.format) == (len(whole), channels, container)


def test_a_program_that_is_stopped_leaves_what_the_tests_make(tmp_path):
    """The programs that write with soundfile, killed after a second of it."""
    code = ("import os, sys, numpy as np, soundfile as sf\n"
            "y = np.linspace(-0.5, 0.5, 16000)\n"
            "files = [sf.SoundFile(sys.argv[1] + form, 'w', 16000, 1, 'PCM_16', format=form)\n"
            "         for form in ('WAV', 'RF64', 'AIFF', 'AU', 'CAF')]\n"
            "for f in files:\n"
            "    f.write(y)\n"
            "os._exit(1)\n")
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "a.")], timeout=300)
    whole = np.round(np.linspace(-0.5, 0.5, 16000) * 32768) / 32768
    for container in ('WAV', *STOPPED):
        with pytest.warns(UserWarning, match="the length of its samples as 0"):
            y, _ = file_load(tmp_path / f"a.{container}")
        assert len(y) == 16000 and np.max(np.abs(y - whole)) < 1e-4, container


def test_a_caf_that_does_not_know_its_length_is_read(tmp_path, sine):
    """-1 is what the format has for that, and what ffmpeg writes to a pipe."""
    path = tmp_path / "take.caf"
    whole = _stopped(path, 'CAF', sine)
    data = path.read_bytes()
    at = data.index(b'data') + 4
    path.write_bytes(data[:at] + b'\xff' * 8 + data[at + 8:])
    assert np.array_equal(_in_silence(file_load, path)[0], whole)
    assert _in_silence(kudio.audio_info, path).frames == len(whole)


def _au(path, y, length, begin=24, endian='BIG'):
    """An AU whose header says its samples are *length* bytes and begin at *begin*."""
    sf.write(str(path), y, 16000, 'PCM_16', endian, 'AU')
    data = path.read_bytes()
    path.write_bytes(data[:4] + struct.pack('>II' if endian == 'BIG' else '<II', begin, length)
                     + data[12:24] + bytes(begin - 24) + data[24:])


@pytest.mark.parametrize("endian", ['BIG', 'LITTLE'])
@pytest.mark.parametrize("begin", [24, 1024])
@pytest.mark.parametrize("beyond, alone", [(-1, True), (0, False)])
def test_an_au_that_ends_past_2_gb_by_its_header_is_read(tmp_path, sine, endian, begin, beyond,
                                                         alone):
    """libsndfile reads none of it, and all of one that is a byte shorter."""
    path = tmp_path / "take.au"
    _au(path, sine, 2 ** 31 - begin + beyond, begin, endian)
    whole, _ = sf.read(str(path), dtype='float32')
    assert len(whole) == (len(sine) if alone else 0)
    # a program that streams may leave the largest number there is, so neither is a cut file
    y, _ = _in_silence(file_load, path)
    assert len(y) == len(sine) and np.max(np.abs(y - sine)) < 1e-4
    assert _in_silence(kudio.audio_info, path).frames == len(sine)


@pytest.mark.parametrize("length, alone", [(0xFFFFFFFE, False), (0xFFFFFFFF, True)], ids=str)
def test_the_last_length_of_an_au_is_one_that_is_not_known(tmp_path, sine, length, alone):
    path = tmp_path / "take.au"
    _au(path, sine, length)
    assert sf.info(str(path)).frames == (len(sine) if alone else 0)
    assert len(_in_silence(file_load, path)[0]) == len(sine)
    info = _in_silence(kudio.audio_info, path)
    assert info.frames == len(sine) and info.missing_seconds is None


@pytest.mark.parametrize("length", [2200000000, 3000000000, 4200000000])
def test_an_au_of_2_to_4_gb_is_held_to_its_header(tmp_path, sine, length):
    path = tmp_path / "take.au"
    _au(path, sine, length)
    assert sf.info(str(path)).frames == 0, "read as it is, or this tests nothing"
    said = re.escape(f"the header says {length / 32000:.2f} s and 1.00 s are there, "
                     f"{length - 32000} bytes fewer")
    for read in (lambda: file_load(path)[0],
                 lambda: np.concatenate([b.own for b in file_blocks(path, seconds=0.3)])):
        with pytest.warns(UserWarning, match=said) as caught:
            y = read()
        assert len(caught) == 1 and np.max(np.abs(y.reshape(-1) - sine)) < 1e-4
    for peak in (True, False):
        with pytest.warns(UserWarning, match=said):
            info = kudio.audio_info(path, peak=peak)
        assert info.frames == len(sine)
        assert info.missing_seconds == pytest.approx(length / 32000 - 1)


@pytest.mark.parametrize("length", [2 ** 63 - 1, -2 ** 63])
def test_a_caf_with_a_chunk_that_goes_on_for_ever_is_refused(tmp_path, sine, length):
    path = tmp_path / "take.caf"
    sf.write(str(path), sine, 16000, 'PCM_16', format='CAF')
    data = path.read_bytes()
    path.write_bytes(data[:52] + struct.pack('>4sq', b'free', length) + data[52:])
    for read in (file_load, kudio.audio_info):
        with pytest.raises(AudioIOError, match="malformed"):
            read(path)


def test_an_aiff_that_does_not_know_its_length_is_read(tmp_path, sine):
    """The least that is one is 8, for two numbers before the samples. ffmpeg leaves 0."""
    path = tmp_path / "take.aiff"
    whole = _stopped(path, 'AIFF', sine)
    data = path.read_bytes()
    at = data.index(b'SSND') + 4
    path.write_bytes(data[:at] + bytes(4) + data[at + 4:])
    assert np.array_equal(_in_silence(file_load, path)[0], whole)
    assert _in_silence(kudio.audio_info, path).frames == len(whole)


#: what may follow the samples: the name of the program, and a chunk of an odd length
AFTER = {'<4sI': struct.pack('<4sI', b'LIST', 26) + b'INFOISFT\x0e\0\0\0Lavf62.0.100\0\0'
                 + struct.pack('<4sI', b'junk', 3) + b'abc\0',
         '>4sI': struct.pack('>4sI', b'NAME', 3) + b'abc\0' + struct.pack('>4sI', b'ANNO', 0),
         '>4sq': struct.pack('>4sq', b'info', 7) + b'\0\0\0\0abc'}


@pytest.mark.parametrize("container, layout", [
    ('WAV', '<4sI'), ('RF64', '<4sI'), ('AIFF', '>4sI'), ('CAF', '>4sq')])
def test_a_file_without_samples_is_empty_whatever_follows(tmp_path, container, layout):
    path = tmp_path / "take"
    sf.write(str(path), np.zeros(0), 16000, 'PCM_16', format=container)
    empty = path.read_bytes()
    for after in (AFTER[layout], AFTER[layout][:-1] if container == 'WAV' else b''):
        path.write_bytes(empty + after)
        assert len(_in_silence(file_load, path)[0]) == 0
        assert _in_silence(lambda p: list(file_blocks(p)), path) == []
        assert _in_silence(kudio.audio_info, path).frames == 0


@pytest.mark.parametrize("container", ['WAV', *STOPPED])
def test_silence_is_not_taken_for_chunks(tmp_path, container):
    """Eight bytes of 0 are a chunk without a name and with nothing in it."""
    path = tmp_path / "take"
    if container == 'WAV':
        path.write_bytes(_riff(FMT, _data(0, 32000)))
    else:
        _stopped(path, container, np.zeros(16000))
    with pytest.warns(UserWarning, match="the 1.00 s after the header were read"):
        y, _ = file_load(path)
    assert len(y) == 16000


def test_a_wav_with_no_samples_is_still_empty(tmp_path):
    import warnings
    path = tmp_path / "empty.wav"
    save_wave(path, np.zeros(0), 16000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(file_load(path)[0]) == 0
        assert kudio.audio_info(path).frames == 0


@pytest.mark.parametrize("suffix", [".raw", ".aiff"])
@pytest.mark.parametrize("subtype", ["DWVW_12", "DWVW_16", "DWVW_24"])
def test_dwvw_is_refused_in_any_format(tmp_path, suffix, subtype):
    """RAW has no header to read back, and a RAW DWVW file nothing could open
    was written as if all was well."""
    path = tmp_path / f"take{suffix}"
    with pytest.raises(kudio.AudioIOError, match=r"cannot read it back"):
        save_wave(path, 0.1 * np.ones(1600), 16000, subtype=subtype)
    assert not path.exists() and not list(tmp_path.iterdir())


@pytest.mark.parametrize("channels", [1, 2, 6])
@pytest.mark.parametrize("subtype", ["ALAC_16", "ALAC_20", "ALAC_24", "ALAC_32"])
def test_alac_is_written_right_or_refused_with_the_file_kept(tmp_path, subtype, channels):
    """libsndfile's ALAC wrote loud noise off by up to 2, in whole packets of 4096
    frames, and nothing said so: at 32 bits on one channel, at 20 and 24 bits on
    two or more. A sine had passed."""
    if subtype not in sf.available_subtypes("CAF"):
        pytest.skip("this libsndfile has no ALAC")
    path = tmp_path / "take.caf"
    save_wave(path, 0.1 * np.sin(np.arange(4000) / 10), 16000, subtype="ALAC_16")
    before = path.read_bytes()
    x = 0.3 * np.random.default_rng(1).standard_normal((48000, channels))
    try:
        # SD 0.3 puts some 0.1 % of it past full scale, and that is said
        with pytest.warns(UserWarning, match=r"^save_wave\(\): \d+ of the \d+ samples are "
                                             r"past full scale"):
            save_wave(path, x, 16000, subtype=subtype)
    except AudioIOError as e:
        assert str(e).startswith(f"Could not write audio file: {path} (libsndfile's ALAC "
                                 f"encoder wrote {subtype} with samples off by up to ")
        assert path.read_bytes() == before
    else:
        back = sf.read(path, dtype="float64", always_2d=True)[0]
        step = 2.0 ** (1 - int(subtype.split("_")[1]))
        assert np.max(np.abs(back - np.clip(x, -1, 1))) <= step
    assert [p.name for p in tmp_path.iterdir()] == ["take.caf"]


@pytest.mark.parametrize("subtype", ["ALAC_16", "ALAC_20", "ALAC_24", "ALAC_32"])
def test_alac_past_full_scale_is_clipped_and_said_as_pcm_is(tmp_path, subtype):
    """ALAC holds integers too, but save_wave left a sample past 1.0 to
    libsndfile, which clipped it and said nothing."""
    if subtype not in sf.available_subtypes("CAF"):
        pytest.skip("this libsndfile has no ALAC")
    path = tmp_path / "take.caf"
    x = 1.5 * np.sin(2 * np.pi * np.arange(16000) / 160)
    with pytest.warns(UserWarning) as said:
        save_wave(path, x, 16000, subtype=subtype)
    over = int(np.count_nonzero(np.abs(x) > 1))
    assert [str(w.message) for w in said] == [
        f"save_wave(): {over} of the 16000 samples are past full scale, the highest at 1.5, "
        f"and are clipped to it in {path} ({subtype})"]
    back = sf.read(path, dtype="float64")[0]
    assert np.max(np.abs(back - np.clip(x, -1, 1))) <= 2.0 ** (1 - int(subtype[5:]))


_LOSSLESS = [(container, subtype) for container in ("FLAC", "WAV", "AIFF", "CAF", "W64", "RF64",
                                                   "WAVEX")
             for subtype in ("PCM_S8", "PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE")
             if container in sf.available_formats()
             and subtype in sf.available_subtypes(container)]


@pytest.mark.parametrize("container, subtype", _LOSSLESS, ids=[" ".join(c) for c in _LOSSLESS])
def test_the_lossless_subtypes_read_back_as_written_from_loud_signals(tmp_path, container,
                                                                       subtype):
    """What no read-back looks at: every PCM, FLOAT and DOUBLE subtype of the
    lossless containers comes back as save_wave rounded it, from Gaussian
    noise of SD 0.3, uniform noise of +-0.95, a full-scale square wave and a
    sine of 1.5 clipped, on 2 and 6 channels."""
    rng = np.random.default_rng(0)
    t = np.arange(16000) / 16000
    path = tmp_path / f"take.{container.lower()}"
    for channels in (2, 6):
        for x in (0.3 * rng.standard_normal((16000, channels)),
                  rng.uniform(-0.95, 0.95, (16000, channels)),
                  np.repeat(np.sign(np.sin(2 * np.pi * 50 * t) + 1e-12)[:, None], channels, 1),
                  np.repeat(1.5 * np.sin(2 * np.pi * 220 * t)[:, None], channels, 1)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                save_wave(path, x, 16000, subtype=subtype)
            back = sf.read(path, dtype="float64", always_2d=True)[0]
            if subtype == "DOUBLE":
                want = x
            elif subtype == "FLOAT":
                want = x.astype(np.float32).astype(np.float64)
            else:
                bits = 8 if subtype in ("PCM_S8", "PCM_U8") else int(subtype[4:])
                full = 2.0 ** (bits - 1)
                held = np.clip(x, -1, 1)
                held = held if bits == 32 else held.astype(np.float32).astype(np.float64)
                want = np.clip(np.round(held * full), -full, full - 1) / full
            assert np.array_equal(back, want), (channels, float(np.max(np.abs(back - want))))


def test_alac_32_keeps_32_bits(tmp_path):
    """Through float32 it kept 24, 1.5e-8 off where PCM_32 is 2.3e-10."""
    if 'ALAC_32' not in sf.available_subtypes('CAF'):
        pytest.skip("this libsndfile has no ALAC")
    x = 0.7 * np.sin(2 * np.pi * 441 * np.arange(44100) / 44100)
    save_wave(tmp_path / "a.caf", x, 44100, subtype="ALAC_32")
    back = sf.read(tmp_path / "a.caf", dtype="float64")[0]
    assert np.max(np.abs(back - x)) < 1e-9
