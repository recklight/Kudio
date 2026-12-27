# -*- coding: utf-8 -*-
import io
import os
import pathlib
import re
import sys
import types

import numpy as np
import pytest
from scipy.io import wavfile

from kudio.cli import build_parser, main


def _write(path, freq=440, sr=16000, seconds=1.0):
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    y = (0.5 * np.sin(2 * np.pi * freq * t) * np.iinfo(np.int16).max).astype(np.int16)
    wavfile.write(str(path), sr, y)


@pytest.mark.parametrize("argv", [
    ["info", "x.wav"],
    ["convert", "a.wav", "b.wav", "--rate", "8000"],
    ["synth", "--clean", "c", "--noise", "n", "--out", "o"],
    ["trim", "a.wav", "b.wav"],
    ["devices"],
])
def test_parser_accepts_subcommands(argv):
    args = build_parser().parse_args(argv)
    assert args.command == argv[0]


def test_info_command(tmp_path, capsys):
    f = tmp_path / "t.wav"
    _write(f)
    assert main(["info", str(f)]) == 0
    out = capsys.readouterr().out
    assert "samplerate: 16000" in out
    assert "duration" in out


def test_convert_command(tmp_path):
    src = tmp_path / "s.wav"
    dst = tmp_path / "d.wav"
    _write(src)
    assert main(["convert", str(src), str(dst), "--rate", "8000"]) == 0
    import soundfile as sf
    info = sf.info(str(dst))
    assert info.samplerate == 8000


def test_trim_command(tmp_path):
    src = tmp_path / "s.wav"
    dst = tmp_path / "d.wav"
    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    y = np.concatenate([np.zeros(sr // 2), tone, np.zeros(sr // 2)])
    wavfile.write(str(src), sr, (y * np.iinfo(np.int16).max).astype(np.int16))
    assert main(["trim", str(src), str(dst), "--top-db", "20"]) == 0
    assert dst.is_file()


def _write_speech(path, sr=16000, seconds=6.0, seed=0):
    from conftest import make_speech
    import kudio
    kudio.save_wave(str(path), make_speech(sr=sr, seconds=seconds, seed=seed), sr)


@pytest.mark.parametrize("argv", [
    ["report", "x.wav"],
    ["repeats", "x", "--min-seconds", "2"],
    ["loudness", "x.wav"],
    ["normalize", "a.wav", "b.wav", "--lufs", "-23"],
    ["vad", "x.wav"],
    ["pitch", "x.wav"],
    ["align", "a.wav", "b.wav"],
    ["room", "ir.wav"],
    ["channel", "a.wav", "b.wav"],
    ["convert", "a", "b", "--recursive"],
])
def test_parser_accepts_the_new_subcommands(argv):
    assert build_parser().parse_args(argv).command == argv[0]


def test_normalize_targets_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["normalize", "a.wav", "b.wav", "--lufs", "-23", "--peak", "0.9"])


def test_report_command_prints_findings(tmp_path, capsys):
    f = tmp_path / "t.wav"
    _write(f)
    code = main(["report", str(f)])
    out = capsys.readouterr().out
    assert "dBFS" in out
    assert "perceptual score" in out          # the honesty note is not optional
    assert code in (0, 1)


def test_report_exits_nonzero_when_something_is_wrong(tmp_path, capsys):
    """A pure tone has no content above its own frequency: band-limited."""
    f = tmp_path / "tone.wav"
    _write(f)
    assert main(["report", str(f)]) == 1
    assert "·" in capsys.readouterr().out


def _take(seed=0, seconds=3.0, sr=16000):
    """Speech-like, with nothing for the report to find."""
    from test_report import _speech
    return _speech(sr, seconds, seed=seed).astype(np.float64)


def _reported(tmp_path, capsys, y, sr=16000, subtype="FLOAT"):
    """What ``kudio report`` returns, its lines, and those it ends with aside."""
    import soundfile as sf
    path = tmp_path / "take.wav"
    sf.write(str(path), y, sr, subtype=subtype)
    code = main(["report", str(path)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2:] == ["", "(This is a technical check. A perceptual score with no reference "
                              "needs a trained model — see kudio.dnsmos.)"]
    return code, lines[:-2]


def test_the_report_of_one_channel(tmp_path, capsys):
    import kudio
    y = _take().astype(np.float32)
    head = str(kudio.audio_report(y, 16000))
    fine = [head, "", "Nothing wrong that a measurement can see."]
    assert _reported(tmp_path, capsys, y) == (0, fine)
    assert _reported(tmp_path, capsys, y[:, None]) == (0, fine)
    hot = np.clip(4 * y, -1, 1)
    report = kudio.audio_report(hot, 16000)
    assert report.problems()
    assert _reported(tmp_path, capsys, hot) == (
        1, [str(report), "", *(f"· {said}" for said in report.problems())])


def test_the_report_lists_the_gaps_and_they_are_no_finding(tmp_path, capsys):
    """A take that went through a noise gate has them and nothing is wrong with it."""
    y = _take()
    y[8000:9600] = 0.0
    y[20000:21000] = 0.25
    code, lines = _reported(tmp_path, capsys, y)
    assert code == 0 and lines[1:] == [
        "", "Nothing wrong that a measurement can see.", "",
        "gap 0.500-0.600 s, held at 0", "gap 1.250-1.312 s, held at 0.25"]
    y = _take()
    for k in range(25):
        y[1900 * k + 100:1900 * k + 1100] = 0.0
    code, lines = _reported(tmp_path, capsys, y)
    listed = [line for line in lines if line.startswith("gap ")]
    assert len(listed) == 10 and listed[0] == "gap 0.006-0.069 s, held at 0"
    assert lines[-1] == "and 15 more, 0.938 s of them"


def test_a_stretch_that_may_be_no_gap_is_not_listed(tmp_path, capsys):
    """Noise under one step of 16 bits stays on one value for as long now and then."""
    import kudio
    y = np.round(0.17 * np.random.default_rng(0).standard_normal(48000)) / 32768
    gaps = kudio.find_gaps(y, 16000)
    assert gaps.unsure and not gaps.spans
    assert not any("gap " in line for line in _reported(tmp_path, capsys, y)[1])


def test_a_clipped_channel_is_found_beside_a_clean_one(tmp_path, capsys):
    """In the mean of the two nothing is at full scale, and that was all that was looked at."""
    import kudio
    clean, hot = _take(), np.clip(4 * _take(seed=1), -1, 1)
    assert kudio.audio_report((clean + hot) / 2, 16000).clipped_samples == 0
    code, lines = _reported(tmp_path, capsys, np.stack([hot, clean], axis=1))
    of = [kudio.audio_report(y.astype(np.float32), 16000) for y in (hot, clean)]
    assert code == 1 and lines == [
        "3.00s @ 16000 Hz · 2 channels",
        "channel 1: " + str(of[0]).split(" · ", 1)[1],
        *(f"  · {said}" for said in of[0].problems()),
        "channel 2: " + str(of[1]).split(" · ", 1)[1]]
    assert "samples clipped" in lines[2]


def test_both_channels_of_a_stereo_file_are_told_whatever_is_in_them(tmp_path, capsys):
    import kudio
    one, two = _take(), _take(seed=1)
    code, lines = _reported(tmp_path, capsys, np.stack([one, two], axis=1))
    of = [str(kudio.audio_report(y.astype(np.float32), 16000)).split(" · ", 1)[1]
          for y in (one, two)]
    assert (code, lines) == (0, [
        "3.00s @ 16000 Hz · 2 channels", f"channel 1: {of[0]}", f"channel 2: {of[1]}", "",
        "Nothing wrong that a measurement can see."])
    two[8000:9600] = 0.0
    code, gap = _reported(tmp_path, capsys, np.stack([one, two], axis=1))
    assert code == 0 and gap[:2] == lines[:2] and gap[3:] == [
        "  gap 0.500-0.600 s, held at 0", "", "Nothing wrong that a measurement can see."]


def _eight_channels():
    y = np.stack([_take(seed=k) for k in range(8)], axis=1)
    y[:, 1] = 0.0
    y[8000:9600, 4] = 0.0
    y[5, 6] = np.nan
    return y


@pytest.mark.filterwarnings("ignore:.*not finite")
def test_the_report_names_the_channels_with_something_in_them(tmp_path, capsys):
    code, lines = _reported(tmp_path, capsys, _eight_channels())
    assert code == 1
    assert [line.split(" dBFS")[0] for line in lines] == [
        "3.00s @ 16000 Hz · 8 channels",
        "channel 2: peak -inf", "  · the clip is digital silence",
        lines[3].split(" dBFS")[0], "  gap 0.500-0.600 s, held at 0",
        "channel 7: peak nan", lines[6],
        "5 channels with nothing found"]
    assert lines[3].startswith("channel 5: peak -")
    assert lines[6].startswith("  · 1 samples are not finite (NaN or inf)")
    y = np.stack([_take(seed=k) for k in range(3)], axis=1)
    assert _reported(tmp_path, capsys, y) == (
        0, ["3.00s @ 16000 Hz · 3 channels", "3 channels with nothing found"])
    y[8000:9600, :2] = 0.0
    code, lines = _reported(tmp_path, capsys, y)
    assert code == 0 and len(lines) == 6 and lines[-1] == "1 channel with nothing found"


@pytest.mark.filterwarnings("ignore:.*not finite")
@pytest.mark.parametrize("held, passes", [
    (48000 * 4, 8), (3 * 48000 * 4, 3), (8 * 48000 * 4, 1)])
def test_channels_too_big_to_hold_are_read_a_few_at_a_time(tmp_path, capsys, monkeypatch, held,
                                                          passes):
    import kudio
    import kudio.cli as cli
    want = _reported(tmp_path, capsys, _eight_channels())
    read = []
    blocks = kudio.file_blocks
    monkeypatch.setattr(kudio, "file_blocks",
                        lambda path, **kwargs: read.append(kwargs) or blocks(path, **kwargs))
    monkeypatch.setattr(cli, "_HELD", held)
    assert _reported(tmp_path, capsys, _eight_channels()) == want
    assert len(read) == passes


@pytest.mark.parametrize("harm, said", [
    ("cut short", "the header says 3.00 s and 1.50 s are there"),
    ("no length", "its header gives the length of its samples as 0"),
    ("nan", "it has samples that are not finite")])
def test_what_is_wrong_with_a_file_is_said_once_however_often_it_is_read(
        tmp_path, capsys, monkeypatch, harm, said):
    import soundfile as sf

    import kudio.cli as cli
    y = np.stack([_take(seed=k) for k in range(8)], axis=1)
    if harm == "nan":
        y[5, 6] = np.nan
    path = tmp_path / "take.wav"
    sf.write(str(path), y, 16000, subtype="FLOAT" if harm == "nan" else "PCM_16")
    data = bytearray(path.read_bytes())
    if harm == "cut short":
        del data[len(data) // 2:]
    elif harm == "no length":
        at = data.index(b"data") + 4
        data[at:at + 4] = bytes(4)
    path.write_bytes(data)
    monkeypatch.setattr(cli, "_HELD", 3 * 48000 * 4)
    main(["report", str(path)])
    warned = [line for line in capsys.readouterr().err.splitlines()
              if line.startswith("warning: ")]
    assert len(warned) == 1 and said in warned[0]


def _in_a_shell(*argv, **kwargs):
    """``python -m kudio.cli``, where the command is the module that runs. A warning that is
    given twice from the same line is shown once when main() is called, and twice there."""
    import subprocess
    root = str(pathlib.Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=os.pathsep.join(
        [root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    return subprocess.run([sys.executable, "-m", "kudio.cli", *map(str, argv)], env=env,
                          capture_output=True, timeout=120, **kwargs)


@pytest.mark.parametrize("channels", [1, 2])
def test_a_file_cut_short_is_said_once_in_a_shell(tmp_path, channels):
    import soundfile as sf
    path = tmp_path / "take.wav"
    sf.write(str(path), np.stack([_take()] * channels, axis=1), 16000)
    path.write_bytes(path.read_bytes()[:48044])
    ran = _in_a_shell("report", path)
    assert ran.returncode == 0
    assert ran.stderr.count(b"warning: ") == ran.stderr.count(b"the header says") == 1


@pytest.mark.skipif(sys.platform == "win32", reason="there is no /dev/stdin")
@pytest.mark.parametrize("channels", [1, 2, 3])
def test_a_recording_is_reported_from_a_pipe(tmp_path, channels):
    """cat take.wav | kudio report /dev/stdin. What was read of a pipe is gone."""
    import soundfile as sf
    path = tmp_path / "take.wav"
    y = np.stack([_take(seed=k) for k in range(channels)], axis=1)
    y[:, -1] = np.clip(4 * y[:, -1], -1, 1)
    sf.write(str(path), y, 16000)
    want, ran = _in_a_shell("report", path), _in_a_shell("report", "/dev/stdin",
                                                         input=path.read_bytes())
    assert (ran.returncode, ran.stdout, ran.stderr) == (1, want.stdout, b"")
    assert b"samples clipped" in ran.stdout


@pytest.mark.parametrize("channels", [1, 2, 3])
def test_what_can_be_read_only_once_is_read_only_once(tmp_path, capsys, monkeypatch, channels):
    import kudio
    y = np.stack([_take(seed=k) for k in range(channels)], axis=1)
    y[8000:9600, -1] = 0.0
    want = _reported(tmp_path, capsys, y)
    read = []
    load = kudio.file_load
    monkeypatch.setattr(kudio, "file_load",
                        lambda path, **kwargs: read.append(path) or load(path, **kwargs))
    monkeypatch.setattr("os.path.isfile", lambda path: False)       # a pipe is none
    monkeypatch.setattr(kudio, "audio_info", None)
    monkeypatch.setattr(kudio, "file_blocks", None)
    assert _reported(tmp_path, capsys, y) == want and len(read) == 1


def test_the_length_in_the_report_is_of_what_was_read(tmp_path, capsys):
    """A FLAC says how long it is in its header, and that is 6 s of the 3 here."""
    import soundfile as sf
    path = tmp_path / "take.flac"
    sf.write(str(path), np.stack([_take(), _take(seed=1)], axis=1), 16000)
    data = bytearray(path.read_bytes())
    word = int.from_bytes(data[18:26], "big")                 # the lower 36 bits of it
    assert word % 2 ** 36 == 48000
    data[18:26] = (word + 48000).to_bytes(8, "big")
    path.write_bytes(data)
    assert main(["report", str(path)]) == 0
    out, err = capsys.readouterr()
    assert out.startswith("3.00s @ 16000 Hz · 2 channels\n")
    assert "3.00 s could be read of the 6.00 s" in err


@pytest.mark.parametrize("channels", [1, 2])
def test_a_sample_too_large_for_the_gaps_is_still_reported(tmp_path, capsys, channels):
    y = np.stack([_take()] * channels, axis=1)
    y[8000:9600] = 0.0
    y[20000, 0] = 1e20
    code, lines = _reported(tmp_path, capsys, y)
    assert code == 1 and lines[channels - 1].split(" · ")[int(channels == 1)] == (
        "channel 1: peak 400.0 dBFS" if channels == 2 else "peak 400.0 dBFS")
    assert sum("gap 0.500-0.600 s" in line for line in lines) == channels - 1


def test_the_report_holds_no_more_than_it_says(tmp_path, capsys, monkeypatch):
    """Sixteen channels of 30 s: a few are held, and one at a time is measured."""
    import tracemalloc

    import soundfile as sf

    import kudio.cli as cli
    path = tmp_path / "take.wav"
    one = 4 * 30 * 16000
    y = _take(seconds=30.0)
    sf.write(str(path), np.stack([y] * 16, axis=1), 16000)
    monkeypatch.setattr(cli, "_HELD", 4 * one)
    main(["report", str(path)])                     # what it imports is not counted
    tracemalloc.start()
    try:
        main(["report", str(path)])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    said = cli._memory_taken(build_parser().parse_args(["report", str(path)]))
    assert said.endswith(f"29 MiB as 32-bit samples, and report, which measures one channel at a "
                         f"time, takes about {cli._amount(19 * one)} at its peak")
    assert 0.8 < peak / (19 * one) < 1.2, peak / one


def test_the_report_at_a_low_rate_and_of_no_samples(tmp_path, capsys):
    """The 50 ms of a gap are under the 16 samples it takes, below 320 Hz."""
    import soundfile as sf
    y = _take()[:3000]
    y[1000:1100] = 0.0
    lines = _reported(tmp_path, capsys, y, 100)[1]
    assert lines[-1] == "gap 10.000-11.000 s, held at 0"
    path = tmp_path / "none.wav"
    for channels in (1, 2):
        sf.write(str(path), np.zeros((0, channels)), 16000)
        assert main(["report", str(path)]) == 2
        out, err = capsys.readouterr()
        assert (out, err) == ("", "kudio report: audio_report(): got an empty waveform\n")


def _recordings(root):
    """Four takes of noise: b has a second of a, and d a second of itself."""
    import soundfile as sf
    takes = 0.1 * np.random.default_rng(0).standard_normal((4, 48000))
    takes[1, 4000:20000] = takes[0, 8000:24000]
    takes[3, 30000:46000] = takes[3, 1600:17600]
    for name, y in zip(("a.wav", "b.wav", "day 2/c.flac", "day 2/d.WAV"), takes):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(root / name), y, 16000)
    (root / "notes.txt").write_text("not audio")
    (root / "._a.wav").write_bytes(b"Finder's")
    return root


def test_the_repeats_of_a_folder(tmp_path, capsys):
    import soundfile as sf
    folder = _recordings(tmp_path / "in")
    assert main(["repeats", str(folder)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "b.wav 0.250-1.250 s is a.wav 0.500-1.500 s",
        "day 2/d.WAV 1.875-2.875 s is day 2/d.WAV 0.100-1.100 s"]
    assert main(["repeats", str(folder), "--min-seconds", "1.5"]) == 0
    assert capsys.readouterr().out == (
        "no passage of 1.5 s or longer was found twice in 4 file(s)\n"
        "(Silence, a steady tone and a copy at another rate or level are not listed.)\n")
    # the same take under two names, as WAV and as FLAC, in the order of the names
    y, _ = sf.read(str(folder / "a.wav"))
    sf.write(str(folder / "B again.flac"), y, 16000)
    assert main(["repeats", str(folder)]) == 1
    assert capsys.readouterr().out.splitlines()[:2] == [
        "a.wav 0.000-3.000 s is B again.flac 0.000-3.000 s",
        "b.wav 0.250-1.250 s is B again.flac 0.500-1.500 s"]


def test_repeats_says_what_is_wrong_with_the_folder(tmp_path, capsys):
    folder = _recordings(tmp_path / "in")
    (tmp_path / "none").mkdir()
    for argument, said in [
            (folder / "a.wav", f"{folder / 'a.wav'} is not a folder"),
            (tmp_path / "gone", f"{tmp_path / 'gone'} does not exist"),
            (tmp_path / "none", f"{tmp_path / 'none'} holds no audio file in a format "
                                f"soundfile reads")]:
        assert main(["repeats", str(argument)]) == 2
        assert capsys.readouterr() == ("", f"kudio repeats: {said}\n")
    (folder / "c.wav").write_bytes(b"not a wave file")
    assert main(["repeats", str(folder)]) == 2
    out, err = capsys.readouterr()
    assert out == "" and "c.wav" in err.splitlines()[-1]


@pytest.mark.skipif(sys.platform != "linux", reason="names are Unicode elsewhere")
def test_a_name_that_is_not_utf_8_is_told_by_repeats(tmp_path):
    import soundfile as sf
    sf.write(str(tmp_path / "a.wav"), _take(), 16000)
    os.rename(tmp_path / "a.wav", os.fsencode(tmp_path) + b"/caf\xe9.wav")
    ran = _in_a_shell("repeats", tmp_path)
    assert ran.returncode == 2 and ran.stdout == b""
    said = ran.stderr.splitlines()[-1]
    assert said.startswith(b"kudio repeats: Could not read audio file: ")
    assert b"/caf\\udce9.wav (" in said


def test_loudness_command(tmp_path, capsys):
    f = tmp_path / "t.wav"
    _write(f)
    assert main(["loudness", str(f)]) == 0
    assert "LUFS" in capsys.readouterr().out


def test_normalize_command_hits_the_target(tmp_path):
    import kudio
    src, dst = tmp_path / "s.wav", tmp_path / "d.wav"
    _write(src)
    assert main(["normalize", str(src), str(dst), "--lufs", "-20"]) == 0
    y, sr = kudio.file_load(dst, sr=None)
    assert kudio.loudness(y, sr) == pytest.approx(-20.0, abs=0.5)


def test_normalize_command_peak_mode(tmp_path):
    import kudio
    src, dst = tmp_path / "s.wav", tmp_path / "d.wav"
    _write(src)
    assert main(["normalize", str(src), str(dst), "--peak", "0.5"]) == 0
    assert kudio.audio_info(dst).peak == pytest.approx(0.5, abs=0.01)


def test_vad_command_lists_spans(tmp_path, capsys):
    f = tmp_path / "speech.wav"
    _write_speech(f)
    assert main(["vad", str(f)]) == 0
    out = capsys.readouterr().out
    assert "span(s)" in out
    assert re.search(r"\d\.\d{3} - +\d+\.\d{3}", out)


def _ansi_stdout(monkeypatch, encoding: str = "cp1252") -> io.TextIOWrapper:
    """stdout as Windows sets it up for `> file`: the ANSI code page, cp1252
    on an English system."""
    stream = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    monkeypatch.setattr(sys, "stdout", stream)
    return stream


@pytest.mark.parametrize("command", [["vad"], ["pitch", "--segments"]])
def test_span_listings_redirect_on_an_english_windows(tmp_path, monkeypatch, command):
    f = tmp_path / "speech.wav"
    _write_speech(f)
    stream = _ansi_stdout(monkeypatch)
    assert main([command[0], str(f), *command[1:]]) == 0
    stream.flush()
    out = stream.buffer.getvalue().decode("cp1252")
    assert re.search(r"\d\.\d{3} - +\d+\.\d{3}", out) and "?" not in out


def test_a_character_the_code_page_lacks_comes_out_as_a_question_mark(monkeypatch):
    import kudio.cli

    def run(args):
        print("Microphone (USB 麥克風)")
        return 0

    monkeypatch.setattr(kudio.cli, "_run", run)
    stream = _ansi_stdout(monkeypatch)
    assert main(["devices"]) == 0
    stream.flush()
    assert stream.buffer.getvalue().decode("cp1252").splitlines() == [
        "Microphone (USB ???)"]


def test_help_redirects_under_a_code_page_without_the_dash(monkeypatch):
    # cp1252 has the em dash in the help text and cp932, a Japanese Windows's, does not
    stream = _ansi_stdout(monkeypatch, "cp932")
    with pytest.raises(SystemExit) as done:
        main(["compare", "--help"])
    assert done.value.code == 0
    stream.flush()
    assert "usage: kudio compare" in stream.buffer.getvalue().decode("cp932")


def test_devices_puts_each_device_on_one_line(capsys):
    from kudio.cli import _cmd_devices

    # Windows's name for a Bluetooth hands-free endpoint, line break included
    name = "Headset (@System32\\drivers\\bthhfenum.sys,#2;%1 Hands-Free%0\r\n;(Buds))"

    fake = types.SimpleNamespace(
        list_devices=lambda: [{"index": 1, "max_input_channels": 1, "max_output_channels": 0,
                               "default_samplerate": 8000.0, "name": name,
                               "api": "Windows WDM-KS"},
                              {"index": 2, "max_input_channels": 0, "max_output_channels": 2,
                               "default_samplerate": 44100.0, "name": "Speakers", "api": ""}])
    _cmd_devices(fake)
    lines = capsys.readouterr().out.splitlines()
    flat = "Headset (@System32\\drivers\\bthhfenum.sys,#2;%1 Hands-Free%0 ;(Buds))"
    assert lines[0].startswith("Devices — the index is device= of kudio.record")
    assert lines[1:] == [f"  [ 1] in=1 out=0 fs=8000  {flat} (Windows WDM-KS)",
                         "  [ 2] in=0 out=2 fs=44100  Speakers"]


def test_vad_command_exits_nonzero_on_silence(tmp_path, capsys):
    import kudio
    import numpy as np
    f = tmp_path / "quiet.wav"
    kudio.save_wave(str(f), np.zeros(16000, dtype=np.float32), 16000)
    assert main(["vad", str(f)]) == 1
    assert "no speech" in capsys.readouterr().out


def test_vad_command_can_split_to_files(tmp_path):
    f = tmp_path / "speech.wav"
    _write_speech(f)
    out_dir = tmp_path / "spans"
    assert main(["vad", str(f), "--split-to", str(out_dir)]) == 0
    assert list(out_dir.glob("*.wav"))


def test_pitch_command_summarises_the_contour(tmp_path, capsys):
    f = tmp_path / "speech.wav"
    _write_speech(f)
    assert main(["pitch", str(f), "--segments"]) == 0
    out = capsys.readouterr().out
    assert "voiced" in out and "semitones" in out
    assert re.search(r"\d\.\d{3} - +\d+\.\d{3}", out)   # the span listing


def test_pitch_command_exits_nonzero_when_nothing_is_voiced(tmp_path, capsys):
    import numpy as np

    import kudio
    f = tmp_path / "quiet.wav"
    kudio.save_wave(str(f), np.zeros(16000, dtype=np.float32), 16000)
    assert main(["pitch", str(f)]) == 1
    assert "no voiced frames" in capsys.readouterr().out


def test_pitch_command_writes_a_label_track(tmp_path):
    import kudio
    f = tmp_path / "speech.wav"
    _write_speech(f)
    labels = tmp_path / "voiced.txt"
    assert main(["pitch", str(f), "--labels", str(labels)]) == 0
    assert len(kudio.load_labels(labels)) >= 1


def test_convert_recursive_walks_a_folder(tmp_path, capsys):
    import kudio
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    for i in range(3):
        _write(src / f"t{i}.wav")
    assert main(["convert", str(src), str(dst), "--rate", "8000",
                 "--recursive"]) == 0
    assert "3/3" in capsys.readouterr().out
    assert all(kudio.audio_info(p, peak=False).sr == 8000
               for p in dst.glob("*.wav"))


def test_info_command_reports_the_encoding(tmp_path, capsys):
    f = tmp_path / "t.wav"
    _write(f)
    assert main(["info", str(f)]) == 0
    assert "encoding  : WAV / PCM_16" in capsys.readouterr().out


def test_enhance_command(tmp_path, capsys):
    import kudio
    src, dst = tmp_path / "s.wav", tmp_path / "d.wav"
    _write_speech(src)
    assert main(["enhance", str(src), str(dst), "--method", "logmmse"]) == 0
    out = capsys.readouterr().out
    assert "log-MMSE" in out and "noise floor" in out
    y, sr = kudio.file_load(dst)
    assert len(y) > 0


def test_enhance_takes_method_parameters(tmp_path, capsys):
    src, dst = tmp_path / "s.wav", tmp_path / "d.wav"
    _write_speech(src)
    assert main(["enhance", str(src), str(dst), "--method", "omlsa",
                 "--set", "q=0.5"]) == 0
    assert dst.is_file()


def test_enhance_rejects_a_malformed_set(tmp_path):
    src, dst = tmp_path / "s.wav", tmp_path / "d.wav"
    _write_speech(src)
    assert main(["enhance", str(src), str(dst), "--set", "q"]) == 2


def test_compare_command_ranks_every_method(tmp_path, capsys):
    src = tmp_path / "s.wav"
    _write_speech(src)
    assert main(["compare", str(src), "--no-metrics"]) == 0
    out = capsys.readouterr().out
    assert "method" in out and "floor dBFS" in out
    for name in ("logmmse", "wiener", "omlsa"):
        assert name in out
    # with no reference these are not quality scores, and it has to say so
    assert "not quality scores" in out


def test_compare_with_a_reference_shows_the_quality_columns(tmp_path, capsys):
    import kudio
    import numpy as np
    from conftest import make_speech

    sr = 16000
    clean = make_speech(sr=sr)
    noisy = clean + (0.05 * np.random.default_rng(1).standard_normal(len(clean))
                     ).astype(np.float32)
    kudio.save_wave(str(tmp_path / "clean.wav"), clean, sr)
    kudio.save_wave(str(tmp_path / "noisy.wav"), noisy, sr)

    assert main(["compare", str(tmp_path / "noisy.wav"),
                 "--reference", str(tmp_path / "clean.wav"), "--no-metrics"]) == 0
    out = capsys.readouterr().out
    assert "SI-SDR" in out and "dSNR" in out


def test_compare_can_write_every_result(tmp_path):
    src = tmp_path / "s.wav"
    _write_speech(src)
    out_dir = tmp_path / "results"
    assert main(["compare", str(src), "--no-metrics", "--methods", "wiener",
                 "logmmse", "--write-to", str(out_dir)]) == 0
    assert sorted(p.stem for p in out_dir.glob("*.wav")) == ["s_logmmse", "s_wiener"]


def _write_varying(path, sr=16000, seconds=12.0):
    """A take whose level moves, so range and the extremes mean something."""
    import numpy as np

    import kudio
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    gate = np.where((t % 4.0) < 2.0, 1.0, 10 ** (-14 / 20))
    y = 0.4 * np.sin(2 * np.pi * 220 * t) * gate
    kudio.save_wave(str(path), y.astype("float32"), sr)


def test_loudness_command_reports_range_and_true_peak(tmp_path, capsys):
    f = tmp_path / "take.wav"
    _write_varying(f)
    assert main(["loudness", str(f)]) == 0

    out = capsys.readouterr().out
    assert "integrated" in out and "LUFS" in out
    assert "range" in out and "LU" in out
    assert "true peak" in out and "dBTP" in out
    assert "short-term" in out and "loudest" in out and "quietest" in out


def test_loudness_command_can_draw_the_curve(tmp_path, capsys):
    f = tmp_path / "take.wav"
    _write_varying(f)
    assert main(["loudness", str(f), "--momentary", "--over-time"]) == 0

    out = capsys.readouterr().out
    assert "momentary" in out
    assert out.count("#") > 50          # one row per 100 ms of a 12 s take


def test_loudness_command_checks_a_delivery_target(tmp_path, capsys):
    f = tmp_path / "take.wav"
    _write_varying(f)

    assert main(["loudness", str(f), "--target", "-23"]) == 1
    assert "over the -23 LUFS target" in capsys.readouterr().out

    import kudio
    y, sr = kudio.file_load(str(f), sr=None, mono=True)
    on_target = tmp_path / "on_target.wav"
    kudio.save_wave(str(on_target), kudio.normalize_lufs(y, sr, -23.0), sr)
    assert main(["loudness", str(on_target), "--target", "-23"]) == 0


def test_loudness_command_survives_a_clip_shorter_than_the_window(tmp_path, capsys):
    """The integrated figure and the true peak still work; only the curve does
    not, and it says which window it could not fill."""
    f = tmp_path / "short.wav"
    _write(f)                                     # the 1 s fixture
    assert main(["loudness", str(f)]) == 0

    out = capsys.readouterr().out
    assert "shorter than the 3 s window" in out
    assert "true peak" in out


def _write_pair(tmp_path, shift=128):
    """A reference and a delayed, denoised copy of it."""
    import numpy as np

    import kudio
    from conftest import make_speech
    clean = make_speech()
    rng = np.random.default_rng(0)
    noisy = kudio.add_noise_snr(
        clean, rng.standard_normal(len(clean)).astype("float32"),
        snr_db=5, seed=0)
    deg = np.concatenate([np.zeros(shift, dtype="float32"),
                          kudio.spectral_enhance(noisy, 16000, method="logmmse")])
    ref_path, deg_path = tmp_path / "ref.wav", tmp_path / "deg.wav"
    kudio.save_wave(str(ref_path), clean, 16000)
    kudio.save_wave(str(deg_path), deg, 16000)
    return ref_path, deg_path


def test_align_command_reports_the_delay(tmp_path, capsys):
    ref, deg = _write_pair(tmp_path, shift=128)
    assert main(["align", str(ref), str(deg)]) == 0

    out = capsys.readouterr().out
    assert "lags by 128 samples" in out
    assert "correlation" in out
    assert "overlap" in out


def test_align_command_shows_what_the_misalignment_cost(tmp_path, capsys):
    """The point of the whole thing: the same two files score 20-odd dB apart
    depending only on whether anyone lined them up."""
    ref, deg = _write_pair(tmp_path, shift=128)
    assert main(["align", str(ref), str(deg), "--metrics"]) == 0

    import re
    out = capsys.readouterr().out
    values = [float(m) for m in re.findall(r"(-?\d+\.\d+) dB", out)]

    assert len(values) == 2, out
    assert "as the files sit" in out and "aligned" in out
    assert values[1] > values[0] + 10.0, out


def test_align_command_writes_the_aligned_pair(tmp_path):
    import kudio
    ref, deg = _write_pair(tmp_path, shift=128)
    out_dir = tmp_path / "aligned"
    assert main(["align", str(ref), str(deg), "--write-to", str(out_dir)]) == 0

    written = sorted(p.name for p in out_dir.glob("*.wav"))
    assert written == ["deg_aligned.wav", "ref_aligned.wav"]
    lengths = {kudio.audio_info(p).frames for p in out_dir.glob("*.wav")}
    assert len(lengths) == 1, "the pair has to come back the same length"


def test_align_command_refuses_two_unrelated_files(tmp_path, capsys):
    import numpy as np

    import kudio
    from conftest import make_speech
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    kudio.save_wave(str(a), make_speech(), 16000)
    kudio.save_wave(str(b), (np.random.default_rng(3).standard_normal(96000)
                             * 0.1).astype("float32"), 16000)

    assert main(["align", str(a), str(b)]) == 1
    assert "do not look like the same recording" in capsys.readouterr().out


def test_align_command_resamples_before_measuring(tmp_path, capsys):
    """A sample offset is not a quantity yet if the two are on different
    clocks."""
    import kudio
    from conftest import make_speech
    clean = make_speech()
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    kudio.save_wave(str(a), clean, 16000)
    kudio.save_wave(str(b), kudio.resample(clean, 16000, 8000), 8000)

    assert main(["align", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "resampling" in out and "8000 to 16000" in out


def test_room_command_synthesises_and_measures_the_same_room(tmp_path, capsys):
    """The knob and the measurement have to agree, or one of them is wrong."""
    import kudio
    out = tmp_path / "room.wav"
    assert main(["room", "--make", str(out), "--rt60", "0.7",
                 "--drr", "6", "--seed", "0"]) == 0
    assert out.exists()

    capsys.readouterr()
    assert main(["room", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "T30" in printed and "EDT" in printed and "DRR" in printed

    measured = kudio.rt60(*reversed(kudio.file_load(str(out), sr=None,
                                                    mono=True)[::-1]))
    assert measured.t30 == pytest.approx(0.7, rel=0.06)
    assert measured.drr == pytest.approx(6.0, abs=0.2)


def test_room_command_puts_audio_through_a_room(tmp_path, capsys):
    import kudio
    speech = tmp_path / "speech.wav"
    _write_speech(speech)
    wet = tmp_path / "wet.wav"

    assert main(["room", str(speech), "--apply", str(wet),
                 "--rt60", "0.8", "--seed", "1"]) == 0
    assert "0.8s room" in capsys.readouterr().out

    dry_len = kudio.audio_info(speech).frames
    assert kudio.audio_info(wet).frames == dry_len, "length is kept"

    dry, sr = kudio.file_load(str(speech), sr=None, mono=True)
    reverberant, _ = kudio.file_load(str(wet), sr=None, mono=True)
    assert not np.allclose(dry, reverberant, atol=1e-3)


def test_room_command_refuses_a_file_that_is_not_an_impulse_response(tmp_path,
                                                                    capsys):
    speech = tmp_path / "speech.wav"
    _write_speech(speech)
    assert main(["room", str(speech)]) == 1
    assert "may not be an impulse response" in capsys.readouterr().out


def test_room_command_needs_something_to_do(capsys):
    # a usage mistake: exit 2, said on stderr, like argparse's own
    assert main(["room"]) == 2
    assert "--make" in capsys.readouterr().err


def test_channel_command_puts_a_file_through_a_phone_line(tmp_path, capsys):
    import kudio
    src, dst = tmp_path / "s.wav", tmp_path / "phone.wav"
    _write_speech(src)
    assert main(["channel", str(src), str(dst), "--telephone"]) == 0

    out = capsys.readouterr().out
    assert "telephone (mu_law)" in out
    assert "bandwidth" in out and "si_sdr" in out

    y, sr = kudio.file_load(dst, sr=None, mono=True)
    report = kudio.audio_report(y, sr)
    assert report.band_limited
    assert 3000 < report.bandwidth_hz < 4200
    assert kudio.audio_info(dst).frames == kudio.audio_info(src).frames


def test_channel_command_drops_packets_reproducibly(tmp_path, capsys):
    import kudio
    src = tmp_path / "s.wav"
    _write_speech(src)
    for name in ("a.wav", "b.wav"):
        assert main(["channel", str(src), str(tmp_path / name),
                     "--loss", "0.1", "--seed", "3"]) == 0
        capsys.readouterr()

    first, sr = kudio.file_load(tmp_path / "a.wav", sr=None, mono=True)
    second, _ = kudio.file_load(tmp_path / "b.wav", sr=None, mono=True)
    assert np.array_equal(first, second)
    assert np.count_nonzero(first == 0.0) > 0


def test_channel_command_stacks_what_it_is_asked_for(tmp_path, capsys):
    src, dst = tmp_path / "s.wav", tmp_path / "d.wav"
    _write_speech(src)
    assert main(["channel", str(src), str(dst), "--codec", "a_law",
                 "--bits", "8", "--loss", "0.02", "--seed", "0"]) == 0

    out = capsys.readouterr().out
    assert "a_law" in out and "8-bit" in out and "packet(s) lost" in out


def test_channel_command_needs_something_to_do(tmp_path, capsys):
    src, dst = tmp_path / "s.wav", tmp_path / "d.wav"
    _write_speech(src)
    assert main(["channel", str(src), str(dst)]) == 2
    assert "nothing asked for" in capsys.readouterr().err


def test_channel_command_loses_packets_in_runs_when_asked(tmp_path, capsys):
    import kudio
    src = tmp_path / "s.wav"
    _write_speech(src, seconds=20.0)

    def longest_hole(path):
        y, _ = kudio.file_load(path, sr=None, mono=True)
        zeros, longest, run = y == 0.0, 0, 0
        for value in zeros:
            run = run + 1 if value else 0
            longest = max(longest, run)
        return longest

    assert main(["channel", str(src), str(tmp_path / "scattered.wav"),
                 "--loss", "0.05", "--seed", "1"]) == 0
    scattered = capsys.readouterr().out
    assert main(["channel", str(src), str(tmp_path / "bursty.wav"),
                 "--loss", "0.05", "--burst", "8", "--seed", "1"]) == 0
    bursty = capsys.readouterr().out

    assert "run(s) of" in scattered and "run(s) of" in bursty
    assert longest_hole(tmp_path / "bursty.wav") > \
        longest_hole(tmp_path / "scattered.wav")


def test_synth_command_sends_the_corpus_down_a_link(tmp_path, capsys):
    import kudio
    clean, noise, out = tmp_path / "c", tmp_path / "n", tmp_path / "m"
    clean.mkdir()
    noise.mkdir()
    _write_speech(clean / "a.wav")
    _write_speech(noise / "n.wav", seed=3)

    manifest = tmp_path / "m.json"
    assert main(["synth", "--clean", str(clean), "--noise", str(noise),
                 "--out", str(out), "--snr", "10", "--mode", "reg",
                 "--channel", "telephone", "--seed", "1",
                 "--manifest", str(manifest)]) == 0
    printed = capsys.readouterr().out
    assert "link: telephone" in printed

    pairs = kudio.load_manifest(manifest)
    assert pairs and all(p.channel == "telephone" for p in pairs)
    y, sr = kudio.file_load(pairs[0].noisy, sr=None, mono=True)
    assert kudio.audio_report(y, sr).band_limited


def test_synth_command_overrides_a_preset_without_restating_it(tmp_path,
                                                               capsys):
    import kudio
    clean, noise, out = tmp_path / "c", tmp_path / "n", tmp_path / "m"
    clean.mkdir()
    noise.mkdir()
    _write_speech(clean / "a.wav")
    _write_speech(noise / "n.wav", seed=3)

    manifest = tmp_path / "m.json"
    assert main(["synth", "--clean", str(clean), "--noise", str(noise),
                 "--out", str(out), "--snr", "10", "--mode", "reg",
                 "--channel", "voip", "--channel-loss", "0.1",
                 "--channel-burst", "6", "--seed", "1",
                 "--manifest", str(manifest)]) == 0
    capsys.readouterr()
    pairs = kudio.load_manifest(manifest)
    assert pairs[0].channel == "mu_law+loss10%x6-hold"


def test_synth_command_writes_reverberant_targets(tmp_path, capsys):
    import kudio
    clean, noise, out = tmp_path / "c", tmp_path / "n", tmp_path / "m"
    clean.mkdir()
    noise.mkdir()
    _write_speech(clean / "a.wav")
    _write_speech(noise / "n.wav", seed=3)

    manifest = tmp_path / "m.json"
    assert main(["synth", "--clean", str(clean), "--noise", str(noise),
                 "--out", str(out), "--snr", "10", "--mode", "reg",
                 "--rt60", "0.5", "--targets", "--seed", "1",
                 "--manifest", str(manifest)]) == 0
    printed = capsys.readouterr().out
    assert "TARGETS" in printed

    pairs = kudio.load_manifest(manifest)
    assert all(pathlib.Path(p.target).is_file() for p in pairs)
    assert all(pathlib.Path(p.target).name == pathlib.Path(p.noisy).name
               for p in pairs)


def test_enhance_a_folder_with_its_own_fft_size(tmp_path):
    """--recursive handed n_fft to enhance_folder, which refused it."""
    src = tmp_path / "noisy"
    src.mkdir()
    _write(src / "a.wav")
    assert main(["enhance", str(src), str(tmp_path / "out"), "--recursive",
                 "--n-fft", "1024"]) == 0
    assert (tmp_path / "out" / "a.wav").exists()



def test_a_missing_file_is_one_line_not_a_traceback(tmp_path, capsys):
    assert main(["info", str(tmp_path / "nope.wav")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("kudio info:") and "Traceback" not in err


def test_a_metrics_refusal_is_one_line_not_a_traceback(tmp_path, capsys):
    """A plain ValueError, as the metrics raise it."""
    import kudio
    kudio.save_wave(tmp_path / "in.wav", np.zeros(1600), 16000)
    assert main(["score", str(tmp_path / "in.wav"), "--reference", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("kudio score: score_dataset()") and "Traceback" not in err


@pytest.mark.parametrize("command", [
    ["convert", "{wav}", "{file}/out.wav"], ["trim", "{wav}", "{file}/out.wav"],
    ["channel", "{wav}", "{file}/out.wav", "--telephone"],
    ["pitch", "{wav}", "--labels", "{file}/labels.txt"]], ids=lambda c: c[0])
def test_a_folder_that_is_a_file_is_one_line_not_a_traceback(tmp_path, capsys, command):
    import kudio
    t = np.arange(32000) / 16000
    noise = 0.01 * np.random.default_rng(0).standard_normal(len(t))
    kudio.save_wave(tmp_path / "in.wav", 0.1 * np.sin(2 * np.pi * 220 * t) + noise, 16000)
    (tmp_path / "file").write_text("no folder")
    argv = [part.format(wav=tmp_path / "in.wav", file=tmp_path / "file") for part in command]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"kudio {command[0]}: ") and "Traceback" not in err
    assert str(tmp_path / "file") in err.replace("\\\\", "\\")
    assert (tmp_path / "file").read_text() == "no folder"


def test_loudness_of_a_stereo_file_keeps_its_channels(tmp_path, capsys):
    """Measured on the mono mix, two identical channels read 3 LU low."""
    import kudio
    sr = 16000
    t = np.arange(4 * sr) / sr
    tone = (0.1 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    kudio.save_wave(tmp_path / "st.wav", np.stack([tone, tone], axis=1), sr)
    assert main(["loudness", str(tmp_path / "st.wav")]) == 0
    stereo = float(capsys.readouterr().out.split()[1])
    assert stereo == pytest.approx(kudio.loudness(np.stack([tone, tone], axis=1), sr), abs=0.01)


def test_synth_says_which_seed_it_drew(tmp_path, capsys):
    clean, noise = tmp_path / "clean", tmp_path / "noise"
    clean.mkdir()
    noise.mkdir()
    _write_speech(clean / "a.wav")
    _write(noise / "n.wav", freq=3000)
    assert main(["synth", "--clean", str(clean), "--noise", str(noise),
                 "--out", str(tmp_path / "out"), "--snr", "2.5"]) == 0
    assert "(seed " in capsys.readouterr().out


def test_compare_writes_one_file_per_method_and_estimator(tmp_path):
    src = tmp_path / "s.wav"
    _write_speech(src)
    assert main(["compare", str(src), "--methods", "wiener", "--noises",
                 "mcra", "minimum", "--write-to", str(tmp_path / "w")]) == 0
    assert sorted(p.name for p in (tmp_path / "w").iterdir()) == [
        "s_wiener_mcra.wav", "s_wiener_minimum.wav"]


# -- a corrupt file is an error, not a finding ---------------------------------
@pytest.mark.parametrize("command", ["pitch", "vad", "loudness", "trim", "compare"])
def test_a_corrupt_file_exits_2_on_one_line(tmp_path, capsys, command):
    import soundfile as sf
    y = (0.1 * np.random.default_rng(0).standard_normal(32000)).astype(np.float32)
    y[100] = np.nan
    src = tmp_path / "nan.wav"
    sf.write(str(src), y, 16000, subtype="FLOAT")
    argv = [command, str(src)] + ([str(tmp_path / "out.wav")] if command == "trim" else [])
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "not finite" in err and "Traceback" not in err


def test_version_prints_the_installed_version(capsys):
    """And a line on kudio-fast; tests/test_fast.py has what that line says."""
    import kudio
    with pytest.raises(SystemExit) as done:
        main(["--version"])
    assert done.value.code == 0
    first, second = capsys.readouterr().out.splitlines()
    assert first == f"kudio {kudio.__version__}"
    assert second.startswith("kudio-fast")


# -- nothing left is not a result --------------------------------------------------
@pytest.mark.parametrize("top_db", ["0", "-5", "nan", "inf"])
@pytest.mark.parametrize("onto_itself", [False, True])
def test_a_trim_that_leaves_nothing_leaves_the_file(tmp_path, capsys, top_db, onto_itself):
    """The destination may be the source."""
    src = tmp_path / "take.wav"
    _write_speech(src)
    before = src.read_bytes()
    dst = src if onto_itself else tmp_path / "out.wav"
    for argv in (["trim", str(src), str(dst), f"--top-db={top_db}"],
                 ["convert", str(src), str(dst), f"--trim-db={top_db}"]):
        assert main(argv) == 2
        said = capsys.readouterr()
        assert said.out == ""
        assert said.err.startswith(f"kudio {argv[0]}: trim_silence(): top_db has to be a finite")
        assert len(said.err.splitlines()) == 1
    assert src.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["take.wav"]


@pytest.mark.parametrize("command", ["convert", "enhance"])
def test_a_folder_reached_again_through_a_link_is_not_written_into(tmp_path, capsys, command):
    """`kudio convert raw raw_link --recursive` wrote t02.wav beside each take."""
    import os
    src, link = tmp_path / "raw", tmp_path / "raw_link"
    (src / "s0").mkdir(parents=True)
    _write(src / "s0" / "t0.wav")
    before = (src / "s0" / "t0.wav").read_bytes()
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(src), str(link))
    else:
        link.symlink_to(src, target_is_directory=True)
    assert main([command, str(src), str(link), "--recursive"]) == 2
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.startswith(f"kudio {command}: {command}_folder(): dst is src itself, "
                               f"{link} leads to ")
    assert [p.relative_to(src).as_posix() for p in src.rglob("*")] == ["s0", "s0/t0.wav"]
    assert (src / "s0" / "t0.wav").read_bytes() == before


def _run_raising(monkeypatch, error):
    import kudio.cli as cli

    def run(args):
        raise error
    monkeypatch.setattr(cli, "_run", run)


@pytest.mark.parametrize("verbose", [False, True])
def test_what_no_one_saw_coming_is_still_an_error_not_a_finding(tmp_path, capsys,
                                                                 monkeypatch, verbose):
    """It went out of main() as Python's traceback and exit 1, which a shell
    test reads as a file that failed its check."""
    _run_raising(monkeypatch, RuntimeError("something gave way"))
    assert main(["-v"] * verbose + ["info", str(tmp_path / "take.wav")]) == 2
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.splitlines()[-1] == "kudio info: RuntimeError: something gave way"
    assert ("Traceback (most recent call last)" in said.err) == verbose


def test_running_out_of_memory_says_what_the_file_takes(tmp_path, capsys, monkeypatch):
    """`kudio vad` on 10 minutes held to 1 GB ended with numpy's 26-line
    traceback and exit 1."""
    path = tmp_path / "take.wav"
    _write(path, sr=16000, seconds=10.0)
    _run_raising(monkeypatch, MemoryError("Unable to allocate 221. MiB for an array"))
    assert main(["vad", str(path)]) == 2
    assert capsys.readouterr().err == (
        f"kudio vad: out of memory (Unable to allocate 221. MiB for an array). {path} holds "
        f"10 s of 1 channel(s) at 16000 Hz, 0.6 MiB as 32-bit samples, and vad takes about "
        f"5 times that at its peak, 3.1 MiB\n")


def _convert_estimate(argv):
    """The memory _memory_taken says convert takes at its peak, in MiB."""
    import kudio.cli as cli
    said = cli._memory_taken(build_parser().parse_args(argv))
    found = re.search(r"at its peak, ([\d.]+) MiB$|about ([\d.]+) MiB at its peak", said)
    return float(found.group(1) or found.group(2)), said


@pytest.mark.parametrize("seconds, rate, said", [
    (10.0, 44100, "; at one channel and 44100 Hz, as convert writes it, 1.7 MiB, and convert "
                  "takes about 7 times that at its peak, 12 MiB"),
    (10.0, None, ", and convert takes about 7 times that at its peak, 4.3 MiB"),
])
def test_converts_memory_estimate_is_of_what_it_writes(tmp_path, seconds, rate, said):
    """It said 3 times the file whatever --rate asked for: 10 minutes at
    16 kHz taken to 44.1 kHz were said to need 110 MiB and took 616 more than
    an idle interpreter. 3 was also short at the file's own rate, where
    tracemalloc measures 6.5."""
    path = tmp_path / "take.wav"
    _write(path, sr=16000, seconds=seconds)
    argv = ["convert", str(path), str(tmp_path / "out.wav")]
    argv += [] if rate is None else ["--rate", str(rate)]
    estimate, line = _convert_estimate(argv)
    assert line == (f". {path} holds 10 s of 1 channel(s) at 16000 Hz, 0.6 MiB as 32-bit "
                    f"samples{said}")


def test_converts_memory_estimate_holds_for_a_stereo_file(tmp_path):
    path = tmp_path / "stereo.wav"
    t = np.arange(160000) / 16000
    wavfile.write(str(path), 16000, (0.1 * np.stack([np.sin(t), np.cos(t)], 1)).astype(np.float32))
    assert _convert_estimate(["convert", str(path), str(tmp_path / "o.wav")])[1] == (
        f". {path} holds 10 s of 2 channel(s) at 16000 Hz, 1.2 MiB as 32-bit samples; at one "
        f"channel and 16000 Hz, as convert writes it, 0.6 MiB, and convert takes about 7 times "
        f"that at its peak, 4.3 MiB")


@pytest.mark.parametrize("rate", [None, 44100])
def test_converts_memory_estimate_is_near_what_it_takes(tmp_path, capsys, rate):
    """tracemalloc, as the factors were measured: the estimate was 5 to 6
    times short going up to 44.1 kHz, and 2.2 times at the file's rate. A
    minute, as what does not grow with the file is 2 MB with numpy 1.24, and
    on 10 s that came to 3 more times the samples."""
    import tracemalloc
    path = tmp_path / "take.wav"
    _write(path, sr=16000, seconds=60.0)
    argv = ["convert", str(path), str(tmp_path / "out.wav")]
    argv += [] if rate is None else ["--rate", str(rate)]
    estimate = _convert_estimate(argv)[0] * 2**20
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        assert main(argv) == 0
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert 0.6 < peak / estimate < 1.25, peak / estimate



def _write_stereo(path, sr, seconds):
    t = np.arange(int(sr * seconds)) / sr
    wavfile.write(str(path), sr, (0.1 * np.stack([np.sin(440 * t), np.cos(440 * t)], 1)
                                  ).astype(np.float32))


def test_converts_memory_estimate_is_of_the_reading_where_that_is_larger(tmp_path):
    """44.1 kHz stereo taken down to 8 kHz writes a tenth of what it reads, and
    7 times what it writes fell short of reading the file and mixing it down."""
    path = tmp_path / "stereo.wav"
    _write_stereo(path, 44100, 10.0)
    assert _convert_estimate(["convert", str(path), str(tmp_path / "o.wav"),
                              "--rate", "8000"])[1] == (
        f". {path} holds 10 s of 2 channel(s) at 44100 Hz, 3.4 MiB as 32-bit samples; at one "
        f"channel and 8000 Hz, as convert writes it, 0.3 MiB, and convert takes about 5.0 MiB "
        f"at its peak, while it reads the file and mixes its channels to one")


def test_converts_memory_estimate_of_the_reading_is_near_what_it_takes(tmp_path):
    import tracemalloc
    path = tmp_path / "stereo.wav"
    _write_stereo(path, 44100, 60.0)
    argv = ["convert", str(path), str(tmp_path / "out.wav"), "--rate", "8000"]
    estimate = _convert_estimate(argv)[0] * 2**20
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        assert main(argv) == 0
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert 0.6 < peak / estimate < 1.25, peak / estimate

def _error_paths(tmp_path):
    """argv for every way a command ends in exit 2: each refusal of the CLI's
    own, and for each command a file that is not there."""
    import kudio
    from conftest import make_speech
    take, silent, broken = tmp_path / "take.wav", tmp_path / "silent.wav", tmp_path / "nan.wav"
    empty, quiet, nothing = tmp_path / "empty.wav", tmp_path / "quiet.wav", tmp_path / "gone.wav"
    kudio.save_wave(str(take), make_speech(), 16000)
    kudio.save_wave(str(silent), np.zeros(16000, np.float32), 16000)
    wavfile.write(str(broken), 16000, np.full(16000, np.nan, np.float32))
    wavfile.write(str(empty), 16000, np.zeros(0, np.float32))
    _write_quiet(quiet)
    folder = tmp_path / "corpus"
    folder.mkdir()
    out = str(tmp_path / "out.wav")
    take, silent, broken, empty, quiet, nothing, folder = map(
        str, (take, silent, broken, empty, quiet, nothing, folder))
    return {
        # refused by the CLI itself
        "an empty path": ["room", ""],
        "--split-to a file": ["vad", take, "--split-to", take],
        "--per-item rows.txt": ["score", folder, "--reference", folder, "--metrics", "snr",
                                "--per-item", "rows.txt"],
        "--groups that does not compile": ["score", folder, "--reference", folder,
                                           "--metrics", "snr", "--groups", "("],
        "--groups with no group": ["score", folder, "--reference", folder, "--metrics", "snr",
                                   "--groups", "abc"],
        "repeats in a folder without audio": ["repeats", folder],
        "loudness of samples not finite": ["loudness", broken],
        "normalize digital silence": ["normalize", silent, out, "--lufs", "-23"],
        "normalize --peak 2": ["normalize", take, out, "--peak", "2"],
        "normalize under the gate": ["normalize", quiet, out, "--lufs", "-23"],
        "enhance --set q": ["enhance", take, out, "--set", "q"],
        "enhance --jobs for one file": ["enhance", take, out, "--jobs", "2"],
        "compare --noise and --noises": ["compare", take, "--noise", "mcra", "--noises", "all"],
        "room --make with a file": ["room", take, "--make", out],
        "room with nothing to do": ["room"],
        "channel with nothing asked": ["channel", take, out],
        "convert of no samples": ["convert", empty, out],
        "synth --channel-loss alone": ["synth", "--clean", folder, "--noise", folder, "--out",
                                       str(tmp_path / "mixed"), "--channel-loss", "0.1"],
        "trim of no samples": ["trim", empty, out],
        # refused by what the command calls
        "info, no file": ["info", nothing],
        "report, no file": ["report", nothing],
        "repeats, no folder": ["repeats", nothing],
        "loudness, no file": ["loudness", nothing],
        "normalize, no file": ["normalize", nothing, out],
        "enhance, no file": ["enhance", nothing, out],
        "compare, no file": ["compare", nothing],
        "vad, no file": ["vad", nothing],
        "pitch, no file": ["pitch", nothing],
        "align, no file": ["align", nothing, take],
        "score, no folder": ["score", nothing, "--metrics", "snr", "--reference", folder],
        "room, no file": ["room", nothing],
        "channel, no file": ["channel", nothing, out, "--telephone"],
        "convert, no file": ["convert", nothing, out],
        "synth, no folder": ["synth", "--clean", nothing, "--noise", folder, "--out",
                             str(tmp_path / "mixed")],
        "trim, no file": ["trim", nothing, out],
    }


_ERROR_CASES = [
    "an empty path", "--split-to a file", "--per-item rows.txt",
    "--groups that does not compile", "--groups with no group",
    "repeats in a folder without audio",
    "loudness of samples not finite", "normalize digital silence", "normalize --peak 2",
    "normalize under the gate", "enhance --set q", "enhance --jobs for one file",
    "compare --noise and --noises",
    "room --make with a file", "room with nothing to do", "channel with nothing asked",
    "convert of no samples", "synth --channel-loss alone", "trim of no samples",
    "info, no file", "report, no file", "repeats, no folder", "loudness, no file",
    "normalize, no file",
    "enhance, no file", "compare, no file", "vad, no file", "pitch, no file",
    "align, no file", "score, no folder", "room, no file", "channel, no file",
    "convert, no file", "synth, no folder", "trim, no file"]


def test_every_error_path_has_a_case(tmp_path):
    """Each refusal in cli.py's source has a row above, and so has each command
    but devices, which has no file to miss."""
    import argparse
    import inspect

    import kudio.cli as cli
    rows = _error_paths(tmp_path)
    assert sorted(rows) == sorted(_ERROR_CASES)
    assert inspect.getsource(cli).count("_fail(args, ") - 1 == 19 == sum(
        1 for name in rows if "," not in name)
    sub, = [a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction)]
    assert {argv[0] for name, argv in rows.items() if "," in name} == set(sub.choices) - {
        "devices"}


@pytest.mark.parametrize("name", _ERROR_CASES)
def test_every_error_line_starts_with_the_command(tmp_path, capsys, monkeypatch, name):
    """15 refusals of the CLI's own printed their sentence alone: in one log
    of several commands, `--peak is a fraction of full scale ...` said
    nothing of which command it came from."""
    monkeypatch.chdir(tmp_path)
    argv = _error_paths(tmp_path)[name]
    capsys.readouterr()
    assert main(argv) == 2
    lines = [line for line in capsys.readouterr().err.splitlines()
             if not line.startswith("warning: ")]
    assert len(lines) == 1 and lines[0].startswith(f"kudio {argv[0]}: "), lines


def test_running_out_of_memory_while_reading_gives_the_memory_line(tmp_path, capsys,
                                                                   monkeypatch):
    """file_load said it as a file that cannot be read, Could not load audio
    file, and the line with the file's size and the estimate never came."""
    path = tmp_path / "take.wav"
    _write(path, sr=16000, seconds=10.0)

    def out_of_memory(*args, **kwargs):
        raise MemoryError("Unable to allocate 202. MiB for an array")
    monkeypatch.setattr("soundfile.read", out_of_memory)
    monkeypatch.setattr("soundfile.SoundFile.read", out_of_memory)
    assert main(["convert", str(path), str(tmp_path / "out.wav"), "--rate", "44100"]) == 2
    assert capsys.readouterr().err == (
        f"kudio convert: out of memory (Unable to allocate 202. MiB for an array). {path} holds "
        f"10 s of 1 channel(s) at 16000 Hz, 0.6 MiB as 32-bit samples; at one channel and 44100 "
        f"Hz, as convert writes it, 1.7 MiB, and convert takes about 7 times that at its peak, "
        f"12 MiB\n")


def test_ctrl_c_ends_a_command_as_shells_count_it(tmp_path, capsys, monkeypatch):
    """130, as 128 + SIGINT, and no traceback."""
    _run_raising(monkeypatch, KeyboardInterrupt())
    try:
        code = main(["info", str(tmp_path / "take.wav")])
    except KeyboardInterrupt:
        code = "KeyboardInterrupt out of main()"
    assert code == 130
    assert capsys.readouterr().err == "kudio info: stopped\n"


@pytest.mark.parametrize("argv", [["trim"], ["convert"], ["convert", "--trim-db", "30"]])
def test_a_file_with_no_samples_is_not_written_out_again(tmp_path, capsys, argv):
    """convert_folder counts it as a failure, and one file is no different."""
    import soundfile as sf
    src, dst = tmp_path / "empty.wav", tmp_path / "out.wav"
    sf.write(str(src), np.zeros(0, dtype=np.float32), 16000)
    _write(dst)
    before = dst.read_bytes()
    assert main([argv[0], str(src), str(dst)] + argv[1:]) == 2
    assert capsys.readouterr().err == (f"kudio {argv[0]}: {src} holds no samples; nothing "
                                       f"was written\n")
    assert dst.read_bytes() == before


def _write_quiet(path, sr=16000):
    """Something is there, 94 dB down, and under the -70 LUFS gate."""
    from conftest import make_speech
    import kudio
    y = make_speech(sr=sr)
    y = (y * 2e-5 / np.sqrt(np.mean(np.square(y)))).astype(np.float32)
    kudio.save_wave(str(path), y, sr, subtype="FLOAT")


def test_normalize_does_not_say_it_normalised_what_it_could_not(tmp_path, capsys):
    """Like digital silence, it is an error: there is no loudness to scale."""
    src, dst = tmp_path / "quiet.wav", tmp_path / "out.wav"
    _write_quiet(src)
    assert main(["normalize", str(src), str(dst), "--subtype", "FLOAT"]) == 2
    said = capsys.readouterr()
    assert said.out == "" and not dst.exists()
    warned, failed = said.err.splitlines()
    assert warned.startswith("warning: normalize_lufs(): the clip has no 400 ms block above "
                             "-70 LUFS")
    assert failed == (f"kudio normalize: {src} was not normalised and nothing was written; "
                      f"--peak scales it by its peak instead")
    assert main(["normalize", str(src), str(dst), "--peak", "0.5", "--subtype", "FLOAT"]) == 0
    assert dst.exists()


def test_convert_says_it_could_not_normalise(tmp_path, capsys):
    """The rest of the conversion stands, so the file is written."""
    src, dst = tmp_path / "quiet.wav", tmp_path / "out.wav"
    _write_quiet(src)
    assert main(["convert", str(src), str(dst), "--lufs", "-23", "--subtype", "FLOAT"]) == 0
    said = capsys.readouterr()
    assert "it was not normalised" in said.err
    assert said.out == f"wrote {dst} (16000 Hz, FLOAT)\n"


@pytest.mark.parametrize("command", [["convert"], ["normalize", "--peak", "0.5"]])
def test_an_ogg_is_written_without_naming_a_subtype(tmp_path, capsys, command):
    import soundfile as sf
    src, dst = tmp_path / "in.wav", tmp_path / "out.ogg"
    sf.write(str(src), 0.1 * np.sin(np.arange(16000) / 5), 16000)
    assert main([command[0], str(src), str(dst), *command[1:]]) == 0
    assert sf.info(str(dst)).subtype == "VORBIS"
    if command == ["convert"]:
        assert capsys.readouterr().out == f"wrote {dst} (16000 Hz, VORBIS)\n"


@pytest.mark.parametrize("verbose", [[], ["-v"]])
def test_an_error_exits_2_with_or_without_the_traceback(tmp_path, capsys, verbose):
    missing = tmp_path / "missing.wav"
    assert main([*verbose, "info", str(missing)]) == 2
    err = capsys.readouterr().err
    assert err.splitlines()[-1].startswith("kudio info: ") and str(missing) in err
    assert ("Traceback (most recent call last)" in err) == bool(verbose)


@pytest.mark.parametrize("page", ["cli.md", "cli.zh-TW.md"])
def test_every_option_the_cli_page_names_is_one_its_command_has(page):
    """The page named vad --labels, convert --peak and synth --subtype and
    --rate, none of which there is."""
    import argparse
    path = pathlib.Path(__file__).resolve().parents[1] / "docs" / page
    if not path.is_file():
        pytest.skip("the docs are not beside the tests")
    parser = build_parser()
    commands = next(a for a in parser._actions
                    if isinstance(a, argparse._SubParsersAction)).choices
    everywhere = {o for a in parser._actions for o in a.option_strings}
    missing = []
    for section in re.split(r"^###? ", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
        name = section.split()[0]
        if name not in commands:
            continue
        has = everywhere | {o for a in commands[name]._actions for o in a.option_strings}
        # the examples run other commands too; what the prose says is this one's
        prose = re.sub(r"```.*?```", "", section, flags=re.S)
        missing += [f"{name} {option}" for option in
                    sorted(set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", prose)))
                    if option not in has]
    assert not missing


@pytest.mark.parametrize("command, option, kind", [
    (["vad", "{take}", "--split-to", "{file}"], "--split-to", "file; it needs a folder"),
    (["align", "{take}", "{take}", "--write-to", "{file}"], "--write-to",
     "file; it needs a folder"),
    (["pitch", "{take}", "--labels", "{folder}"], "--labels", "folder; it needs a file")])
def test_an_output_of_the_wrong_kind_is_named_before_anything_is_done(
        tmp_path, capsys, command, option, kind):
    """The operating system's words came after the result had been printed,
    and a folder given for --labels was said to be a matter of permission."""
    import soundfile as sf
    take, file, folder = tmp_path / "take.wav", tmp_path / "notes.txt", tmp_path / "labels"
    t = np.arange(16000) / 16000
    sf.write(str(take), 0.3 * np.sin(2 * np.pi * 150 * t) * (t > 0.3), 16000)
    file.write_text("keep")
    folder.mkdir()
    argv = [a.format(take=take, file=file, folder=folder) for a in command]
    assert main(argv) == 2
    said = capsys.readouterr()
    path = file if kind.startswith("file") else folder
    assert said.out == ""
    assert said.err == f"kudio {command[0]}: {option} {path} is a {kind}\n"
    assert file.read_text() == "keep"


def test_compare_exits_1_when_a_method_failed(tmp_path, capsys):
    """Every method failing on a clip shorter than a frame came back as 0."""
    import soundfile as sf
    tiny, take = tmp_path / "tiny.wav", tmp_path / "take.wav"
    sf.write(str(tiny), 0.1 * np.ones(100), 16000)
    sf.write(str(take), 0.1 * np.random.default_rng(0).standard_normal(16000), 16000)
    assert main(["compare", str(tiny), "--methods", "logmmse", "wiener"]) == 1
    assert capsys.readouterr().out.count("failed: ") == 2
    assert main(["compare", str(take), "--methods", "logmmse", "wiener"]) == 0


def test_a_single_output_that_is_a_folder_is_said_to_be_one(tmp_path, capsys):
    import soundfile as sf
    take = tmp_path / "take.wav"
    sf.write(str(take), 0.3 * np.sin(np.arange(16000) / 5), 16000)
    (tmp_path / "adir").mkdir()
    assert main(["normalize", str(take), str(tmp_path / "adir"), "--peak", "0.5"]) == 2
    assert capsys.readouterr().err == (f"kudio normalize: Could not write audio file: "
                                       f"{tmp_path / 'adir'} (it is a folder, not a file)\n")


def test_loudness_tells_quiet_from_silent(tmp_path, capsys):
    import kudio
    quiet, silent = tmp_path / "quiet.wav", tmp_path / "silent.wav"
    _write_quiet(quiet)
    kudio.save_wave(str(silent), np.zeros(16000), 16000)
    assert main(["loudness", str(quiet)]) == 0
    out = capsys.readouterr().out
    assert "silence" not in out
    assert re.fullmatch(r"integrated      -inf LUFS — nothing in the file rises above the "
                        r"-70 LUFS gate; its peak is -7\d\.\d dBFS\n", out)
    assert main(["loudness", str(quiet), "--target", "-23"]) == 1
    capsys.readouterr()
    assert main(["loudness", str(silent)]) == 0
    assert capsys.readouterr().out == "integrated      -inf LUFS — the file is digital silence\n"


#: every argument of the commands that names a file or folder, given as '':
#: the command line and the line it ends with, with exit status 2. An option
#: is refused by the command, as `if args.write_to:` would take '' for an
#: option left out; a file or folder that has to be given, by the call it goes to
EMPTY_ARGUMENTS = [
    (["info", ""], "kudio info: Could not read audio header: '' (the path is empty)"),
    (["report", ""], "kudio report: Could not load audio file: '' (the path is empty)"),
    (["repeats", ""], "kudio repeats: folder '' (the path is empty)"),
    (["loudness", ""], "kudio loudness: Could not load audio file: '' (the path is empty)"),
    (["normalize", "", "o.wav", "--peak", "0.9"],
     "kudio normalize: Could not load audio file: '' (the path is empty)"),
    (["normalize", "a.wav", "", "--peak", "0.9"],
     "kudio normalize: Could not write audio file: '' (the path is empty)"),
    (["enhance", "", "o.wav"], "kudio enhance: Could not load audio file: '' (the path is empty)"),
    (["enhance", "a.wav", ""],
     "kudio enhance: Could not write audio file: '' (the path is empty)"),
    (["enhance", "", "out", "--recursive"],
     "kudio enhance: enhance_folder(): no audio files found in '' (the path is empty)"),
    (["enhance", "clean", "", "--recursive"],
     "kudio enhance: enhance_folder(): dst='' (the path is empty)"),
    (["compare", ""], "kudio compare: Could not load audio file: '' (the path is empty)"),
    (["compare", "a.wav", "--reference", ""],
     "kudio compare: --reference '' (the path is empty)"),
    (["compare", "a.wav", "--write-to", ""], "kudio compare: --write-to '' (the path is empty)"),
    (["vad", ""], "kudio vad: Could not load audio file: '' (the path is empty)"),
    (["vad", "a.wav", "--split-to", ""], "kudio vad: --split-to '' (the path is empty)"),
    (["pitch", ""], "kudio pitch: Could not load audio file: '' (the path is empty)"),
    (["pitch", "a.wav", "--labels", ""], "kudio pitch: --labels '' (the path is empty)"),
    (["align", "", "a.wav"], "kudio align: Could not load audio file: '' (the path is empty)"),
    (["align", "a.wav", ""], "kudio align: Could not load audio file: '' (the path is empty)"),
    (["align", "a.wav", "a.wav", "--write-to", ""],
     "kudio align: --write-to '' (the path is empty)"),
    (["score", "", "--reference", "clean", "--metrics", "snr"],
     "kudio score: score_dataset(): deg='' (the path is empty)"),
    (["score", "clean", "--reference", ""], "kudio score: --reference '' (the path is empty)"),
    (["score", "clean", "--reference", "clean", "--baseline", ""],
     "kudio score: --baseline '' (the path is empty)"),
    (["score", "clean", "--groups", ""], "kudio score: --groups '' (the path is empty)"),
    (["score", "clean", "--per-item", ""], "kudio score: --per-item '' (the path is empty)"),
    (["score", "clean", "--bib", ""], "kudio score: --bib '' (the path is empty)"),
    (["room", ""], "kudio room: file '' (the path is empty)"),
    (["room", "--make", ""], "kudio room: --make '' (the path is empty)"),
    (["room", "a.wav", "--apply", ""], "kudio room: --apply '' (the path is empty)"),
    (["channel", "", "o.wav", "--telephone"],
     "kudio channel: Could not load audio file: '' (the path is empty)"),
    (["channel", "a.wav", "", "--telephone"],
     "kudio channel: Could not write audio file: '' (the path is empty)"),
    (["convert", "", "o.wav"], "kudio convert: Could not load audio file: '' (the path is empty)"),
    (["convert", "a.wav", ""],
     "kudio convert: Could not write audio file: '' (the path is empty)"),
    (["convert", "", "out", "--recursive"],
     "kudio convert: convert_folder(): no audio files found in '' (the path is empty)"),
    (["convert", "clean", "", "--recursive"],
     "kudio convert: convert_folder(): dst='' (the path is empty)"),
    (["synth", "--clean", "", "--noise", "noise", "--out", "mix"],
     "kudio synth: --clean '' (the path is empty)"),
    (["synth", "--clean", "clean", "--noise", "", "--out", "mix"],
     "kudio synth: --noise '' (the path is empty)"),
    (["synth", "--clean", "clean", "--noise", "noise", "--out", ""],
     "kudio synth: --out '' (the path is empty)"),
    (["synth", "--clean", "clean", "--noise", "noise", "--out", "mix", "--manifest", ""],
     "kudio synth: --manifest '' (the path is empty)"),
    (["trim", "", "o.wav"], "kudio trim: Could not load audio file: '' (the path is empty)"),
    (["trim", "a.wav", ""], "kudio trim: Could not write audio file: '' (the path is empty)"),
]


@pytest.mark.parametrize("argv, said", EMPTY_ARGUMENTS,
                         ids=[" ".join(a or "''" for a in argv) for argv, _ in EMPTY_ARGUMENTS])
def test_a_path_argument_given_as_empty_is_refused(tmp_path, monkeypatch, capsys, argv, said):
    """Before, enhance --recursive with dst '' wrote into the folder it ran in,
    synth --out '' emptied ./mixed and wrote there, and every option given as
    '' was passed over as one left out."""
    for name in ("a.wav", "clean/c.wav", "noise/n.wav"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        _write(tmp_path / name, seconds=2.0)
    monkeypatch.chdir(tmp_path)
    there = sorted(p.as_posix() for p in tmp_path.rglob("*"))
    assert main(argv) == 2
    assert capsys.readouterr().err.splitlines()[-1] == said
    assert sorted(p.as_posix() for p in tmp_path.rglob("*")) == there


# -- an output whose folder cannot be made --------------------------------------

@pytest.mark.parametrize("args", [
    ["pitch", "{take}", "--labels", "{notes}/voiced.txt"],
    ["vad", "{take}", "--split-to", "{notes}/spans"],
    ["align", "{take}", "{take}", "--write-to", "{notes}/al"],
])
def test_an_output_under_a_file_is_refused_before_anything_is_worked_out(tmp_path, capsys,
                                                                         args):
    """[WinError 183], after pitch and vad had printed what they found."""
    sr = 16000
    t = np.arange(2 * sr) / sr
    y = 0.3 * sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 9))
    take = tmp_path / "take.wav"
    wavfile.write(take, sr, (y * 32767 / np.max(np.abs(y))).astype(np.int16))
    notes = tmp_path / "notes"
    notes.write_text("keep me")
    code = main([a.format(take=take, notes=notes) for a in args])
    out, err = capsys.readouterr()
    assert code == 2 and out == ""
    assert f"{notes} is a file, not a folder" in err
    assert notes.read_text() == "keep me"
