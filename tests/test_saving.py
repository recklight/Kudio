# -*- coding: utf-8 -*-
"""A file kudio writes takes the place of the one there only when it is whole.

Labels are set by ear, one at a time, and a take is played once. A full disk, an error or a
program that is stopped half-way through a save must not cost what the file already held.
How save_wave does it is tested in test_io.py.
"""
from __future__ import annotations

import builtins
import errno
import io
import os
import re
import stat
import subprocess
import sys
import threading

import numpy as np
import pytest

import kudio
from conftest import make_speech
from kudio import _textfile
from kudio.cli import main

posix = pytest.mark.skipif(os.name == 'nt', reason="Windows has none")
windows = pytest.mark.skipif(os.name != 'nt', reason="only Windows keeps a file that is open")


def _labels(n=1):
    return [kudio.Label(i, i + 0.5, f"敲門 {i}") for i in range(20 * n)]


def _bib(path, n, folder):
    """kudio score --bib; its entries are the same every time, so what is there is a comment."""
    if n == 1:
        path.write_text("% mine\n", encoding="utf-8")
        return
    clip = folder / "clips" / "a.wav"
    if not clip.exists():
        kudio.save_wave(clip, make_speech(), 16000)
    code = main(["score", str(clip.parent), "--metrics", "wada_snr", "--bib", str(path)])
    if code:
        raise KeyboardInterrupt if code == 130 else OSError("the reason was printed")


def _rows(path, n, folder):
    result = object.__new__(kudio.DatasetScore)
    for name, value in dict(columns=("snr",), grouped=False, has_baseline=False, rows=[
            {"id": f"字/{i}", "snr": i / 7, "reasons": {}, "notes": ["two\nlines"]}
            for i in range(20 * n)]).items():
        object.__setattr__(result, name, value)
    result.save_rows(path)


def _xlsx(path, n, folder):
    pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    from kudio.util.conv import data2xlsx
    data2xlsx({"x": list(range(20 * n))}, path, f"sheet{n}")


def _take(path, n, folder):
    take = object.__new__(kudio.Recorder)
    take.frames, take.rate, take.channels = np.arange(1600 * n, dtype=np.int16), 16000, 1
    if not take.save(str(path)):
        raise OSError("the reason is in the log")


#: everything that writes a file other than save_wave: the name of the file, and the call that
#: writes it, with *n* for one content or another
SAVES = {
    'save_labels, JSON': ("a.json", lambda p, n, d: kudio.save_labels(p, _labels(n))),
    'save_labels, Audacity': ("a.txt", lambda p, n, d: kudio.save_labels(p, _labels(n))),
    'save_manifest': ("m.json", lambda p, n, d: kudio.save_manifest(
        p, [kudio.Pair(f"a{i}.wav", "a.wav") for i in range(20 * n)])),
    'write_config': ("cfg.yaml", lambda p, n, d: kudio.KudioConfig(
        {f"k{i}": i for i in range(20 * n)}).write_config(str(p), exist_ok=True)),
    'kudio score --bib': ("refs.bib", _bib),
    'save_rows, JSON lines': ("rows.jsonl", _rows),
    'save_rows, CSV': ("rows.csv", _rows),
    'Standardizer.save': ("stats.npz", lambda p, n, d: kudio.Standardizer().fit(
        np.arange(12.0 * n).reshape(-1, 3) ** 2).save(p)),
    'data2xlsx': ("scores.xlsx", _xlsx),
    'Recorder.save': ("take.wav", _take),
}


class _HalfFull:
    """An open file on a disk with room for half of what it is given."""

    def __init__(self, fh, error):
        self._fh, self._error = fh, error

    def write(self, data):
        self._fh.write(data[:len(data) // 2])
        self._fh.flush()
        raise self._error

    def __getattr__(self, name):
        return getattr(self._fh, name)

    def __enter__(self):
        return self

    def __exit__(self, *why):
        self._fh.close()


def _break_off(monkeypatch, error):
    """Every file opened for writing gives *error* at the first write."""
    real = builtins.open

    def opened(file, mode="r", *args, **kwargs):
        fh = real(file, mode, *args, **kwargs)
        return _HalfFull(fh, error) if set(mode) & set("wax+") else fh
    for module in (builtins, io):
        monkeypatch.setattr(module, "open", opened)


@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "No space left on device"),
                                   KeyboardInterrupt()], ids=["disk full", "Ctrl-C"])
@pytest.mark.parametrize("name", SAVES)
def test_a_save_that_breaks_off_leaves_the_file_there(tmp_path, monkeypatch, name, error):
    file, save = SAVES[name]
    folder = tmp_path / "saved"
    folder.mkdir()
    path = folder / file
    save(path, 1, tmp_path)
    before = path.read_bytes()
    save(tmp_path / file, 2, tmp_path)              # what it needs beside it is made here
    with monkeypatch.context() as patched:
        _break_off(patched, error)
        for target in (path, folder / f"new_{file}"):
            with pytest.raises(type(error)):
                save(target, 2, tmp_path)
    assert path.read_bytes() == before
    assert [p.name for p in folder.iterdir()] == [file], "and nothing is left beside it"
    save(path, 2, tmp_path)
    assert path.read_bytes() != before
    assert [p.name for p in folder.iterdir()] == [file]


@pytest.mark.parametrize("name", [n for n in SAVES if n != 'Recorder.save'])
def test_it_is_on_the_disk_before_it_takes_the_place(tmp_path, monkeypatch, name):
    """A name can reach the disk before what is in the file does, and a machine that loses
    power in between comes back with an empty one."""
    file, save = SAVES[name]
    save(tmp_path / file, 2, tmp_path)
    seen, fsync, replace = [], os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (seen.append(os.fstat(fd).st_size), fsync(fd)))
    monkeypatch.setattr(os, "replace",
                        lambda new, old: (seen.append(os.path.getsize(new)), replace(new, old)))
    save(tmp_path / file, 2, tmp_path)
    assert seen == [(tmp_path / file).stat().st_size] * 2


def test_a_disk_that_cannot_be_told_to_keep_it_is_written_to_all_the_same(tmp_path,
                                                                          monkeypatch):
    path = kudio.save_labels(tmp_path / "a.txt", _labels())

    def refuse(number):
        def fsync(fd):
            raise OSError(number, os.strerror(number))
        monkeypatch.setattr(os, "fsync", fsync)
    refuse(errno.EINVAL)                            # there is no such call for this one
    kudio.save_labels(path, _labels(2))
    assert kudio.load_labels(path) == _labels(2)
    refuse(errno.EIO)                               # there is, and it failed
    with pytest.raises(OSError, match="error"):
        kudio.save_labels(path, _labels())
    assert kudio.load_labels(path) == _labels(2)
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]


@pytest.mark.parametrize("newline", [None, "", "\n"])
def test_lines_end_as_open_ends_them(tmp_path, newline):
    text = "a\nb\r\nc\rd 字\n"
    with open(tmp_path / "open", "w", encoding="utf-8", newline=newline) as fh:
        fh.write(text)
    _textfile.write(tmp_path / "kudio", text, newline=newline)
    assert (tmp_path / "kudio").read_bytes() == (tmp_path / "open").read_bytes()


@pytest.mark.parametrize("name", ["a" * 300 + ".txt", pytest.param("a?.txt", marks=windows)],
                         ids=["too long", "no name"])
def test_the_system_is_quoted_on_the_file_and_not_on_the_one_beside_it(tmp_path, name):
    path = tmp_path / name
    with pytest.raises(OSError) as plain:
        open(path, "w")
    with pytest.raises(OSError) as caught:
        kudio.save_labels(path, _labels())
    assert str(caught.value) == str(plain.value)
    assert not list(tmp_path.iterdir())


# -- what is at the path stays what it is ---------------------------------------------

def test_a_link_stays_a_link(tmp_path):
    (tmp_path / "real").mkdir()
    path = kudio.save_labels(tmp_path / "real" / "a.txt", _labels())
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(path)
    except OSError as e:
        pytest.skip(f"no links here: {e}")
    kudio.save_labels(link, _labels(2))
    assert link.is_symlink() and not path.is_symlink()
    assert kudio.load_labels(path) == _labels(2)
    assert [p.name for p in path.parent.iterdir()] == ["a.txt"]


@posix
def test_a_file_has_the_permissions_it_had_and_a_new_one_those_open_gives(tmp_path):
    before = os.umask(0o027)
    try:
        path = kudio.save_labels(tmp_path / "a.txt", _labels())
        (tmp_path / "open").write_text("")
        assert stat.S_IMODE(path.stat().st_mode) == 0o640
        assert path.stat().st_mode == (tmp_path / "open").stat().st_mode
        path.chmod(0o664)
        kudio.save_labels(path, _labels(2))
    finally:
        os.umask(before)
    assert stat.S_IMODE(path.stat().st_mode) == 0o664


@posix
def test_a_file_stays_with_the_group_it_was_shared_with(tmp_path):
    """The new file belongs to the group of whoever writes it, and the others in the folder
    would no longer get at a file that is closed to everybody else."""
    path = kudio.save_labels(tmp_path / "a.txt", _labels())
    others = set(os.getgroups()) - {path.stat().st_gid}
    if not others:
        pytest.skip("this user is in one group")
    os.chown(path, -1, min(others))
    path.chmod(0o660)
    kudio.save_labels(path, _labels(2))
    assert (path.stat().st_gid, stat.S_IMODE(path.stat().st_mode)) == (min(others), 0o660)


@posix
def test_a_pipe_is_written_to(tmp_path):
    pipe, got = tmp_path / "pipe.txt", []
    os.mkfifo(pipe)
    reader = threading.Thread(target=lambda: got.append(pipe.read_bytes()), daemon=True)
    reader.start()
    kudio.save_labels(pipe, _labels())
    reader.join(20)
    assert got == [kudio.save_labels(tmp_path / "a.txt", _labels()).read_bytes()]
    assert pipe.is_fifo()


@posix
def test_what_a_shell_has_for_a_command_is_written_to(tmp_path):
    """>(gzip) is /dev/fd/63, a link that says pipe:[4026]. No file has that name."""
    out, into = os.pipe()
    with open(out, "rb") as read:
        with open(into, "wb"):
            kudio.save_labels(f"/dev/fd/{into}", _labels(), fmt="audacity")
        got = read.read()
    assert got == kudio.save_labels(tmp_path / "a.txt", _labels()).read_bytes()


@posix
def test_a_file_that_was_deleted_is_written_while_it_is_open(tmp_path):
    """What tempfile.TemporaryFile makes, by its number: the link says "a.txt (deleted)"."""
    with open(tmp_path / "a.txt", "w+b") as fh:
        os.unlink(tmp_path / "a.txt")
        kudio.save_labels(f"/dev/fd/{fh.fileno()}", _labels(), fmt="audacity")
        got = fh.read()
    assert os.listdir(tmp_path) == []
    assert got == kudio.save_labels(tmp_path / "b.txt", _labels()).read_bytes()


#: a script that saves to where it prints, and prints another line after that
PRINTS = """import sys, kudio
kudio.save_labels(sys.argv[1], [kudio.Label(0.0, 1.0, 'a')], fmt='audacity')
if sys.stdout.seekable():
    sys.stdout.seek(0, 2)
print('printed')
"""


@posix
def test_dev_stdout_is_the_pipe_behind_it():
    """/dev/stdout is a link, and what it says it points to, pipe:[123], is no path."""
    run = subprocess.run([sys.executable, "-c", PRINTS, "/dev/stdout"], capture_output=True,
                         text=True)
    assert (run.stdout, run.stderr) == ("0.000000\t1.000000\ta\nprinted\n", "")


def test_the_file_a_script_prints_to_is_written_where_it_is(tmp_path):
    """With another file in its place, what is printed from then on would be in none."""
    out = tmp_path / "out.txt"
    with open(out, "w") as fh:
        subprocess.run([sys.executable, "-c", PRINTS,
                        str(out) if os.name == 'nt' else "/dev/stdout"], stdout=fh, check=True)
    assert out.read_text().splitlines() == ["0.000000\t1.000000\ta", "printed"]


@posix
def test_a_file_in_a_folder_that_takes_no_new_one_is_written_where_it_is(tmp_path):
    path = kudio.save_labels(tmp_path / "a.txt", _labels())
    tmp_path.chmod(0o555)
    try:
        if os.access(tmp_path, os.W_OK):
            pytest.skip("root writes in every folder")
        kudio.save_labels(path, _labels(2))
        assert kudio.load_labels(path) == _labels(2)
    finally:
        tmp_path.chmod(0o755)


@pytest.mark.parametrize("number", [errno.EBUSY, errno.EPERM], ids=["a mount", "in /tmp"])
def test_a_file_nothing_can_take_the_place_of_is_overwritten(tmp_path, monkeypatch, number):
    """One that is mounted by itself, docker run -v ./cfg.yaml:/app/cfg.yaml, and one that
    belongs to somebody else in a folder where each can delete only their own."""
    path = tmp_path / "cfg.yaml"
    kudio.KudioConfig(a=1).write_config(str(path))

    def refuse(new, old):
        raise OSError(number, os.strerror(number), new, None, old)
    monkeypatch.setattr(os, "replace", refuse)
    kudio.KudioConfig(b=2).write_config(str(path), exist_ok=True)
    assert path.read_text() == "b: 2\n"
    assert [p.name for p in tmp_path.iterdir()] == ["cfg.yaml"]


@windows
def test_a_name_with_a_colon_is_a_stream_of_another_file(tmp_path):
    path = tmp_path / "10:30.txt"
    for n in (1, 2):
        assert kudio.load_labels(kudio.save_labels(path, _labels(n))) == _labels(n)
    assert [p.name for p in tmp_path.iterdir()] == ["10"]


@windows
def test_a_file_that_is_open_elsewhere_is_overwritten(tmp_path):
    path = kudio.save_labels(tmp_path / "a.txt", _labels(2))
    with open(path, "rb"):
        kudio.save_labels(path, _labels())
    assert kudio.load_labels(path) == _labels()
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]


@windows
def test_a_file_that_is_closed_to_writing_is_left_as_it_was(tmp_path):
    from test_io import _held
    path = kudio.save_labels(tmp_path / "a.txt", _labels())
    with _held(path, 1), pytest.raises(PermissionError) as caught:
        kudio.save_labels(path, _labels(2))
    assert str(caught.value) == (f"Could not write label file: {path} (Permission denied; it "
                                 f"may be open in another program)")
    assert kudio.load_labels(path) == _labels()
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]


# -- a program that is killed, and one that does the same around it -------------------

@pytest.mark.parametrize("file", ["take.txt", "cfg.yaml"])
def test_what_a_killed_program_leaves_is_taken_for_no_file_of_its_kind(tmp_path, file):
    kudio.save_wave(tmp_path / "take.wav", np.zeros(1600), 16000)
    save = {"take.txt": "kudio.save_labels(p, [kudio.Label(0.0, 1.0, {0!r})])",
            "cfg.yaml": "kudio.KudioConfig(name={0!r}).write_config(p, exist_ok=True)"}[file]
    path = tmp_path / file
    exec(save.format("mine"), {"kudio": kudio, "p": str(path)})
    before = path.read_bytes()
    run = subprocess.run([sys.executable, "-c", "import os, sys, kudio; p = sys.argv[1]; "
                          "os.fsync = lambda fd: os._exit(9); " + save.format("new"), str(path)])
    assert run.returncode == 9 and path.read_bytes() == before
    left, = set(tmp_path.iterdir()) - {path, tmp_path / "take.wav"}
    assert re.fullmatch(rf"\.kudio-{re.escape(file)}\.[0-9a-f]{{8}}\.tmp", left.name)
    assert list(tmp_path.glob("*.txt")) + list(tmp_path.glob("*.yaml")) == [path]
    assert kudio.check_input(tmp_path) == ([tmp_path / "take.wav"], [])
    if file == "cfg.yaml":
        assert kudio.KudioConfig.load_config(str(tmp_path)).name == "mine"
    else:
        with pytest.raises(ValueError, match="is not JSON"):
            kudio.load_labels(left)


@pytest.mark.parametrize("broken", [False, True], ids=["whole", "breaks off"])
def test_a_program_may_move_it_into_place_itself(tmp_path, monkeypatch, broken):
    """KudioStudio writes its markers to take.labels.part.json and moves that over
    take.labels.json."""
    path = kudio.save_labels(tmp_path / "take.labels.json", _labels())
    part = path.with_name("take.labels.part.json")

    def save(labels):
        try:
            kudio.save_labels(part, labels)
            os.replace(part, path)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
    if broken:
        with monkeypatch.context() as patched:
            _break_off(patched, OSError(errno.ENOSPC, "No space left on device"))
            with pytest.raises(OSError, match="No space left"):
                save(_labels(2))
    else:
        save(_labels(2))
    assert kudio.load_labels(path) == _labels(1 if broken else 2)
    assert [p.name for p in tmp_path.iterdir()] == ["take.labels.json"]
