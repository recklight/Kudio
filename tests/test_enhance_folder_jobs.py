# -*- coding: utf-8 -*-
"""enhance_folder with *jobs*: several processes write what one would have, under the same
names, with the same failures and warnings in the same order, and leave nothing else."""
from __future__ import annotations

import ast
import multiprocessing
import os
import re
import shutil
import stat
import subprocess
import sys
import textwrap
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

import kudio
from kudio import _workers
from kudio.cli import main
from kudio.exceptions import FeatureError

SR = 16000


def _clip(seed: int, level: float = 0.1, n: int = SR // 2) -> np.ndarray:
    return level * np.random.default_rng(seed).standard_normal(n)


# -- what is passed as a method has to be found by the processes, at the top of a module

def halve(y, sr):
    return 0.5 * y


def halve_slowly(y, sr):
    time.sleep(0.5)
    return 0.5 * y


class TwoThings(Exception):
    """One that does not come back from a pickle: it is made of two things and keeps one."""

    def __init__(self, what, why):
        super().__init__(f"{what}: {why}")


class Noted(UserWarning):
    pass


def fussy(y, sr):
    """Warns of every clip on one line, as numpy does, and cannot do with a quiet one."""
    warnings.warn("a clip came by", Noted)
    np.log(np.zeros(1))
    if np.max(np.abs(y)) < 0.01:
        raise TwoThings("too quiet", len(y))
    return y


def careful(y, sr):
    """Has a way out where its warning is an error."""
    try:
        warnings.warn("a clip came by", Noted)
    except Noted:
        return 0.25 * y
    return y


class Counting:
    """What it does depends on how many clips it has had."""
    seen = 0

    def __call__(self, y, sr):
        self.seen += 1
        return y / self.seen


class CountingAtHome(Counting):
    def __call__(self, y, sr):
        only_at_home(y, sr)
        return super().__call__(y, sr)


class Large:
    """A model there is no room for a copy of in another process, or not here either."""

    def __init__(self, error, here):
        self.error, self.here = error, here

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.here or multiprocessing.parent_process() is not None:
            raise self.error

    def __call__(self, y, sr):
        return 0.5 * y


def only_at_home(y, sr):
    if multiprocessing.parent_process() is not None:
        raise RuntimeError("not in a process kudio started")
    return 0.5 * y


def last(y, sr):
    """Ends the process on the one clip that is this long."""
    if len(y) == 4321:
        os._exit(9)
    return y


# -- everything a run does --------------------------------------------------------------

def _files(folder: Path):
    return {p.relative_to(folder).as_posix(): p.read_bytes()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _everything(src, dst, action="always", **settings):
    """All there is to see of a run."""
    calls = []
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter(action)
        for module in list(sys.modules.values()):       # none of these was given before
            if isinstance(module, type(sys)):
                vars(module).pop('__warningregistry__', None)
        try:
            r = kudio.enhance_folder(src, dst, progress=lambda *a: calls.append(a), **settings)
            end = (r.written, r.total, r.outputs, r.failed, r.floors)
        except Exception as e:                                       # noqa: BLE001
            end = type(e).__name__, str(e)
    heard = [(w.category, str(w.message), w.filename, w.lineno) for w in said]
    folders = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_dir())
    return end, heard, calls, folders, _files(dst)


@pytest.fixture
def odd_folder(tmp_path):
    """Three that go straight through, and one of each that does not."""
    src = tmp_path / "in"
    for k, name in enumerate(("a", "day1/a", "day2/z")):
        kudio.save_wave(src / f"{name}.wav", _clip(k), SR)
    (src / "day1" / "broken.wav").write_bytes(b"RIFF no more")
    kudio.save_wave(src / "day1" / "empty.wav", np.zeros(0), SR)
    kudio.save_wave(src / "day1" / "loud.wav", _clip(5, 2.0), SR, subtype="FLOAT")
    kudio.save_wave(src / "day2" / "quiet.wav", _clip(7, 1e-4), SR, subtype="FLOAT")
    kudio.save_wave(src / "day2" / "wide.wav", np.c_[_clip(8), _clip(9)], 44100)
    import soundfile
    bad = _clip(6)
    bad[100] = np.nan
    soundfile.write(str(src / "day2" / "nan.wav"), bad, SR, subtype="FLOAT")
    # what is imported for a file soundfile cannot read warns once a process, on Python 3.12
    with warnings.catch_warnings(), pytest.raises(kudio.AudioIOError):
        warnings.simplefilter("ignore")
        kudio.file_load(src / "day1" / "broken.wav")
    return src


def _same_with_jobs(src, tmp_path, before=lambda dst: None, jobs=2, **settings):
    runs = []
    for given in ({"jobs": jobs}, {}):      # in this order: the second has the first's imports
        dst = tmp_path / "out"
        dst.mkdir()
        before(dst)
        runs.append(_everything(src, dst, **settings, **given))
        for p in dst.rglob("*"):
            os.chmod(p, stat.S_IRWXU)
        dst.rename(tmp_path / f"out{len(runs)}")
    for several, one in zip(*runs):
        assert several == one
    return runs[1]


def test_jobs_change_nothing_about_a_run(odd_folder, tmp_path):
    (written, total, outputs, failed, floors), heard, calls, _, files = _same_with_jobs(
        odd_folder, tmp_path, jobs=3, report=True, subtype="PCM_24")
    assert (written, total, len(floors)) == (6, 9, 6) and len(files) == 6
    assert [p.name for p, _ in failed] == ["broken.wav", "empty.wav", "nan.wav"]
    assert len(calls) == 9 and any("past full scale" in text for _, text, *_ in heard)


def test_names_that_are_taken_go_by_the_order_of_the_files(odd_folder, tmp_path):
    """A second run into the folder of the first, with one name that is a folder's and one
    that cannot be: a file is where its folder would go."""
    def before(dst):
        for name in ("a.wav", "a2.wav", "day1/a.wav", "day1/a7.wav"):
            kudio.save_wave(dst / name, _clip(99), SR)
        (dst / "day2").write_text("in the way")
    end, *_ = _same_with_jobs(odd_folder, tmp_path, before, method="wiener")
    assert [p.name for p in end[2]] == ["a3.wav", "a8.wav", "loud.wav"]
    assert "day2 is a file, not a folder" in dict((p.name, why) for p, why in end[3])["z.wav"]


def test_an_output_that_cannot_be_replaced_is_the_same_failure(odd_folder, tmp_path):
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip("root writes over a read-only file")

    def before(dst):
        kudio.save_wave(dst / "day1" / "a.wav", _clip(99), SR)
        os.chmod(dst / "day1" / "a.wav", stat.S_IREAD)
    end, *_ = _same_with_jobs(odd_folder, tmp_path, before, method=halve, overwrite=True)
    why = dict((p.relative_to(odd_folder).as_posix(), why) for p, why in end[3])["day1/a.wav"]
    assert why.startswith("AudioIOError: Could not write audio file: ") and "ermission" in why


@pytest.mark.parametrize("action", ["always", "default", "error"])
def test_the_warnings_and_errors_of_a_callable_are_those_of_one_process(
        odd_folder, tmp_path, action):
    """Under Python's own filter a line does not warn again for every file, and a warning
    that is an error fails its file."""
    end, heard, *_ = _same_with_jobs(odd_folder, tmp_path, method=fussy, action=action)
    noted = sum(w[0] is Noted for w in heard)
    # every file but the one that cannot be read
    assert {"always": noted == 8, "default": 0 < noted < 8, "error": noted == 0}[action]
    why = dict((p.name, why) for p, why in end[3])
    assert why["quiet.wav"] == ("Noted: a clip came by" if action == "error" else
                                "TwoThings: too quiet: 8000")


def test_a_callable_can_catch_the_warning_that_is_an_error(odd_folder, tmp_path):
    end, *_ = _same_with_jobs(odd_folder, tmp_path, method=careful, action="error")
    assert [p.name for p, _ in end[3]] == ["broken.wav", "loud.wav", "nan.wav"]


def _python(folder, *given, given_in=None):
    """What a Python of its own says in *folder*, and how it ends."""
    there = os.environ.get("PYTHONPATH")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(Path(kudio.__file__).parents[1])] + ([there] if there else [])))
    done = subprocess.run([sys.executable, *given], cwd=str(folder), env=env, timeout=100,
                          input=given_in, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True)
    return done.stdout, done.returncode


#: a module a callable imports as it works
LATE = """
import warnings


class OfTwo(UserWarning):
    def __init__(self, what, n):
        super().__init__(f"{what} of {n}")
        self.n = n


class OwnWarning(UserWarning):
    n = 0


def halve(y, given):
    own = OwnWarning("a clip")
    if given == "marked":
        own.n = len(y)
    warnings.warn({"text": "a clip", "two": OfTwo("a clip", len(y))}.get(given, own))
    return 0.5 * y
"""

#: run with the number of processes
LATE_MAIN = """
import sys
import warnings
from functools import partial
from importlib import import_module

import numpy as np
import kudio


def late(y, sr, name, given="text"):
    if name == "aside" and "there" not in sys.path:
        sys.path.append("there")
    np.divide(1.0, np.zeros(1))
    return import_module(name).halve(y, given)


def run(name, given="text", action="always", divide="warn"):
    with warnings.catch_warnings(record=True) as said, np.errstate(divide=divide):
        warnings.simplefilter(action)
        warnings.filterwarnings("ignore", module="(__main__|late4)$")
        done = kudio.enhance_folder("in", f"out{jobs}/{name}", partial(late, name=name, given=given),
                                    jobs=jobs)
    print(name, done, done.failed, calls,
          [(w.category, str(w.message), vars(w.message), w.filename, w.lineno) for w in said])


if __name__ == "__main__":
    jobs, calls = int(sys.argv[1]), []
    np.seterrcall(lambda *what: calls.append(what))
    run("late1")
    run("late2", action="default")
    run("late3", "two")
    run("late5", "marked")
    run("aside", "own")
    run("late4", divide="raise")
    run("late4", divide="call")
"""


def test_a_callable_that_imports_as_it_works_warns_the_same(tmp_path):
    """Then the module that warns is not there in this process, which every other test here
    would have seen to. Each number of processes has a Python of its own. numpy's error
    state is the caller's in both."""
    for k in range(3):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)
    (tmp_path / "there").mkdir()
    for name in ("late1", "late2", "late3", "late4", "late5", "there/aside"):
        (tmp_path / f"{name}.py").write_text(LATE)
    (tmp_path / "main.py").write_text(LATE_MAIN)
    (two, _), (one, code) = (_python(tmp_path, "main.py", jobs) for jobs in "21")
    assert two == one and code == 0
    assert _files(tmp_path / "out2") == _files(tmp_path / "out1")
    said = one.splitlines()
    assert [len(re.findall("UserWarning|OfTwo|OwnWarning", line)) for line in said
            ] == [3, 1, 3, 3, 3, 0, 0], one
    assert "3/3" in said[4] and "0/3" in said[5] and "3/3" in said[6]
    assert said[6].count("divide by zero") == 3


#: a module the method imports only as it runs, which warns as it is imported
NOISY = """
import warnings

warnings.warn("imported")


def halve(y, sr):
    warnings.warn("halved")
    return 0.5 * y
"""

#: two calls, with the numbers of processes given, for each of the filters and folders given
NOISY_MAIN = """
import hashlib
import multiprocessing
import os
import sys
import warnings
from functools import partial
from pathlib import Path

import kudio


def late(y, sr, name, seen):
    if len(y) == 4321 and multiprocessing.parent_process() is not None:
        raise RuntimeError("done again in the process that called")
    if name not in sys.modules:     # which processes import it, which is chance
        Path(seen).mkdir(parents=True, exist_ok=True)
        (Path(seen) / str(os.getpid())).touch()
    return __import__(name).halve(y, sr)


if __name__ == "__main__":
    for k, case in enumerate(sys.argv[1:]):
        action, src, *jobs = case.split()
        got = []
        for n in jobs:
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter(action)
                dst, seen = f"out/{k}/{len(got)}", f"seen/{k}/{len(got)}"
                kudio.enhance_folder(src, dst, partial(late, name=f"noisy{k}", seen=seen),
                                     jobs=int(n))
            files = b"".join(p.read_bytes() for p in sorted(Path(dst).iterdir()))
            got.append((sum(str(w.message) == "imported" for w in said),
                        sum(str(w.message) == "halved" for w in said),
                        len(list(Path(seen).glob("*"))), hashlib.md5(files).hexdigest()))
        print(case, got)
"""


def test_a_module_the_method_imports_as_it_runs_warns_of_its_import_in_each_process(tmp_path):
    """And nothing else differs from one process, but for a file done again in this one under
    a filter that keeps a registry: as the guide says. Under always that is once for each
    process that imports the module, whichever got a file."""
    for k in range(6):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)
        kudio.save_wave(tmp_path / "again" / f"{k}.wav", _clip(k, n=4321 if k == 5 else SR), SR)
    cases = ["always in 1 1", "always in 1 2", "always in 3 3", "always in 2 1",
             "always again 2 2", "default in 1 2", "default again 2 2"]
    for k in range(len(cases)):
        (tmp_path / f"noisy{k}.py").write_text(NOISY)
    (tmp_path / "main.py").write_text(NOISY_MAIN)
    said, code = _python(tmp_path, "main.py", *cases)
    assert code == 0, said
    heard = {case: ast.literal_eval("[" + rest) for case, rest in
             (line.split(" [", 1) for line in said.splitlines())}
    for case in cases[:5]:
        assert all(imported == importing and halved == 6
                   for imported, halved, importing, _ in heard[case]), (case, heard[case])
    importing = {case: [got[2] for got in heard[case]] for case in cases}
    assert importing["always in 1 1"] == [1, 0] and importing["always in 2 1"][1] == 1
    # a later call with processes has the warning again, and a file done again here too
    assert min(importing["always in 1 2"][1], importing["always in 3 3"][1]) >= 1
    assert importing["always again 2 2"][0] >= 2
    assert [got[:2] for got in heard["default in 1 2"]] == [(1, 1), (1, 1)]
    assert [got[:2] for got in heard["default again 2 2"]] == [(2, 2), (1, 1)]
    files = {(case.split()[1], got[3]) for case in cases for got in heard[case]}
    assert len(files) == 2


def test_the_first_failure_stops_the_run_where_it_stops_one_process(odd_folder, tmp_path):
    end, _, calls, _, files = _same_with_jobs(odd_folder, tmp_path, on_error="raise")
    assert end[0] == "AudioIOError" and "broken.wav" in end[1]
    assert list(files) == ["a.wav", "day1/a.wav"] and len(calls) == 2


def test_a_file_listed_twice_is_denoised_twice_in_place(tmp_path):
    """The second time reads what the first one wrote, which is why this one does not go to
    several processes."""
    after = []
    for jobs in (1, 2):
        src = tmp_path / f"takes{jobs}"
        for k in range(3):
            kudio.save_wave(src / f"{k}.wav", _clip(k), SR)
        files = [src / "0.wav", src / "0.wav", src / "1.wav", src / "2.wav"]
        kudio.enhance_folder(files, src, halve_slowly, overwrite=True, jobs=jobs)
        after.append(_files(src))
    assert after[0] == after[1]
    once, twice = (np.max(np.abs(kudio.file_load(src / f"{k}.wav")[0])) for k in (1, 0))
    assert twice < 0.6 * once


def test_every_file_gets_the_callable_as_it_was_passed(tmp_path):
    """Which process a file goes to is chance, so what a callable keeps from one clip to the
    next must not show. Nor must that it failed there and is tried again here."""
    for k in range(4):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(1), SR)
    for method in (Counting(), CountingAtHome()):
        kudio.enhance_folder(tmp_path / "in", tmp_path / "out", method, jobs=2)
        assert method.seen == 0 and len(_files(tmp_path / "out")) == 4
        assert len(set(_files(tmp_path / "out").values())) == 1
        shutil.rmtree(tmp_path / "out")


def test_what_fails_in_a_process_is_tried_once_more_in_this_one(tmp_path):
    for k in range(3):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)
    for method, jobs in ((halve, 1), (only_at_home, 2)):
        done = kudio.enhance_folder(tmp_path / "in", tmp_path / str(jobs), method, jobs=jobs)
        assert done.written == 3 and not done.failed
    assert _files(tmp_path / "1") == _files(tmp_path / "2")


@pytest.mark.parametrize("error, here", [(MemoryError(), False),
                                         (RuntimeError("CUDA out of memory"), False),
                                         (RuntimeError("CUDA out of memory"), True)])
def test_a_model_there_is_no_room_for_a_copy_of_does_every_file_here(tmp_path, error, here):
    for k in range(3):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)
    for method, jobs in ((halve, 1), (Large(error, here), 2)):
        done = kudio.enhance_folder(tmp_path / "in", tmp_path / str(jobs), method, jobs=jobs)
        assert done.written == 3 and not done.failed
    assert _files(tmp_path / "1") == _files(tmp_path / "2")


# -- what is refused --------------------------------------------------------------------

@pytest.mark.parametrize("jobs", [0, -1, 2.0, True, "2", None])
def test_jobs_that_is_no_number_of_processes_is_refused(tmp_path, jobs):
    with pytest.raises(FeatureError) as caught:
        kudio.enhance_folder(tmp_path / "nothing", tmp_path / "out", jobs=jobs)
    assert str(caught.value) == (f"enhance_folder(): jobs is how many files are denoised at "
                                 f"once, a whole number from 1, got {jobs!r}")


def test_a_callable_that_does_not_pickle_is_refused_before_the_first_file(tmp_path):
    kudio.save_wave(tmp_path / "in" / "a.wav", _clip(0), SR)
    model = ("my model", lambda y, sr: y)
    with pytest.raises(FeatureError, match=r"^enhance_folder\(\): jobs=2 hands 'my model' to "
                                           r"other processes, and it does not pickle \("):
        kudio.enhance_folder(tmp_path / "in", tmp_path / "out", model, jobs=2)
    assert not (tmp_path / "out").exists()
    assert kudio.enhance_folder(tmp_path / "in", tmp_path / "out", model).written == 1


NOTEBOOK = """
import sys
import types
import kudio


def halve(y, sr):
    return 0.5 * y


def run(*method):
    try:
        print(kudio.enhance_folder("in", "out", *method, jobs=2))
    except kudio.exceptions.FeatureError as e:
        print(e)


run()
run(("my model", halve))
sys.modules["nofile"] = nofile = types.ModuleType("nofile")
exec("def halve(y, sr): return y", vars(nofile))
run(("my model", nofile.halve))
"""


def test_a_callable_the_processes_cannot_find_is_refused_by_name(tmp_path):
    """One defined in a notebook or at a prompt pickles, as a name in __main__, and theirs
    has no such name. Nor have they a module that is in no file. A method of kudio's works
    there."""
    for k in range(2):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)
    said, _ = _python(tmp_path, "-c", NOTEBOOK)
    ours, *theirs = said.splitlines()
    assert ours == "2/2 written, 0 failed" and len(theirs) == 2, said
    for line, why in zip(theirs, ("AttributeError: .*halve", "ModuleNotFoundError: .*nofile")):
        assert re.fullmatch(r"enhance_folder\(\): the processes jobs starts cannot load "
                            rf"'my model' \({why}.*\)\. They import it by name, so it has to "
                            r"be in a \.py file, not in a notebook or at a prompt; jobs=1 takes "
                            r"any callable", line)
    _leaves_nothing(tmp_path / "out", ["0.wav", "1.wav"])


def test_a_program_read_from_standard_input_cannot_have_processes(tmp_path):
    for k in range(2):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)
    said, code = _python(tmp_path, "-", given_in=textwrap.dedent("""
        import kudio
        if __name__ == "__main__":
            kudio.enhance_folder("in", "out", jobs=2)
    """))
    assert code != 0 and "a worker process died (exit code 1) as it started" in said, said
    assert "a program read from standard input, python -," in said
    _leaves_nothing(tmp_path / "out", [])


# -- what is left when it does not get to its end -----------------------------------------

def _leaves_nothing(dst, names):
    assert sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*")) == names


def test_an_interrupted_run_leaves_the_files_it_had_finished(tmp_path):
    for k in range(6):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)

    def stop(n, total, path):
        if n == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        kudio.enhance_folder(tmp_path / "in", tmp_path / "out", jobs=2, progress=stop)
    _leaves_nothing(tmp_path / "out", ["0.wav", "1.wav"])


def test_a_process_that_dies_is_an_error_and_leaves_the_files_before_it(tmp_path):
    for k in range(6):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k, n=4321 if k == 3 else SR), SR)
    with pytest.raises(kudio.KudioError, match=r"^enhance_folder\(\): a worker process died "
                                               r"\(exit code 9\) over item 4 of 6\."):
        kudio.enhance_folder(tmp_path / "in", tmp_path / "out", last, jobs=2)
    left = sorted(p.name for p in (tmp_path / "out").rglob("*"))
    assert left == [f"{k}.wav" for k in range(len(left))] and len(left) <= 3


def test_the_blas_variables_are_set_only_while_the_processes_start(tmp_path, monkeypatch):
    for name in _workers._THREADS:
        monkeypatch.delenv(name, raising=False)
    for k in range(2):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)
    during = []
    kudio.enhance_folder(tmp_path / "in", tmp_path / "out", jobs=2, progress=lambda *a:
                         during.append(set(os.environ) & set(_workers._THREADS)))
    assert during == [set(), set()]


def test_want_of_memory_as_a_file_is_put_in_its_place_stops_the_run(tmp_path, monkeypatch):
    """As it does in one process, rather than count as a file that failed."""
    for k in range(2):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)

    def full(*args):
        raise MemoryError
    monkeypatch.setattr("kudio.core.io._put_in_place", full)
    for jobs in (2, 1):
        with pytest.raises(MemoryError):
            kudio.enhance_folder(tmp_path / "in", tmp_path / "out", jobs=jobs)


def test_a_folder_the_processes_cannot_have_one_in_is_left_to_one(tmp_path, monkeypatch):
    """Where nothing can be written each file says so; it is not the run that fails."""
    for k in range(2):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)
    real = Path.mkdir

    def mkdir(self, *args, **kwargs):
        if self.name.startswith(".kudio"):
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)
    monkeypatch.setattr(Path, "mkdir", mkdir)
    monkeypatch.setattr("kudio._workers.Workers.__enter__", lambda self: pytest.fail("a pool"))
    assert kudio.enhance_folder(tmp_path / "in", tmp_path / "out", jobs=2).written == 2


# -- from a script and from the command line ------------------------------------------------

@pytest.mark.parametrize("jobs, ends", [("", "2/2 written, 0 failed"),
                                        (", jobs=2", "if __name__ == '__main__':")])
def test_a_script_without_a_guard_runs_as_long_as_it_asks_for_one_process(tmp_path, jobs, ends):
    for k in range(2):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)
    (tmp_path / "main.py").write_text(textwrap.dedent(f"""
        import kudio
        print(kudio.enhance_folder("in", "out"{jobs}))
    """))
    said, code = _python(tmp_path, "main.py")
    assert ends in said, said
    assert (code == 0) is (jobs == "")
    if jobs:            # the second process can be stopped between making its folder and
        for folder in (tmp_path / "out").glob(".kudio-jobs.*.tmp"):     # removing it again
            folder.rmdir()
    _leaves_nothing(tmp_path / "out", [] if jobs else ["0.wav", "1.wav"])


def test_the_command_takes_jobs_for_a_folder(tmp_path, capsys):
    for k in range(2):
        kudio.save_wave(tmp_path / "in" / f"{k}.wav", _clip(k), SR)
    src = str(tmp_path / "in")
    said = []
    for jobs in ([], ["--jobs", "2"]):
        assert main(["enhance", src, str(tmp_path / "out"), "--recursive", *jobs]) == 0
        said.append(capsys.readouterr().out)
    assert said[0] == said[1] and said[0].startswith("2/2 file(s)")
    assert sorted(_files(tmp_path / "out")) == ["0.wav", "02.wav", "1.wav", "12.wav"]
    for argv, message in ((["--recursive", "--jobs", "0"], "a whole number from 1, got 0"),
                          (["--jobs", "2"], "--jobs is for the files of a folder, so it needs "
                                            "--recursive")):
        assert main(["enhance", src, str(tmp_path / "x"), *argv]) == 2
        assert message in capsys.readouterr().err
