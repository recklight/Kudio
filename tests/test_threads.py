# -*- coding: utf-8 -*-
"""srmr and ncm spread their bands over threads. However many there are, the score, the
error and the warnings have to be those of one."""
from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import kudio
from kudio import _threads, _workers

srmr_module = sys.modules['kudio.core.srmr']
ncm_module = sys.modules['kudio.core.intelligibility']


def _pair(n: int):
    """Noise in syllables, 4 a second, and the same with a floor of noise."""
    rng = np.random.default_rng(n)
    clean = rng.standard_normal(n) * (np.sin(2 * np.pi * 4 * np.arange(n) / 16000) > 0) * 0.1
    return clean, clean + 0.02 * rng.standard_normal(n)


@pytest.fixture
def threads_used(monkeypatch):
    """The threads the filters ran in, under the function's name."""
    used = {'srmr': set(), 'ncm': set()}
    for name, module, function in (('srmr', srmr_module, '_filter_channel'),
                                   ('ncm', ncm_module, '_band')):
        def filtered(*given, name=name, real=getattr(module, function)):
            used[name].add(threading.get_ident())
            return real(*given)
        monkeypatch.setattr(module, function, filtered)
    return used


# 2 s; 5 x 7 x 23 x 41; a prime
@pytest.mark.parametrize("n", [32000, 33005, 32003])
def test_any_number_of_threads_gives_the_same_score_to_the_bit(n, monkeypatch, threads_used):
    clean, noisy = _pair(n)
    scores = []
    for threads in ('1', '2', '4', '64'):
        monkeypatch.setenv('KUDIO_THREADS', threads)
        scores.append((kudio.srmr(noisy, 16000).hex(), kudio.srmr(noisy, 16000, norm=True).hex(),
                       kudio.srmr(noisy, 16000, drop_silence=False).hex(),
                       kudio.ncm(clean, noisy, 16000).hex()))
        if threads == '1':
            here = {threading.get_ident()}
            assert threads_used == {'srmr': here, 'ncm': here}
    assert scores[1:] == scores[:1] * 3
    assert len(threads_used['srmr']) > 1 and len(threads_used['ncm']) > 1


def _one_band(monkeypatch, module, function, do):
    """*do* of the number of the band, before it is filtered."""
    real = getattr(module, function)
    bands = (srmr_module._gammatone(16000) if module is srmr_module
             else ncm_module._ncm_filterbank(16000)[2])
    number = {np.asarray(band).tobytes(): k for k, band in enumerate(bands)}

    def filtered(*given):
        for array in given:
            if np.ndim(array) == 2:
                do(number[np.asarray(array).tobytes()])
        return real(*given)
    monkeypatch.setattr(module, function, filtered)


BOTH = pytest.mark.parametrize("module, function, call", [
    (srmr_module, '_filter_channel', lambda clean, noisy: kudio.srmr(noisy, 16000)),
    (ncm_module, '_band', lambda clean, noisy: kudio.ncm(clean, noisy, 16000))],
    ids=['srmr', 'ncm'])


@BOTH
def test_the_error_is_that_of_the_first_band_to_fail(module, function, call, monkeypatch):
    """Band 7 fails last of all here, and it is the one a loop would have stopped at."""
    later = threading.Event()

    def fail(band):
        if band == 7:
            later.wait(1.0)
            raise ArithmeticError("band 7")
        if band > 7:
            later.set()
            raise MemoryError(f"band {band}")
    _one_band(monkeypatch, module, function, fail)
    pair = _pair(16000)
    for threads in ('1', '4'):
        monkeypatch.setenv('KUDIO_THREADS', threads)
        with pytest.raises(ArithmeticError, match="^band 7$"):
            call(*pair)


@BOTH
def test_the_warnings_are_the_same(module, function, call, monkeypatch):
    """numpy's of a division, and what the caller made of those with np.errstate, which
    numpy 1 keeps for each thread."""
    _one_band(monkeypatch, module, function,
              lambda band: np.divide(1.0, float(band not in (3, 11))))
    pair = _pair(16000)
    said = {}
    for threads in ('1', '4'):
        monkeypatch.setenv('KUDIO_THREADS', threads)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            call(*pair)
        said[threads] = [(w.category, str(w.message), w.filename, w.lineno) for w in caught]
        with warnings.catch_warnings(), np.errstate(divide='ignore'):
            warnings.simplefilter('error')
            call(*pair)
        with np.errstate(divide='raise'), pytest.raises(FloatingPointError):
            call(*pair)
    assert said['1'] and said['1'] == said['4']


@pytest.mark.parametrize("word", ['0', '-1', '2.5', 'two', '1_0', '٤'])
def test_a_KUDIO_THREADS_that_is_no_number_of_threads_is_refused(word, monkeypatch):
    """siib reads it with kudio-fast or without, once it has a pair to score."""
    monkeypatch.setenv('KUDIO_THREADS', word)
    clean, noisy = _pair(16000)
    talk, heard = _pair(16000 * 12)
    for call in (lambda: kudio.srmr(noisy, 16000), lambda: kudio.ncm(clean, noisy, 16000),
                 lambda: kudio.siib(talk, heard, 16000)):
        with pytest.raises(ValueError) as caught:
            call()
        assert str(caught.value) == (f"KUDIO_THREADS={word!r}: takes a whole number of "
                                     f"threads, 1 or more")
    # what is wrong with the call itself comes first, and nothing else reads the variable
    with pytest.raises(ValueError, match="8 and 16 kHz only"):
        kudio.srmr(noisy, 44100)
    kudio.srmr(noisy, 16000, fast=True)


@pytest.mark.parametrize("metrics", [["stoi", "ncm"], ["si_sdr", "ncm"], ["ncm", "stoi"],
                                     ["stoi", "siib"]])
def test_score_refuses_a_KUDIO_THREADS_before_it_works_out_a_metric(metrics, monkeypatch):
    clean, noisy = _pair(16000)
    monkeypatch.setenv('KUDIO_THREADS', 'two')
    with monkeypatch.context() as here:
        here.setattr('kudio.core.evaluator._score_pair', lambda *a, **k: pytest.fail("it scored"))
        with pytest.raises(ValueError, match="^KUDIO_THREADS='two': takes a whole number"):
            kudio.score(clean, noisy, 16000, metrics)
    assert list(kudio.score(clean, noisy, 16000, ['stoi', 'si_sdr'])) == ['stoi', 'si_sdr']


def test_how_many_threads_a_call_takes(monkeypatch):
    """Four, or the CPUs where those are fewer, until what they hold between them passes
    1 GB more than one would: at 16 kHz up to 144.7, 217.0 and 434.0 s. A number in
    KUDIO_THREADS is taken as it is."""
    monkeypatch.delenv('KUDIO_THREADS', raising=False)
    monkeypatch.setattr(_threads, '_cpus', lambda: 20)
    lengths = [1, 2314814, 2314815, 3472222, 3472223, 6944444, 6944445, 10 ** 9]
    assert [_threads._threads(n) for n in lengths] == [4, 4, 3, 3, 2, 2, 1, 1]
    assert _threads._threads() == 4                    # siib's, whatever the length
    for cpus, threads in ((1, 1), (2, 2), (3, 3)):
        monkeypatch.setattr(_threads, '_cpus', lambda: cpus)
        assert _threads._threads(16000) == _threads._threads() == threads
    for word, threads in ((' 3 ', 3), ('16', 16), ('', 3), (' ', 3)):
        monkeypatch.setenv('KUDIO_THREADS', word)
        assert _threads._threads(16000) == threads
    monkeypatch.setenv('KUDIO_THREADS', '6')
    assert _threads._threads(10 ** 9) == 6


def test_the_CPUs_counted_are_those_the_process_may_use():
    """The task set of Linux, the affinity mask of Windows, in a process of its own, which
    keeps itself to two of them."""
    if sys.platform == 'darwin':
        pytest.skip("macOS ties no process to a CPU")
    if (os.cpu_count() or 1) < 2 or _threads._cpus() < 2:
        pytest.skip("one CPU here")
    done = subprocess.run([sys.executable, '-c', '''
import ctypes, os
from kudio import _threads
if os.name == "nt":
    two, all_of_them = ctypes.c_size_t(), ctypes.c_size_t()
    kernel, this = ctypes.WinDLL("kernel32"), ctypes.c_void_p(-1)
    kernel.GetProcessAffinityMask(this, ctypes.byref(two), ctypes.byref(all_of_them))
    bits = [k for k in range(64) if two.value >> k & 1]
    kernel.SetProcessAffinityMask(this, ctypes.c_size_t(1 << bits[0] | 1 << bits[-1]))
else:
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
print(_threads._cpus())
'''], capture_output=True, text=True, cwd=Path(kudio.__file__).parents[1])
    assert done.stdout.strip() == '2', done.stderr


def _asked(_):
    return _threads._threads(16000), _threads._threads()


@pytest.mark.parametrize("method", multiprocessing.get_all_start_methods())
def test_a_process_of_a_pool_takes_one_thread_unless_it_was_told(method, monkeypatch):
    """kudio's own pool, multiprocessing's and an executor's, however they are started."""
    context = multiprocessing.get_context(method)
    monkeypatch.setattr(_threads, '_cpus', lambda: 20)
    # a fork server has the environment of when it was started, so it is asked once
    for word, threads in (('', 1), ('3', 3))[:1 if method == 'forkserver' else 2]:
        monkeypatch.setenv('KUDIO_THREADS', word)
        with _workers.Workers(1, 'here', method=method) as team:
            assert list(team.imap(_asked, range(2))) == [(threads, threads)] * 2
        with context.Pool(1) as pool:
            assert pool.map(_asked, range(2)) == [(threads, threads)] * 2
        with ProcessPoolExecutor(1, mp_context=context) as pool:
            assert list(pool.map(_asked, range(2))) == [(threads, threads)] * 2
    monkeypatch.setenv('KUDIO_THREADS', '')
    with ThreadPoolExecutor(2) as pool:                 # a thread is no process
        assert list(pool.map(_asked, range(2))) == [(4, 4)] * 2


def test_a_score_once_the_program_has_ended_is_worked_out_in_one_thread():
    """A thread of the caller's can outlive the main one, and no pool starts by then."""
    done = subprocess.run([sys.executable, '-c', '''
import concurrent.futures.thread as pools
import os, threading, time
import numpy as np
import kudio
os.environ["KUDIO_THREADS"] = "4"
y = np.random.default_rng(0).standard_normal(16000)
before = kudio.srmr(y, 16000)


def after():
    while not pools._shutdown:
        time.sleep(0.01)
    print(kudio.srmr(y, 16000) == before)


threading.Thread(target=after).start()
'''], capture_output=True, text=True, timeout=120, cwd=Path(kudio.__file__).parents[1])
    assert done.stdout.strip() == 'True', done.stderr
