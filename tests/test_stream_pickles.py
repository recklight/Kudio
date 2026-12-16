# -*- coding: utf-8 -*-
"""Streams that kudio 5.0.0 and 5.0.1 pickled part way through, read back here.

tests/data holds them, written by tools/stream_pickles.py with each release
under numpy 1.24. Each is read with no kudio_fast, with a stand-in for it and
with ``KUDIO_FAST=0``; tests/test_fast.py reads them with kudio-fast itself.

A loaded stream goes on as a new stream here does when fed the same audio from
the start. The tracker, the gain rule and the sums of the overlap-add move as
they did in 5.0.0, so the state a release pickled after the head is the state
this kudio reaches after it; 5.0.1 changed only what the sums are divided by
on the way out, and a loaded stream divides as this kudio does. That holds to
the bit under numpy 1.24, which rounds as the writer did. numpy 2 has another
FFT, and there the loaded state parts from a new stream's by under 1e-15 of
each array's peak; the test then holds the state within 1e-12 and each output
sample within one float32 ulp, or 1e-9 of the peak. Under numpy 2.0 and 2.5
the outputs still came out the same to the bit.

The window comes with the pickle as well, and reset() keeps it. The pickles were
written on Windows; on Linux x86_64, under numpy 2.5 and scipy 1.18, 10 of the
512 values of a new stream's Hann window are another number, by up to 2 ulp.
After reset() a loaded stream is held to a new one's bits where the windows are
the same, and otherwise to the bounds above.
"""
import io
import os
import pickle
import sys
import types
from collections import deque
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import get_window

import kudio
from kudio import _fast

DATA = Path(__file__).parent / 'data'
PICKLES = sorted(DATA.glob('stream-*.pkl'))
BY_5_0_0 = [path for path in PICKLES if path.name.startswith('stream-5.0.0-')]
BY_5_0_1 = [path for path in PICKLES if path.name.startswith('stream-5.0.1-')]


def load(path):
    return pickle.loads(path.read_bytes())


class AsPickled(pickle.Unpickler):
    """Loads a record with its StreamEnhancer as a bare object holding the
    attributes the release pickled: StreamEnhancer.__setstate__ is left out."""

    class Stream:
        pass

    def find_class(self, module, name):
        if (module, name) == ('kudio.enhance.streaming', 'StreamEnhancer'):
            return self.Stream
        return super().find_class(module, name)


def in_python(make):
    """*make*() with ``KUDIO_FAST=0``, for a stream on kudio's own Python."""
    saved = os.environ.get('KUDIO_FAST')
    os.environ['KUDIO_FAST'] = '0'
    try:
        return make()
    finally:
        if saved is None:
            del os.environ['KUDIO_FAST']
        else:
            os.environ['KUDIO_FAST'] = saved


def same(a, b, share=0.0):
    """*a* and *b* hold the same numbers, down through the objects, lists and
    deques they carry: to the bit, or each float within *share* of the peak
    of the array it is in."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
                and a.dtype == b.dtype and a.shape == b.shape):
            return False
        if a.dtype.kind != 'f' or not share:
            return np.array_equal(a, b)
        return np.max(np.abs(a - b), initial=0.0) <= share * np.max(np.abs(b), initial=0.0)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], share) for k in a)
    if isinstance(a, (list, tuple, deque)):
        return (len(a) == len(b) and getattr(a, 'maxlen', None) == getattr(b, 'maxlen', None)
                and all(same(x, y, share) for x, y in zip(a, b)))
    if hasattr(a, '__dict__') and not callable(a):
        return same(vars(a), vars(b), share)
    if isinstance(a, float):
        return abs(a - b) <= share * abs(b)
    return a == b


def within(got, want, share):
    """Every sample of *got* within *share* of *want*'s peak."""
    assert got.dtype == want.dtype and got.shape == want.shape
    off = np.max(np.abs(got.astype(np.float64) - want.astype(np.float64)))
    return off <= share * np.max(np.abs(want))


def rounded_apart(got, want):
    """Every sample of *got* within one float32 ulp of *want*'s, or within
    1e-9 of its peak: two runs of the same sums, rounded otherwise."""
    assert got.dtype == want.dtype and got.shape == want.shape
    off = np.abs(got.astype(np.float64) - want.astype(np.float64))
    ulp = np.spacing(np.abs(want)).astype(np.float64)
    return bool(np.all(off <= np.maximum(ulp, 1e-9 * np.max(np.abs(want)))))


class StandIn(types.ModuleType):
    """kudio_fast with a stream core and nothing else, writing down what each
    core is made with."""
    API = _fast.API

    def __init__(self):
        super().__init__('kudio_fast')
        self.made = []

    def StreamCore(self, window, hop, steady, tracker, settings, rule, alpha, floor, *,
                   q=0.0, g_min=0.0):
        self.made.append(([window.copy(), steady.copy()],
                          (hop, tracker, list(settings), rule, alpha, floor, q, g_min)))
        return _Core(len(window), hop)


class _Core:
    """Hands back, for each frame, a hop holding the frame's number."""

    def __init__(self, n_fft, hop):
        self.n_fft, self.hop, self.frames, self.reached = n_fft, hop, 0, 0

    def consume(self, samples):
        frames = 0 if len(samples) < self.n_fft else (len(samples) - self.n_fft) // self.hop + 1
        if frames:
            self.reached = self.n_fft - self.hop
        numbers = np.arange(self.frames, self.frames + frames, dtype=np.float32)
        self.frames += frames
        return np.repeat(numbers, self.hop)

    def drain(self):
        tail, self.reached = np.ones(self.reached, dtype=np.float32), 0
        return tail


@pytest.fixture(params=['no kudio_fast', 'stand-in', 'KUDIO_FAST=0'])
def fast(request, monkeypatch):
    """The stand-in, or None without one, and whether a stream made now
    takes it up."""
    monkeypatch.delenv('KUDIO_FAST', raising=False)
    if request.param == 'no kudio_fast':
        monkeypatch.setattr(_fast, '_module', _fast._UNSET)
        monkeypatch.setitem(sys.modules, 'kudio_fast', None)       # import kudio_fast fails
        return None, False
    stand_in = StandIn()
    monkeypatch.setattr(_fast, '_module', stand_in)
    if request.param == 'KUDIO_FAST=0':
        monkeypatch.setenv('KUDIO_FAST', '0')
        return stand_in, False
    return stand_in, True


def test_the_pickles_of_both_releases_are_here():
    """The tests below take whatever files there are; with none they would not
    run, and nothing would say so. Each file holds what its release pickled,
    read past __setstate__: 5.0.0's streams have _wola_norm and no _steady,
    5.0.1's have _steady and no _core, so one written over by a later kudio
    does not pass for theirs."""
    records = [load(path) for path in PICKLES]
    found = {(r['kudio'], r['method'], r['noise']) for r in records}
    for release in ('5.0.0', '5.0.1'):
        assert {(release, 'wiener', 'mcra'), (release, 'mmse_stsa', 'minimum'),
                (release, 'logmmse', 'initial')} <= found
    assert any(r['kudio'] == '5.0.0' and r['kwargs'].get('hop_length') == 256 for r in records)
    # numpy 2 pickles its arrays under numpy._core, which numpy 1.24 has not got
    assert all(r['numpy'].startswith('1.') for r in records)
    for path in PICKLES:
        record = AsPickled(io.BytesIO(path.read_bytes())).load()
        pickled = vars(record['stream'])
        assert path.name.startswith(f"stream-{record['kudio']}-"), path.name
        if record['kudio'] == '5.0.0':
            assert '_wola_norm' in pickled and '_steady' not in pickled, path.name
        else:
            assert record['kudio'] == '5.0.1', path.name
            assert '_steady' in pickled and '_core' not in pickled, path.name


def goes_on(path, fast):
    """The stream in *path*, loaded: it has no core and goes on in Python,
    kudio-fast or not, as a new stream here fed the head and then the rest.
    It gives what the release itself gave next wherever the release divided
    as this kudio does: always for 5.0.1, and for 5.0.0 where the window's
    squares overlap to one number, give or take rounding, as Hann's do at a
    quarter of its length. At half, 5.0.0 divided every position within a
    hop by one number, a ripple at the hop rate that a loaded stream leaves
    behind. reset() makes it a new stream, kudio-fast and all."""
    stand_in, takes_it_up = fast
    record = load(path)
    loaded, head, rest = record['stream'], record['head'], record['rest']
    assert type(loaded) is kudio.StreamEnhancer and loaded._core is None
    assert '_wola_norm' not in vars(loaded)

    def made():
        return kudio.StreamEnhancer(record['sr'], record['method'], noise=record['noise'],
                                    **record['kwargs'])
    fresh = in_python(made)
    fresh.process(head)
    to_the_bit = same(vars(loaded), vars(fresh))
    assert to_the_bit or same(vars(loaded), vars(fresh), 1e-12)
    got = np.concatenate([loaded.process(rest), loaded.flush()])
    want = np.concatenate([fresh.process(rest), fresh.flush()])
    assert got.dtype == np.float32 and np.all(np.isfinite(got))
    assert np.array_equal(got, want) if to_the_bit else rounded_apart(got, want)
    assert loaded._core is None and (stand_in is None or stand_in.made == [])

    steady = loaded._steady
    if record['kudio'] != '5.0.0' or np.ptp(steady) <= 1e-12 * np.max(steady):
        theirs = record['goes_on']
        assert np.array_equal(got, theirs) if to_the_bit else rounded_apart(got, theirs)
    else:
        assert not within(got, record['goes_on'], 0.1)

    loaded.reset()
    new = made()
    # kudio's own window, off in its last bits, is not another machine's rounding
    assert np.array_equal(new._window, get_window('hann', 512, fftbins=True))
    y = np.concatenate([head, rest])
    after, new_one = (np.concatenate([s.process(y), s.flush()]) for s in (loaded, new))
    alike = np.array_equal(loaded._window, new._window)
    assert np.array_equal(after, new_one) if alike else rounded_apart(after, new_one)
    if takes_it_up:
        assert loaded._core is not None and len(stand_in.made) == 2
        (window, settings), (new_window, new_settings) = stand_in.made
        assert same(window, new_window, 0.0 if alike else 1e-12)
        assert settings == new_settings
    else:
        assert loaded._core is None and (stand_in is None or stand_in.made == [])


@pytest.mark.parametrize('path', BY_5_0_0, ids=lambda path: path.stem)
def test_a_stream_kudio_5_0_0_pickled_goes_on_as_a_new_one_fed_the_same(path, fast):
    """5.0.1 loads these and stops with an AttributeError the first time it
    has audio to give back; here they go on."""
    goes_on(path, fast)


@pytest.mark.parametrize('path', BY_5_0_1, ids=lambda path: path.stem)
def test_a_stream_kudio_5_0_1_pickled_goes_on_as_a_new_one_fed_the_same(path, fast):
    """And as 5.0.1 itself went on."""
    goes_on(path, fast)
