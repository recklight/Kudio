# -*- coding: utf-8 -*-
"""The hand-over to kudio-fast.

Two halves. A stand-in module, written here in Python on kudio's own code,
takes kudio-fast's place, so the hand-over is tested on every install: which
calls go to it, with which settings, which stay in Python, and what use_fast()
and KUDIO_FAST make of that. Then, where kudio-fast itself is installed, kudio
with it against kudio without it. ``KUDIO_REQUIRE_FAST=1`` stops the run
wherever kudio cannot use kudio-fast, for any of the reasons fast_info()
gives, or the one installed is too old to have every loop, instead of letting
that half skip.
"""
import copy
import importlib
import importlib.metadata
import logging
import pickle
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import get_window

import kudio
from kudio import _fast, _threads
from kudio.core import _yin
from kudio.core.verification import _pav_blocks
from kudio.core.wer import _cost_python
from kudio.enhance import spectral, traditional
from kudio.enhance.spectral import METHODS, NOISE_ESTIMATORS
from kudio.exceptions import FeatureError

# the module, whatever kudio's flat API binds to the name
_siib = importlib.import_module('kudio.core.siib')


def clip(n=12000, sr=16000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    on = (np.sin(2 * np.pi * 1.3 * t) > 0).astype(float)
    voiced = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate([180, 360, 540, 2200], 1))
    return (0.3 * on * voiced + 0.05 * rng.standard_normal(n)).astype(np.float32)


def in_python(fn, *args, **kwargs):
    """*fn* on kudio's own Python, under use_fast('off') whatever was given
    before: the stand-in calls it too, from inside a test under require."""
    saved, _fast._given = _fast._given, 'off'
    try:
        return fn(*args, **kwargs)
    finally:
        _fast._given = saved


class StandIn(types.ModuleType):
    """kudio-fast's functions, each one kudio's own Python, writing down what
    it was handed."""
    API = _fast.API

    def __init__(self):
        super().__init__('kudio_fast')
        self.calls = []

    def track_noise(self, power, method, settings):
        self.calls.append(('track_noise', method, list(settings)))
        tracker = spectral._TRACKERS[method](*settings)
        return np.stack([tracker.update(frame) for frame in power])

    def decision_directed(self, power, noise, rule, alpha, *, q=0.0, g_min=0.0):
        self.calls.append(('decision_directed', rule, alpha, q, g_min))
        gain_fn = spectral._gain_omlsa_factory(q, g_min) if rule == 'omlsa' else \
            spectral.make_gain_rule(rule)
        return in_python(spectral._decision_directed, power, noise, alpha, gain_fn)

    def subtraction_gains(self, power, noise, over_subtraction, spectral_floor):
        self.calls.append(('subtraction_gains', over_subtraction, spectral_floor))
        return in_python(spectral._subtraction_gains, power, noise, over_subtraction,
                         spectral_floor)

    def multiband_gains(self, power, noise, edges, spectral_floor):
        self.calls.append(('multiband_gains', list(edges), spectral_floor))
        return in_python(spectral._multiband_gains, power, noise, len(edges) - 1,
                         spectral_floor)

    def trad_frames(self, y, window):
        self.calls.append(('trad_frames', len(y)))
        return traditional._frames(y, window)

    def edit_cost(self, a, b, weight):
        self.calls.append(('edit_cost', a, b, weight))
        return _cost_python(a, b, weight)

    def pool_blocks(self, hits, sizes):
        self.calls.append(('pool_blocks', hits, sizes))
        place = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        return _pav_blocks(np.repeat(np.arange(len(sizes)), sizes), place < np.repeat(hits, sizes))

    def search_pitch(self, value, same, other, never, voiced, unvoiced, back, jump):
        self.calls.append(('search_pitch', same.shape, never, voiced.shape, back.dtype))
        search = _yin._Search(len(same), same.shape[1] // 2, len(voiced) + 1)
        assert np.array_equal(search.same, same) and np.array_equal(search.other, other)
        search.value[:], search.t = value, 1
        search.push(voiced, unvoiced)
        value[:], back[:], jump[:] = search.value, search.back[1:], search.jump[1:]

    def ksg_counts(self, u, v, k, threads):
        self.calls.append(('ksg_counts', u.shape, k, threads))
        nu, nv = zip(*(_siib._counts(a, b, k) for a, b in zip(u, v)))
        return np.array(nu), np.array(nv), np.zeros(len(u), dtype=bool)

    def StreamCore(self, window, hop, steady, tracker, settings, rule, alpha, floor, *,
                   q=0.0, g_min=0.0):
        self.calls.append(('StreamCore', len(window), hop, len(steady), tracker, list(settings),
                           rule, alpha, floor, q, g_min))
        return _HopCounter(len(window), hop)


class _HopCounter:
    """A stream core that hands back, for each frame, a hop holding the
    frame's number, to check what StreamEnhancer does with what comes back
    and how often it calls."""

    def __init__(self, n_fft, hop):
        self.n_fft, self.hop, self.reached = n_fft, hop, 0
        self.frames = self.consumed = 0

    def consume(self, samples):
        self.consumed += 1
        frames = 0 if len(samples) < self.n_fft else (len(samples) - self.n_fft) // self.hop + 1
        if frames:
            self.reached = self.n_fft - self.hop
        numbers = np.arange(self.frames, self.frames + frames, dtype=np.float32)
        self.frames += frames
        return np.repeat(numbers, self.hop)

    def drain(self):
        tail, self.reached = np.ones(self.reached, dtype=np.float32), 0
        return tail


@pytest.fixture(autouse=True)
def mode_of_its_own(monkeypatch):
    """Each test starts with nothing given to use_fast() and no KUDIO_FAST,
    whatever the run was started with, and what it gives there ends with it."""
    monkeypatch.delenv('KUDIO_FAST', raising=False)
    monkeypatch.setattr(_fast, '_given', None)
    monkeypatch.setattr(_fast, '_missing', _fast._missing)


@pytest.fixture
def stand_in(monkeypatch):
    module = StandIn()
    monkeypatch.delenv('KUDIO_FAST', raising=False)
    monkeypatch.setattr(_fast, '_module', module)
    return module


def test_without_kudio_fast_everything_stays_in_python(monkeypatch, caplog):
    monkeypatch.setattr(_fast, '_module', _fast._UNSET)
    monkeypatch.setitem(sys.modules, 'kudio_fast', None)       # import kudio_fast fails
    monkeypatch.delenv('KUDIO_FAST', raising=False)
    with caplog.at_level(logging.WARNING, logger='kudio._fast'):
        assert _fast.kernels() is None
    assert not [r for r in caplog.records if r.name == 'kudio._fast']  # nothing to say


def test_kudio_fast_0_keeps_python_on_every_call(stand_in, monkeypatch):
    """spectral_enhance and trad_enhance read KUDIO_FAST on every call; a
    StreamEnhancer when it is made and on reset(), so one already made keeps
    the loops it took."""
    made_with = kudio.StreamEnhancer(16000)
    assert _fast.kernels() is stand_in
    monkeypatch.setenv('KUDIO_FAST', '0')
    assert _fast.kernels() is None
    kudio.spectral_enhance(clip(), 16000)
    kudio.StreamEnhancer(16000).process(clip())
    kudio.trad_enhance(clip(), 16000)
    made_without = kudio.StreamEnhancer(16000)
    assert [call[0] for call in stand_in.calls] == ['StreamCore']
    made_with.process(clip())
    assert made_with._core.consumed == 1
    made_with.reset()
    assert made_with._core is None
    monkeypatch.setenv('KUDIO_FAST', 'auto')
    assert _fast.kernels() is stand_in
    made_without.process(clip())
    assert made_without._core is None
    made_without.reset()
    assert made_without._core is not None
    assert [call[0] for call in stand_in.calls] == ['StreamCore', 'StreamCore']


def test_a_kudio_fast_of_another_interface_is_not_used(monkeypatch, caplog):
    other = types.ModuleType('kudio_fast')
    other.API, other.__version__ = _fast.API + 1, '9.0'
    monkeypatch.setattr(_fast, '_module', _fast._UNSET)
    monkeypatch.setitem(sys.modules, 'kudio_fast', other)
    monkeypatch.delenv('KUDIO_FAST', raising=False)
    with caplog.at_level(logging.WARNING, logger='kudio._fast'):
        assert _fast.kernels() is None
    assert 'kudio-fast 9.0' in caplog.text and 'run in Python' in caplog.text


def _installed(tmp_path, monkeypatch, body):
    """A kudio_fast in tmp_path whose __init__ runs *body*, found before any
    other, and kudio's answer cleared so that it looks again."""
    package = tmp_path / 'kudio_fast'
    package.mkdir()
    (package / '__init__.py').write_text(f'{body}\nAPI = {_fast.API}\n', encoding='utf-8')
    for name in [name for name in sys.modules if name.split('.')[0] == 'kudio_fast']:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    monkeypatch.setattr(_fast, '_module', _fast._UNSET)
    monkeypatch.delenv('KUDIO_FAST', raising=False)


def _no_dist_info(monkeypatch):
    """No dist-info of kudio-fast anywhere, as for its folder put on the path
    by hand. Without this, the one of a kudio-fast installed where the tests
    run would answer for the kudio_fast in tmp_path."""
    def none(name):
        raise importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(importlib.metadata, 'distribution', none)


@pytest.mark.parametrize('body,error', [
    ('from kudio_fast import _kernels', 'ImportError'),           # the compiled module missing
    ('import kudio_fast._kernels', 'ModuleNotFoundError'),        # and no wheel's dist-info
    ('import a_package_kudio_fast_needs', 'ModuleNotFoundError'),
    ('raise RuntimeError("the loader said no")', 'RuntimeError'),
])
def test_a_kudio_fast_that_does_not_import_is_said_once(tmp_path, monkeypatch, caplog,
                                                       body, error):
    """Installed and not importing is not the same as not installed: one
    warning with what went wrong, then Python for every call after it."""
    _installed(tmp_path, monkeypatch, body)
    _no_dist_info(monkeypatch)
    y = clip()
    with caplog.at_level(logging.WARNING, logger='kudio._fast'):
        assert _fast.kernels() is None
        got = [kudio.spectral_enhance(y, 16000), kudio.trad_enhance(y, 16000)]
        enhancer = kudio.StreamEnhancer(16000)
        got.append(enhancer.process(y))
    assert enhancer._core is None
    said = [r.getMessage() for r in caplog.records if r.name == 'kudio._fast']
    assert len(said) == 1
    assert said[0].startswith(f'kudio-fast is installed and does not import ({error}: ')
    assert said[0].endswith('its loops run in Python')
    want = [in_python(kudio.spectral_enhance, y, 16000), in_python(kudio.trad_enhance, y, 16000),
            in_python(lambda: kudio.StreamEnhancer(16000).process(y))]
    for a, b in zip(got, want):
        assert np.array_equal(a, b)


def test_running_out_of_memory_while_importing_kudio_fast_is_not_a_broken_install(
        tmp_path, monkeypatch, caplog):
    """The MemoryError goes up, as it does from anywhere else in kudio, with
    nothing said and nothing kept: the next call imports again rather than
    settling on Python for good."""
    _installed(tmp_path, monkeypatch, 'raise MemoryError')
    with caplog.at_level(logging.WARNING, logger='kudio._fast'):
        for _ in range(2):
            with pytest.raises(MemoryError):
                kudio.spectral_enhance(clip(), 16000)
    assert _fast._module is _fast._UNSET
    assert not [r for r in caplog.records if r.name == 'kudio._fast']


def test_an_error_out_of_kudio_fast_itself_is_not_caught(stand_in, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError('out of the loop')
    monkeypatch.setattr(stand_in, 'track_noise', broken)
    with pytest.raises(RuntimeError, match='out of the loop'):
        kudio.spectral_enhance(clip(), 16000)


@pytest.mark.parametrize('method', sorted(METHODS))
@pytest.mark.parametrize('noise', sorted(NOISE_ESTIMATORS))
def test_the_offline_path_hands_over_and_gets_the_same(stand_in, method, noise):
    y = clip()
    want = in_python(kudio.spectral_enhance, y, 16000, method, noise=noise)
    got = kudio.spectral_enhance(y, 16000, method, noise=noise)
    assert np.array_equal(got, want)
    gains = {'specsub': ['subtraction_gains'], 'multiband': ['multiband_gains'],
             'spectral_gate': []}.get(method, ['decision_directed'])
    tracked = [] if noise == 'quantile' else ['track_noise']
    assert [call[0] for call in stand_in.calls] == tracked + gains


def test_the_settings_handed_over_are_kudios(stand_in):
    y = clip()
    kudio.spectral_enhance(y, 16000, 'omlsa', q=0.4, alpha=0.9, gain_floor_db=-30,
                           noise='mcra', noise_kwargs={'window': 7, 'delta': 3})
    kudio.spectral_enhance(y, 16000, 'multiband', bands=4, spectral_floor=0.01,
                           noise='minimum', noise_kwargs={'window': 9})
    kudio.spectral_enhance(y, 16000, 'specsub', over_subtraction=3, noise='initial')
    assert stand_in.calls == [
        ('track_noise', 'mcra', [0.8, 0.95, 0.2, 3, 7]),
        ('decision_directed', 'omlsa', 0.9, 0.4, 10.0 ** (-30 / 20.0)),
        ('track_noise', 'minimum', [9, 1.5, 0.85]),
        ('multiband_gains', [0, 64, 128, 192, 257], 0.01),
        ('track_noise', 'initial', [6]),
        ('subtraction_gains', 3, 0.002),
    ]


@pytest.mark.parametrize('alpha,gain_fn,said', [
    (1.5, spectral._gain_wiener, 'DecisionDirected(): alpha=1.5 is outside'),
    (0.98, 'wiener', 'DecisionDirected(): gain_fn is a function'),
])
def test_the_decision_directed_checks_come_before_the_hand_over(stand_in, alpha, gain_fn,
                                                               said):
    """spectral_enhance holds its settings to their ranges first, so this is
    the loop called on its own: DecisionDirected refuses, and nothing goes
    over."""
    power, noise = np.full((5, 257), 4.0), np.ones((5, 257))
    with pytest.raises(FeatureError) as handed:
        spectral._decision_directed(power, noise, alpha, gain_fn)
    with pytest.raises(FeatureError) as kept:
        in_python(spectral._decision_directed, power, noise, alpha, gain_fn)
    assert str(handed.value) == str(kept.value)
    assert str(kept.value).startswith(said)
    assert stand_in.calls == []


@pytest.mark.parametrize('call,said', [
    (lambda: kudio.spectral_enhance(clip(4000).astype(np.float64) * 1e25, 16000),
     'the power of a frame'),
    (lambda: kudio.spectral_enhance(clip(), 16000, noise_kwargs='mcra'),
     'noise_kwargs is a dict of settings'),
    (lambda: kudio.StreamEnhancer(16000, noise_kwargs='mcra'),
     'noise_kwargs is a dict of settings'),
])
def test_the_settings_and_the_power_are_checked_before_the_hand_over(stand_in, call, said):
    """Samples float32 holds whose power it does not, and noise settings that
    are not a dict, are refused the same either way, with nothing handed
    over."""
    with pytest.raises(FeatureError) as handed:
        call()
    with pytest.raises(FeatureError) as kept:
        in_python(call)
    assert str(handed.value) == str(kept.value)
    assert said in str(kept.value)
    assert stand_in.calls == []


def test_samples_past_float32_are_refused_before_the_hand_over(stand_in):
    """Samples float32 cannot hold are refused ahead of the loops, in the same
    words either way, and a refused block leaves the stream as it was."""
    loud = clip(4000).astype(np.float64) * 1e40
    for call in (lambda y: kudio.spectral_enhance(y, 16000),
                 lambda y: kudio.trad_enhance(y, 16000),
                 lambda y: kudio.StreamEnhancer(16000).process(y)):
        with pytest.raises(FeatureError) as handed:
            call(loud)
        with pytest.raises(FeatureError) as kept:
            in_python(call, loud)
        assert str(handed.value) == str(kept.value)
        assert 'go as high as' in str(kept.value)
    assert [call[0] for call in stand_in.calls] == ['StreamCore']
    enhancer = kudio.StreamEnhancer(16000)
    with pytest.raises(FeatureError):
        enhancer.process(loud)
    assert enhancer._core.consumed == 0
    y = clip(5000)
    out = [enhancer.process(y)]
    assert enhancer._core.consumed == 1
    out.append(enhancer.flush())
    assert sum(len(part) for part in out) == len(y)


@pytest.mark.parametrize('settings,kernel', [
    (dict(method='logmmse', alpha=np.float64(0.98)), 'decision_directed'),
    (dict(method='omlsa', q=np.float32(0.3)), 'decision_directed'),
    (dict(method='specsub', over_subtraction=np.float32(2.0)), 'subtraction_gains'),
    (dict(method='multiband', spectral_floor=np.float64(0.002)), 'multiband_gains'),
    (dict(noise_kwargs={'ass': np.float32(0.8)}), 'track_noise'),
    (dict(noise_kwargs={'n_frames': np.int64(6)}, noise='initial'), None),
])
def test_a_numpy_scalar_among_the_settings_stays_in_python(stand_in, settings, kernel):
    """numpy works some steps in float32 or float64 by the type of a setting;
    kudio-fast does not follow that, so such a call is not handed over. alpha
    too, although DecisionDirected keeps it as a float: one rule for every
    setting."""
    y = clip()
    want = in_python(kudio.spectral_enhance, y, 16000, **settings)
    assert np.array_equal(kudio.spectral_enhance(y, 16000, **settings), want)
    handed = [call[0] for call in stand_in.calls]
    if kernel is None:
        assert handed.count('track_noise') == 1      # int() made n_frames plain again
    else:
        assert kernel not in handed


@pytest.mark.parametrize('method', ['wiener', 'mmse_stsa', 'logmmse', 'omlsa'])
@pytest.mark.parametrize('noise', ['mcra', 'initial', 'minimum'])
def test_the_stream_hands_its_frames_over(stand_in, method, noise):
    enhancer = kudio.StreamEnhancer(16000, method, noise=noise, n_fft=400, hop_length=160,
                                    gain_floor_db=-20)
    call = stand_in.calls[-1]
    assert call[:4] == ('StreamCore', 400, 160, 160)
    assert call[4] == noise and call[6:9] == (method, enhancer.settings['alpha'], 0.1)
    assert call[9:] == ((enhancer.settings['q'], 0.1) if method == 'omlsa' else (0.0, 0.0))
    for block in (1, 7, 160, 399, 401, 5000):
        enhancer.reset()
        y = clip(12345)
        out = [enhancer.process(y[i:i + block]) for i in range(0, len(y), block)]
        out.append(enhancer.flush())
        assert sum(len(part) for part in out) == len(y)
        assert enhancer.frames_seen == (len(y) + 159) // 160


def test_the_stream_keeps_to_python_for_numpy_scalar_settings(stand_in):
    kudio.StreamEnhancer(16000, alpha=np.float32(0.9))
    kudio.StreamEnhancer(16000, noise='minimum', noise_kwargs={'bias': np.float64(2.0)})
    assert stand_in.calls == []


def test_trad_enhance_hands_over_the_padded_clip(stand_in):
    for n in (512, 700, 16000):
        y = clip(n)
        assert np.array_equal(kudio.trad_enhance(y, 16000), in_python(kudio.trad_enhance, y, 16000))
    assert stand_in.calls == [('trad_frames', 512), ('trad_frames', 768), ('trad_frames', 16128)]


def copied(thing, how):
    """*how* is 'deepcopy', 'pickle', or 'pickle' and a protocol."""
    if how == 'deepcopy':
        return copy.deepcopy(thing)
    protocol = int(how.split()[1]) if ' ' in how else None
    return pickle.loads(pickle.dumps(thing, protocol))


@pytest.mark.parametrize('how', ['deepcopy', 'pickle'])
def test_a_stream_copied_part_way_takes_its_core_along(stand_in, how):
    """A copy of a stream that hands its frames over has a core of its own,
    as far on as the original's, and goes on as the original does."""
    y = clip(9000)
    enhancer = kudio.StreamEnhancer(16000, noise='minimum')
    enhancer.process(y[:4321])
    twin = copied(enhancer, how)
    assert twin._core is not enhancer._core and vars(twin._core) == vars(enhancer._core)
    assert twin._core.frames > 0 and len(twin._input) == len(enhancer._input) > 0
    ahead = [twin.process(y[4321:]), twin.flush()]
    behind = [enhancer.process(y[4321:]), enhancer.flush()]
    assert all(np.array_equal(a, b) for a, b in zip(ahead, behind))


@pytest.mark.parametrize('how', ['deepcopy', 'pickle'])
def test_a_copied_stream_keeps_the_loops_of_the_one_it_came_from(stand_in, monkeypatch, how):
    """A copy, or a pickle read back, is not made, so KUDIO_FAST is not read
    for it: it goes on as the stream it came from did, until its own
    reset()."""
    y = clip(9000)
    handed = kudio.StreamEnhancer(16000)
    monkeypatch.setenv('KUDIO_FAST', '0')
    kept = kudio.StreamEnhancer(16000)
    for stream in (handed, kept):
        stream.process(y[:4321])
    twin = copied(handed, how)
    frames = twin._core.frames
    twin.process(y[4321:])
    assert twin._core.frames > frames
    twin.reset()
    assert twin._core is None
    monkeypatch.delenv('KUDIO_FAST')
    twin = copied(kept, how)
    twin.process(y[4321:])
    assert twin._core is None and [call[0] for call in stand_in.calls] == ['StreamCore']
    twin.reset()
    assert twin._core is not None


def test_a_stream_handed_over_stops_code_that_ignores_its_core(stand_in, monkeypatch):
    """kudio 5.0.1 has no hand-over and never looks at _core: loading a pickle
    of a stream that handed its frames over, it would go on in Python from
    sums that never moved, and give the wrong audio without a word. Those
    sums are gone once the core takes over, so it stops with a TypeError
    instead, at its next frame or at flush(); reset() starts it again. Taking
    the core away here does what 5.0.1 does."""
    enhancer = kudio.StreamEnhancer(16000)
    enhancer.process(clip(4321))
    for go_on in (lambda s: s.process(clip(4000)), lambda s: s.flush()):
        loaded = copied(enhancer, 'pickle')
        loaded._core = None
        with pytest.raises(TypeError):
            go_on(loaded)
    y = clip(4000)

    def whole(stream):
        return np.concatenate([stream.process(y), stream.flush()])
    monkeypatch.setenv('KUDIO_FAST', '0')
    loaded.reset()
    assert loaded._core is None
    assert np.array_equal(whole(loaded), whole(kudio.StreamEnhancer(16000)))


@pytest.mark.parametrize('how', ['deepcopy'] + [f'pickle {protocol}'
                                                for protocol in range(pickle.HIGHEST_PROTOCOL + 1)])
@pytest.mark.parametrize('method,noise', [('wiener', 'mcra'), ('mmse_stsa', 'minimum'),
                                          ('logmmse', 'initial')])
def test_a_stream_made_to_look_pickled_by_kudio_5_0_1_goes_on_in_python(stand_in, monkeypatch,
                                                                        how, method, noise):
    """kudio 5.0.1 has no _core, so a stream it pickled has none of its own;
    loading it gives it None and does not reset it. Here it goes on in Python
    from the sums it brought, kudio-fast installed or not, as the same stream
    not pickled does, and takes kudio-fast up at its own reset(). Taking _core
    out of a stream that runs in Python leaves what 5.0.1 pickles;
    tests/test_stream_pickles.py reads ones 5.0.0 and 5.0.1 wrote."""
    y = clip(9000)
    monkeypatch.setenv('KUDIO_FAST', '0')
    old, kept = (kudio.StreamEnhancer(16000, method, noise=noise) for _ in range(2))
    for stream in (old, kept):
        stream.process(y[:4321])
    del old.__dict__['_core']
    monkeypatch.delenv('KUDIO_FAST')
    loaded = copied(old, how)
    assert loaded._core is None
    for go_on in (lambda s: s.process(y[4321:4400]), lambda s: s.process(y[4400:]),
                  lambda s: s.flush()):
        assert np.array_equal(go_on(loaded), go_on(kept))
    assert stand_in.calls == []
    loaded.reset()
    assert loaded._core is not None


@pytest.mark.parametrize('broken,error', [('kernels', MemoryError), ('StreamCore', ValueError)])
def test_a_reset_that_cannot_hand_over_leaves_a_stream_reset_for_python(stand_in, monkeypatch,
                                                                        broken, error):
    """reset() lets the old core go before it asks for a new one. When asking
    raises, a MemoryError while kudio-fast imports or a core refusing the
    settings, the stream is reset all the same and goes on in Python, not
    half reset with the core it had."""
    def fail(*args, **kwargs):
        raise error(broken)

    y = clip(9000)
    fresh = in_python(kudio.StreamEnhancer, 16000)
    enhancer = kudio.StreamEnhancer(16000)
    enhancer.process(y[:4321])
    monkeypatch.setattr(_fast if broken == 'kernels' else stand_in, broken, fail)
    with pytest.raises(error):
        enhancer.reset()
    assert enhancer._core is None and enhancer.frames_seen == 0
    assert np.array_equal(np.concatenate([enhancer.process(y), enhancer.flush()]),
                          np.concatenate([fresh.process(y), fresh.flush()]))


# --------------------------------------------------------- the error rates

ERROR_RATES = [kudio.wer, kudio.cer, kudio.word_errors, kudio.char_errors]
SAID = ["the cat sat on the mat and looked at me", "今天天氣很好，我們去公園走走，晚點再回來", "", "yes"]
HEARD = ["a cat sit on that mat and look to me", "今天天汽不好，我門去公圓走一走，早點回來", "uh", "yes"]


@pytest.mark.parametrize('fn', ERROR_RATES)
def test_the_error_rates_hand_over_their_tables_and_count_the_same(stand_in, fn):
    want = in_python(fn, SAID, HEARD)
    assert fn(SAID, HEARD) == want
    assert stand_in.calls and {call[0] for call in stand_in.calls} == {'edit_cost'}
    for _, a, b, weight in stand_in.calls:
        assert {type(t) for t in a + b} == {int} and weight == min(len(a), len(b)) + 1
    stand_in.calls.clear()
    assert fn(SAID[0], SAID[0]) == in_python(fn, SAID[0], SAID[0])
    kudio.use_fast('off')
    assert fn(SAID, HEARD) == want
    assert stand_in.calls == []
    kudio.use_fast('require')
    assert fn(SAID, HEARD) == want
    assert {call[0] for call in stand_in.calls} == {'edit_cost'}
    stand_in.calls.clear()
    # one token left to align: Python's under every mode
    assert fn('今天', '明天') == in_python(fn, '今天', '明天')
    assert stand_in.calls == []


def test_equal_tokens_are_handed_over_as_the_same_int(stand_in):
    """Neither the start nor the end is a hit, so the whole pair goes, the
    shorter side first."""
    kudio.word_errors("b a b a x", "c a c b a y")
    (_, a, b, weight), = stand_in.calls
    names = {}
    for token, number in zip("babax" + "cacbay", a + b):
        assert names.setdefault(token, number) == number
    assert len(set(names.values())) == len(names) == 5 and weight == 6


@pytest.mark.parametrize('ref,hyp,handed', [
    ('a b c', 'a x c', 0), ('a b c', 'a x y z c', 0), ('a b c d', 'a x d', 0),
    ('a b c d', 'a x y d', 1), ('a b', 'x y z', 1)])
def test_a_single_token_left_on_one_side_stays_in_python(stand_in, ref, hyp, handed):
    """What is left once the start and the end the two share are set aside."""
    assert kudio.word_errors(ref, hyp) == in_python(kudio.word_errors, ref, hyp)
    assert len(stand_in.calls) == handed


@pytest.mark.parametrize('fn', ERROR_RATES)
def test_beside_a_kudio_fast_without_the_edit_distance(stand_in, monkeypatch, caplog, fn):
    """Beside one too old to have edit_cost, auto counts in Python and says
    nothing; require stops these four, with a table to fill or without, and
    what that one does have still goes to it."""
    monkeypatch.delattr(StandIn, 'edit_cost')
    monkeypatch.setattr(stand_in, '__version__', '0.1.0', raising=False)
    with caplog.at_level(logging.DEBUG, logger='kudio._fast'):
        assert fn(SAID, HEARD) == in_python(fn, SAID, HEARD)
    assert caplog.records == []
    assert kudio.use_fast('require') is None
    for texts in ((SAID, HEARD), ('yes', 'yes'), ([], [])):
        with pytest.raises(kudio.DependencyError) as caught:
            fn(*texts)
        assert str(caught.value) == (
            "'kudio-fast' >=0.3,<0.4 is required for this feature, and 0.1.0 is installed. "
            'Install it with: pip install "kudio-fast>=0.3,<0.4"')
    with pytest.raises(ValueError, match="hypothesis"):         # kudio's own checks come first
        fn('yes', None)
    kudio.spectral_enhance(clip(), 16000)
    assert 'decision_directed' in [call[0] for call in stand_in.calls]


# ---------------------------------------------------------------- min_cllr

def trials(n=600, seed=4):
    """Scores to one decimal, so that some are shared, with both infinities."""
    rng = np.random.default_rng(seed)
    labels = rng.random(n) < 0.3
    scores = np.round(rng.normal(size=n) + labels, 1)
    scores[:4] = np.inf, -np.inf, np.inf, -np.inf
    return scores, labels


def test_min_cllr_hands_over_its_pooling_and_gives_the_same(stand_in):
    scores, labels = trials()
    want = in_python(kudio.min_cllr, scores, labels)
    for mode in ('auto', 'require'):
        kudio.use_fast(mode)
        assert kudio.min_cllr(scores, labels) == want
        (name, hits, sizes), = stand_in.calls
        assert name == 'pool_blocks' and type(hits) is type(sizes) is np.ndarray
        assert hits.tolist() == [labels[scores == s].sum() for s in np.unique(scores)]
        assert sizes.tolist() == [(scores == s).sum() for s in np.unique(scores)]
        stand_in.calls.clear()
    kudio.use_fast('off')
    assert kudio.min_cllr(scores, labels) == want
    assert stand_in.calls == []


def test_min_cllr_beside_a_kudio_fast_without_the_pooling(stand_in, monkeypatch, caplog):
    """As the error rates do beside an old one: Python and not a word under auto, and
    under require an error. kudio's own checks come first, so a list that cannot
    be scored is nan or refused as ever."""
    monkeypatch.delattr(StandIn, 'pool_blocks')
    monkeypatch.setattr(stand_in, '__version__', '0.1.0', raising=False)
    scores, labels = trials()
    with caplog.at_level(logging.DEBUG, logger='kudio._fast'):
        assert kudio.min_cllr(scores, labels) == in_python(kudio.min_cllr, scores, labels)
    assert caplog.records == []
    kudio.use_fast('require')
    with pytest.raises(kudio.DependencyError, match=r">=0\.3,<0\.4 .* 0\.1\.0 is installed"):
        kudio.min_cllr(scores, labels)
    with pytest.warns(UserWarning, match="scored nan"):
        assert np.isnan(kudio.min_cllr(scores, np.ones_like(labels)))
    with pytest.raises(ValueError, match="are NaN"):
        kudio.min_cllr(np.full_like(scores, np.nan), labels)


# ---------------------------------------------------------------------- f0

def pitch(y, sr=16000, **kwargs):
    track = kudio.f0(y, sr, **kwargs)
    return track.f0, track.voiced, track.voiced_prob


def same_pitch(got, want):
    return all(np.array_equal(a, b, equal_nan=a.dtype.kind == 'f') for a, b in zip(got, want))


def test_f0_hands_over_its_search_and_gives_the_same(stand_in, monkeypatch):
    """All but the first frame of the 76 goes, a block at a time, and a clip of
    many blocks looks for kudio-fast once."""
    looked, kernel = [], _fast.kernel
    monkeypatch.setattr(_fast, 'kernel', lambda name: looked.append(name) or kernel(name))
    want = in_python(pitch, clip())
    for mode in ('auto', 'require'):
        kudio.use_fast(mode)
        looked.clear()
        stand_in.calls.clear()
        assert same_pitch(pitch(clip()), want)
        assert looked == ['search_pitch']
        assert stand_in.calls == [('search_pitch', (315, 41), np.log(_yin._TINY), (frames, 315),
                                   np.uint8) for frames in (31, 32, 12)]
    stand_in.calls.clear()
    kudio.use_fast('off')
    assert same_pitch(pitch(clip()), want)
    assert stand_in.calls == []


def test_f0_beside_a_kudio_fast_without_the_search(stand_in, monkeypatch, caplog):
    """As min_cllr does beside an old one, a clip with no frames aside, which
    has nothing to search."""
    monkeypatch.delattr(StandIn, 'search_pitch')
    monkeypatch.setattr(stand_in, '__version__', '0.1.0', raising=False)
    with caplog.at_level(logging.DEBUG, logger='kudio._fast'):
        assert same_pitch(pitch(clip()), in_python(pitch, clip()))
    assert caplog.records == []
    kudio.use_fast('require')
    with pytest.raises(kudio.DependencyError, match=r">=0\.3,<0\.4 .* 0\.1\.0 is installed"):
        pitch(clip())
    with pytest.raises(FeatureError, match="fmin"):
        pitch(clip(), fmin=0)
    assert len(pitch(np.zeros(0))[0]) == 0


# --------------------------------------------------------------------- siib

def pair(n=96000):
    """*n* samples siib scores and the same under as loud a noise: from 87401 on
    every frame of clip() is kept, 6 s are 463 stacks with 4 neighbours, and no
    more than 16 of the 420 channels reach _I_MAX, where a count gone wrong
    would not show."""
    ref = clip(n)
    return ref, ref + clip(n, seed=1)


def test_siib_hands_over_its_counts_and_gives_the_same(stand_in, monkeypatch):
    """All 420 channels in one call, with the threads _threads gives; siib_gauss
    has nothing to hand over."""
    ref, deg = pair()
    want = in_python(kudio.siib, ref, deg, 16000)
    gauss = in_python(kudio.siib_gauss, ref, deg, 16000)
    monkeypatch.setattr(_threads, '_threads', lambda samples=0: 7)
    for mode in ('auto', 'require'):
        kudio.use_fast(mode)
        assert kudio.siib(ref, deg, 16000) == want
        assert stand_in.calls == [('ksg_counts', (420, 463), 4, 7)]
        stand_in.calls.clear()
        assert kudio.siib_gauss(ref, deg, 16000) == gauss
        assert stand_in.calls == []
    kudio.use_fast('off')
    assert kudio.siib(ref, deg, 16000) == want
    assert stand_in.calls == []


def tied_in(counts, channels, handed):
    """*counts* that report a tie in *channels*, with counts there that would not
    score, and keep what they were handed."""
    def tied(u, v, k, threads):
        nu, nv, tie = counts(u, v, k, threads)
        nu[channels] = nv[channels] = -5
        tie[channels] = True
        handed.append(u)
        return nu, nv, tie
    return tied


def test_a_channel_kudio_fast_finds_a_tie_in_is_counted_in_python(stand_in, monkeypatch):
    """_ksg counts those three again, and the score is Python's, under require too."""
    ref, deg = pair()
    want = in_python(kudio.siib, ref, deg, 16000)
    handed, by_python, ksg = [], [], _siib._ksg
    monkeypatch.setattr(stand_in, 'ksg_counts', tied_in(stand_in.ksg_counts, [0, 7, 419], handed))
    monkeypatch.setattr(_siib, '_ksg', lambda u, v, k: by_python.append(u) or ksg(u, v, k))
    for mode in ('auto', 'require'):
        kudio.use_fast(mode)
        assert kudio.siib(ref, deg, 16000) == want
        (u,) = handed
        assert len(by_python) == 3
        assert all(np.array_equal(a, u[j]) for a, j in zip(by_python, [0, 7, 419]))
        handed.clear()
        by_python.clear()


def test_siib_beside_a_kudio_fast_without_the_counts(stand_in, monkeypatch, caplog):
    """As min_cllr does beside an old one. A pair too short to score is nan
    before kudio-fast is looked for, under require too."""
    monkeypatch.delattr(StandIn, 'ksg_counts')
    monkeypatch.setattr(stand_in, '__version__', '0.2.0', raising=False)
    ref, deg = pair()
    with caplog.at_level(logging.DEBUG, logger='kudio._fast'):
        assert kudio.siib(ref, deg, 16000) == in_python(kudio.siib, ref, deg, 16000)
    assert caplog.records == []
    kudio.use_fast('require')
    with pytest.raises(kudio.DependencyError, match=r">=0\.3,<0\.4 .* 0\.2\.0 is installed"):
        kudio.siib(ref, deg, 16000)
    assert kudio.score(ref, deg, 16000, ['siib_gauss']) == {
        'siib_gauss': in_python(kudio.siib_gauss, ref, deg, 16000)}      # it counts nothing
    with pytest.warns(UserWarning, match="scored nan"):
        assert np.isnan(kudio.siib(ref[:87400], deg[:87400], 16000))


def test_siib_without_kudio_fast_counts_every_channel_in_python(tmp_path, monkeypatch, caplog):
    """Most installs have none, and nothing is said of it."""
    ref, deg = pair()
    want = in_python(kudio.siib, ref, deg, 16000)
    by_python, ksg = [], _siib._ksg
    monkeypatch.setattr(_siib, '_ksg', lambda u, v, k: by_python.append(k) or ksg(u, v, k))
    _cannot('not installed', tmp_path, monkeypatch)
    with caplog.at_level(logging.DEBUG, logger='kudio._fast'):
        assert kudio.siib(ref, deg, 16000) == want
    assert kudio.fast_info()['reason'] == 'not installed'
    assert by_python == [4] * 420 and caplog.records == []


def test_siib_starts_no_more_threads_than_it_has_channels(stand_in, monkeypatch):
    """However many KUDIO_THREADS asks for: 2**64 would not go over to kudio-fast
    as a number of threads at all."""
    ref, deg = pair()
    monkeypatch.setenv('KUDIO_THREADS', str(2 ** 64))
    assert kudio.siib(ref, deg, 16000) == in_python(kudio.siib, ref, deg, 16000)
    assert stand_in.calls == [('ksg_counts', (420, 463), 4, 420)]


@pytest.mark.parametrize('word,error,said', [
    ('require', kudio.DependencyError, r">=0\.3,<0\.4 .* 0\.2\.0 is installed"),
    ('1', ValueError, r"^KUDIO_FAST='1': takes auto")])
def test_score_looks_for_the_counts_before_it_works_out_a_metric(stand_in, monkeypatch, word,
                                                                error, said):
    """Beside a kudio-fast 0.2, as it reads KUDIO_THREADS: what would stop siib
    stops score before anything is scored, and a score without siib does not look."""
    monkeypatch.delattr(StandIn, 'ksg_counts')
    monkeypatch.setattr(stand_in, '__version__', '0.2.0', raising=False)
    monkeypatch.setenv('KUDIO_FAST', word)
    ref, deg = clip(16000), clip(16000, seed=1)
    with monkeypatch.context() as here:
        here.setattr('kudio.core.evaluator._score_pair', lambda *a, **k: pytest.fail("it scored"))
        for metrics in (['stoi', 'siib'], ['siib']):
            with pytest.raises(error, match=said):
                kudio.score(ref, deg, 16000, metrics)
    assert list(kudio.score(ref, deg, 16000, ['stoi', 'si_sdr'])) == ['stoi', 'si_sdr']


# --------------------------------------------------------------- the switch

def _cannot(reason, folder, monkeypatch):
    """kudio-fast there and not usable for *reason*, as fast_info() says it."""
    if reason == 'not installed':
        monkeypatch.setattr(_fast, '_module', _fast._UNSET)
        monkeypatch.setitem(sys.modules, 'kudio_fast', None)
    elif reason == 'no compiled module':
        _installed(folder, monkeypatch, 'import kudio_fast._kernels as _kernels')
        _wheel(folder, purelib=True)
    elif reason == 'does not import':
        _installed(folder, monkeypatch, 'raise RuntimeError("the loader said no")')
    else:
        other = types.ModuleType('kudio_fast')
        other.API, other.__version__ = _fast.API + 1, '9.0'
        monkeypatch.setattr(_fast, '_module', _fast._UNSET)
        monkeypatch.setitem(sys.modules, 'kudio_fast', other)
    monkeypatch.delenv('KUDIO_FAST', raising=False)


def _wheel(folder, purelib):
    """The dist-info pip leaves beside the kudio_fast in *folder*: from the
    pure-Python wheel, the build without compiled loops, or from a platform
    wheel."""
    info = folder / 'kudio_fast-0.2.0.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: kudio-fast\nVersion: 0.2.0\n',
                                   encoding='utf-8')
    tag = 'py3-none-any' if purelib else 'cp39-abi3-win_amd64'
    (info / 'WHEEL').write_text(f'Wheel-Version: 1.0\nRoot-Is-Purelib: {str(purelib).lower()}\n'
                                f'Tag: {tag}\n', encoding='utf-8')
    importlib.invalidate_caches()


@pytest.mark.parametrize('value,mode', [
    (None, 'auto'), ('', 'auto'), ('auto', 'auto'), (' Auto ', 'auto'),
    ('0', 'off'), ('off', 'off'), (' OFF', 'off'), ('require', 'require'), ('Require ', 'require'),
])
def test_kudio_fast_takes_the_three_modes_and_0(stand_in, monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv('KUDIO_FAST', raising=False)
    else:
        monkeypatch.setenv('KUDIO_FAST', value)
    assert kudio.fast_info()['mode'] == mode
    assert (_fast.kernels() is None) == (mode == 'off')


@pytest.mark.parametrize('value', ['1', 'on', 'true', 'of', 'requier', 'fast'])
def test_any_other_kudio_fast_is_an_error_naming_the_three(stand_in, monkeypatch, value):
    """1 too: it reads as on, and on could be auto or require. The call that
    reads it says so, rather than one of the two being picked for it."""
    monkeypatch.setenv('KUDIO_FAST', value)
    y = clip()
    for call in (kudio.fast_info, lambda: kudio.spectral_enhance(y, 16000),
                 lambda: kudio.StreamEnhancer(16000), lambda: kudio.trad_enhance(y, 16000),
                 lambda: kudio.wer('a', 'a')):
        with pytest.raises(ValueError, match=r"takes auto, off \(or 0\) or require") as caught:
            call()
        assert str(caught.value).startswith(f"KUDIO_FAST={value!r}: ")
        assert ("1 could mean auto or require, so write the one meant" in str(caught.value)) \
            == (value == '1')
    assert stand_in.calls == []


def test_use_fast_beats_kudio_fast_and_none_hands_back(stand_in, monkeypatch):
    monkeypatch.setenv('KUDIO_FAST', 'off')
    assert kudio.use_fast('auto') is None
    assert kudio.fast_info()['mode'] == 'auto' and _fast.kernels() is stand_in
    assert kudio.use_fast('require') == 'auto'
    assert kudio.fast_info()['mode'] == 'require'
    assert kudio.use_fast(None) == 'require'
    assert kudio.fast_info()['mode'] == 'off' and _fast.kernels() is None
    monkeypatch.setenv('KUDIO_FAST', 'of')
    kudio.use_fast('off')                   # given here, KUDIO_FAST is not read at all
    assert kudio.fast_info()['mode'] == 'off'


@pytest.mark.parametrize('mode', ['Auto', 'on', '', '0', 0, False, True])
def test_use_fast_takes_only_the_three_modes_and_none(mode):
    with pytest.raises(ValueError, match=r"^use_fast\(\): takes 'auto', 'off', 'require' or None"):
        kudio.use_fast(mode)
    assert kudio.fast_info()['mode'] == 'auto'


def test_off_hands_nothing_over_and_gives_pythons_own(stand_in):
    y = clip()
    want = [in_python(kudio.spectral_enhance, y, 16000), in_python(kudio.trad_enhance, y, 16000),
            in_python(lambda: kudio.StreamEnhancer(16000).process(y))]
    kudio.use_fast('off')
    got = [kudio.spectral_enhance(y, 16000), kudio.trad_enhance(y, 16000),
           kudio.StreamEnhancer(16000).process(y)]
    assert stand_in.calls == []
    for a, b in zip(got, want):
        assert np.array_equal(a, b)


def test_require_without_kudio_fast_stops_where_it_is_asked_for(tmp_path, monkeypatch):
    """use_fast('require') stops at once and changes nothing; KUDIO_FAST=require
    at the first call with a compiled loop. Calls with none, the quantile and
    the gate, run in Python as ever."""
    _cannot('not installed', tmp_path, monkeypatch)
    with pytest.raises(kudio.DependencyError, match='with: pip install "kudio-fast>=0.3,<0.4"$'):
        kudio.use_fast('require')
    assert kudio.fast_info()['mode'] == 'auto'
    monkeypatch.setenv('KUDIO_FAST', 'require')
    y = clip()
    power = np.ones((20, 257))
    for call in (lambda: kudio.spectral_enhance(y, 16000), lambda: kudio.trad_enhance(y, 16000),
                 lambda: kudio.StreamEnhancer(16000), lambda: kudio.estimate_noise_psd(power),
                 lambda: kudio.wer('a', 'a')):
        with pytest.raises(kudio.DependencyError, match="'kudio-fast' is required"):
            call()
    want = in_python(kudio.spectral_enhance, y, 16000, 'spectral_gate', noise='quantile')
    assert np.array_equal(kudio.spectral_enhance(y, 16000, 'spectral_gate', noise='quantile'), want)
    kudio.estimate_noise_psd(power, 'quantile')


@pytest.mark.parametrize('reason,said,version', [
    ('not installed', 'Install it with: pip install "kudio-fast>=0.3,<0.4"', None),
    ('no compiled module', 'the kudio-fast 0.2.0 installed is the build without compiled loops',
     '0.2.0'),
    ('does not import', 'importing it failed: RuntimeError: the loader said no', None),
    ('other interface', "'kudio-fast' >=0.3,<0.4 is required for this feature, and 9.0 is "
                        'installed. Install it with: pip install "kudio-fast>=0.3,<0.4"', '9.0'),
])
def test_require_stops_for_each_reason_kudio_fast_cannot_be_used(tmp_path, monkeypatch, reason,
                                                                 said, version):
    _cannot(reason, tmp_path, monkeypatch)
    with pytest.raises(kudio.DependencyError, match=re.escape(said)):
        kudio.use_fast('require')
    info = kudio.fast_info()
    assert info == {'mode': 'auto', 'available': False, 'reason': reason,
                    'version': info['version'] if reason == 'does not import' else version}
    monkeypatch.setenv('KUDIO_FAST', 'require')
    with pytest.raises(kudio.DependencyError, match=re.escape(said)):
        kudio.spectral_enhance(clip(), 16000)


def test_require_beside_another_interface_that_gives_no_version(monkeypatch):
    _cannot('other interface', None, monkeypatch)
    monkeypatch.delattr(sys.modules['kudio_fast'], '__version__')
    with pytest.raises(kudio.DependencyError, match='and an unknown version is installed'):
        kudio.use_fast('require')


@pytest.mark.parametrize('wheel,reason,warned', [
    ('pure', 'no compiled module', False),
    ('platform', 'does not import', True),
    (None, 'does not import', True),
])
def test_without_its_compiled_module_kudio_fast_is_quiet_only_from_a_pure_wheel(
        tmp_path, monkeypatch, caplog, wheel, reason, warned):
    """The build of kudio-fast without compiled loops is a pure-Python wheel,
    and leaving it out is nothing to warn of. A platform wheel short of its
    compiled module, which an antivirus that quarantines it leaves, or the
    package's folder on the path with no dist-info, is a broken install and
    gets its one warning."""
    # kudio-fast's own __init__.py has this line
    _installed(tmp_path, monkeypatch, 'import kudio_fast._kernels as _kernels')
    if wheel:
        _wheel(tmp_path, purelib=wheel == 'pure')
    else:
        _no_dist_info(monkeypatch)
    y = clip()
    with caplog.at_level(logging.WARNING, logger='kudio._fast'):
        got = kudio.spectral_enhance(y, 16000)
        assert kudio.StreamEnhancer(16000).backend == 'python'
    said = [r.getMessage() for r in caplog.records if r.name == 'kudio._fast']
    assert len(said) == int(warned)
    if warned:
        assert "No module named 'kudio_fast._kernels'" in said[0]
    assert kudio.fast_info()['reason'] == reason
    assert np.array_equal(got, in_python(kudio.spectral_enhance, y, 16000))


@pytest.mark.parametrize('call,where', [
    (lambda y: kudio.spectral_enhance(y, 16000, 'omlsa', q=np.float32(0.3)), 'spectral_enhance'),
    (lambda y: kudio.spectral_enhance(y, 16000, 'logmmse', alpha=np.float64(0.98)),
     'spectral_enhance'),
    (lambda y: kudio.spectral_enhance(y, 16000, 'specsub', over_subtraction=np.float32(2.0)),
     'spectral_enhance'),
    (lambda y: kudio.spectral_enhance(y, 16000, 'multiband', spectral_floor=np.float64(0.002)),
     'spectral_enhance'),
    (lambda y: kudio.spectral_enhance(y, 16000, noise_kwargs={'ass': np.float32(0.8)}),
     'spectral_enhance'),
    (lambda y: kudio.estimate_noise_psd(np.ones((20, 257)), 'minimum', bias=np.float64(2.0)),
     'estimate_noise_psd'),
    (lambda y: kudio.StreamEnhancer(16000, alpha=np.float32(0.9)), 'StreamEnhancer'),
    (lambda y: kudio.StreamEnhancer(16000, noise_kwargs={'bias': np.float64(2.0)},
                                    noise='minimum'), 'StreamEnhancer'),
])
def test_require_stops_a_call_that_would_go_to_python_for_a_numpy_scalar(stand_in, call, where):
    kudio.use_fast('require')
    with pytest.raises(kudio.FeatureError,
                       match=rf"^{where}\(\): kudio-fast is required here and takes the "
                             rf"settings only as Python ints and floats \(got numpy\.float"):
        call(clip())


def test_require_takes_the_counts_kudio_makes_ints_itself(stand_in):
    kudio.use_fast('require')
    kudio.spectral_enhance(clip(), 16000, noise='initial', noise_kwargs={'n_frames': np.int64(6)})
    assert [call[0] for call in stand_in.calls].count('track_noise') == 1


def test_require_stops_a_tracker_rule_or_array_kudio_fast_does_not_run(stand_in):
    """kudio's own calls hand over only its own trackers and rules and the
    arrays kudio-fast takes, so these are tried on the checks themselves:
    under auto each says Python, under require each says why not."""
    class Own:
        pass

    def halved(xi, gamma):
        return np.full_like(xi, 0.5)

    power = np.abs(np.random.default_rng(0).standard_normal((20, 257))) ** 2
    noise = np.full((20, 257), 0.5)
    tries = [
        (lambda: spectral._tracker_settings('estimate_noise_psd', Own()),
         r"^estimate_noise_psd\(\): kudio-fast is required here and runs only kudio's own noise "
         r"trackers \(got Own\)"),
        (lambda: spectral._decision_directed(power, noise, 0.98, halved),
         r"^spectral_enhance\(\): kudio-fast is required here and runs only the gain rules "
         r"make_gain_rule\(\) returns \(got .*halved\)"),
        (lambda: spectral._subtraction_gains(power.astype(np.float16), noise, 2.0, 0.002),
         r"^spectral_enhance\(\): kudio-fast is required here and takes power in float32 or "
         r"float64 and noise in float64, of one shape \(got float16 \(20, 257\) and float64 "
         r"\(20, 257\)\)"),
    ]
    kudio.use_fast('require')
    for go, said in tries:
        with pytest.raises(kudio.FeatureError, match=said + r"; kudio\.use_fast\('auto'\) lets"):
            go()
    kudio.use_fast('auto')
    assert spectral._tracker_settings('estimate_noise_psd', Own()) is None
    spectral._decision_directed(power, noise, 0.98, halved)
    spectral._subtraction_gains(power.astype(np.float16), noise, 2.0, 0.002)
    assert stand_in.calls == []


@pytest.mark.parametrize('how', ['deepcopy', 'pickle'])
def test_backend_says_which_runs_the_frames_and_a_copy_keeps_its_own(stand_in, how):
    """Settled when a stream is made and on reset(). A copy or a pickle read
    back is not made, so under off one that came from kudio-fast goes on with
    it, and under require one that came from Python goes on in Python."""
    y = clip(9000)
    handed = kudio.StreamEnhancer(16000)
    kudio.use_fast('off')
    kept = kudio.StreamEnhancer(16000)
    assert (handed.backend, kept.backend) == ('kudio-fast', 'python')
    for stream in (handed, kept):
        stream.process(y[:4321])
    twin = copied(handed, how)
    assert twin.backend == 'kudio-fast'
    twin.process(y[4321:])
    twin.reset()
    assert twin.backend == 'python'
    kudio.use_fast('require')
    twin = copied(kept, how)
    assert twin.backend == 'python'
    twin.process(y[4321:])
    twin.reset()
    assert twin.backend == 'kudio-fast'


def _mode_in_a_worker(_):
    return kudio.fast_info()['mode']


@pytest.mark.parametrize('method', [None, 'spawn'])
def test_the_workers_kudio_starts_are_given_what_use_fast_was(stand_in, monkeypatch, method):
    """A worker started afresh imports kudio again and reads KUDIO_FAST, which
    use_fast() does not change: without being handed it, use_fast('off') would
    hold here and not in Synthesizer's or map_waves' processes."""
    from kudio._workers import Workers
    monkeypatch.setenv('KUDIO_FAST', 'auto')
    for mode in ('off', 'require', None):
        kudio.use_fast(mode)
        with Workers(1, 'here', method=method) as team:
            assert set(team.imap(_mode_in_a_worker, range(2))) == {mode or 'auto'}


def test_kudio_version_says_which_kudio_fast_and_whether_it_is_used(stand_in, monkeypatch):
    from kudio.cli import _fast_line
    stand_in.__version__ = '0.2.0'
    assert _fast_line() == 'kudio-fast 0.2.0 (auto)'
    kudio.use_fast('off')
    assert _fast_line() == 'kudio-fast 0.2.0 (off)'
    kudio.use_fast(None)
    monkeypatch.setenv('KUDIO_FAST', '1')
    assert _fast_line().startswith("kudio-fast: KUDIO_FAST='1': takes auto, off (or 0) or require")
    for reason, line in (('not installed', 'kudio-fast not used: not installed (auto)'),
                         ('other interface', 'kudio-fast 9.0 not used: other interface (auto)')):
        _cannot(reason, None, monkeypatch)
        assert _fast_line() == line


def test_kudio_version_says_what_stopped_kudio_fast_importing(tmp_path, monkeypatch, capsys):
    """--version is answered before the command line sets up its log, so the
    warning that names what failed goes nowhere; the second line carries it."""
    from kudio.cli import main
    _cannot('does not import', tmp_path, monkeypatch)
    _no_dist_info(monkeypatch)
    with pytest.raises(SystemExit):
        main(['--version'])
    assert capsys.readouterr().out.splitlines()[1] == (
        'kudio-fast not used: does not import (auto); RuntimeError: the loader said no')


# ----------------------------------------------------------- with kudio-fast


def _real():
    """kudio-fast and None where it is installed and of this kudio's
    interface; otherwise None and why not."""
    try:
        import kudio_fast
    except ModuleNotFoundError as e:
        if e.name == 'kudio_fast':
            return None, "kudio-fast is not installed"
        return None, f"kudio-fast does not import: {type(e).__name__}: {e}"
    except Exception as e:      # noqa: BLE001 -- the reason for the skip
        return None, f"kudio-fast does not import: {type(e).__name__}: {e}"
    found = getattr(kudio_fast, 'API', None)
    if found != _fast.API:
        return None, (f"kudio-fast {getattr(kudio_fast, '__version__', '?')} has interface "
                      f"{found!r}, and this kudio needs {_fast.API}")
    return kudio_fast, None


REAL, WHY_NOT = _real()
needs_kudio_fast = pytest.mark.skipif(REAL is None, reason=WHY_NOT or "kudio-fast is here")


def _close(got, want):
    """Each sample within one float32 ulp of kudio's own, or within 2e-15 of
    the clip's peak, the rounding noise of a float64 FFT: what
    docs/validation.md gives for the paths that go through another FFT or
    another ive."""
    assert got.dtype == want.dtype and got.shape == want.shape
    peak = float(np.max(np.abs(want))) if want.size else 0.0
    diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
    ulp = np.spacing(np.abs(want.astype(np.float32))).astype(np.float64)
    assert np.all(diff <= np.maximum(ulp, 2e-15 * peak))


def _numpy_math_is_libm():
    """kudio-fast takes exp, log10 and power from the C library. So does
    numpy, except where it has code of its own for the processor (AVX-512);
    there log-MMSE, OM-LSA and multiband can move by a last bit."""
    import math
    rng = np.random.default_rng(0)
    x, y, p = rng.uniform(-50, 50, 4096), rng.uniform(1e-6, 1e4, 4096), rng.uniform(0, 1, 4096)
    return (np.array_equal(np.exp(x), [math.exp(v) for v in x])
            and np.array_equal(np.log10(y), [math.log10(v) for v in y])
            and np.array_equal(y ** p, [math.pow(a, b) for a, b in zip(y, p)]))


def _scipy_e1_is_kudio_fasts():
    """The Windows wheels of scipy 1.13.1 and 1.10.1 take E1's exp(-x) from
    an exp an ulp off the C library's now and then. On Windows 11 x64, on the
    spectrograms of kudio-fast's tests, that moved log-MMSE gains by up to 4
    ulps and OM-LSA gains by up to 8."""
    from scipy.special import exp1
    x = np.concatenate([np.geomspace(1e-9, 1.0, 1500), np.linspace(1.0, 60.0, 3000)])
    return np.array_equal(REAL.exp1(x), exp1(x))


@needs_kudio_fast
@pytest.mark.parametrize('method', sorted(METHODS))
@pytest.mark.parametrize('noise', sorted(NOISE_ESTIMATORS))
def test_with_kudio_fast_spectral_enhance_is_the_same(monkeypatch, method, noise):
    monkeypatch.delenv('KUDIO_FAST', raising=False)
    monkeypatch.setattr(_fast, '_module', _fast._UNSET)
    assert _fast.kernels() is REAL
    for sr, n_fft, hop in [(16000, 512, None), (8000, 256, 128), (48000, 1024, 256)]:
        y = clip(sr // 2, sr, seed=sr)
        want = in_python(kudio.spectral_enhance, y, sr, method, noise=noise, n_fft=n_fft,
                         hop_length=hop)
        got = kudio.spectral_enhance(y, sr, method, noise=noise, n_fft=n_fft, hop_length=hop)
        if (method == 'mmse_stsa'
                or (method in ('logmmse', 'omlsa', 'multiband') and not _numpy_math_is_libm())
                or (method in ('logmmse', 'omlsa') and not _scipy_e1_is_kudio_fasts())):
            _close(got, want)
        else:
            assert np.array_equal(got, want)


@pytest.mark.skipif(not hasattr(REAL, 'edit_cost'), reason=WHY_NOT or "kudio-fast is too old")
@pytest.mark.parametrize('fn', ERROR_RATES)
def test_with_kudio_fast_the_error_rates_are_the_same(monkeypatch, fn):
    monkeypatch.setattr(_fast, '_module', REAL)
    rng = np.random.default_rng(11)
    words = list("的一是不了在人有我他") + [f"w{k}" for k in range(20)]
    refs, hyps = [], []
    for _ in range(300):
        ref = rng.choice(words, rng.integers(0, 80)).tolist()
        hyp = [w if rng.random() > 0.2 else str(rng.choice(words)) for w in ref
               if rng.random() > 0.1]
        refs.append(" ".join(ref))
        hyps.append(" ".join(hyp))
    assert fn(refs, hyps) == in_python(fn, refs, hyps)


@pytest.mark.skipif(not hasattr(REAL, 'pool_blocks'), reason=WHY_NOT or "kudio-fast is too old")
def test_with_kudio_fast_min_cllr_is_the_same(monkeypatch):
    """To the bit: ranked right, ranked backwards, which merges at every step,
    all tied, one trial alone on its side, and lists in between."""
    monkeypatch.setattr(_fast, '_module', REAL)
    up, labels = np.arange(500.0), np.arange(500) >= 350
    lists = [trials(n, seed) for seed, n in enumerate((6, 50, 3000))]
    lists += [(s, labels) for s in (up, -up, up % 7, np.zeros(500))]
    lists += [(s, only) for s in (up, -up) for only in (up == 200, up != 200)]
    for scores, which in lists:
        want = in_python(kudio.min_cllr, scores, which)
        assert kudio.min_cllr(scores, which) == want and want == want


@pytest.mark.skipif(not hasattr(REAL, 'search_pitch'), reason=WHY_NOT or "kudio-fast is too old")
@pytest.mark.filterwarnings("ignore:f0")        # the clip too short, the hop too long
@pytest.mark.parametrize('y,sr,kwargs,frames,reach', [
    (clip(100), 16000, {}, 1, 20),
    (clip(63 * 160), 16000, {}, 64, 20),                    # two blocks to the frame
    (np.zeros(8000), 16000, {}, 51, 20),
    (np.random.default_rng(2).normal(size=16000), 16000, {}, 101, 20),
    (clip(8000, 8000), 8000, {}, 101, 20),
    (clip(48000, 48000), 48000, {}, 101, 20),
    (clip(8000), 16000, {'hop_length': 16}, 501, 0),        # no move is allowed
    (clip(16000), 16000, {'fmin': 50.0, 'fmax': 2000.0, 'hop_length': 640}, 26, 85)],
    ids=['a frame', 'two blocks', 'silence', 'noise', '8 kHz', '48 kHz', '1 ms', '40 ms'])
def test_with_kudio_fast_f0_is_the_same(monkeypatch, y, sr, kwargs, frames, reach):
    """To the bit. From a reach of 64 on the way back takes two bytes a state."""
    monkeypatch.setattr(_fast, '_module', REAL)
    want = in_python(pitch, y, sr, **kwargs)
    assert same_pitch(pitch(y, sr, **kwargs), want) and len(want[0]) == frames
    assert _yin.states(sr, kwargs.get('fmin', 65.0), kwargs.get('fmax', 400.0),
                       kwargs.get('hop_length', sr // 100))[1] == reach


@pytest.mark.skipif(not hasattr(REAL, 'ksg_counts'), reason=WHY_NOT or "kudio-fast is too old")
@pytest.mark.parametrize('n', [87401, 96000, 320000], ids=['the shortest', '6 s', '20 s'])
def test_with_kudio_fast_siib_is_the_same_on_any_number_of_threads(monkeypatch, n):
    """To the bit, on 1 to 4 threads; and siib_gauss, which hands nothing over."""
    monkeypatch.setattr(_fast, '_module', REAL)
    ref, deg = pair(n)
    want = in_python(kudio.siib, ref, deg, 16000)
    for threads in ('1', '2', '3', '4'):
        monkeypatch.setenv('KUDIO_THREADS', threads)
        assert kudio.siib(ref, deg, 16000) == want
    assert kudio.siib_gauss(ref, deg, 16000) == in_python(kudio.siib_gauss, ref, deg, 16000)


@pytest.mark.skipif(not hasattr(REAL, 'ksg_counts'), reason=WHY_NOT or "kudio-fast is too old")
def test_with_kudio_fast_a_channel_it_finds_a_tie_in_is_counted_in_python(monkeypatch):
    """It finds none in siib's own channels, which are dithered; told there are
    three, kudio counts those and the score is still Python's."""
    monkeypatch.setattr(_fast, '_module', REAL)
    ref, deg = pair()
    want = in_python(kudio.siib, ref, deg, 16000)
    found, counts = [], REAL.ksg_counts

    def watched(*given):
        out = counts(*given)
        found.append(bool(out[2].any()))
        return out
    monkeypatch.setattr(REAL, 'ksg_counts', watched)
    assert kudio.siib(ref, deg, 16000) == want and found == [False]
    monkeypatch.setattr(REAL, 'ksg_counts', tied_in(counts, [0, 7, 419], []))
    assert kudio.siib(ref, deg, 16000) == want


@needs_kudio_fast
@pytest.mark.parametrize('method', ['wiener', 'mmse_stsa', 'logmmse', 'omlsa'])
@pytest.mark.parametrize('noise', ['mcra', 'initial', 'minimum'])
def test_with_kudio_fast_the_stream_is_within_the_bound(monkeypatch, method, noise):
    monkeypatch.delenv('KUDIO_FAST', raising=False)
    monkeypatch.setattr(_fast, '_module', _fast._UNSET)

    def run():
        enhancer = kudio.StreamEnhancer(16000, method, noise=noise)
        y = clip(20000)
        parts = [enhancer.process(y[i:i + 777]) for i in range(0, len(y), 777)]
        return enhancer, np.concatenate(parts + [enhancer.flush()])
    (compiled, got), (python, want) = run(), in_python(run)
    assert compiled._core is not None and python._core is None
    _close(got, want)


@needs_kudio_fast
def test_with_kudio_fast_trad_enhance_is_within_the_bound(monkeypatch):
    monkeypatch.delenv('KUDIO_FAST', raising=False)
    monkeypatch.setattr(_fast, '_module', _fast._UNSET)
    handed, frames = [], REAL.trad_frames
    monkeypatch.setattr(REAL, 'trad_frames', lambda y, win: handed.append(len(y)) or frames(y, win))
    for n in (512, 1000, 48000):
        y = clip(n)
        _close(kudio.trad_enhance(y, 16000), in_python(kudio.trad_enhance, y, 16000))
    assert handed == [512, 1024, 48128]


@needs_kudio_fast
@pytest.mark.parametrize('how', ['deepcopy', 'pickle'])
@pytest.mark.parametrize('method', ['wiener', 'mmse_stsa', 'logmmse', 'omlsa'])
@pytest.mark.parametrize('noise', ['mcra', 'initial', 'minimum'])
def test_with_kudio_fast_a_stream_copied_part_way_goes_on_to_the_bit(monkeypatch, how, method,
                                                                    noise):
    """The copy, and the original after it, give what a stream never copied
    gives, to the bit; the two share nothing. omlsa's gain is a closure that
    _gain_omlsa_factory makes, which pickle does not take, kudio-fast or not."""
    monkeypatch.delenv('KUDIO_FAST', raising=False)
    monkeypatch.setattr(_fast, '_module', _fast._UNSET)
    y = clip(20000)
    blocks = [y[i:i + 777] for i in range(0, len(y), 777)]
    enhancer, never = (kudio.StreamEnhancer(16000, method, noise=noise) for _ in range(2))
    assert enhancer._core is not None
    for block in blocks[:9]:
        enhancer.process(block)
        never.process(block)
    if how == 'pickle' and method == 'omlsa':
        with pytest.raises((AttributeError, pickle.PicklingError), match='_gain_omlsa_factory'):
            pickle.dumps(enhancer)
        return
    twin = copied(enhancer, how)
    assert twin._core is not None and twin._core is not enhancer._core
    want = [never.process(block) for block in blocks[9:]] + [never.flush()]
    for stream in (twin, enhancer):
        got = [stream.process(block) for block in blocks[9:]] + [stream.flush()]
        assert all(np.array_equal(a, b) for a, b in zip(got, want))


def _pickled_by(release, *streams):
    """tests/data's streams of *release*, each by name, so that one gone missing
    fails its test rather than leaving it out."""
    return [Path(__file__).parent / 'data' / f'stream-{release}-{stream}.pkl'
            for stream in streams]


_BOTH_RELEASES = ('wiener-mcra', 'mmse_stsa-minimum', 'logmmse-initial')


def _goes_on_in_python_with_kudio_fast(monkeypatch, path):
    """kudio-fast installed changes nothing for a stream an earlier 5.x
    pickled: it goes on in Python, to the bit as with KUDIO_FAST=0. At its own
    reset() it takes kudio-fast up and is a new stream with it."""
    monkeypatch.delenv('KUDIO_FAST', raising=False)
    monkeypatch.setattr(_fast, '_module', _fast._UNSET)
    record = pickle.loads(path.read_bytes())
    loaded = record['stream']
    kept = in_python(lambda: pickle.loads(path.read_bytes())['stream'])
    assert loaded._core is None
    for go_on in (lambda s: s.process(record['rest']), lambda s: s.flush()):
        assert np.array_equal(go_on(loaded), in_python(go_on, kept))
    loaded.reset()
    assert loaded._core is not None
    y = np.concatenate([record['head'], record['rest']])

    def whole(stream):
        return np.concatenate([stream.process(y), stream.flush()])

    def made():
        return kudio.StreamEnhancer(record['sr'], record['method'], noise=record['noise'],
                                    **record['kwargs'])
    new = made()
    # kudio's own window, off in its last bits, is not another machine's rounding
    assert np.array_equal(new._window, get_window('hann', 512, fftbins=True))
    got, want = whole(loaded), whole(new)
    if np.array_equal(loaded._window, new._window):
        assert np.array_equal(got, want)
    else:       # the machine that wrote the pickle rounded its window otherwise
        _close(got, want)
    _close(got, in_python(lambda: whole(made())))


@needs_kudio_fast
@pytest.mark.parametrize('path', _pickled_by('5.0.0', *_BOTH_RELEASES, 'logmmse-mcra-hop256'),
                         ids=lambda path: path.stem)
def test_with_kudio_fast_a_stream_pickled_by_kudio_5_0_0_goes_on_in_python(monkeypatch, path):
    _goes_on_in_python_with_kudio_fast(monkeypatch, path)


@needs_kudio_fast
@pytest.mark.parametrize('path', _pickled_by('5.0.1', *_BOTH_RELEASES),
                         ids=lambda path: path.stem)
def test_with_kudio_fast_a_stream_pickled_by_kudio_5_0_1_goes_on_in_python(monkeypatch, path):
    _goes_on_in_python_with_kudio_fast(monkeypatch, path)
