# -*- coding: utf-8 -*-
import os

import numpy as np
import pytest

SR = 16000


def make_sine(freq: float = 440.0, seconds: float = 1.0, sr: int = SR) -> np.ndarray:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def write_wav(path, wave: np.ndarray, sr: int = SR) -> None:
    """Write a fixture through the library's own writer.

    Not ``(wave * iinfo(int16).max).astype(int16)``: the shared noise fixture
    peaks at 1.207, so that cast would flip the sign of twelve of its samples,
    and every test that mixed against it would be mixing against clicks it did
    not ask for. It is clipped here, as the 16-bit file clips it, rather
    than said in a warning by every test that writes it.
    """
    from kudio import save_wave
    if np.issubdtype(np.asarray(wave).dtype, np.floating):
        wave = np.clip(wave, -1.0, 1.0)
    save_wave(path, wave, sr)


def beside_a_thread_that_warns(run):
    """*run*() on this thread while another one calls kudio.snr on a pair under
    one step of 16-bit audio, which warns every time: *run*'s result, how many
    warnings the other thread gave, and how many of them reached the filters.
    Up to Python 3.13 warnings.catch_warnings swaps the warning machinery of
    the whole process, so a block of it inside *run* takes some of them."""
    import threading
    import warnings

    import kudio
    quiet = (3e-6 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)).astype(np.float32)
    stop, given = threading.Event(), [0]

    def other():
        while not stop.is_set():
            kudio.snr(quiet, 1.1 * quiet)
            given[0] += 1

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        thread = threading.Thread(target=other)
        thread.start()
        try:
            result = run()
        finally:
            stop.set()
            thread.join()
    reached = [w for w in caught if str(w.message).startswith("snr(): ref and deg peak")]
    return result, given[0], len(reached)


def make_speech(sr: int = SR, seconds: float = 6.0, seed: int = 0) -> np.ndarray:
    """Two harmonic bursts over a noise floor — a stand-in for a recording.

    A pure sine is the wrong fixture for anything that reasons about *activity*:
    it has one constant level, so nothing in it stands out from anything else,
    and it has no noise floor to stand out from.
    """
    rng = np.random.default_rng(seed)
    y = (0.01 * rng.standard_normal(int(sr * seconds))).astype(np.float32)

    def burst(n: int, f0: float) -> np.ndarray:
        t = np.arange(n) / sr
        harmonics = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)     # syllable rate
        return (harmonics * envelope / 6).astype(np.float32)

    y[sr:2 * sr] += burst(sr, 120.0)
    # a burst as long as its slice: at 11025 Hz int(4.8 sr) - int(3.5 sr) is
    # 14333 samples, and int(1.3 sr) 14332
    start, stop = int(3.5 * sr), int(4.8 * sr)
    y[start:stop] += burst(stop - start, 150.0)
    return y


#: float64 samples past float32's largest, and past the root of float64's,
#: where a sum of their squares is inf
FAR = (1e39, 1e40, 1e155, 1e200)


def _numbers(value):
    """Every number in *value*, a result of any shape, in one float64 array."""
    out = []

    def walk(v):
        if isinstance(v, dict):
            for key in sorted(v, key=str):
                walk(v[key])
        elif isinstance(v, (list, tuple)):
            for item in v:
                walk(item)
        elif isinstance(v, np.ndarray):
            if v.dtype.kind in 'fiub':
                out.extend(v.astype(float).ravel().tolist())
            elif v.dtype.kind == 'c':
                out.extend(np.abs(v).astype(float).ravel().tolist())
        elif isinstance(v, (bool, int, float, np.bool_, np.integer, np.floating)):
            out.append(float(v))
        elif hasattr(v, '_asdict'):
            walk(v._asdict())
        elif hasattr(v, '__dict__') and not isinstance(v, type):
            walk(vars(v))
    walk(value)
    return np.array(out, dtype=float)


def _close(a, b, rel, abs_):
    with np.errstate(over='ignore', invalid='ignore'):
        return np.isclose(a, b, rtol=rel, atol=abs_, equal_nan=True)


def _run(call, scale):
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            return call(scale), None, caught
        except Exception as e:      # noqa: BLE001 -- judged below
            return None, e, caught


def far_past_full_scale(name, call, metric=False):
    """What is wrong with *call* given samples :data:`FAR` past full scale,
    one line a level; *call* takes the level.

    A refusal starts with *name* (or a method of it), says how high the
    samples go and calls them neither NaN nor inf. A result holds no inf or
    NaN that the clip at its own level does not, gives numpy no warning, and
    has each number go with the level as it goes from 0.5 to 1 to 1e6: the
    same, times the level, or that many dB up. A metric may score nan with
    a warning of its own that the pair is too loud.
    """
    import math
    import re
    levels = [_run(call, s) for s in (0.5, 1.0, 1e6)]
    assert all(e is None for _, e, _ in levels), [e for _, e, _ in levels]
    half, one, million = (_numbers(v) for v, _, _ in levels)
    rules = {'same': lambda r, s: r, 'times': lambda r, s: r * s,
             'dB': lambda r, s: r + 20 * math.log10(s)}
    kind = np.full(one.shape, '', dtype=object)
    if half.shape == one.shape == million.shape:
        for rule, at in rules.items():
            kind[(kind == '') & np.isfinite(one) & _close(half, at(one, 0.5), 1e-6, 1e-9)
                 & _close(million, at(one, 1e6), 1e-5, 1e-6)] = rule
    wrong = []
    for scale in FAR:
        value, error, said = _run(call, scale)
        if error is not None:
            text = str(error)
            if not (re.match(re.escape(name) + r"(\.\w+)?\(", text) and 'go as high as' in text
                    and not re.search(r"\b(NaN|inf|not finite)\b", text)):
                wrong.append(f"{scale:g}: {type(error).__name__}: {text}")
            continue
        got = _numbers(value)
        if got.shape != one.shape:
            wrong.append(f"{scale:g}: {got.size} numbers, {one.size} at full scale")
            continue
        broken = ~np.isfinite(got) & np.isfinite(one)
        if metric and broken.any() and any(
                w.category is UserWarning and 'too loud' in str(w.message) for w in said):
            continue
        with np.errstate(over='ignore'):
            want = np.full(got.shape, np.nan)
            for rule, at in rules.items():
                want = np.where(kind == rule, at(one, scale), want)
        off = (kind != '') & ~_close(got, want, 1e-4, 1e-6)
        numpy_said = [str(w.message) for w in said if w.category is RuntimeWarning]
        if broken.any() or off.any() or numpy_said:
            wrong.append(f"{scale:g}: {int(broken.sum())} inf or NaN, {int(off.sum())} of "
                         f"{got.size} off; numpy: {numpy_said[:2]}")
    return wrong


def pytest_sessionstart(session):
    """Stop a run that is there to hold kudio against librosa and cannot:
    ``KUDIO_REQUIRE_LIBROSA=0.11`` with no librosa, or with another one. Every
    such test skips where librosa is missing, and a CI job of nothing but skips
    passes. The same for PyWavelets, ``KUDIO_REQUIRE_PYWAVELETS=1``, and
    mir_eval, ``KUDIO_REQUIRE_MIR_EVAL=1``, pystoi, ``KUDIO_REQUIRE_PYSTOI=1``, pesq,
    ``KUDIO_REQUIRE_PESQ=1``, and kudio-fast, ``KUDIO_REQUIRE_FAST=1``, which must
    also be of the interface kudio hands its loops to and have every loop kudio
    asks for by name."""
    _required("KUDIO_REQUIRE_PYWAVELETS", "pywt")
    _required("KUDIO_REQUIRE_MIR_EVAL", "mir_eval")
    _required("KUDIO_REQUIRE_PYSTOI", "pystoi")
    _required("KUDIO_REQUIRE_PESQ", "pesq")
    _fast_required()
    wanted = os.environ.get("KUDIO_REQUIRE_LIBROSA")
    if not wanted:
        return
    try:
        import librosa
    except ImportError as e:
        raise pytest.UsageError(f"KUDIO_REQUIRE_LIBROSA={wanted}, and librosa does not "
                                f"import: {e}") from e
    found = librosa.__version__
    if found != wanted and not found.startswith(f"{wanted}."):
        raise pytest.UsageError(f"KUDIO_REQUIRE_LIBROSA={wanted}, and librosa {found} is "
                                f"installed")


def _required(variable, module):
    """``KUDIO_REQUIRE_PYWAVELETS=1`` and the like: the run stops where the package the
    comparison is with does not import, as it would otherwise skip and pass."""
    if os.environ.get(variable) != "1":
        return
    try:
        __import__(module)
    except ImportError as e:
        raise pytest.UsageError(f"{variable}=1, and {module} does not import: {e}") from e


def _fast_required():
    """``KUDIO_REQUIRE_FAST=1``: the run stops where kudio cannot hand its loops
    to kudio-fast, for any of the reasons kudio.fast_info() gives, or the one
    installed is short of a loop kudio asks for by name; the tests of the real
    one would otherwise skip and pass."""
    if os.environ.get("KUDIO_REQUIRE_FAST") != "1":
        return
    import kudio
    from kudio import _fast
    try:
        info = kudio.fast_info()
    except ValueError as e:                 # a KUDIO_FAST kudio does not know
        raise pytest.UsageError(f"KUDIO_REQUIRE_FAST=1, and {e}") from e
    if not info["available"]:
        found = _fast._missing[1]
        raise pytest.UsageError(f"KUDIO_REQUIRE_FAST=1, and kudio-fast is not used: "
                                f"{info['reason']}" + (f" ({found})" if found else ""))
    for loop, since in (("edit_cost", "0.2"), ("pool_blocks", "0.2"), ("search_pitch", "0.2"),
                        ("ksg_counts", "0.3")):
        if not hasattr(_fast._loaded(), loop):
            raise pytest.UsageError(f"KUDIO_REQUIRE_FAST=1, and the kudio-fast {info['version']} "
                                    f"installed has no {loop}; {since} has")


@pytest.fixture(scope="session")
def librosa():
    """librosa, for a test that compares with it; skipped without."""
    return pytest.importorskip("librosa")


@pytest.fixture
def sine():
    return make_sine()


@pytest.fixture
def speech():
    """Speech-like audio: bursts at 1.0-2.0s and 3.5-4.8s over a noise floor."""
    return make_speech()


@pytest.fixture
def wav_file(tmp_path):
    p = tmp_path / "sine.wav"
    write_wav(p, make_sine())
    return p


@pytest.fixture
def wav_dir(tmp_path):
    d = tmp_path / "waves"
    d.mkdir()
    for i, freq in enumerate((220, 440, 880)):
        write_wav(d / f"tone_{i}.wav", make_sine(freq))
    return d


@pytest.fixture
def clean_noise_dirs(tmp_path):
    clean = tmp_path / "clean"
    noise = tmp_path / "noise"
    clean.mkdir()
    noise.mkdir()
    # 12 dB below make_sine's own level, so that a mixture at this fixture's
    # lowest SNR still fits in the format. The noise is renormalised to hit the
    # requested SNR, so the mixture's peak is set by the CLEAN level and the
    # SNR -- quietening the noise file would change nothing. At -5 dB a 0.5
    # peak mixes to 2.68 and every test using this fixture warned about
    # clipping; the warning was right, and a warning that fires on a dozen of
    # your own tests is one nobody reads.
    for i, freq in enumerate((220, 440)):
        write_wav(clean / f"clean_{i}.wav", make_sine(freq) * 0.25)
    rng = np.random.default_rng(0)
    write_wav(noise / "white.wav",
              (0.3 * rng.standard_normal(SR)).astype(np.float32))
    return clean, noise
