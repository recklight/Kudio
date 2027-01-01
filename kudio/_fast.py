# -*- coding: utf-8 -*-
"""The compiled loops of kudio-fast, where they are installed, and the switch
that says whether kudio uses them.

``pip install "kudio[fast]"`` adds kudio-fast, a package of compiled loops
for the parts of the enhancement that go frame by frame: the noise trackers,
the decision-directed gain rules, spectral subtraction, the frames of
:class:`~kudio.StreamEnhancer` and those of :func:`~kudio.trad_enhance`. It has
the edit distance behind :func:`~kudio.wer` and :func:`~kudio.cer`, the pooling
behind :func:`~kudio.min_cllr`, the search behind :func:`~kudio.f0` and, from 0.3
on, the neighbour counts behind :func:`~kudio.siib` as well.
The extra asks for it only for CPython on Windows x64 and on Linux x86_64 and
aarch64, where it has wheels. kudio checks what it is given first, as it does
without it, and only then hands the loop over, so it refuses the same things with
the same messages.

:func:`~kudio.use_fast` and ``KUDIO_FAST`` choose ``auto``, ``off`` or
``require``, and :func:`~kudio.fast_info` says which is in force and whether
kudio-fast can be used. :func:`~kudio.spectral_enhance`,
:func:`~kudio.estimate_noise_psd`, :func:`~kudio.trad_enhance`, the four
functions of the error rates, min_cllr, f0 and siib look on every call; a
StreamEnhancer when it is made and on ``reset()``. A copy or a pickle read back
is not made: it keeps the loops of the stream it was taken from until its own
``reset()``.

A kudio-fast that is installed and does not import, or whose interface this
kudio does not know, gets one warning in the log and is left out. A build of
kudio-fast without compiled loops, a pure-Python wheel whose ``import
kudio_fast`` stops for want of ``kudio_fast._kernels``, is left out without a
word: it is meant for the platforms kudio-fast has no compiled loops for. Out
of memory while importing it is neither: the MemoryError goes up, as it does
from everywhere else in kudio, and the next call tries again.

Most of the loops give kudio's own results to the bit. MMSE-STSA does not:
kudio-fast evaluates the Bessel functions itself, and on the one machine this
was measured on, Windows 11 x64, its gains came within 14 ulps of these. Nor do
the frames of StreamEnhancer and trad_enhance, which go through another FFT.
Either way an output sample is at most one float32 ulp off, apart from
rounding noise under 1e-15 of the clip's peak; ``docs/validation.md`` has the
comparison. The error counts and what min_cllr pools are whole numbers, and the
same. The search of f0 adds and compares as numpy does, so the pitch, the voicing
and the probability are kudio's to the bit. So is siib: its counts are whole
numbers, and the same, and a channel in which cKDTree could have picked either of
two neighbours as far as each other is counted in Python under every mode, the
same as without kudio-fast.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

from kudio.exceptions import DependencyError, FeatureError

log = logging.getLogger(__name__)

#: The kudio-fast interface this kudio is written against. kudio-fast changes
#: it only with a new minor version, which is why [fast] stops before the next one.
#: A function it adds leaves the number alone, and kernel() asks for it by name.
API = 1
#: The versions [fast] takes, for the install hint: without them pip would bring
#: the newest, whose interface this kudio may not know.
VERSIONS = '>=0.3,<0.4'

_MODES = ('auto', 'off', 'require')
_UNSET = object()
_module = _UNSET
#: why _module is None: one of fast_info()'s reasons, what was found, and the
#: version of the kudio-fast it was found in
_missing = ('not installed', None, None)
#: what use_fast() was last given; None leaves the choice to KUDIO_FAST
_given: Optional[str] = None


def use_fast(mode: Optional[str]) -> Optional[str]:
    """Whether kudio hands the loops kudio-fast has to it, for the whole process.

    ``'auto'`` uses kudio-fast where it is installed and works, and Python
    elsewhere. ``'off'`` keeps kudio on its own Python, to the bit as if
    kudio-fast were not installed. ``'require'`` stops rather than run one of
    those loops in Python: here, with :class:`~kudio.DependencyError`, where
    kudio-fast cannot be used, and later with :class:`~kudio.FeatureError` from
    a call kudio-fast would not run as kudio does, one given a setting as a
    numpy scalar say. What has no compiled loop, the quantile noise estimate,
    the gains of ``'spectral_gate'`` and everything that is not the enhancement,
    the error rates, min_cllr, f0 or siib, runs in Python under every mode, and so
    do pairs of transcripts with a single token left to align on one side, which
    Python counts just as fast. So does ``update()`` called directly on a tracker
    from ``make_noise_tracker()`` or on a ``DecisionDirected``: kudio-fast takes
    over the loop over the frames, not these classes. A channel of siib in which
    kudio-fast finds a point's k-th and (k+1)-th nearest others as far from it as
    each other is counted in Python under every mode as well, under ``'require'``
    without an error: the counts there depend on which of the two cKDTree keeps.
    ``None`` hands the choice
    back to ``KUDIO_FAST``. A copy of a :class:`~kudio.StreamEnhancer`, or one
    read back from a pickle, keeps the loops it had until its own ``reset()``,
    whatever the mode; its ``backend`` says which.

    This beats ``KUDIO_FAST``, and the worker processes kudio starts
    (:class:`~kudio.Synthesizer`, :func:`~kudio.load_waves`,
    :func:`~kudio.map_waves`, :func:`~kudio.score_dataset`,
    :func:`~kudio.enhance_folder`) are given it too.

    :param mode: ``'auto'``, ``'off'``, ``'require'`` or None.
    :returns: what it was before, None if it was never given, so that
        ``kudio.use_fast(old)`` puts it back.
    :raises DependencyError: for ``'require'`` where kudio-fast is not
        installed or cannot be used; the setting stays as it was.
    :raises ValueError: for any other *mode*.

    >>> old = kudio.use_fast('off')
    >>> kudio.fast_info()['mode']
    'off'
    >>> kudio.use_fast(old)
    'off'
    """
    global _given
    if mode is not None and mode not in _MODES:
        raise ValueError(f"use_fast(): takes 'auto', 'off', 'require' or None, got {mode!r}")
    if mode == 'require' and _loaded() is None:
        raise _not_there()
    previous, _given = _given, mode
    return previous


def fast_info() -> dict:
    """The mode in force and whether kudio-fast can be used, as a new dict.

    - ``mode``: ``'auto'``, ``'off'`` or ``'require'``, from :func:`use_fast`
      or else ``KUDIO_FAST``.
    - ``available``: whether this kudio can hand its loops to the kudio-fast
      installed, whatever the mode.
    - ``version``: the version of the kudio-fast installed, None where there
      is none.
    - ``reason``: why ``available`` is False, None where it is True:
      ``'not installed'``; ``'no compiled module'``, a build of kudio-fast
      without compiled loops; ``'does not import'``; or ``'other interface'``,
      a kudio-fast of an interface this kudio does not know.

    It imports kudio-fast to answer, under ``'off'`` too. Which loops one
    :class:`~kudio.StreamEnhancer` runs is its
    :attr:`~kudio.StreamEnhancer.backend`.

    :raises ValueError: for a ``KUDIO_FAST`` that is none of the modes.

    >>> sorted(kudio.fast_info())
    ['available', 'mode', 'reason', 'version']
    """
    mode = _mode()
    module = _loaded()
    if module is not None:
        return {'mode': mode, 'available': True,
                'version': getattr(module, '__version__', None), 'reason': None}
    reason, _, version = _missing
    return {'mode': mode, 'available': False, 'version': version, 'reason': reason}


def kernels():
    """kudio_fast for a loop to be handed to, or None for Python: switched off,
    or under auto not installed, not importing or of an interface this kudio
    does not know. Under require that is a DependencyError instead. The answer
    is kept, so each warning comes once."""
    mode = _mode()
    if mode == 'off':
        return None
    module = _loaded()
    if module is None and mode == 'require':
        raise _not_there()
    return module


def kernel(name: str):
    """The function *name* of kudio_fast, or None for Python: where kernels()
    gives None, and beside a kudio-fast of this interface from before it had
    that function. It is good for everything it does have, so auto says nothing
    of it; under require it is a DependencyError. edit_cost, pool_blocks and
    search_pitch came with 0.2, ksg_counts with 0.3."""
    module = kernels()
    found = getattr(module, name, None)
    if found is None and module is not None and _mode() == 'require':
        raise DependencyError('kudio-fast', needs=VERSIONS, found=module.__version__)
    return found


def unused(where: str, why: str) -> None:
    """None, for a loop that stays in Python because kudio-fast would not run
    it as kudio does; under require, the FeatureError that says *why*."""
    if _mode() == 'require':
        raise FeatureError(f"{where}(): kudio-fast is required here and {why}; "
                           f"kudio.use_fast('auto') lets this run in Python")


def _mode() -> str:
    if _given is not None:
        return _given
    given = os.environ.get('KUDIO_FAST', '')
    word = given.strip().lower()
    if word in ('', 'auto'):
        return 'auto'
    if word in ('0', 'off'):
        return 'off'
    if word == 'require':
        return 'require'
    # 1 reads as "on", and on could be either of the two that are not off
    also = "; 1 could mean auto or require, so write the one meant" if word == '1' else ""
    raise ValueError(f"KUDIO_FAST={given!r}: takes auto, off (or 0) or require{also}")


def _loaded():
    global _module
    if _module is _UNSET:
        _module = _load()
    return _module


def _load():
    global _missing
    try:
        import kudio_fast
    except ModuleNotFoundError as e:
        if e.name == 'kudio_fast':
            _missing = ('not installed', None, None)
            return None
        if e.name == 'kudio_fast._kernels' and _pure_wheel():
            # the build without compiled loops, for a platform kudio-fast has
            # none for: the Python is all there is, and nothing is wrong
            version = _installed_version()
            _missing = ('no compiled module', f"the kudio-fast {version} installed is "
                                              f"the build without compiled loops", version)
            return None
        error = e
    except MemoryError:
        raise
    except Exception as e:      # noqa: BLE001 -- said once below
        error = e
    else:
        if getattr(kudio_fast, 'API', None) == API:
            return kudio_fast
        version = getattr(kudio_fast, '__version__', None)
        found = (f"kudio-fast {version or '?'} has interface "
                 f"{getattr(kudio_fast, 'API', None)!r} and this kudio needs {API!r}")
        log.warning("%s; its loops run in Python", found)
        _missing = ('other interface', found, version)
        return None
    # installed and broken: a platform wheel whose compiled module is missing
    # or refused by the loader, or a package it needs not there. One warning
    # and Python, not an error out of every call that would have used it
    found = f"{type(error).__name__}: {error}"
    log.warning("kudio-fast is installed and does not import (%s); "
                "its loops run in Python", found)
    _missing = ('does not import', found, _installed_version())
    return None


def _not_there() -> DependencyError:
    reason, found, version = _missing
    if reason == 'not installed':
        # by its own name: where it has no wheel, kudio[fast] installs nothing
        return DependencyError('kudio-fast', needs=VERSIONS)
    if reason == 'other interface':
        return DependencyError('kudio-fast', needs=VERSIONS,
                               found=version or 'an unknown version')
    return DependencyError('kudio-fast', failed=found)


def _pure_wheel() -> bool:
    """Whether the kudio-fast installed came from a pure-Python wheel: what
    its dist-info's WHEEL file says. A platform wheel short of its compiled
    module, which on Windows an antivirus that quarantines it leaves, or a
    source folder on the path with no dist-info, is not."""
    try:
        from importlib.metadata import distribution
        said = distribution('kudio-fast').read_text('WHEEL') or ''
    except Exception:           # noqa: BLE001 -- no metadata, nothing to go on
        return False
    for line in said.splitlines():
        key, _, value = line.partition(':')
        if key.strip().lower() == 'root-is-purelib':
            return value.strip().lower() == 'true'
    return False


def _installed_version() -> Optional[str]:
    try:
        from importlib.metadata import version
        return version('kudio-fast')
    except Exception:           # noqa: BLE001 -- not installed, or no metadata
        return None
