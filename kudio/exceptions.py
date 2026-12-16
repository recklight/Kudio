# -*- coding: utf-8 -*-
"""Exception hierarchy for kudio.

What goes wrong with a file, a device, a feature, a synthesis run or a missing
extra derives from :class:`KudioError`, so callers can::

    try:
        kudio.file_load(path)
    except kudio.KudioError:
        ...

A wrong argument -- a negative rate, an unknown metric, two signals too
different in length to compare -- raises ``ValueError`` or ``TypeError`` as the
standard library would, and a buffer that waited too long raises
``TimeoutError``. :class:`FeatureError` is a ``ValueError`` as well, so
``except ValueError`` catches what an effect or a measurement refuses along
with what a metric does; ``except KudioError`` catches the first alone.
"""
from __future__ import annotations

__all__ = [
    'KudioError',
    'AudioIOError',
    'UnsupportedFormatError',
    'DeviceError',
    'FeatureError',
    'SynthesisError',
    'DependencyError',
]


class KudioError(Exception):
    """Base class for every error raised by kudio.

    >>> try:
    ...     kudio.file_load('missing.wav')
    ... except kudio.KudioError as e:
    ...     print(type(e).__name__)
    AudioIOError
    """


class AudioIOError(KudioError):
    """Reading or writing an audio file failed. The message names the file
    and the reason; the example under :class:`KudioError` catches one."""


class UnsupportedFormatError(AudioIOError):
    """The file type / dtype is not supported.

    kudio itself does not raise it: a file that cannot be read or decoded
    comes back as a plain :class:`AudioIOError`. Catch that one.
    """


class DeviceError(KudioError, RuntimeError):
    """An audio input/output device could not be opened or configured.

    Also a ``RuntimeError``, so a handler around device code that catches
    ``RuntimeError`` catches it too.

    >>> issubclass(kudio.DeviceError, RuntimeError)
    True
    """


class FeatureError(KudioError, ValueError):
    """A feature, effect, room, channel or enhancement step refused its input
    or its settings: the wrong shape of audio, a parameter out of range, a
    clip too short to frame.

    Also a ``ValueError``, the one a metric raises for input it refuses: which
    of the two a function raises depends on the module it lives in, and a
    caller should not have to know that.

    >>> try:
    ...     kudio.rir(16000, rt60=0)
    ... except ValueError as e:
    ...     print(type(e).__name__)
    FeatureError
    """


class SynthesisError(KudioError):
    """Noisy-data synthesis failed: :class:`kudio.Synthesizer` met an input
    it cannot use, or refused to empty its output folder. The message names
    the file or the folder."""


class DependencyError(KudioError, ImportError):
    """An optional dependency is required for this operation but not installed.

    Also an ``ImportError``. It pickles with its arguments, so one raised in a
    worker process reaches the parent as it was raised.

    :param package: the package's name, as pip installs it.
    :param extra: kudio's extra that brings it, for the install hint; without
        one the hint installs the package itself.
    :param failed: why an installed package would not import; the message
        then says that instead of how to install it.
    :param needs: the versions that will do, as pip writes them, such as
        ``'>=0.2,<0.3'``; without an *extra* the hint asks pip for those.
    :param found: the version installed, where it is none of them.

    >>> print(kudio.DependencyError('pesq', extra='pesq'))
    'pesq' is required for this feature. Install it with: pip install "kudio[pesq]"
    """

    def __init__(self, package: str, extra: str | None = None,
                 failed: str | None = None, needs: str | None = None,
                 found: str | None = None):
        if failed:
            # installed, but it will not import: installing it again is not
            # the cure, what it failed on is
            message = (f"'{package}' is required for this feature, and importing "
                       f"it failed: {failed}")
        else:
            # quoted, or zsh reads the brackets as a file pattern and any shell
            # the > as where to write the output
            if extra:
                hint = f'pip install "kudio[{extra}]"'
            elif needs:
                hint = f'pip install "{package}{needs}"'
            else:
                hint = f"pip install {package}"
            if found:
                message = (f"'{package}' {needs} is required for this feature, and "
                           f"{found} is installed. Install it with: {hint}")
            else:
                message = f"'{package}' is required for this feature. Install it with: {hint}"
        super().__init__(message)
        self.package = package
        self.extra = extra
        self.failed = failed
        self.needs = needs
        self.found = found

    def __reduce__(self):
        # Rebuilt from its arguments, so one raised in a worker process
        # (Synthesizer, map_waves) reaches the parent as it was raised.
        # Exception's own pickling hands the message back to __init__, which
        # would take it for the package's name.
        return type(self), (self.package, self.extra, self.failed, self.needs, self.found)
