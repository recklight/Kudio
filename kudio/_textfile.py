# -*- coding: utf-8 -*-
"""Writing a manifest, a label file, a config or a table in one piece.

Opening a file for writing empties it. A value JSON or YAML has no form for,
met with the first rows already written, leaves half a manifest where a whole
one was, so the text is finished first. A full disk or a program that is
stopped does the same, so it is written beside the file that is there and
takes its place when it is whole.
"""
from __future__ import annotations

import contextlib
import errno
import os
import stat
from pathlib import Path, PurePath
from typing import Any, Iterator, Optional, Union

import numpy as np


def plain(value: Any) -> Any:
    """A numpy number as Python's own and a path as its text, with forward
    slashes; anything else as it came.

    A time is often measured and a path globbed, and JSON and YAML know
    neither ``np.float32`` nor ``Path``.
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    # not .item(), which hands a np.longdouble back as it is
    for numpys, pythons in ((np.bool_, bool), (np.integer, int),
                            (np.floating, float), (np.str_, str)):
        if isinstance(value, numpys):
            return pythons(value)
    if isinstance(value, PurePath):
        return value.as_posix()
    return value


@contextlib.contextmanager
def said(path: Union[str, PurePath], what: str, verb: str) -> Iterator[None]:
    """The system's refusal to open *path*, said the way an audio file's is:
    which file, and why.

    A folder is said to be one on every system. Windows answers it with
    PermissionError and Linux with IsADirectoryError; it is raised as the
    second on both. A file that is not there keeps the system's
    FileNotFoundError, which says as much."""
    try:
        yield
    except (IsADirectoryError, PermissionError) as e:
        if os.path.isdir(path):
            raise IsADirectoryError(f"Could not {verb} {what}: {path} (it is a folder, "
                                    f"not a file)") from e
        if isinstance(e, PermissionError):
            raise PermissionError(f"Could not {verb} {what}: {path} "
                                  f"({e.strerror or 'permission denied'})") from e
        raise


def in_the_way(path: Union[str, PurePath], what: str) -> None:
    """NotADirectoryError, said as :func:`said` says the rest, when a file
    stands where the folder of *path* would have to be."""
    from kudio._paths import file_in_the_way
    blocker = file_in_the_way(Path(path).parent)
    if blocker is not None:
        raise NotADirectoryError(f"Could not write {what}: {path} ({blocker} is a file, "
                                 f"not a folder)")


def write(path: Union[str, PurePath], text: str, newline: Optional[str] = None,
          what: str = 'file') -> None:
    """*text* to *path* in UTF-8, as :func:`put` puts it there, its lines ended
    the way ``open()`` ends them for *newline*. Text UTF-8 cannot hold, a lone
    surrogate out of a file name say, is refused before anything is touched."""
    if newline is None:
        text = text.replace("\n", os.linesep)
    put(path, text.encode("utf-8"), what)


def put(path: Union[str, PurePath], data: bytes, what: str = 'file') -> None:
    """*data* to *path*, with its folder made first. *what* the file is,
    ``'label file'``, is what a refusal to open it calls it.

    It takes the place of the file there the way a wave file of
    :func:`kudio.save_wave` does, once it is whole and on the disk: a name can
    get there before what is in the file, and a machine that loses power in
    between would come back with an empty one."""
    from kudio.core.io import _put_in_place

    def whole(name: str) -> None:
        with open(name, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError as e:
                # what has no disk to go to, a pipe say, or no such call.
                # Windows says EBADF whatever the reason
                if e.errno not in (errno.EINVAL, errno.EBADF):
                    raise

    in_the_way(path, what)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with said(path, what, 'write'):
        if _stays(path):
            whole(str(path))
        else:
            _put_in_place(path, '', whole)


def _stays(path: Union[str, PurePath]) -> bool:
    """Whether *path* has to be written where it is: a pipe or a device, the
    file this program prints to, which would go on printing into the one that
    was replaced, a file in a folder that takes no new ones, or 10:30.txt,
    which on Windows is a stream of the file 10 and cannot be moved to."""
    if os.name == 'nt' and ':' in os.path.basename(path):
        return True
    try:
        there = os.stat(path)
    except OSError:
        return False
    if not stat.S_ISREG(there.st_mode):
        return True
    for fd in (1, 2):
        with contextlib.suppress(OSError):
            if os.path.samestat(os.fstat(fd), there):
                return True
    return not os.access(os.path.dirname(os.path.realpath(path)), os.W_OK)
