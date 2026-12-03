# -*- coding: utf-8 -*-
"""Writing a manifest, a label file or a config in one piece.

Opening a file for writing empties it. A value JSON or YAML has no form for,
met with the first rows already written, leaves half a manifest where a whole
one was, so the text is finished first and the file opened last.
"""
from __future__ import annotations

import contextlib
import os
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
          parents: bool = False, what: str = 'file') -> None:
    """*text* to *path* in UTF-8, with its folder made first if *parents*.
    Text UTF-8 cannot hold, a lone surrogate out of a file name say, is refused
    before either is touched. *what* the file is, ``'label file'``, is what a
    refusal to open it calls it."""
    text.encode("utf-8")
    in_the_way(path, what)
    if parents:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    with said(path, what, 'write'), open(path, "w", encoding="utf-8", newline=newline) as fh:
        fh.write(text)
