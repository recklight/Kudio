# -*- coding: utf-8 -*-
"""A path given as ''.

``Path('')`` is ``.``, the folder the program runs in, so a path left empty,
an unset variable or a blank field, would read that folder or write into it,
and a check such as ``if out:`` would take it for no path at all. Every call
that takes a path refuses it instead, in the words it uses for a file that is
not there.
"""
from __future__ import annotations

import errno
import numbers
import os
from pathlib import Path, PurePath
from typing import Any, Optional

#: what is said in place of the path
EMPTY = "'' (the path is empty)"


#: what a path, or a list of them, is said to be where an integer is refused
A_PATH = "a path, a str or os.PathLike"
PATHS = "a path, a str or os.PathLike, or a list of them"
SOURCE = "a path, a str or os.PathLike, or an array of samples"
SET = "a folder, a list file, or a dict from id to path"


def given_path(value: Any, name: str, where: str, what: str = A_PATH) -> Any:
    """*value*, given to *where* as a path, as *where* reads it.

    An integer, True and False among them, is a TypeError: ``open()`` and
    soundfile take one for a file descriptor, and ``load_manifest(3)`` read
    the file the caller had open on descriptor 3 as a manifest and closed
    it. An ``os.PathLike`` that is not a pathlib path comes back as
    ``os.fspath()`` gives it, in a list or a tuple as well: nine entries took
    one for text, and ``file_load`` of an ``os.scandir`` entry looked for a
    file named ``<DirEntry 'a.wav'>``.
    """
    if isinstance(value, numbers.Integral):
        raise TypeError(f"{where}(): {name} is {what}, got {type(value).__name__} "
                        f"{value}")
    if isinstance(value, (list, tuple)) and any(_foreign(item) for item in value):
        plain = [os.fspath(item) if _foreign(item) else item for item in value]
        return plain if isinstance(value, list) else tuple(plain)
    return os.fspath(value) if _foreign(value) else value


def _foreign(value: Any) -> bool:
    """An ``os.PathLike`` other than a pathlib path."""
    return isinstance(value, os.PathLike) and not isinstance(value, PurePath)


def empty(path: Any) -> bool:
    """Is *path* the empty string? No ``Path`` is: ``Path('')`` is ``.``."""
    return isinstance(path, (str, bytes)) and len(path) == 0


def file_in_the_way(folder: Any) -> Optional[Path]:
    """The file standing where *folder*, or a folder above it, would have to
    be made: ``notes`` for ``notes/out`` when ``notes`` is a file. None when
    there is none. The system says this in its own words, and on Windows in
    the language it is set to: ``[WinError 183]``."""
    path = Path(folder)
    for part in (path, *path.parents):
        if part.exists():
            return None if part.is_dir() else part
    return None


def no_such_file(path: Any) -> None:
    """FileNotFoundError for an empty *path*, as the system raises one for a
    file that is not there. Opened as it is, '' is the folder this runs in,
    which Windows answers with PermissionError and Linux with the error of a
    missing file."""
    if empty(path):
        raise FileNotFoundError(errno.ENOENT, f"No such file or directory: {EMPTY}")
