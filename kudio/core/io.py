# -*- coding: utf-8 -*-
"""Audio file I/O: path resolution, loading and saving of wave files."""
from __future__ import annotations

import contextlib
import contextvars
import errno
import itertools
import logging
import math
import numbers
import os
import re
import secrets
import shutil
import stat
import struct
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO, RawIOBase
from pathlib import Path, PurePath
from typing import (Any, BinaryIO, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence,
                    Tuple, Union)

import numpy as np
import soundfile as sf

from kudio._numbers import flag, within
from kudio._paths import EMPTY, PATHS, SOURCE, empty, file_in_the_way, given_path
from kudio._progress import tqdm
from kudio._samples import as_float, channels_last, fits, in_float32, layout_known, real_samples
from kudio.core._policy import called_as, give, warn
from kudio.exceptions import AudioIOError, DependencyError

__all__ = [
    'check_path',
    'check_file',
    'check_input',
    'save_wave',
    'file_load',
    'load_wave',
    'load_waves',
    'copy_waves',
    'AudioInfo',
    'audio_info',
    'ConvertResult',
    'convert_folder',
    'LoadAudio',
]

log = logging.getLogger(__name__)

WAVE_SUFFIX = '.wav'
PathLike = Union[str, PurePath]


def check_path(path: PathLike, exist_ok: bool = False, sep: str = '') -> str:
    """Return *path* if nothing is there yet, otherwise the first free variant
    with a number added: ``runs/exp`` gives ``runs/exp2``, then ``runs/exp3``.

    Meant for a run's output folder, so that a second run does not write into
    the first one's. Nothing is created; make the folder right after asking.

    :param path: the folder, or file, wanted.
    :param exist_ok: hand back *path* even when it exists. False by default.
    :param sep: put between the name and the number, ``"_"`` for
        ``runs/exp_2``. Nothing by default.
    :returns: the path to use, as a string.
    :raises ValueError: for an empty *path*, and an *exist_ok* that is not
        True or False.

    >>> from pathlib import Path
    >>> Path("runs/exp").mkdir(parents=True)
    >>> Path(kudio.check_path("runs/exp")).as_posix()
    'runs/exp2'
    >>> Path(kudio.check_path("runs/exp", sep="_")).as_posix()
    'runs/exp_2'
    """
    path = given_path(path, 'path', 'check_path')
    exist_ok = flag(exist_ok, 'exist_ok', 'check_path', ValueError)
    if empty(path):
        raise ValueError(f"check_path(): path={EMPTY}")
    path = Path(path)
    if exist_ok or not path.exists():
        return str(path)
    # listed rather than globbed: a name holding [ or * is a glob pattern,
    # and runs/exp[1] missed its own runs/exp[1]2 and handed it back
    pattern = re.compile(rf"{re.escape(path.name)}{re.escape(sep)}(\d+)")
    siblings = path.parent.iterdir() if path.parent.exists() else []
    indices = [int(m.group(1)) for m in (pattern.fullmatch(p.name) for p in siblings) if m]
    n = max(indices) + 1 if indices else 2
    while Path(f"{path}{sep}{n}").exists():
        n += 1
    return f"{path}{sep}{n}"


#: Containers a caller may name instead of ``.wav``. Their suffix is an
#: extension and gets replaced, because ``clip.flac`` is asking for
#: ``clip.wav``. Anything else -- ``take.v2``, ``session.2026-10-11`` -- is
#: part of the name and keeps it.
_AUDIO_SUFFIXES = frozenset((
    '.wav', '.wave', '.flac', '.mp3', '.m4a', '.aac', '.ogg', '.oga', '.opus',
    '.aiff', '.aifc', '.aif', '.au', '.snd', '.caf', '.w64', '.sph', '.pcm',
    '.raw',
))


def _as_wave_path(path: Path) -> Path:
    """*path* ending in ``.wav``, with the rest of its name left alone.

    ``with_suffix`` cannot tell an extension from a dotted name, so it reads
    ``take.v2`` as a stem plus an extension and hands back ``take.wav`` --
    which is a *different* recording. Only a real container suffix is
    replaced; everything else gets ``.wav`` appended.
    """
    if path.suffix.lower() in _AUDIO_SUFFIXES:
        return path.with_suffix(WAVE_SUFFIX)
    return path.parent / (path.name + WAVE_SUFFIX)


def _free_wave_path(path: Path, sep: str = '') -> Path:
    """A sibling of *path* that nothing occupies: ``rec.wav`` -> ``rec2.wav``.

    The counter is joined onto the stem and the suffix put back by hand.
    Numbering through ``with_suffix`` instead turned the candidate
    ``take.v22`` into ``take.wav``, so a folder holding ``take.wav`` and
    ``take.v2.wav`` lost the first of them to the second -- in the mode whose
    whole job is to leave existing files alone.

    The highest index already in the folder is where the search starts, not
    where it ends: it says nothing about the names between it and *path*, and
    a sibling may have appeared since the glob. Every candidate is tested
    before it is handed back, so the name the caller gets really is free.
    """
    stem, suffix = path.stem, path.suffix
    pattern = re.compile(rf"{re.escape(stem)}{re.escape(sep)}(\d+)")
    existing = path.parent.iterdir() if path.parent.exists() else []
    indices = [int(m.group(1)) for m in
               (pattern.fullmatch(p.stem) for p in existing) if m]
    n = max(indices) + 1 if indices else 2
    while True:
        candidate = path.parent / f"{stem}{sep}{n}{suffix}"
        if not candidate.exists():
            return candidate
        n += 1


def check_file(file_dir: PathLike, rename: bool = True, sep: str = '') -> str:
    """Normalize an output wave path: force the ``.wav`` suffix, create parent
    directories, and (optionally) rename to avoid overwriting an existing file.

    A folder becomes ``<folder>/unknown.wav``. A path ending in a separator is
    taken as a folder even before it exists: ``Path`` drops the trailing
    slash, so ``"newdir/"`` would otherwise come back as ``newdir.wav``.

    :param file_dir: the file wanted. An audio suffix such as ``.flac`` is
        replaced by ``.wav``; anything else after a dot is part of the name.
    :param rename: hand back the next free name, ``take2.wav``, when the file
        exists. True by default; False keeps the name and logs a warning that
        the file will be overwritten.
    :param sep: put between the name and the number, ``"_"`` for
        ``take_2.wav``. Nothing by default.
    :returns: the ``.wav`` path to write, as a string. Its folder exists; the
        file is not created.
    :raises ValueError: for an empty *file_dir*, and a *rename* that is not
        True or False.

    >>> kudio.save_wave("take.wav", np.zeros(160), 16000)
    >>> kudio.check_file("take.wav")
    'take2.wav'
    >>> kudio.check_file("take.wav", rename=False)
    'take.wav'
    >>> kudio.check_file("new.flac")
    'new.wav'
    """
    file_dir = given_path(file_dir, 'file_dir', 'check_file')
    rename = flag(rename, 'rename', 'check_file', ValueError)
    if empty(file_dir):
        raise ValueError(f"check_file(): file_dir={EMPTY}")
    spelled = str(file_dir)
    file_dir = Path(file_dir)
    if file_dir.is_dir() or spelled.endswith(('/', '\\')):
        file_dir = file_dir / 'unknown'
    file_dir = _as_wave_path(file_dir)
    if file_dir.exists():
        log.info("File already exists: %s", file_dir)
        if rename:
            file_dir = _free_wave_path(file_dir, sep)
            log.info("Renamed to: %s", file_dir)
        else:
            log.warning("Existing file will be overwritten: %s", file_dir)
    _no_file_in_the_way(file_dir)
    file_dir.parent.mkdir(exist_ok=True, parents=True)
    return str(file_dir)


def _no_file_in_the_way(path) -> None:
    """AudioIOError, before anything is worked out, when a file stands where
    the folder of *path* would have to be made."""
    blocker = file_in_the_way(Path(path).parent)
    if blocker is not None:
        raise AudioIOError(f"Could not write audio file: {path} ({blocker} is a file, not a "
                           f"folder)")


def _output_folder(dst, where: str) -> None:
    """Refuse a *dst* no folder can be made at, before the first file is read."""
    if empty(dst):
        raise ValueError(f"{where}(): dst={EMPTY}")
    if not isinstance(dst, (str, os.PathLike)):
        raise ValueError(f"{where}(): dst is the folder to write into, a path, got "
                         f"{type(dst).__name__}")
    if os.path.exists(dst) and not os.path.isdir(dst):
        raise ValueError(f"{where}(): dst={str(dst)!r} is a file; the files are "
                         f"written into a folder")
    blocker = file_in_the_way(dst)
    if blocker is not None:
        raise ValueError(f"{where}(): dst={str(dst)!r} cannot be made: {blocker} is a "
                         f"file, not a folder")


def _source_there(src, where: str, name: str = 'src') -> None:
    """AudioIOError for a *src* given as one path that is not there: it is a
    name that is wrong, not a folder without audio in it."""
    if isinstance(src, (str, os.PathLike)) and not os.path.exists(src):
        raise AudioIOError(f"{where}(): {name} {str(src)!r} does not exist")


def _progress(progress, where: str) -> None:
    """Refuse a *progress* that cannot be called, before a file is written: it
    was called after the first one, which stayed behind."""
    if progress is not None and not callable(progress):
        raise ValueError(f"{where}(): progress is a function, progress(done, total, path), "
                         f"or None, got {type(progress).__name__}")


def check_input(input: Any) -> Tuple[List[Path], List[Any]]:
    """Recursively collect ``.wav`` files from *input*.

    ``input`` may be a file path, a directory, a ``.txt`` file containing one
    path per line, or a (nested) list/tuple of any of those.

    Returns ``(right_list, wrong_list)`` where ``right_list`` holds resolved
    ``.wav`` paths and ``wrong_list`` everything that could not be resolved.

    The suffix test ignores case, so a recorder's ``ZOOM0001.WAV`` counts
    whether it is named directly, listed, or found in a folder -- and a folder
    collects the same files on Windows as on Linux, where a plain
    ``rglob("*.wav")`` would not. A ``.txt`` list is read as UTF-8 (a BOM is
    fine), and relative paths in it resolve against the working directory.

    A folder leaves out the files whose names start with a dot, as
    :func:`kudio.score_dataset` does: macOS writes a ``._take.wav`` beside each
    file it copies to a drive of another kind, 4 KB of Finder's data that no
    program reads as audio. A file named on its own or in a list is taken.

    :raises ValueError: for an array, whose truth numpy will not say; the names
        in one go as a list.

    >>> kudio.save_wave("raw/a.wav", np.zeros(160), 16000)
    >>> kudio.save_wave("raw/sub/b.wav", np.zeros(160), 16000)
    >>> files, rejected = kudio.check_input(["raw", "missing.wav"])
    >>> [f.as_posix() for f in files], rejected
    (['raw/a.wav', 'raw/sub/b.wav'], ['missing.wav'])
    """
    input = given_path(input, 'input', 'check_input', PATHS)
    right_list: List[Path] = []
    wrong_list: List[Any] = []
    if isinstance(input, np.ndarray):
        raise ValueError(f"check_input(): takes a path, or a list of them, and got an array "
                         f"of shape {input.shape}; for the names in one, pass it as a list")
    if isinstance(input, (list, tuple)):
        for item in input:
            if isinstance(item, numbers.Integral):
                raise TypeError(f"check_input(): a list of paths holds "
                                f"{type(item).__name__} {item}")
            r, w = check_input(item)
            right_list.extend(r)
            wrong_list.extend(w)
    elif input and isinstance(input, (str, PurePath)):
        input = Path(input)
        if input.is_file():
            if input.suffix.lower() == '.txt':
                text = input.read_text(encoding='utf-8-sig')
                lines = [x.strip() for x in text.strip().splitlines() if x.strip()]
                for item in lines:
                    r, w = check_input(item)
                    right_list.extend(r)
                    wrong_list.extend(w)
            elif input.suffix.lower() == WAVE_SUFFIX:
                right_list.append(input)
            else:
                wrong_list.append(str(input))
        elif input.is_dir():
            right_list.extend(sorted(p for p in input.rglob('*')
                                     if p.suffix.lower() == WAVE_SUFFIX
                                     and not p.name.startswith('.') and p.is_file()))
        else:
            wrong_list.append(str(input))
    else:
        wrong_list.append(input)
    return right_list, wrong_list


def _abspath(path: PathLike) -> Path:
    # textual, like os.path.abspath: '..' is folded away rather than kept, so
    # two spellings of one folder compare equal without touching the disk
    return Path(os.path.abspath(str(path)))


def _real(path: PathLike) -> Path:
    # every link on the way followed, junctions included, as
    # Synthesizer._check_clearable compares its out_path
    return Path(os.path.realpath(str(path)))


def _not_into_itself(src: Any, dst: PathLike, where: str) -> None:
    """Refuse a *dst* that is the folder *src* itself, as it is spelled or
    where a junction or a symbolic link on the way leads: every file in it
    would be left out as one the run writes, or, read before the run wrote
    into the same folder, would get its output beside it, and with
    ``overwrite=True`` in its place."""
    if not (isinstance(src, (str, os.PathLike)) and os.path.isdir(src)):
        return
    if _abspath(src) == _abspath(dst):
        raise ValueError(f"{where}(): dst is src itself, {dst}; the files written would "
                         f"land on the ones read. Write to another folder")
    if _real(src) == _real(dst):
        raise ValueError(f"{where}(): dst is src itself, {dst} leads to {_real(dst)} as "
                         f"{src} does; the files written would land on the ones read. "
                         f"Write to another folder")


def _within(folder: PathLike) -> Callable[[PathLike], bool]:
    """A test of whether a path lies inside *folder*, either of them as it is
    spelled or where the links on the way lead."""
    @lru_cache(maxsize=None)
    def real(place: str) -> Path:
        return _real(place)

    outs = {_abspath(folder), _real(folder)}

    def inside(f: PathLike) -> bool:
        path = _abspath(f)
        places = [path.parent, real(str(path.parent))]
        if os.path.islink(path):
            places.append(_real(path).parent)
        return any(out == p or out in p.parents for out in outs for p in places)

    return inside


def _holds(folder: PathLike, place: PathLike) -> bool:
    """Whether the folder *place* lies inside *folder*, either of them as it is
    spelled or where the links on the way, its own included, lead."""
    outer = {_abspath(folder), _real(folder)}
    inner = {_abspath(place), _real(place)}
    return any(o in p.parents for o in outer for p in inner)


def _walked(given: Any) -> List[Path]:
    """The folders in *given* that check_input walks for files."""
    if isinstance(given, (list, tuple)):
        return [folder for item in given for folder in _walked(item)]
    if isinstance(given, (str, PurePath)) and str(given) and Path(given).is_dir():
        return [Path(given)]
    return []


def _not_in_dst(files: List[Path], src: Any, dst: PathLike, where: str) -> List[Path]:
    """*files* less those inside *dst*, as it is spelled or where its links
    lead: a dst inside src would be collected on the next run and processed
    again, one folder deeper each time. Refuse when that leaves none."""
    inside = _within(dst)
    kept = [f for f in files if not inside(f)]
    if not kept and files:
        raise AudioIOError(f"{where}(): the {len(files)} file(s) of {src!r} all lie "
                           f"in dst, {dst}, which it writes to; write somewhere else")
    return kept


def _common_root(files: Sequence[PathLike]) -> Optional[Path]:
    """The deepest folder holding every one of *files*, or ``None`` if none
    does (files on two Windows drives)."""
    if not files:
        return None
    try:
        return Path(os.path.commonpath([str(_abspath(f).parent) for f in files]))
    except ValueError:
        return None


def _source_root(src: Any, files: Sequence[PathLike],
                 root: Optional[PathLike] = None, *,
                 where: str = 'convert_folder') -> Optional[Path]:
    """Where the folder layout of *files* is measured from.

    An explicit *root* wins and must hold every file. Otherwise a folder input
    is its own root, and anything else -- a list, a ``.txt`` manifest -- is
    measured from the folder the files have in common, so that two files
    called ``sx133.wav`` by two different talkers stay two files.
    """
    if root is not None:
        base = _abspath(root)
        for f in files:
            try:
                _abspath(f).relative_to(base)
            except ValueError:
                raise ValueError(f"{where}(): {f} is not inside root={str(root)!r}") \
                    from None
        return Path(root)
    if isinstance(src, (str, PurePath)) and Path(src).is_dir():
        return Path(src)
    return _common_root(files)


def _relative(path: PathLike, root: Optional[PathLike]) -> Path:
    """*path* below *root*, or just its name when there is no root."""
    if root is None:
        return Path(Path(path).name)
    return _abspath(path).relative_to(_abspath(root))


def _check_rate(value: Any, name: str = 'sr', optional: bool = False,
                whole: bool = True, *, where: str) -> Any:
    """*value* as an int -- or, for a rate that need not be *whole*, as the
    float it is -- or a ValueError naming the argument it was passed as.

    Headers, configs and numpy hand rates out as 16000.0, np.int32(16000) or a
    0-d array, so a number of any type passes, and None where the argument is
    *optional*. ``True`` equals 1 and is refused by type: taken as a rate of
    1 Hz it makes two samples of two seconds of audio.
    """
    if value is None and optional:
        return None
    number = value.item() if isinstance(value, np.ndarray) and value.ndim == 0 else value
    # float() would read '16000' too, and text has no __float__; a complex
    # number of numpy's does, and drops its imaginary part
    if hasattr(number, '__float__') and not isinstance(
            number, (bool, np.bool_, complex, np.complexfloating, np.ndarray)):
        try:
            rate = float(number)
        except (TypeError, ValueError, OverflowError):
            rate = math.nan
        if 0 < rate < math.inf:
            if rate.is_integer():
                return int(rate)
            if not whole:
                return rate
    raise ValueError(f"{where}(): {name} must be a positive "
                     f"{'whole ' if whole else ''}rate{' or None' if optional else ''}, "
                     f"got {value!r}")


class _Unread(Exception):
    """A file that could not be read. The text is the reason, which the caller
    puts in an error of its own together with the path."""


def _nothing_to_read(path: PathLike) -> Optional[str]:
    """Why there is nothing at *path* to decode, or None when there is.

    Asked before any decoder is: libsndfile says "System error" for a missing
    file and for a folder alike.
    """
    try:
        found = os.stat(str(path))
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return "no such file"              # ValueError: a null in the name
    except OSError as e:
        return e.strerror or type(e).__name__
    if stat.S_ISDIR(found.st_mode):
        return "it is a folder, not a file"
    # only a regular file says how long it is; a pipe says 0 and may hold audio
    if stat.S_ISREG(found.st_mode) and not found.st_size:
        return "the file is empty, 0 bytes"
    return None


#: libsndfile's SF_ERR_UNRECOGNISED_FORMAT, SF_ERR_SYSTEM,
#: SF_ERR_UNSUPPORTED_ENCODING and SFE_BAD_FILE
_UNRECOGNISED, _SYSTEM, _UNSUPPORTED, _BAD_FILE = 1, 2, 4, 7


def _left_to_ffmpeg(error: BaseException, path: PathLike) -> Optional[str]:
    """How a message puts it that soundfile does not read *path*, when that is
    for ffmpeg to try; None when soundfile's refusal stands.

    Two refusals are not about the file: the format is not known, or the
    encoding not supported. Any other one is: from a damaged FLAC ffmpeg hands
    back as much as it can, and does not say how much that was.

    An extension of .mp3 is all libsndfile needs to take a file it does not
    recognise for MP3. Finding no frame in it, it says that the file does not
    exist or is a pipe.
    """
    code = error.code if isinstance(error, sf.LibsndfileError) else None
    if code == _UNSUPPORTED:
        return "soundfile does not support the encoding"
    if code == _UNRECOGNISED or (code == _BAD_FILE and Path(path).suffix.lower() == '.mp3'):
        return "soundfile does not recognise the format"
    return None


def _not_valid(error: BaseException, path: PathLike) -> Optional[str]:
    """That *path* is not a valid file of the format its name says, with
    soundfile's reason, when that format is one soundfile reads; None for any
    other, and for an encoding soundfile lacks, which ffmpeg may well have.

    ffmpeg still gets a try at such a file, since it reads one with the wrong
    extension, but installing it is no advice for a .wav that holds text.
    """
    from kudio.core.dataset_score import _audio_suffixes
    suffix = Path(path).suffix.lower()
    code = error.code if isinstance(error, sf.LibsndfileError) else None
    if code == _UNSUPPORTED or suffix not in _audio_suffixes():
        return None
    # for this one libsndfile's own words are that the file does not exist
    why = ("soundfile found no MP3 frame in it" if code == _BAD_FILE else
           _reason(error, path))
    return f"it is not a valid {suffix} file: {why}"


#: the extensions of a format that starts with a header, whose file without
#: one libsndfile reads as RAW rather than refuse: Sun's old headerless .au
#: was 8 kHz mu-law, so a text file named .au comes back as noise
_HEADED = {'.au': 'AU', '.snd': 'AU'}


def _headerless(path: PathLike, fmt: str) -> Optional[str]:
    """Why *path* is no audio, when it is named as a format with a header and
    libsndfile found none and took it for RAW; None otherwise."""
    suffix = Path(path).suffix.lower()
    if suffix in _HEADED and fmt == 'RAW':
        return (f"there is no {_HEADED[suffix]} header at its start, so it is not a valid "
                f"{suffix} file; libsndfile would read it as 8 kHz mu-law without one")
    return None


def _reason(error: BaseException, path: PathLike) -> str:
    """What stopped *path* from being read, for the brackets at the end of the
    message: the text of *error*, or its type when it has none.

    libsndfile's "System error" is all it says of a file that is there and
    will not open, so the operating system is asked what it has against it.
    """
    if isinstance(error, sf.LibsndfileError) and error.code == _SYSTEM:
        try:
            with open(str(path), 'rb'):
                pass
        except OSError as e:
            return e.strerror or type(e).__name__
    # nobody who reads a file at another rate has called resample
    return str(error).removeprefix('resample(): ') or type(error).__name__


# What libsndfile leaves -- AAC in m4a, mp4, 3gp or on its own, WebM, AMR, WMA,
# ALAC -- goes through audioread, which runs ffmpeg or, on a Mac, Core Audio. It
# is imported here and not at the top: a machine that reads WAV needs neither,
# and neither comes with kudio.

def _decoders(refused: str) -> list:
    """What audioread can decode with on this machine."""
    try:
        import audioread
        for fresh in (False, True):
            # its own WAV, AIFF and AU reader is left out: those are
            # libsndfile's, and it has already turned the file down
            found = [backend for backend in audioread.available_backends(flush_cache=fresh)
                     if backend.__name__ != 'RawAudioFile']
            if found:
                return found
            # audioread looks once and remembers; ffmpeg may be on the PATH by now
    except ImportError as e:
        if isinstance(e, ModuleNotFoundError) and e.name == 'audioread':
            raise _Unread(f"{refused}. Such a file is decoded with audioread and ffmpeg, "
                          f"and audioread is not installed. Install it with: "
                          f"pip install \"kudio[compressed]\"") from e
        raise _Unread(f"{refused}. Such a file is decoded with audioread, which cannot be "
                      f"imported: {e}") from e
    raise _Unread(f"{refused}. Such a file is decoded with ffmpeg, and audioread found "
                  f"none: install ffmpeg and put it on the PATH")


def _warn_decoded(path: PathLike, error: BaseException, seconds: float,
                  header: float, counted: bool = True) -> None:
    """Say so when a file soundfile refused with *error* may not be what it
    seems, now that audioread has read it.

    One named as a format soundfile reads, and not recognised by it, is damaged
    or has the wrong extension; ffmpeg reads both, and of a FLAC that lost its
    beginning it hands back the rest. And ffmpeg decodes as far as a file goes
    and reports no error: half of an m4a made for streaming, or of a WebM, is
    half the clip. Only containers that store how long they are can be held to
    it. For a bare AAC or AMR stream ffmpeg guesses from the bit rate.
    """
    from kudio.core.dataset_score import _audio_suffixes
    suffix = Path(path).suffix.lower()
    if error.code != _UNSUPPORTED and suffix in _audio_suffixes():
        made = (f"ffmpeg decoded {seconds:.2f} s of it" if counted else
                f"ffmpeg reads {seconds:.1f} s off its header")
        warn(f"{path}: soundfile does not recognise it as the {suffix} file its name says, "
             f"and {made}. The file is damaged, or its extension is wrong.")
        return
    with open(str(path), 'rb') as f:
        head = f.read(8)
    stored = head[4:8] == b'ftyp' or head[:4] == b'\x1aE\xdf\xa3'     # MP4, Matroska
    # the header's figure comes rounded down to a tenth of a second
    if counted and stored and header - seconds > 0.1:
        warn(f"{path}: {seconds:.2f} s could be decoded of the {header:.1f} s in its "
             f"header. The file is cut short or damaged, unless it is a video whose "
             f"sound ends early.")


#: The lengths of samples that are none, from the first to the last. A program that streams
#: its output writes a header before it knows the length and cannot go back to it. sox leaves
#: 0x7FFFF000 in a WAV and 0x7F000000 in an AIFF, both rounded down to whole blocks, and
#: ffmpeg 0xFFFFFFFF in a WAV. The ranges are wider, for a program that takes the header off
#: the largest number there is, with a sign or without.
_STREAMED = ((0x7F000000, 0x7F000000), (0x7FFFF000, 0x80000FFF), (0xFFFFF000, 0xFFFFFFFF))

#: the numbers a WAV has for PCM, float, the two G.711 codes and what names one of those further
#: on: its other encodings are codecs
_WAV_WHOLE = (1, 3, 6, 7, 0xFFFE)
#: the names an AIFF-C has for whole numbers of as many bits as its header says. The last two
#: are in24 and in32 the other way round, as libsndfile spells them
_AIFF_WHOLE = (b'NONE', b'twos', b'sowt', b'in24', b'in32', b'42n1', b'23ni')
#: the bytes of a sample in its other encodings, but for the codecs, and by the number of an AU
_AIFF_WIDTHS = {b'raw ': 1, b'ulaw': 1, b'ULAW': 1, b'alaw': 1, b'ALAW': 1, b'fl32': 4,
                b'FL32': 4, b'fl64': 8, b'FL64': 8}
_AU_WIDTHS = {1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 6: 4, 7: 8, 27: 1}

#: the chunks looked through for the samples of a file, which has a dozen
_MOST_CHUNKS = 4096


class _Samples(NamedTuple):
    """The samples of a file as its header has them, all lengths in bytes."""
    #: how long the header says they are, None where it says that it does not know
    told: Optional[int]
    #: how much there is from where they begin to the end of the file
    there: int
    #: what a second of them takes, and a block; 0 where that is not known
    per_second: float = 0
    block: int = 0
    #: a header that gives `there` for their length, where libsndfile would not read them by the
    #: one they have, and how many bytes of the file it stands for
    head: Optional[bytes] = None
    skip: int = 0


def _samples(path: PathLike) -> Optional[_Samples]:
    """What the header of a WAV, RF64, AIFF, AU or CAF says of the samples; None for any other
    file, and for one that is too broken to say.

    A program that is stopped before it can go back to its header leaves 0 there for their
    length, and libsndfile then reads none of them, however many follow."""
    if not stat.S_ISREG(os.stat(str(path)).st_mode):                # a pipe is read by now
        return None
    with open(str(path), 'rb') as f:
        start = f.read(12)
        if start[8:] == b'WAVE' and start[:4] in (b'RIFF', b'RF64'):
            return _riff_samples(f, start[:4])
        if start[8:] in (b'AIFF', b'AIFC') and start[:4] == b'FORM':
            return _aiff_samples(f, start[8:])
        if start[:4] in (b'.snd', b'dns.') and len(start) == 12:
            return _au_samples(f, start)
        if start[:4] == b'caff' and len(start) == 12:
            f.seek(8)
            return _caf_samples(f, start[:8])
    return None


def _chunks(f: BinaryIO, layout: str, pad: int = 2) -> Iterator[Tuple[bytes, int, bytes]]:
    """The name, the length and the eight bytes or more that give them of each chunk from here
    on, with the file at what is in it. They begin at multiples of *pad*."""
    for _ in range(_MOST_CHUNKS):
        chunk = f.read(struct.calcsize(layout))
        if len(chunk) < struct.calcsize(layout):
            return
        name, length = struct.unpack(layout, chunk)
        start, left = f.tell(), _left(f)
        yield name, length, chunk
        length += length % pad
        # Windows goes past the end and reads nothing there. For Linux a seek past the largest
        # file the disk can have, 4 GB on FAT32, is an error
        if not 0 <= length < left:
            return
        f.seek(start + length)


def _told(length: int, block: int) -> Optional[int]:
    return None if any(first - block < length <= last for first, last in _STREAMED) else length


def _left(f: BinaryIO) -> int:
    return os.fstat(f.fileno()).st_size - f.tell()


def _only_chunks(f: BinaryIO, layout: str, pad: int = 2) -> bool:
    """Is what is left of the file whole chunks, one after the other? A file without samples
    may have the name of a program behind them. The names have to be letters: digital silence
    is chunks as well, each with four 0 for its name and 0 for its length."""
    here, end = f.tell(), f.tell() + _left(f)
    at = here
    for name, length, _ in _chunks(f, layout, pad):
        if not all(32 <= letter < 127 for letter in name) or length < 0:
            break
        at = f.tell() + length + length % pad
    f.seek(here)
    return at in (end, end + 1)                       # the last byte that fills up may be missing


def _goes_on(f: BinaryIO, length: int, block: int, layout: str) -> bool:
    """Is there sound behind a *length* that is none? libsndfile reads as much and no more: 2 GB
    of what sox wrote to a pipe, 4 GB of what ffmpeg did, and nothing where it is 0. A recorder
    that begins a new file at 2 GB has nothing but chunks there."""
    here = f.tell()
    if _left(f) <= length or length and _told(length, block) is not None:
        return False
    f.seek(here + length + length % 2)
    chunks = _only_chunks(f, layout)
    f.seek(here)
    return not chunks


def _riff_samples(f: BinaryIO, form: bytes) -> Optional[_Samples]:
    kept, long, per_second, block, tag = b'', None, 0, 0, 0
    for name, length, chunk in _chunks(f, '<4sI'):
        if name == b'ds64' and form == b'RF64':
            sizes = f.read(16)
            if len(sizes) < 16:
                return None
            long = struct.unpack('<QQ', sizes)[1]
        elif name == b'data':
            break
        elif name in (b'fmt ', b'fact') and length < 1024:
            # what says how to read the samples. A cover picture may be there as well
            content = f.read(length + length % 2)
            kept += chunk + content
            if name == b'fmt ':
                if len(content) < 16:
                    return None
                tag, _, rate, average, block, _ = struct.unpack('<HHIIHH', content[:16])
                # a block is a frame in PCM, float, the G.711 codes and the
                # extensible form of them; in a codec it is a packet
                per_second = rate * block if tag in _WAV_WHOLE else average
    else:
        return None
    there = _left(f)
    if form == b'RF64':
        if long is None or not kept:
            return None
        if length in (0, 0xFFFFFFFF):
            if long:
                return _Samples(long if long < 1 << 62 else None, there, per_second, block)
            length = 0
    told = _told(length, block)
    if not _goes_on(f, length, block, '<4sI'):
        return _Samples(told, there, per_second, block)
    size, more = min(there, 0xFFFFFFFF), b''
    # a WAV has no length to give for more than 4 GB. An RF64 has, but libsndfile reads none
    # with a codec in it
    if form == b'RF64' or there > size and tag in _WAV_WHOLE:
        form, size = b'RF64', 0xFFFFFFFF
        more = struct.pack('<4sIQQQI', b'ds64', 28, len(kept) + there + 48, there, 0, 0)
    total = 0xFFFFFFFF if more else min(len(kept) + size + 12, 0xFFFFFFFF)
    return _Samples(told, there, per_second, block,
                    form + struct.pack('<I', total) + b'WAVE' + more + kept
                    + struct.pack('<4sI', b'data', size), f.tell())


def _aiff_samples(f: BinaryIO, form: bytes) -> Optional[_Samples]:
    kept, rate, block = b'', 0, 0
    for name, length, chunk in _chunks(f, '>4sI'):
        if name == b'SSND':
            break
        if name in (b'COMM', b'FVER') and length < 1024:
            content = f.read(length + length % 2)
            kept += chunk + content
            if name == b'COMM' and len(content) >= 18:
                channels, _, bits, power, digits = struct.unpack('>HIHHQ', content[:18])
                code = content[18:22] if form == b'AIFC' else b'NONE'
                block = channels * ((bits + 7) // 8 if code in _AIFF_WHOLE
                                    else _AIFF_WIDTHS.get(code, 0))
                rate = digits >> max(16383 + 63 - power, 0)    # a float of 80 bits
    else:
        return None
    before = f.read(8)                                # where in it the samples begin, nearly always 0
    if len(before) < 8 or b'COMM' not in kept:
        return None
    there = _left(f)
    if length < 8:                                    # ffmpeg leaves 0 in a pipe, which is read
        return _Samples(None, there)
    told = _told(length - 8, block)
    if not _goes_on(f, length - 8, block, '>4sI'):
        return _Samples(told, there, rate * block, block)
    size = there + 8 if there + 8 <= 0xFFFFFFFF else 0             # 0 is read to the end as well
    total = min(len(kept) + there + 20, 0xFFFFFFFF)
    return _Samples(told, there, head=b'FORM' + struct.pack('>I', total) + form + kept
                    + struct.pack('>4sI', b'SSND', size) + before, skip=f.tell())


def _au_samples(f: BinaryIO, start: bytes) -> Optional[_Samples]:
    order = '>' if start[:1] == b'.' else '<'
    begin, length = struct.unpack(order + 'II', start[4:])
    more = f.read(12)
    if len(more) < 12:
        return None
    code, rate, channels = struct.unpack(order + 'III', more)
    block = channels * _AU_WIDTHS.get(code, 0)
    there = max(f.tell() + _left(f) - begin, 0)
    # libsndfile adds the two up in 32 bits with a sign, and past 2 GB reads nothing. Only for
    # 0xFFFFFFFF, a length that is not known, does it read to the end of the file
    lost = length == 0 or begin + length >= 1 << 31 and length != 0xFFFFFFFF
    return _Samples(_told(length, block) if length else 0, there, rate * block, block,
                    start[:8] + b'\xff' * 4 if lost and there else None, 12)


def _caf_samples(f: BinaryIO, start: bytes) -> Optional[_Samples]:
    kept = b''
    for name, length, chunk in _chunks(f, '>4sq', 1):
        if name == b'data':
            break
        if name == b'desc' and length == 32:
            kept = chunk + f.read(32)
    else:
        return None
    edits = f.read(4)
    # what a codec needs to be read comes behind the samples, or did not come
    if len(edits) < 4 or kept[20:24] not in (b'lpcm', b'alaw', b'ulaw'):
        return None
    there, told = _left(f), None if length == -1 else max(length - 4, 0)
    if told or (told == 0 and (not there or _only_chunks(f, '>4sq', 1))):
        return _Samples(told, there)
    return _Samples(told, there, head=start + kept + struct.pack('>4sq', b'data', there + 4)
                    + edits, skip=f.tell())


def _shortfall(samples: Optional[_Samples]) -> Optional[Tuple[float, int]]:
    """``(seconds, bytes)`` of the *samples* of a WAV, RF64, AIFF or AU that ends before they
    do: how long its header says it is, and how much of that is missing. None for one
    that is whole, or short by a block at most, and for any other file.
    """
    if samples is None or not samples.told or not samples.per_second:
        return None
    missing = samples.told - samples.there
    return (samples.told / samples.per_second, missing) if missing > samples.block else None


def _warn_zero_length(path: PathLike, frames: int, sr: int) -> None:
    warn(f"{path}: its header gives the length of its samples as 0, which a recorder "
         f"that stopped before it could go back to its header leaves; the "
         f"{frames / sr:.2f} s after the header were read")


def _warn_cut(path: PathLike, frames: int, sr: int) -> None:
    """Say so when a file ends before its header says, which libsndfile reads as
    a shorter recording, and when the header says 0. Only the header and the size
    of the file are looked at, so it is said of a file whose samples nobody asked
    for as well."""
    try:
        samples = _samples(path)
    except OSError:
        return
    if samples and samples.head and samples.told == 0:
        _warn_zero_length(path, frames, sr)
    short = _shortfall(samples)
    if short:
        seconds, missing = short
        warn(f"{path}: the header says {seconds:.2f} s and {frames / sr:.2f} s are there, "
             f"{missing} bytes fewer. The file may have been cut short.")


def _unreadable(path: Path, e: BaseException) -> AudioIOError:
    return AudioIOError(f"Could not read audio file: {path} ({_reason(e, path)})")


#: encodings where a sample is the same wherever the reading began. A decoder that begins in
#: the middle of a file needs what came before. Begun a second early, 12 of 300 MP3 files were
#: still off, by up to 0.26, and libsndfile lands in the wrong place in the last page of an
#: Ogg Vorbis file, seconds long in a quiet one
_EXACT = ('PCM_', 'FLOAT', 'DOUBLE', 'ULAW', 'ALAW', 'IMA_ADPCM', 'MS_ADPCM')


def _in_packets(fh: sf.SoundFile) -> bool:
    """Is *fh* PCM in packets, which only an SDS and a 24-bit PAF are? libsndfile gives nothing
    more of the last one after a seek into it, nor after a read that ended in it."""
    return fh.format == 'SDS' or fh.format == 'PAF' and fh.subtype == 'PCM_24'


def _exact(fh: sf.SoundFile) -> bool:
    """Is a sample of *fh* the same wherever the reading began?"""
    return fh.subtype.startswith(_EXACT) and not _in_packets(fh)


def _open_for_parts(path: Path) -> Optional[sf.SoundFile]:
    """*path* open, for any part of it to be read. None where a sample depends on where the
    reading began, for a FLAC that ends before its header says, and for what soundfile does not
    open: :func:`_source` decodes that one, or says why not."""
    try:
        samples = _samples(path)
        head = samples and samples.head
        fh = sf.SoundFile(_Headed(path, head, samples.skip) if head else str(path))
    # TypeError: a .raw file, it has no header. UnicodeEncodeError: a name that is not UTF-8,
    # as Linux has them
    except (sf.LibsndfileError, TypeError, OSError, UnicodeEncodeError):
        return None
    # a file with no length in its header says 0 frames or more than there can be
    if (_exact(fh) and fh.format != 'RAW' and fh.seekable() and 0 < fh.frames < 2 ** 62
            and (fh.format != 'FLAC' or _has_its_last(fh))):
        return fh
    fh.close()
    return None


def _has_its_last(fh: sf.SoundFile) -> bool:
    """Is the last sample its header speaks of in *fh*? Of a FLAC without it no part can be
    read: after every read soundfile seeks to where it should be by now."""
    try:
        fh.seek(fh.frames - 1)
        return len(fh.read(1)) == 1
    except sf.LibsndfileError:
        return False


class _reading:
    """What goes wrong with *path* in here as an AudioIOError that names it.

    Not a generator with contextlib.contextmanager: since Python 3.11 the error it is given
    and its own frame hold each other, and with them all that was in memory at the time."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> None:
        pass

    def __exit__(self, kind: Any, e: Optional[BaseException], trace: Any) -> None:
        if isinstance(e, Exception) and not isinstance(e, MemoryError):
            raise _unreadable(self.path, e) from e


# There are two ways to read a file, _Read and _Decoded. Each has its `rate` and `channels`, and
# `frames`, how many samples there are per channel, or None where nothing says so before the
# end. `go` moves to a place, once, before the first `read`; `read` fills an array and says how
# much of it, less than all only at the end.

def _source(path: Path) -> Union[_Read, _Decoded]:
    """*path* ready to be read, by soundfile or by what soundfile leaves it to."""
    gone = _nothing_to_read(path)
    if gone:
        raise _Unread(gone)
    try:
        return _Read(path)
    except sf.LibsndfileError as e:
        if _left_to_ffmpeg(e, path) is None:
            raise
        # an error leads to the frames it came through, and those to the block being read. Kept
        # with what reads it, they would hold each other
        return _Decoded(path, e.with_traceback(None))


#: how many samples to ask memory for before any were read, 64 MB of float32. A minute of
#: stereo at 48 kHz is 23 MB
_ROOM = 1 << 24


class _Source:
    path: Path
    rate: int
    channels: int
    frames: Optional[int]
    #: soundfile's names, for what soundfile reads
    format: Optional[str] = None
    subtype: Optional[str] = None
    #: so many frames `after` asks memory for without having seen them: the most it has given
    full = 0

    def room(self, frames: int) -> np.ndarray:
        return np.empty(frames if self.channels == 1 else (frames, self.channels), np.float32)

    def after(self, held: np.ndarray, frames: int) -> np.ndarray:
        """*held* and what follows it in the file, *frames* in all, or less at the end.

        *frames* comes from the rate, the channels and the length in the header, and a
        damaged header has a billion of anything. So the memory for them is not asked for
        before the file has shown that it holds as much: 64 MB at first, and twice that
        each time it was filled."""
        out = self.room(min(frames, max(self.full, _ROOM // self.channels)))
        n = len(held)
        out[:n] = held
        while True:
            n += self.read(out[n:])
            if n < len(out) or n == frames:
                self.full = max(self.full, n)
                # a copy, or a second of sound would hold on to all 64 MB
                return out if n == len(out) else out[:n].copy()
            larger = self.room(min(frames, 2 * n))
            larger[:n] = out
            out = larger

    def whole(self) -> np.ndarray:
        """All there is from where `go` went, for which that is 0.

        An array that grows is there twice while it does, and most files are as long as they
        say. So the length is believed where the file is large enough for it. Four samples to
        a byte is more than ADPCM has. A FLAC of silence has more, and is left to grow."""
        frames = 2 ** 62 if self.frames is None else self.frames
        if frames * self.channels <= max(_ROOM, 4 * os.path.getsize(self.path)):
            self.full = frames
        y = self.after(self.room(0), frames)
        while len(y) == frames:
            # few at a time: libsndfile fills with 0 what it has no samples for, and 64 MB of
            # that took 15 ms, for a file read in 0.2
            more = self.after(self.room(0), 4096)
            if not len(more):
                break
            frames = self.full = 2 * frames + 4096
            y = self.after(np.concatenate((y, more)), frames)
        return y

    def drop(self, frames: int) -> None:
        """Read *frames* and forget them."""
        room = self.room(min(frames, (1 << 20) // self.channels))
        while frames > 0:
            got = self.read(room[:frames])
            if not got:
                return
            frames -= got

    def read(self, out: np.ndarray) -> int:
        raise NotImplementedError

    def warn(self) -> None:
        """Say what is known of the file before it is read."""

    def warn_last(self) -> None:
        """Say what is known of it afterwards."""

    @property
    def length(self) -> Optional[int]:
        """How many frames there are, as far as that is known without reading them."""
        return self.frames

    def missing(self) -> Optional[float]:
        """How many seconds there should be that are not in the file. None where nothing
        says how many there should be."""
        return None


class _Straight(sf.SoundFile):
    """A SoundFile that only reads on. soundfile's own seeks to where it is already after
    every read, and an MP3 decoder starts afresh there: read a second at a time, a file at
    8 kHz came out up to 0.6 off."""

    def seekable(self) -> bool:
        return False


class _Read(_Source):
    """A file soundfile reads."""

    def __init__(self, path: Path) -> None:
        self.path, self.headed = path, None
        self.samples = samples = _samples(path)
        head = samples and samples.head
        self.no_length = bool(head) and samples.told == 0
        self.fh = self._with(head, samples.skip) if head else _Straight(str(path))
        try:
            why = _headerless(path, self.fh.format)
            if why:
                raise _Unread(why)
            self.rate, self.channels = int(self.fh.samplerate), int(self.fh.channels)
            self.format, self.subtype = self.fh.format, self.fh.subtype
            self.front, self.at, self.over = self.room(0), 0, False
            # a FLAC written to a pipe has no length, and gets the largest there is
            self.frames = self.fh.frames if self.fh.frames < 2 ** 62 else None
            # an MP2 has no place for its length, and libsndfile guesses it from the size. Of
            # an SDS or PAF it may leave out the end
            self.counted = (self.frames is not None and not _in_packets(self.fh)
                            and self.subtype not in ('MPEG_LAYER_I', 'MPEG_LAYER_II'))
            self.said = self.every = 0
            self.led = False
            if self.subtype == 'MPEG_LAYER_III':
                self._to_its_end()
        except BaseException:
            self.close()
            raise

    def _with(self, head: bytes, skip: int) -> _Straight:
        """The file with *head* in place of its first *skip* bytes."""
        self.headed = _Headed(self.path, head, skip)
        try:
            return _Straight(self.headed)
        except BaseException:
            self.headed.close()
            raise

    def _to_its_end(self) -> None:
        """Have an MP3 read to its end. libsndfile stops after the frames the header gives,
        or, without one, after as many as it guesses from the size of the first."""
        self.frames, head, skip, late, self.counted, self.said, self.every = \
            _mp3_length(self.path, self.frames or 0)
        if self.counted:
            self.full = self.frames                  # each of them has been looked at
        if head is None:
            return
        if late > 0:
            self.fh.seek(0)
            self.front = self.fh.read(late, dtype='float32')
        # what the head puts before the sound is for `go` to drop
        self.at, self.led = min(late, 0), late < 0
        self.fh.close()
        self.fh = self._with(head, skip)

    def go(self, place: int, rewind: bool = True) -> None:
        # of a FLAC with some damage in its header libsndfile gives nothing before the first
        # seek, and says so in the seek alone if there is nothing
        if (rewind or self.format == 'FLAC') and sf.SoundFile.seekable(self.fh):
            if self.frames is not None and _exact(self.fh):
                self.at = min(place, self.frames)
            # to 0 as well, as soundfile.read does: some samples of an MP3 move a step of
            # float32 without it
            try:
                self.fh.seek(max(self.at, 0))
            except sf.LibsndfileError:
                if self.format != 'FLAC' or not self.at:
                    raise
                # a FLAC that ends before that place, whatever its header says. Opened afresh:
                # after such a seek no other one works
                self.fh.close()
                self.fh, self.at = _Straight(str(self.path)), 0
                self.fh.seek(0)
        if _in_packets(self.fh):
            self.front = self.fh.read(self.frames, dtype='float32')
            # of an SDS that was cut libsndfile gives the last packet over and over, and only
            # the seek that soundfile does after a read is an error
            self.fh.seek(len(self.front))
        self.drop(place - self.at)

    def read(self, out: np.ndarray) -> int:
        asked = len(out)
        if self.led:                             # what the encoder put behind the sound is left
            out = out[:max(self.frames - self.at, 0)]
        n = min(len(self.front), len(out))
        out[:n], self.front = self.front[:n], self.front[n:]
        n += len(self.fh.read(out=out[n:]))
        self.at, self.over = self.at + n, self.over or n < asked
        if self.over and not self.at and self.frames is None:
            raise _Unread("the file is damaged, cut short or holds no audio")
        return n

    def warn(self) -> None:
        if self.frames is not None:
            _warn_cut(self.path, self.frames, self.rate)
        if self.said > (self.frames or 0) and not self.every:
            warn(f"{self.path}: the header says {self.said / self.rate:.2f} s and "
                 f"{self.frames / self.rate:.2f} s are there. The file may have been cut short.")

    def _unread(self) -> int:
        """How many frames of those there should be did not come."""
        # an MP3 decoder drops up to three frames at the two ends. libsndfile reads some FLAC
        # files that break off to where they do, and says nothing
        slack = 5 * 1152 if self.subtype == 'MPEG_LAYER_III' and not self.every else 0
        if self.over and self.counted and max(self.frames, self.every) - self.at > slack:
            return max(self.frames, self.said, self.every) - self.at
        return 0

    def warn_last(self) -> None:
        gone = self._unread()
        if gone:
            warn(f"{self.path}: {self.at / self.rate:.2f} s could be read of the "
                 f"{(self.at + gone) / self.rate:.2f} s there should be. "
                 f"The file is damaged, or was cut short.")

    def missing(self) -> Optional[float]:
        gone, samples = self._unread(), self.samples
        if gone:
            return gone / self.rate
        if self.subtype == 'MPEG_LAYER_III':
            there = max(self.said, self.every)
            return max(0, there - self.frames) / self.rate if there else None
        if self.format == 'FLAC':                # nothing shows it before all of it was read
            return 0.0 if self.over and self.frames is not None else None
        if (samples is None or self.no_length or samples.told is None
                or not samples.per_second):
            return None
        short = samples.told - samples.there
        return short / samples.per_second if short > samples.block else 0.0

    def close(self) -> None:
        self.fh.close()
        if self.headed is not None:
            self.headed.close()


class _Decoded(_Source):
    """A file soundfile refused with *error*, by way of audioread and ffmpeg."""

    def __init__(self, path: Path, error: sf.LibsndfileError) -> None:
        self.path, self.error = path, error
        self.parts, self.left = _decoded(path, error), b''
        self.rate, self.channels, self.header = next(self.parts)
        # the header's figure comes rounded down to a tenth of a second, and nothing after
        # `frames` is read
        self.frames = math.ceil((self.header + 0.1) * self.rate) if self.header > 0 else None
        self.count, self.over = 0, False

    @property
    def length(self) -> Optional[int]:
        return round(self.header * self.rate) if self.header > 0 else None

    def go(self, place: int, rewind: bool = True) -> None:
        self.drop(place)

    def read(self, out: np.ndarray) -> int:
        flat, n = out.reshape(-1), 0
        while n < len(flat):
            # a part may end in the middle of a sample
            got = np.frombuffer(self.left, '<i2', len(self.left) // 2)[:len(flat) - n]
            if not len(got):
                part = next(self.parts, None)
                if part is None:
                    self.over = True
                    break
                self.left += part
                continue
            flat[n:n + len(got)] = got.astype(np.float32) / 32768.0
            n, self.left = n + len(got), self.left[2 * len(got):]
        self.count += n // self.channels
        return n // self.channels

    def warn_last(self) -> None:
        seconds = self.count / self.rate if self.over else self.header
        _warn_decoded(self.path, self.error, seconds, self.header, self.over)

    def close(self) -> None:
        self.parts.close()


def _decoded(path: Path, error: sf.LibsndfileError) -> Iterator[Any]:
    """A file soundfile refused with *error*: first ``(rate, channels, seconds)`` as its
    header has them, then its 16-bit samples, a few at a time."""
    refused, invalid = _left_to_ffmpeg(error, path), _not_valid(error, path)
    try:
        decoders = _decoders(refused)
    except _Unread:
        if invalid:
            raise _Unread(invalid) from error
        raise
    import audioread
    cause: Optional[BaseException] = None
    try:
        # the whole path: ffmpeg takes what stands before a colon in a
        # relative one for a protocol
        with audioread.audio_open(os.path.abspath(str(path)), backends=decoders) as reader:
            rate, channels, got = int(reader.samplerate), int(reader.channels), False
            if rate > 0 and channels > 0:
                with _not_too_far_ahead(reader):
                    yield rate, channels, float(reader.duration)
                    for part in reader:
                        got = True
                        yield part
            if got:
                return
    except (audioread.DecodeError, EOFError, OSError) as e:
        cause = e.with_traceback(None)      # held here, it must not lead back here either
    if invalid:
        raise _Unread(invalid) from cause or error
    raise _Unread(f"{refused}, and it could not be decoded either: the file is damaged, "
                  f"cut short or holds no audio") from cause


#: how many parts of 4 KB ffmpeg may be ahead of whoever reads
_AHEAD = 1024


@contextlib.contextmanager
def _not_too_far_ahead(reader: Any) -> Iterator[None]:
    """ffmpeg waits when it is :data:`_AHEAD` parts ahead.

    audioread has a thread that takes whatever ffmpeg gives into a queue without an end. If
    the blocks are looked at more slowly than ffmpeg decodes, that is the whole file: 690 MB
    for an hour of stereo at 48 kHz."""
    parts = getattr(getattr(reader, 'stdout_reader', None), 'queue', None)
    if parts is None:                       # one of the decoders that wait by themselves
        yield
        return
    parts.maxsize = _AHEAD
    try:
        yield
    finally:
        # to close it audioread waits for that thread, and the thread for room in the queue
        with parts.mutex:
            parts.maxsize = math.inf
            parts.not_full.notify_all()


class _Headed(RawIOBase):
    """The file *path* with *head* in place of its first *skip* bytes, for libsndfile to
    read: a header put right without the file being changed, or held in memory."""

    def __init__(self, path: Path, head: bytes, skip: int) -> None:
        super().__init__()
        self.path = str(path)
        self.file, self.head, self.skip, self.at = open(self.path, 'rb'), head, skip, 0
        self.size = len(head) + os.fstat(self.file.fileno()).st_size - skip

    def __repr__(self) -> str:
        return repr(self.path)                           # for the errors of soundfile

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        self.at = offset + {os.SEEK_SET: 0, os.SEEK_CUR: self.at, os.SEEK_END: self.size}[whence]
        return self.at

    def readinto(self, out: Any) -> int:
        out = memoryview(out).cast('B')
        n = len(self.head[self.at:self.at + len(out)])
        out[:n] = self.head[self.at:self.at + n]
        if n < len(out) and self.at + n < self.size:
            # over the end of the head as well: libsndfile takes less for the end of the file
            self.file.seek(self.at + n - len(self.head) + self.skip)
            n += self.file.readinto(out[n:])
        self.at += n
        return n

    def close(self) -> None:
        self.file.close()
        super().close()


#: what an MP3 decoder is late by, in samples. mpg123 takes them off the start of a file
#: that says how many frames it has
_LATE = 529
#: the most frames it believes a header. That is 932,067 on Windows, where a C long has 32 bits:
#: 6.8 h at 44.1 kHz. Past it mpg123 guesses, from the size of the file and of the first frame
_MPG123_MOST = (256 ** struct.calcsize('L') - 1) // 4 // 1152
#: the kbit/s of Layer III, in MPEG-1 and in the lower rates of MPEG-2 and 2.5
_KBITS = ((0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
          (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160))
#: the first three bytes of what mpg123 takes for a frame: any layer, bit rate and rate there is
_MP3_START = re.compile(rb'\xff[\xe2-\xe7\xea-\xef\xf2-\xf7\xfa-\xff][' + b''.join(
    re.escape(bytes([third])) for third in range(0xF0) if third & 0x0C != 0x0C) + rb']')
#: how many bytes that are nothing it skips to get to the next one
_MP3_SKIPS = 1023
#: the largest frame there is, in bytes
_MP3_LARGEST = 1441
#: how much of an MP3 is in memory at a time while its frames are counted
_MP3_PART = 1 << 20
#: the sample rates of MPEG-2.5, 2 and 1, by the version's number in the header
_RATES = {0: (11025, 12000, 8000), 2: (22050, 24000, 16000), 3: (44100, 48000, 32000)}


def _mp3_length(path: Path, frames: int
                ) -> Tuple[int, Optional[bytes], int, int, bool, int, int]:
    """``(frames, head, skip, late, counted, said, every)`` of an MP3 that has *frames*
    samples as libsndfile sees it. The first is how many it can read, by counting the frames.
    Where libsndfile would read fewer or run into what it cannot, *head* is what to put in
    place of its first *skip* bytes, and *late* how many samples of the start get lost that
    way, or less than 0 for how many there are before the sound. *counted* is False for a file
    whose frames could not be counted. *said* is how many samples the header gives, or 0, and
    *every* how many there are where some are behind a gap that ends the reading, or 0."""
    if not stat.S_ISREG(os.stat(str(path)).st_mode):
        return frames, None, 0, 0, False, 0, 0
    with open(str(path), 'rb') as f:
        first, count, every = _mp3_frames(f, os.fstat(f.fileno()).st_size)
        if not count:
            return frames, None, 0, 0, False, 0, 0
        f.seek(first)
        tag = bytearray(f.read(_MP3_LARGEST))
    header = bytes(tag[:4])
    size, samples = _mp3_frame(header)
    del tag[size:]
    said, off, at = 0, 0, max(tag.find(name, 0, 48) for name in (b'Xing', b'Info'))
    if at >= 0:                                          # the tag is a frame without sound
        first, count, every = first + size, count - 1, every - 1
    total, behind = count * samples, every * samples if every > count else 0
    if at >= 0 and tag[at + 7] & 1:
        said, = struct.unpack_from('>I', tag, at + 8)
        whole = count == said or not behind and abs(count - said) <= 1
        # it says what to take off the two ends as well, 4095 samples each at the most. That is
        # 21 bytes into LAME's part, which follows what the flags say there is
        flags = tag[at + 7]
        lame = at + 12 + 4 * (flags >> 1 & 1) + 100 * (flags >> 2 & 1) + 4 * (flags >> 3 & 1)
        ends = int.from_bytes(tag[lame + 21:lame + 24], 'big') if lame + 23 < len(tag) else 0
        said = total if whole else max(said, count) * samples
        if count > _MPG123_MOST:
            off = (ends >> 12) + _LATE
            gone = off + (max((ends & 4095) - _LATE, 0) if whole else 0)
            total, said = total - gone, said - gone
        elif whole:
            total = min(frames, total) if frames >= total - 8192 else total
            return total, None, 0, 0, True, total, behind
        else:
            # several files in one with the header of the first, or a file that was cut: what
            # to take off the end belonged to another end
            struct.pack_into('>I', tag, at + 8, count)
            if ends:
                tag[lame + 22] &= 0xF0
                tag[lame + 23] = 0
            return total, bytes(tag), first, 0, True, said, behind
    elif not behind and total <= frames:
        return total, None, 0, 0, True, 0, 0
    # a frame of the same kind, at a bit rate with room for this
    made = bytes((255, header[1] | 1, 0x90 | header[2] & 0x0C, header[3] & 0xC0))
    if count > _MPG123_MOST:
        # one of silence instead, as small as there are: judged by it there are enough
        made = made[:2] + bytes((0x10 | made[2] & 0x0C,)) + made[3:]
        return (total, made.ljust(_mp3_frame(made)[0], b'\0'), first, -samples - off, True, said,
                behind)
    low, mono = samples == 576, header[3] >> 6 == 3
    side = (9 if mono else 17) if low else (17 if mono else 32)
    made += bytes(side) + b'Info' + struct.pack('>II', 1, count)
    return total, made.ljust(_mp3_frame(made)[0], b'\0'), first, _LATE, True, 0, behind


def _mp3_frame(header: bytes) -> Optional[Tuple[int, int]]:
    """``(bytes, samples)`` of the Layer III frame that *header* begins, None when it does
    not begin one."""
    if len(header) < 4 or header[0] != 0xFF or header[1] & 0xE6 != 0xE2:
        return None
    version, kbits, rate = header[1] >> 3 & 3, header[2] >> 4, header[2] >> 2 & 3
    if version == 1 or kbits in (0, 15) or rate == 3:
        return None
    samples = 1152 if version == 3 else 576
    return (samples // 8 * _KBITS[version != 3][kbits] * 1000 // _RATES[version][rate]
            + (header[2] >> 1 & 1), samples)


def _mp3_frames(f: BinaryIO, end: int) -> Tuple[int, int, int]:
    """Where the first frame of an MP3 of *end* bytes begins, how many of its kind mpg123 reads
    from there on, and how many there are.

    Tags and a little of anything else are skipped between two frames. A frame of another kind
    ends the file for libsndfile, and it takes a longer gap for an error."""
    first, count, at, kind, lost, read = 0, 0, 0, None, True, None
    sizes: Dict[bytes, int] = {}
    # a part of the file, and where it begins. Not all of it as one mmap: on a card with a bad
    # block that ends the program, where a read is an error
    m, start = b'', 0

    def size(place: int) -> int:
        header = m[place:place + 4]
        if header in sizes:
            return sizes[header]
        frame = _mp3_frame(header)
        if frame is None or kind not in (None, _mp3_kind(header)):
            return 0
        sizes[header] = frame[0]
        return frame[0]

    while at + 4 <= end:
        # a frame, the header behind it and the bytes skipped to the next one are in here
        if at + 4096 > start + len(m) < end:
            f.seek(at)
            m, start = f.read(_MP3_PART), at
            if len(m) < 4:
                break
        i = at - start
        n = size(i)
        # a picture has bytes like these too: after a break it takes two frames in a row
        if n and lost and at + n < end and not size(i + n):
            n = 0
        if n:
            if kind is None:
                first, kind = at, _mp3_kind(m[i:i + 4])
                sizes.clear()
            count, at, lost = count + (at + n <= end), at + n, False
        elif m[i:i + 3] == b'ID3':
            a, b, c, d = m[i + 6:i + 10].ljust(4, b'\0')
            at += 10 + (a << 21 | b << 14 | c << 7 | d)
        elif m[i:i + 3] == b'TAG':
            at += 128
        elif m[i:i + 12] == b'APETAGEX\xd0\x07\0\0' and m[i + 24:i + 32] == bytes(8):
            at += 32 + int.from_bytes(m[i + 12:i + 16], 'little')
        else:
            # a card that was erased holds 0xFF from one end to the other
            found = _MP3_START.search(m, i + 1)
            if not lost and read is None and (
                    found is None or found.start() - i > _MP3_SKIPS
                    or _MP3_START.match(m, i) and m[i + 2] >> 4):
                read = count
            lost = lost or read is not None
            while found is None and len(m) > 2 and start + len(m) < end:
                start += len(m) - 2                      # two of the three may be the last here
                f.seek(start)
                m = f.read(_MP3_PART)
                found = _MP3_START.search(m)
            if found is None:
                break
            at = start + found.start()
    return first, count if read is None else read, count


def _mp3_kind(header: bytes) -> Tuple[int, int, bool]:
    """What stays the same through a file: version and layer, rate, one channel or two."""
    return header[1] & 0x1E, header[2] & 0x0C, header[3] >> 6 == 3


def _read_native(path: PathLike, rewind: bool = True) -> Tuple[np.ndarray, int]:
    """*path* at its own rate: float32, 1-D or ``(frames, channels)``, and the
    rate. Every function that reads the whole of a file reads it here.

    *rewind* is what ``soundfile.read`` does before it reads, seek to the first
    frame. In a low-rate MP3 that moves some samples by a step of float32, so
    ``file_load`` keeps to it without *sr* and does without it with one.

    :raises _Unread: with the reason, when the file is not there or cannot be
        decoded. soundfile's own errors are passed on.
    """
    with contextlib.closing(_source(Path(path))) as source:
        source.warn()
        source.go(0, rewind)
        y = source.whole()
        source.warn_last()
        return y, source.rate


def _read_mono(path: PathLike) -> Tuple[np.ndarray, int]:
    """:func:`_read_native` without the rewind, its channels averaged, for what
    cannot be made from a clip with NaN or inf in it: a mixture, a phase."""
    y, rate = _read_native(path, rewind=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    bad = _count_non_finite(y)
    if bad:
        raise _Unread(f"{bad} of {y.size} sample(s) are not finite (NaN or inf)")
    return y, rate


def _count_non_finite(y: np.ndarray) -> int:
    """How many samples of *y* are NaN or inf."""
    y = np.asarray(y)
    if not y.size or not np.issubdtype(y.dtype, np.floating):
        return 0
    return int(np.count_nonzero(~np.isfinite(y)))


def _warn_non_finite(y: np.ndarray, wav_dir: PathLike) -> None:
    """Say so when a file comes back with NaN or inf samples in it.

    Not an error: repairing a corpus means reading it first. But this is the
    last point at which anyone can be told what is actually wrong with the
    clip, because every measurement taken from it afterwards comes back nan
    or -inf, and that reads like a microphone nobody switched on. A writer
    that does not check leaves FLOAT files like this, and corpora hold them.
    """
    bad = _count_non_finite(y)
    if bad:
        # a warning rather than a log line: the kudio logger has a
        # NullHandler, so a log.warning here reached nobody who had not set
        # up logging first, which is everybody this message is for
        give(f"{wav_dir}: {bad} of {y.size} sample(s) are not finite "
             f"(NaN or inf). This is a corrupt file, not a quiet one "
             f"-- anything measured from it comes back nan or -inf. "
             f"Repair the clip or drop it from the set.", UserWarning, stacklevel=3)


def file_load(wav_dir: PathLike, sr: Optional[int] = None, mono: bool = True
              ) -> Tuple[np.ndarray, int]:
    """Load a wave file; returns ``(waveform float32, sample_rate)``.

    ``sr=None`` keeps the file's native sample rate. Another *sr* resamples, as
    :func:`resample` does; a file already at *sr* comes back as it is.

    The file is read with soundfile. What soundfile does not read -- m4a, mp4,
    aac, webm, 3gp, amr -- is decoded to 16 bits with audioread and ffmpeg,
    whichever *sr* is asked for; neither comes with kudio. A file that gives
    less than its header promises, or is not recognised as what its extension
    says, is read with a warning. An MP3 is read to its end, also where its
    header gives fewer frames than there are, or none, and where several were
    put one behind the other. One of another rate or another number of channels
    ends it: only what comes before that is read, without a warning. An MP3 that
    does not say how many frames it has can be refused for what stands behind the
    last one, from about 1 kB of anything but a tag.

    Multi-channel audio (``mono=False``) comes back **channels last**, shaped
    ``(frames, channels)`` -- the layout soundfile uses and the one
    :func:`kudio.loudness` expects. A mono file stays 1-D with ``mono=False``;
    it does not become ``(frames, 1)``.

    A file with NaN or inf in it is read with a warning too, at its own rate;
    it is not resampled.

    :param wav_dir: the file to read.
    :param sr: the rate to return it at, in Hz; None, the default, keeps the
        file's own.
    :param mono: average the channels into one. True by default.
    :returns: ``(waveform, sr)``: float32 with full scale at ±1.0, 1-D for mono
        and ``(frames, channels)`` otherwise, and its rate in Hz.
    :raises ValueError: for an *sr* that is not a positive whole rate. That is
        a mistake in the call, so it is not dressed up as a bad file.
    :raises AudioIOError: when there is no such file, it is a folder or empty,
        it cannot be read, or it would have to be resampled and holds NaN or
        inf or would become as long as :func:`resample` refuses to make it.

    >>> tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
    >>> kudio.save_wave("take.wav", tone, 16000)
    >>> y, sr = kudio.file_load("take.wav")
    >>> y.shape, y.dtype, sr
    ((16000,), dtype('float32'), 16000)
    >>> kudio.file_load("take.wav", sr=8000)[0].shape
    (8000,)
    """
    wav_dir = given_path(wav_dir, 'wav_dir', 'file_load')
    mono = flag(mono, 'mono', 'file_load', ValueError)
    sr = _check_rate(sr, optional=True, where='file_load')
    if empty(wav_dir):
        raise AudioIOError(f"Could not load audio file: {EMPTY}")
    try:
        y, rate = _read_native(wav_dir, rewind=sr is None)
        if mono and y.ndim > 1:
            y = y.mean(axis=1)
        y = np.ascontiguousarray(y, dtype=np.float32)
        if sr is None or sr == rate:
            _warn_non_finite(y, wav_dir)
            return y, rate
        bad = _count_non_finite(y)
        if bad:
            # a resampler's filter is long, and would turn one NaN into a
            # whole filter length of them
            raise _Unread(f"{bad} of {y.size} sample(s) are not finite (NaN or inf), so "
                          f"it cannot be resampled from {rate} to {sr} Hz; read it with "
                          f"sr=None, repair it and resample that")
        with layout_known():
            y = resample(y, rate, sr)
        return np.ascontiguousarray(y, dtype=np.float32), sr
    except (DependencyError, MemoryError):
        # a missing soxr is not a file that cannot be read, and neither is
        # memory that runs out
        raise
    except Exception as e:
        raise AudioIOError(f"Could not load audio file: {wav_dir} "
                           f"({_reason(e, wav_dir)})") from e


#: what *res_type* can name: soxr's five settings, and scipy's Fourier and
#: polyphase resamplers
_RES_TYPES = ('soxr_vhq', 'soxr_hq', 'soxr_mq', 'soxr_lq', 'soxr_qq',
              'fft', 'scipy', 'polyphase')

#: how far :func:`resample` takes a clip up: over 48 times only to this many samples, 1.07 GB
#: as float32. A header with 16 in it for 16000 makes 3.8 GB of a minute. It takes both, since
#: sensor data at 100 Hz goes up 160 times to 16 kHz, and a day at 8 kHz has more samples
_MOST_TIMES, _MOST_SAMPLES = 48, 1 << 28
#: the larger of two rates over their common measure, for which scipy's polyphase filter has
#: 20 million samples and takes 1.3 GB
_MOST_POLYPHASE = 1_000_000


def _check_growth(samples: int, orig_sr: float, target_sr: float) -> None:
    """Refuse to take this many *samples* from *orig_sr* to *target_sr* where that is more than
    there can be a use for."""
    times = float(target_sr) / orig_sr
    made = samples * times
    if times > _MOST_TIMES and made > _MOST_SAMPLES:
        raise ValueError(f"resample(): {samples} samples from {orig_sr} to {target_sr} Hz would "
                         f"be {made:.0f}, {times:.0f} times as many and {made * 4 / 1e9:.1f} GB "
                         f"as 32-bit floats. Rates that far apart mostly mean that one is in kHz "
                         f"or that a file's header is damaged. If both are right, resample a "
                         f"part at a time")


def resample(y: np.ndarray, orig_sr: float, target_sr: float,
             res_type: str = 'soxr_hq') -> np.ndarray:
    """Resample a waveform already in memory.

    The in-memory counterpart of ``file_load(..., sr=target_sr)``, which can
    only resample on the way in from disk. Returns *y* untouched when the rates
    already match, so it is safe to call unconditionally.

    >>> y8 = np.sin(2 * np.pi * 440 * np.arange(8000) / 8000)
    >>> y16 = kudio.resample(y8, orig_sr=8000, target_sr=16000)
    >>> len(y16)
    16000

    A ``(frames, channels)`` array is resampled along its frames, the layout
    :func:`file_load` returns, and a row ``(1, n)`` is one channel. Integer
    input comes back in its own dtype, rounded and clipped to its range rather
    than truncated; unsigned types are read around their midpoint.

    :param orig_sr: the rate *y* is at. It need not be whole, unlike a file's:
        22254.5 Hz is a rate an array can be at.
    :param target_sr: the rate to take it to, the same.
    :param res_type: ``'soxr_hq'`` and the other settings of soxr, ``soxr_vhq``,
        ``soxr_mq``, ``soxr_lq`` and ``soxr_qq``, from the longest filter to the
        shortest; or scipy's: ``'polyphase'``, for whole rates, is
        :func:`scipy.signal.resample_poly`, and ``'fft'``, also called
        ``'scipy'``, is :func:`scipy.signal.resample`, which takes the clip for
        one period of a signal that repeats.
    :raises ValueError: for a rate that is not a positive number, 64-bit
        integers, an array that is channels first, samples that are not finite,
        or a *res_type* there is not; for a clip that would become more than 48
        times as long and more than 268,435,456 samples, 1.07 GB; and for
        ``'polyphase'`` where the larger rate over the greatest common divisor
        of the two is more than 1,000,000, as with 1000003 and 16000 Hz.
    """
    orig_sr = _check_rate(orig_sr, 'orig_sr', whole=False, where='resample')
    target_sr = _check_rate(target_sr, 'target_sr', whole=False, where='resample')
    if not isinstance(res_type, str) or res_type not in _RES_TYPES:
        raise ValueError(f"resample(): res_type has to be one of {', '.join(_RES_TYPES)}, "
                         f"got {res_type!r}")
    if res_type == 'polyphase' and not (isinstance(orig_sr, int) and isinstance(target_sr, int)):
        raise ValueError(f"resample(): res_type='polyphase' takes whole rates, got {orig_sr} "
                         f"and {target_sr}")
    y = channels_last(real_samples(y, 'resample'), 'resample', clip=False)
    # frames of no channel are as much no clip as a number: (0, 2) is a clip of none
    if y.ndim not in (1, 2) or (y.ndim == 2 and len(y) > 1 and not y.shape[1]):
        raise ValueError(f"resample(): expected (frames,) or (frames, channels), got shape "
                         f"{y.shape}")
    if orig_sr == target_sr or y.size == 0:
        return y
    _check_growth(y.size, orig_sr, target_sr)
    if res_type == 'polyphase':
        common = math.gcd(orig_sr, target_sr)
        larger = max(orig_sr, target_sr) // common
        if larger > _MOST_POLYPHASE:
            raise ValueError(f"resample(): res_type='polyphase' from {orig_sr} to {target_sr} Hz "
                             f"takes a filter of {20 * larger + 1} samples, because the two "
                             f"rates have no larger common measure than {common} Hz. The "
                             f"settings of soxr do without it")
    limits = np.iinfo(y.dtype) if np.issubdtype(y.dtype, np.integer) else None
    middle = (int(limits.max) + 1) / 2 if limits is not None and limits.min == 0 else 0
    x = y.astype(np.float64) - middle if middle else y
    bad = _count_non_finite(x)
    if bad:
        raise ValueError(f"resample(): {bad} of {x.size} sample(s) are not finite (NaN or inf); "
                         f"repair the clip first")
    x = in_float32(x, 'resample')
    out = _at_rate(x, orig_sr, target_sr, res_type)
    if limits is None:
        return out.astype(y.dtype, copy=False)
    # in float64: the largest int32 is not a float32, and 2**31 cast back to
    # int32 is full scale the other way
    return np.clip(np.round(out.astype(np.float64) + middle),
                   limits.min, limits.max).astype(y.dtype)


def _soxr():
    """The soxr module, or DependencyError saying why there is none.

    It comes with kudio. Where it has no wheel -- Windows on ARM, Alpine -- and
    was not built, or was built for another numpy, everything that resamples
    nothing works without it.
    """
    try:
        import soxr
    except ImportError as e:
        missing = isinstance(e, ModuleNotFoundError) and e.name == 'soxr'
        raise DependencyError('soxr', failed=None if missing else str(e)) from e
    return soxr


def _resampled_length(n: int, orig_sr: float, target_sr: float) -> int:
    """How many frames :func:`resample` makes of *n*: ``n * target_sr / orig_sr``,
    up to a whole number."""
    if float(orig_sr).is_integer() and float(target_sr).is_integer():
        # in whole numbers: 147 * (48000 / 44100) is 160.00000000000003, and a
        # second of 44.1 kHz would come out as 48001 samples
        return -(-n * int(target_sr) // int(orig_sr))
    return int(np.ceil(n * (float(target_sr) / orig_sr)))


def _at_rate(x: np.ndarray, orig_sr: float, target_sr: float, res_type: str) -> np.ndarray:
    """*x*, floating point and ``(frames,)`` or ``(frames, channels)``, at
    *target_sr*, in the same type."""
    n = _resampled_length(len(x), orig_sr, target_sr)
    if res_type == 'polyphase':
        from scipy.signal import resample_poly
        common = math.gcd(orig_sr, target_sr)
        out = resample_poly(x, target_sr // common, orig_sr // common, axis=0)
    elif res_type in ('fft', 'scipy'):
        from scipy.signal import resample as resample_fft
        out = resample_fft(x, n, axis=0)
    else:
        out = _soxr().resample(np.ascontiguousarray(x), orig_sr, target_sr, quality=res_type)
    # soxr rounds the length, and of one or two samples may give back none
    if len(out) < n:
        out = np.pad(out, [(0, n - len(out))] + [(0, 0)] * (out.ndim - 1))
    return np.asarray(out[:n], dtype=x.dtype)


@dataclass(frozen=True)
class AudioInfo:
    """What a file is, before you decide whether to load it.

    ``duration`` is in seconds and ``peak`` is the largest absolute sample:
    ``nan`` when some samples are not finite, ``None`` when it was not
    measured (``peak=False``).
    ``subtype`` / ``format`` are soundfile's (``'PCM_16'``, ``'WAV'``) and are
    ``None`` when the info was taken from an array, or from a file soundfile
    does not read. ``sr`` is the rate in Hz, ``channels`` the channel count,
    ``frames`` the samples per channel, and ``path`` the file it describes,
    None for an array.

    ``missing_seconds`` is how much shorter the file is than its header says,
    0.0 for one that is whole. It is ``None`` where the header does not say or
    cannot be held to it, as of an Ogg, a CAF or a W64. A WAV, RF64, AIFF or AU
    says it, and so does an MP3 with its number of frames in it. Some of the
    silence the encoder puts around the sound is counted as well there, and
    ``duration + missing_seconds`` is too long by up to 0.15 s at 8 kHz, 0.22 s
    with ``peak=False``, and by half of that at the most from 16 kHz on. A FLAC
    says it once its samples were read, so not with ``peak=False``.

    >>> info = kudio.audio_info(np.zeros((8000, 2)), sr=16000)
    >>> info.sr, info.channels, info.frames, info.duration, info.peak
    (16000, 2, 8000, 0.5, 0.0)
    """
    sr: int
    channels: int
    frames: int
    duration: float
    peak: Optional[float]
    path: Optional[Path] = None
    subtype: Optional[str] = None
    format: Optional[str] = None
    missing_seconds: Optional[float] = None

    def __str__(self) -> str:  # pragma: no cover - presentation only
        name = self.path.name if self.path is not None else "<array>"
        enc = f", {self.subtype}" if self.subtype else ""
        level = "peak not measured" if self.peak is None else f"peak {self.peak:.4f}"
        return (f"{name}: {self.duration:.3f}s, {self.sr} Hz, "
                f"{self.channels}ch{enc}, {level}")


def audio_info(source: Union[PathLike, np.ndarray], sr: Optional[int] = None,
               peak: bool = True) -> AudioInfo:
    """Describe an audio file (or an in-memory waveform) without interpreting it.

    >>> tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(56000) / 16000)
    >>> kudio.save_wave("clip.wav", tone, 16000)
    >>> info = kudio.audio_info("clip.wav")
    >>> info.duration, info.sr, info.channels, info.subtype
    (3.5, 16000, 1, 'PCM_16')

    ``peak=False`` takes everything but the peak from the header. Only an MP3
    is read to its end, to count its frames, and a FLAC without a length, which
    is what an encoder writes to a pipe, is decoded for it. The default reads the
    samples, because every caller so far wanted the peak too, and ``frames``
    is then as many as :func:`file_load` gives. Without the samples it can be
    some more where a decoder leaves out the ends: 1105 of an MP3 that was cut.

    What soundfile does not read (m4a, aac, webm) goes through audioread and
    ffmpeg, as in :func:`file_load`. ``frames`` and ``duration``
    are then counted from what was decoded; with ``peak=False`` they are the
    header's, rounded down to a tenth of a second, unless it gives no duration.

    A file that ends before its header says is described as the shorter
    recording it holds, with a warning, and ``missing_seconds`` is the rest.

    :param source: a file, or a waveform.
    :param sr: the rate of a waveform in Hz; a file's comes from its header.
    :param peak: measure the peak, which reads every sample. True by default.
    :returns: an :class:`AudioInfo`.

    An array, or a list of samples, needs its *sr* passed in — a waveform does
    not carry one — and is read **channels last**, matching :func:`file_load`. A
    row ``(1, n)`` is one channel.

    :raises ValueError: for an array without *sr*, or with one that is not a
        positive whole rate, and for an array that is channels first or holds
        64-bit integers.
    :raises TypeError: for None.
    :raises AudioIOError: when there is no such file, it is a folder or empty,
        or its header cannot be read.
    """
    source = given_path(source, 'source', 'audio_info', SOURCE)
    peak = flag(peak, 'peak', 'audio_info', ValueError)
    if source is None:
        raise TypeError("audio_info(): takes a path or an array of samples, got None")
    if not isinstance(source, (str, os.PathLike)):        # samples, or a number of them
        if sr is None:
            raise ValueError("audio_info(): an array of samples needs sr=")
        sr = _check_rate(sr, where='audio_info')
        y = channels_last(real_samples(source, 'audio_info'), 'audio_info')
        if y.ndim not in (1, 2):
            raise ValueError(f"audio_info(): takes (frames,) or (frames, channels), got shape "
                             f"{y.shape}")
        frames = int(y.shape[0]) if y.size else 0
        channels = 1 if y.ndim == 1 else int(y.shape[1])
        top: Optional[float] = None
        if peak:
            # on the full scale a file's peak is read on; abs(-32768) is
            # -32768 in int16 besides
            top = _peak(as_float(y, 'audio_info'), "<array>")
        return AudioInfo(sr=sr, channels=channels, frames=frames,
                         duration=frames / float(sr), peak=top)

    if empty(source):
        # Path('') is '.', the folder this runs in, and was described as one
        raise AudioIOError(f"Could not read audio header: {EMPTY}")
    path, doing = Path(source), "header"
    try:
        with contextlib.closing(_source(path)) as file:
            file.warn()
            doing = "file"
            frames, top, bad = file.length, None, 0
            if peak or frames is None:
                frames, top, bad = _looked_through(file)
            file.warn_last()
            missing = file.missing()
    except (MemoryError, Warning):
        raise
    except Exception as e:
        raise AudioIOError(f"Could not read audio {doing}: {path} ({_reason(e, path)})") from e
    if not peak:
        top = None
    elif bad:
        top = _undefined_peak(path, bad)
    return AudioInfo(sr=file.rate, channels=file.channels, frames=frames,
                     duration=frames / file.rate if file.rate else 0.0,
                     peak=top, path=path, subtype=file.subtype, format=file.format,
                     missing_seconds=missing)


def _looked_through(file: _Source) -> Tuple[int, float, int]:
    """The frames of *file*, its peak and how many samples are NaN or inf, a part at a time."""
    room = file.room(max(1, (1 << 20) // file.channels))
    frames, top, bad, n = 0, 0.0, 0, len(room)
    file.go(0)
    while n == len(room):
        n = file.read(room)
        frames += n
        if n:
            part = room[:n]
            bad += _count_non_finite(part)
            top = max(top, float(part.max()), -float(part.min()))
    return frames, top, bad


def _undefined_peak(name: Any, bad: int) -> float:
    """`max(0.0, nan)` keeps the 0.0, so a clip with NaN in it once reported a
    peak of 0.0 -- digital silence, for a clip that is anything but. There is
    no largest sample when some of them are not numbers, so the answer is nan,
    and callers can ask ``isfinite(info.peak)``."""
    give(f"{name}: {bad} sample(s) are not finite (NaN or inf), so the "
         f"peak is undefined. Repair the clip or drop it from the set.",
         UserWarning, stacklevel=4)
    return float('nan')


def _peak(y: np.ndarray, name: Any) -> float:
    """The largest absolute sample, or nan (with a warning) when some are not
    finite -- the same answer audio_info gives for a file."""
    if not y.size:
        return 0.0
    bad = _count_non_finite(y)
    if bad:
        return _undefined_peak(name, bad)
    return float(np.max(np.abs(y)))


def load_wave(wave: Any, num: Optional[int] = None
              ) -> Union[Tuple[np.ndarray, int], List[Tuple[np.ndarray, int]]]:
    """Load one ``.wav`` file, or a list of them, into ``(waveform, sr)`` tuples.

    *wave* is a path, or a list or tuple of paths; *num* picks one of the list.
    A path is one file whatever its type. Other formats are read with
    :func:`file_load`, and a folder with :func:`load_waves`.

    :param wave: a ``.wav`` path, or a list or tuple of them.
    :param num: the position in the list of the one file to read; None, the
        default, reads them all.
    :returns: ``(waveform, sr)`` for one file, as :func:`file_load` gives it
        mixed to mono, or a list of them.
    :raises ValueError: for *num* with a single path, and for anything that is
        not an existing ``.wav`` file.
    :raises IndexError: for a *num* past the end of the list.

    >>> kudio.save_wave("a.wav", np.zeros(160), 16000)
    >>> kudio.save_wave("b.wav", np.zeros(80), 8000)
    >>> y, sr = kudio.load_wave("a.wav")
    >>> len(y), sr
    (160, 16000)
    >>> [(len(y), sr) for y, sr in kudio.load_wave(["a.wav", "b.wav"])]
    [(160, 16000), (80, 8000)]
    """
    wave = given_path(wave, 'wave', 'load_wave', PATHS)
    if num is None:
        info = wave
    elif isinstance(wave, (str, PurePath)):
        raise ValueError(f"load_wave(): num picks one file of a list, and {str(wave)!r} is a "
                         f"single path; leave num out")
    elif isinstance(wave, (list, tuple)):
        try:
            info = wave[num]
        except IndexError:
            raise IndexError(f"load_wave(): num={num!r} is out of range for a list of "
                             f"{len(wave)} file(s)") from None
    else:
        raise ValueError(f"load_wave(): num picks one file of a list or tuple, got "
                         f"{type(wave).__name__}")
    if isinstance(info, (list, tuple)):
        return [load_wave(w) for w in tqdm(info, desc="[kudio] Loading audios")]
    if not isinstance(info, (str, PurePath)):
        raise ValueError(f"load_wave(): expects a .wav path or a list of them, got "
                         f"{type(info).__name__}")
    if empty(info):
        raise ValueError(f"load_wave(): there is no file {EMPTY}")
    path = Path(info)
    if path.is_dir():
        raise ValueError(f"load_wave(): {str(info)!r} is a folder; load_waves() reads one")
    if path.suffix.lower() != WAVE_SUFFIX:
        raise ValueError(f"load_wave(): reads .wav files and {str(info)!r} is not one; "
                         f"file_load() reads the other formats")
    if not path.is_file():
        raise ValueError(f"load_wave(): there is no file {str(info)!r}")
    return file_load(info)


def load_waves(wave: Any, use_pool: bool = False, std_len: bool = False, core_: int = 8
               ) -> Union[List[Tuple[np.ndarray, int]], Tuple[List[np.ndarray], int, int]]:
    """Convert every ``.wav`` in *wave* (see :func:`check_input`) to waveform data.

    Returns a list of ``(np.ndarray, int)``. With ``std_len=True`` returns
    ``(waves_2d, sr, min_len)`` where every waveform is truncated to the
    shortest length (all files must share one sample rate).

    *use_pool* reads more than 300 files in *core_* processes, 31 at most on
    Windows before Python 3.13.

    :param wave: anything :func:`check_input` takes.
    :param use_pool: read in several processes when there are more than 300
        files. False by default.
    :param std_len: cut every waveform to the shortest. False by default.
    :param core_: how many processes *use_pool* starts, 8 by default.
    :returns: a list of ``(waveform, sr)``, mono at each file's rate; with
        *std_len*, ``(waveforms, sr, length)``.
    :raises AudioIOError: when one of the processes of *use_pool* dies, besides
        what :func:`file_load` raises.

    >>> kudio.save_wave("raw/a.wav", np.zeros(16000), 16000)
    >>> kudio.save_wave("raw/b.wav", np.zeros(8000), 16000)
    >>> [len(y) for y, sr in kudio.load_waves("raw")]
    [16000, 8000]
    >>> waves, sr, length = kudio.load_waves("raw", std_len=True)
    >>> len(waves), sr, length
    (2, 16000, 8000)
    """
    wave = given_path(wave, 'wave', 'load_waves', PATHS)
    use_pool = flag(use_pool, 'use_pool', 'load_waves', ValueError)
    std_len = flag(std_len, 'std_len', 'load_waves', ValueError)
    if empty(wave):
        raise AudioIOError(f"load_waves(): no audio files found in {EMPTY}")
    with called_as('load_waves', 'check_input'):
        waves, skipped = check_input(wave)
    for item in skipped:
        log.warning("Skipped, not an existing .wav file: %s", item)
    if not waves:
        # one folder named wrong gave [] and a log line nobody sees, and a
        # training script 0 examples without an error
        _source_there(wave, 'load_waves', 'wave')
        raise AudioIOError(f"load_waves(): no audio files found in {wave!r}")
    if use_pool and len(waves) > 300:
        from kudio._workers import Workers
        with Workers(core_, 'load_waves', AudioIOError) as pool:
            result = list(tqdm(pool.imap(file_load, [str(w) for w in waves]),
                               total=len(waves), desc="[kudio] Loading audios (pool)"))
    else:
        result = load_wave(waves)

    if std_len:
        w2d = [y for y, _ in result]
        srs = {sr for _, sr in result}
        if len(srs) != 1:
            raise ValueError(f"load_waves(): std_len=True cuts the files to one length, "
                             f"which needs one sample rate, and they have {sorted(srs)}")
        min_len = min(len(y) for y in w2d)
        w2d = [y[:min_len] for y in w2d]
        return w2d, srs.pop(), min_len

    return result


def _check_subtype(subtype: Any, where: str) -> str:
    """*subtype*, unless a WAV file has no such. soundfile's names, in any case."""
    import soundfile as sf
    try:
        known = isinstance(subtype, str) and sf.check_format('WAV', subtype)
    except (TypeError, ValueError):
        known = False
    if not known:
        raise ValueError(f"{where}(): subtype is one of what a WAV file holds, "
                         f"{', '.join(sorted(sf.available_subtypes('WAV')))}; got {subtype!r}")
    return subtype


def _is_fixed_point(subtype: str) -> bool:
    """Does *subtype* store integers, so that a sample past ±1.0 cannot be
    written as it is? True for ``PCM_*``, ``ALAC_*`` and the G.711 codes;
    false for ``FLOAT`` / ``DOUBLE``, which keep it."""
    name = str(subtype).upper()
    return name.startswith(('PCM_', 'ALAC_')) or name in ('ULAW', 'ALAW')


#: Bits per sample of the fixed-point subtypes save_wave rounds itself.
_PCM_BITS = {'PCM_S8': 8, 'PCM_U8': 8, 'PCM_16': 16, 'PCM_24': 24, 'PCM_32': 32}


#: extensions soundfile cannot read the container from, and the container
_CONTAINERS = {'.aif': 'AIFF'}

#: containers libsndfile puts the file's own name in, or writes as two files
#: under one name. They are written under that name in a folder of their own
#: beside the path, and moved into place when they are whole.
_BY_NAME = ('MPC2K', 'SD2', 'SVX')

#: containers libsndfile 1.2.2 writes wrong samples into while it says nothing:
#: SDS at some lengths and with 8 or 24 bits, PAF with 24 bits on 3, 5, 6 or 7
#: channels, off by up to 0.8. What is written in them is read back and held
#: to what was meant. DWVW, in any container, it writes and cannot read.
_READ_BACK = ('SDS', 'PAF')

#: how many frames of Vorbis are written at a time, 5.9 s at 44.1 kHz. libvorbis puts the first
#: it is given on the stack, four bytes each. On Windows Python 3.9 has 2 MB of that and 3.13
#: has 3, and 12 or 18 s at once ended the program. A file this long is still written at once,
#: because its first 256 samples depend on how many there are
_VORBIS_AT_ONCE = 1 << 18

#: subtypes it writes wrong samples in, whatever the container: ALAC, once a
#: packet of 4096 frames holds loud noise (Gaussian of SD 0.2 and up, uniform
#: of +-0.5), comes back off by up to 2 in whole packets -- at 32 bits on any
#: number of channels, at 20 and 24 bits on two or more (libsndfile 1.2.0 and
#: 1.2.2). Sines and square waves come back right, and ALAC_16 did every time;
#: all four are read back. Their own float to integer conversion is
#: libsndfile's, so what is held to is one step of the subtype's bits.
_READ_BACK_SUBTYPES = {'ALAC_16': 16, 'ALAC_20': 20, 'ALAC_24': 24, 'ALAC_32': 32}


def _replace(source: str, target: str) -> None:
    """``os.replace``, again for a moment on Windows, where a virus scanner or
    an indexer holds a file it has just seen."""
    for wait in (0.01, 0.05, 0.2, None):
        try:
            os.replace(source, target)
            return
        except PermissionError as e:
            if os.name != 'nt':
                raise
            if wait is None:
                raise PermissionError(e.errno, "Permission denied; it may be open in "
                                               "another program") from e
            time.sleep(wait)


def _overwrite(source: str, target: str) -> bool:
    """Copy *source* over what is in *target*. False when that cannot begin,
    and then *target* is as it was: it does not open for writing, or it has to
    become shorter and will not, being mapped into another program's memory.
    """
    size = os.path.getsize(source)
    try:
        f = open(target, 'r+b')                     # 'w' would empty it first
    except OSError:
        return False
    with f:
        if size < os.path.getsize(target):
            try:
                f.truncate(size)
            except OSError:
                return False
        with open(source, 'rb') as whole:
            shutil.copyfileobj(whole, f)
    return True


def _settle(new: str, target: str) -> None:
    """Move the finished file *new* to *target*, with the permissions of the
    file there. Where nothing can take that one's place, *new* is copied over
    it instead, if it opens for writing: on Windows a file that another program
    has open, elsewhere one that is mounted by itself, as ``docker run -v
    ./cfg.yaml:/app/cfg.yaml`` does, or somebody else's in a folder like
    ``/tmp``."""
    try:
        there: Optional[os.stat_result] = os.stat(target)
    except OSError:
        there = None
    if there is not None:
        # the group people share it by, and its owner where this is root
        for whose in ((-1, there.st_gid), (there.st_uid, -1)):
            with contextlib.suppress(OSError, AttributeError):  # Windows has no chown
                os.chown(new, *whose)
        with contextlib.suppress(OSError):
            os.chmod(new, stat.S_IMODE(there.st_mode))
    try:
        _replace(new, target)
    except OSError as e:
        if (there is None or e.errno not in (errno.EACCES, errno.EPERM, errno.EBUSY)
                or not _overwrite(new, target)):
            raise
        os.unlink(new)


def _channels_written(container: str, subtype: str, sr: int, below: int) -> int:
    """The most channels under *below* that libsndfile writes *container*
    *subtype* with at *sr*, tried on a file in memory; 0 for none. In 1.2.0
    and 1.2.2 it takes from 1 up to a count of its own, 1, 2, 8, 255 or 256,
    and nothing past it."""
    def opens(n: int) -> bool:
        try:
            with sf.SoundFile(BytesIO(), 'w', sr, n, subtype, format=container):
                return True
        except Exception:
            return False

    low, high = 0, below
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if opens(middle) else (low, middle)
    return low


def _not_written(container: str, subtype: str, sr: int, channels: int) -> str:
    """Said for libsndfile's "Format not recognised.", which is all it says
    when it does not write *container* *subtype* with that many channels."""
    said = (f"libsndfile does not write {container} {str(subtype).upper()} with "
            f"{channels} channel{'s' if channels > 1 else ''}")
    most = _channels_written(container, subtype, sr, channels)
    if most:
        return (f"{said}; it writes it with {'up to ' if most > 1 else ''}{most} "
                f"channel{'s' if most > 1 else ''}")
    return f"{said} at {sr} Hz"


def _check_written(name: str, container: str, subtype: str, sr: int,
                   wave: np.ndarray) -> None:
    """Refuse the file *name* unless libsndfile reads back what was meant.

    Some containers keep a rate of their own: WVE has 8 kHz alone, XI 44.1 kHz,
    HTK a period in 100 ns, SDS rounds it, and SVX and MPC2K keep 16 bits of
    it, 96 kHz coming back as 30464 Hz. Some it cannot open again, DWVW, and
    in some the samples are wrong (:data:`_READ_BACK`,
    :data:`_READ_BACK_SUBTYPES`). Raised while the file is still the
    temporary one, so what was at the path stays as it was. RAW has no
    header.
    """
    if container == 'RAW' or not os.path.isfile(name):
        return
    try:
        info = sf.info(name)
    except MemoryError:
        raise
    except Exception as e:
        why = getattr(e, 'error_string', None) or str(e) or type(e).__name__
        raise ValueError(f"libsndfile cannot read back the {container} file it wrote: "
                         f"{why}") from None
    if info.samplerate != sr:
        raise ValueError(f"{container} holds the rate as {info.samplerate} Hz, not the {sr} Hz "
                         f"of the clip, which would play at {info.samplerate} Hz; resample "
                         f"it to a rate {container} holds or write another format")
    shape = (len(wave), 1 if wave.ndim == 1 else wave.shape[1])
    # more frames is the last block of an ADPCM or G.721 filled up, as it is
    if info.channels != shape[1] or info.frames < shape[0]:
        raise ValueError(f"libsndfile wrote {container} with {info.frames} frames of "
                         f"{info.channels} channel(s) for {shape[0]} of {shape[1]}")
    bits = _READ_BACK_SUBTYPES.get(str(subtype).upper())
    if container in _READ_BACK or bits or str(subtype).upper().startswith('DWVW'):
        try:
            back, _ = sf.read(name, dtype='float64', always_2d=True)
        except MemoryError:
            raise
        except Exception as e:
            why = getattr(e, 'error_string', None) or str(e) or type(e).__name__
            raise ValueError(f"libsndfile cannot read back the {container} {subtype} "
                             f"file it wrote: {why}") from None
        meant = _as_written(wave).reshape(shape)
        back = back[:shape[0]]
        off = float(np.max(np.abs(back - meant))) if meant.size else 0.0
        if bits:
            if not off <= 2.0 ** (1 - bits):
                raise ValueError(f"libsndfile's ALAC encoder wrote {subtype} with samples off "
                                 f"by up to {off:.2g}, as it does with loud noise; write "
                                 f"ALAC_16, or FLAC or WAV with PCM_24")
        elif not off <= 1e-6:
            raise ValueError(f"libsndfile wrote {container} {subtype} with samples "
                             f"off by up to {off:.2g}; write another subtype or format")


def _as_written(wave: np.ndarray) -> np.ndarray:
    """What libsndfile is handed, as the floats it reads back: an integer
    type on its own full scale."""
    if np.issubdtype(wave.dtype, np.integer):
        return wave.astype(np.float64) / (2.0 ** (8 * wave.dtype.itemsize - 1))
    return wave.astype(np.float64)


def _too_long(path: str) -> bool:
    """Whether *path* is past what the system takes for a file: 255 for its
    name (characters on Windows, bytes elsewhere), and on Windows 259
    characters for the whole path, the limit while long paths are off."""
    name = os.path.basename(path)
    if os.name == 'nt':
        return len(name) > 255 or len(os.path.abspath(path)) > 259
    return len(os.fsencode(name)) > 255


def _temporary_beside(target: str) -> str:
    """A path beside *target* that nothing is at, for what is written before
    it takes *target*'s place, named for whoever finds it left behind:
    ``.kudio-take.wav.3f2a9c01.tmp``. Where that would make the path too long
    and fail a write that *target* itself takes, the name is no longer than
    *target*'s: ``.kudio`` and random letters, or a dot and random letters
    for a name under 10 characters."""
    folder, name = os.path.split(target)
    size = len(name)
    for attempt in itertools.count(1):
        random = secrets.token_hex(4)
        path = os.path.join(folder, f".kudio-{name}.{random}.tmp")
        if _too_long(path):
            short = f".kudio{random}" if size >= 10 else '.' + random * 2
            path = os.path.join(folder, short[:size])
            # a name of 4 letters has 65536 of them
            size += attempt % 50 == 0
        if not os.path.lexists(path):
            return path
    raise AssertionError('unreachable')


def _open_here(there: os.stat_result) -> bool:
    """Whether this program has the file *there* open, or prints to it. What it
    reads or prints from then on would be in the one that was replaced."""
    opened = {1, 2}
    with contextlib.suppress(OSError):              # Windows has no such folder
        opened.update(int(name) for name in os.listdir('/dev/fd') if name.isdigit())
    for number in opened:
        with contextlib.suppress(OSError):          # closed by now, as that of listdir is
            if os.path.samestat(os.fstat(number), there):
                return True
    return False


def _begun(temporary: str, there: Optional[os.stat_result]) -> bool:
    """Make *temporary*, still empty, for what is to take the place of the file
    *there*, so that nobody can read in it what that one is closed to. False
    when that file is in a folder that takes no new one."""
    mode = 0o666 if there is None else stat.S_IMODE(there.st_mode) | 0o600
    try:
        os.close(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode))
    except OSError as e:
        if there is None or e.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        return False
    return True


def _put_over(target: str, write: Callable[[str], Any]) -> None:
    """Have *write* make *target* where it is, because nothing can take its
    place. It is made in the system's temporary folder and copied over the file
    there, which so stays as it was when libsndfile gives up. Where that folder
    takes nothing either, it is written straight to *target*."""
    if os.path.exists(target):
        with contextlib.suppress(OSError), tempfile.TemporaryDirectory() as folder:
            made = os.path.join(folder, 'made')
            write(made)
            if _overwrite(made, target):
                return
    write(target)


def _put_in_place(path: PathLike, container: str, write: Callable[[str], Any],
                  keep_open: bool = False) -> None:
    """Have *write* make *path*: in a temporary file beside it, which takes its
    place when it is whole.

    Until then the file that is at *path* is not touched. libsndfile empties a
    file as it opens it, and only then finds that FLAC takes 8 channels, that
    it has no bitrate for the rate, that the disk is full.

    Windows does not let a file be replaced while another program has it open.
    The finished one is then copied over it, if it opens for writing; a disk
    that fails in the middle of that does damage the file. :func:`_settle` has
    where else that is so, and it is so in a folder that takes no new file, for
    10:30.wav on Windows, which is a stream of the file 10 that nothing can be
    moved to, and with *keep_open* for a file this program has open itself.
    :func:`save_wave` replaces that one, so that the old file can be read in
    blocks while the new one is written under its name.

    A link stays one, and the file it points to is replaced. What is no
    ordinary file, /dev/null for one, is written as it is, and so is a link
    that names no path: ``/dev/fd/63``, which a shell has for ``>(gzip)``, says
    ``pipe:[4026]``, and of a file that was deleted its old name.

    The temporary file is deleted when the write fails or is interrupted. A
    process that is killed, or a machine that loses power, leaves it there,
    under the name :func:`_temporary_beside` gives it.
    """
    target = os.path.realpath(path) if os.path.islink(path) else str(path)
    try:
        there: Optional[os.stat_result] = os.stat(path)
    except OSError:
        there = None
    if there is not None and not (stat.S_ISREG(there.st_mode) and os.path.exists(target)):
        write(str(path))
        return
    if there is not None and not os.access(target, os.W_OK):
        # replacing it would only ask for the folder's permission
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    if (os.name == 'nt' and ':' in os.path.basename(target)
            or keep_open and there is not None and _open_here(there)):
        _put_over(target, write)
        return
    if container in _BY_NAME:
        _put_by_name(target, write)
        return
    temporary = _temporary_beside(target)
    try:
        if _begun(temporary, there):
            write(temporary)
            _settle(temporary, target)
        else:
            _put_over(target, write)
    except BaseException as e:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        if isinstance(e, OSError) and e.filename == temporary:
            # said of the file that was asked for, and not in Windows' own language
            raise OSError(e.errno, os.strerror(e.errno), str(path)) from e
        raise


def _not_put(path: PathLike, e: Exception) -> AudioIOError:
    """*e*, which stopped *path* from being written, in the operating system's words
    or libsndfile's, without the name of the temporary file."""
    why = getattr(e, 'error_string', None) or getattr(e, 'strerror', None) or str(e)
    return AudioIOError(f"Could not write audio file: {path} ({why or type(e).__name__})")


def _moved(made: PathLike, path: Path) -> None:
    """Put *made*, a finished WAV file, at *path* as :func:`save_wave` puts one there."""
    def move(name: str) -> None:
        # a pipe is written to
        if os.path.isfile(name) or not os.path.exists(name):
            with contextlib.suppress(OSError):      # another disk, reached through a link
                _replace(str(made), name)
                return
        shutil.copyfile(made, name)

    try:
        _put_in_place(path, 'WAV', move)
    except MemoryError:
        raise
    except Exception as e:
        raise _not_put(path, e) from e


def _put_by_name(target: str, write: Callable[[str], Any]) -> None:
    """Have *write* make *target* under its own name in a folder of its own
    beside it, then move what it made into place: the file holds its name,
    and SD2 writes a second one, ``._name``. Written straight to the path,
    an SVX of two channels that libsndfile gave up on left the file there
    at 0 bytes.

    Each file takes its place the way :func:`_put_in_place` puts one there:
    with the permissions of the file it replaces, and on Windows copied over
    one that another program has open. SD2's two go one after the other, and
    a copy of each file there is kept until both are in place: if the second
    cannot go, the first is put back, so neither has changed. Should putting
    it back fail as well, the error says which file is the new one.
    """
    parent = os.path.dirname(target)
    folder = _temporary_beside(target)
    os.mkdir(folder)
    try:
        write(os.path.join(folder, os.path.basename(target)))
        made = sorted(os.listdir(folder))
        kept = {}
        if len(made) > 1:                   # to put back if the second cannot go
            for name in made:
                if os.path.isfile(os.path.join(parent, name)):
                    kept[name] = os.path.join(folder, f"{name}.kept")
                    shutil.copy2(os.path.join(parent, name), kept[name])
        moved: List[str] = []
        try:
            for name in made:
                _settle(os.path.join(folder, name), os.path.join(parent, name))
                moved.append(name)
        except BaseException as e:
            for name in reversed(moved):
                here = os.path.join(parent, name)
                try:
                    if name in kept:
                        _settle(kept[name], here)
                    else:
                        os.unlink(here)
                except OSError as again:
                    raise OSError(f"{e}; {here} stays the new file, since putting it "
                                  f"back failed as well ({again})") from e
            raise
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _subtype_for(container: str, subtype: Optional[str], path) -> str:
    """*subtype*, or with none PCM_16 where *container* holds it and its own
    default otherwise; AudioIOError for one named that it does not hold."""
    if container not in sf.available_formats():
        return subtype or 'PCM_16'          # said when the write is tried
    if subtype is None:
        if sf.check_format(container, 'PCM_16'):
            return 'PCM_16'
        return sf.default_subtype(container) or 'PCM_16'
    if not sf.check_format(container, str(subtype).upper()):
        raise AudioIOError(f"Could not write audio file: {path} ({container} does not "
                           f"hold subtype {subtype!r}; it holds "
                           f"{', '.join(sorted(sf.available_subtypes(container)))})")
    return subtype


#: The function save_wave's warning of the samples it clipped is said in the
#: name of: a function that writes through it names itself, and one that
#: lists the files it clipped once they are all written, as Synthesizer does,
#: sets None, and save_wave says nothing of them.
_CLIPPING_SAID_BY: contextvars.ContextVar = contextvars.ContextVar(
    'kudio_clipping_said_by', default='save_wave')


@contextlib.contextmanager
def _clipping_said_by(where: Optional[str]):
    """save_wave's warning of the samples it clipped in the name of *where*,
    or none with *where* None."""
    token = _CLIPPING_SAID_BY.set(where)
    try:
        yield
    finally:
        _CLIPPING_SAID_BY.reset(token)


def save_wave(path: PathLike, wave: np.ndarray, sr: int,
              d_sample: Optional[int] = None, subtype: Optional[str] = None) -> None:
    """Write *wave* to an audio file via soundfile.

    The container follows the extension, the way soundfile picks it: a
    ``.wav`` path writes WAV, ``.flac`` writes FLAC, and ``.aiff`` or
    ``.aif`` AIFF.

    The file is written beside *path* and replaces it when it is whole, so a
    write that fails leaves the file that was there as it was. Some files cannot
    be replaced and are overwritten with the finished one: if the disk fails in
    the middle of that, the file is damaged. On Windows it is one that another
    program has open, elsewhere one mounted by itself into a container and
    somebody else's in a folder like ``/tmp``, and on both one in a folder that
    takes no new files. It does not wait until the new file is on the disk, so
    a power cut right after it can still cost both.

    A write cut off where nothing gets to clean up after it -- the process
    killed, the window closed, the power gone -- leaves what it had written
    beside *path*, as ``.kudio-take.wav.3f2a9c01.tmp`` for ``take.wav``, or
    under a name as short as the file's where that one would make the path too
    long. It holds nothing else and can be deleted.

    :param subtype: soundfile subtype — ``'PCM_16'``, ``'PCM_24'``, ``'FLOAT'``
        (32-bit float), ... see ``soundfile.available_subtypes()``. Omitted, it
        is ``'PCM_16'`` where the format holds it and the format's own default
        otherwise (``soundfile.default_subtype``): ``'VORBIS'`` for ``.ogg``,
        ``'MPEG_LAYER_III'`` for ``.mp3``.
    :param d_sample: optional resample rate before writing.

    Integer input is scaled by its own type's full scale, the way soundfile
    reads such a file back: int16 by ``1 / 32768``, int32 by ``1 / 2**31``,
    and unsigned types around their midpoint, so a 16-bit array is written
    unchanged. Float input is written as it is; ``DOUBLE`` keeps float64, and
    ``PCM_32`` and ``ALAC_32`` are worked out in float64 as well, so int32 and
    float64 input keep all 32 bits rather than the 24 of float32 -- in
    ``ALAC_32``, where libsndfile writes it right at all, which loud noise it
    does not: see below. A row ``(1, n)`` is one channel.

    A fixed-point *subtype* clips anything beyond ±1.0 to full scale, with a
    warning that counts the samples, and every ``PCM_*`` subtype is rounded to
    the nearest step. Both are done here rather than left to libsndfile, whose
    conversion floors -- every sample half a step low -- and wraps around
    unless clipping has been switched on: 1.2 comes back as -0.8. Whether it
    has been is up to the soundfile release. :class:`kudio.Synthesizer` lists
    the files it clipped once they are all written, and says nothing per file.

    :raises ValueError: for an *sr* or *d_sample* that is not a positive whole
        rate, for a *d_sample* that would make the clip as long as
        :func:`resample` refuses to make it, and for a *wave* that is neither
        ``(frames,)`` nor ``(frames, channels)`` with 1 to 1024 channels, that is
        channels first, or that holds 64-bit integers.
    :raises AudioIOError: for a *subtype* the format does not hold, with the
        ones it does, for Vorbis past 255 channels or 200 kHz, which crash
        libsndfile, and if any sample is NaN or inf, before anything is
        written or any folder created. Neither subtype family survives one:
        ``FLOAT`` keeps it, and an integer subtype writes NaN as a zero that
        reads back as silence, and inf as a full-scale sample. For more
        channels than libsndfile writes in that format and subtype, with the
        most it does: one in SVX, SDS, HTK, WVE and XI and with GSM610,
        G.721/G.723, DWVW, NMS ADPCM or VOX ADPCM; two in MP3, VOC, AVR and
        MPC2K and with IMA or MS ADPCM; 8 in FLAC, 255 in Opus, 256 in IRCAM.
        And for a file libsndfile does not read back as meant: a rate its
        header cannot hold (WVE, XI, HTK, SDS, and SVX or MPC2K past 65535
        Hz), a file it cannot open again (DWVW), or samples it got wrong
        (some SDS and PAF; and ALAC at 20, 24 and 32 bits, whose encoder
        writes loud noise off by up to 2 in whole packets: every ALAC file is
        read back). The file at *path* stays as it was in every case.

    >>> tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
    >>> kudio.save_wave("out/take.wav", tone, 16000)                     # 16-bit PCM
    >>> kudio.save_wave("out/take.flac", tone, 16000, subtype="PCM_24")
    >>> kudio.audio_info("out/take.flac").subtype
    'PCM_24'
    """
    path = given_path(path, 'path', 'save_wave')
    if empty(path):
        raise AudioIOError(f"Could not write audio file: {EMPTY}")
    if os.path.isdir(path):
        # said as file_load says it, not as an extension there is no format for
        raise AudioIOError(f"Could not write audio file: {path} (it is a folder, not a file)")
    _no_file_in_the_way(path)
    sr = _check_rate(sr, where='save_wave')
    d_sample = _check_rate(d_sample, 'd_sample', optional=True, where='save_wave')
    # soundfile takes the container from the extension spelled as libsndfile
    # names it, so .aiff writes and .aif, AIFF's other usual extension, does not
    suffix = Path(path).suffix.lower()
    container = _CONTAINERS.get(suffix, suffix[1:].upper())
    subtype = _subtype_for(container, subtype, path)
    if str(subtype).upper().startswith('DWVW'):
        # in AIFF the read-back caught it, and RAW, which has no header to read
        # back, kept a file nothing could open
        raise AudioIOError(f"Could not write audio file: {path} (libsndfile writes "
                           f"{subtype} in any format and cannot read it back; write "
                           f"another subtype)")
    wave = channels_last(real_samples(wave, 'save_wave'), 'save_wave', clip=False)
    if wave.ndim not in (1, 2) or (wave.ndim == 2 and not 1 <= wave.shape[1] <= 1024):
        raise ValueError(f"save_wave(): writes (frames,) or (frames, channels) with 1 to "
                         f"1024 channels, got shape {wave.shape}")
    channels = 1 if wave.ndim == 1 else wave.shape[1]
    if container == 'OGG' and str(subtype).upper() == 'VORBIS':
        # past these libsndfile 1.2.0 and 1.2.2 crash the program instead of refusing
        if channels > 255:
            raise AudioIOError(f"Could not write audio file: {path} (libsndfile does not "
                               f"write OGG VORBIS with {channels} channels; it writes it "
                               f"with up to 255 channels)")
        if (d_sample or sr) > 200000:
            raise AudioIOError(f"Could not write audio file: {path} (libsndfile does not "
                               f"write OGG VORBIS at {d_sample or sr} Hz; it writes it at "
                               f"up to 200000 Hz)")
    # float32 holds 24 bits, which is every bit of PCM_24 and less than PCM_32
    precision = (np.float64 if str(subtype).upper() in ('DOUBLE', 'PCM_32', 'ALAC_32')
                 else np.float32)

    if np.issubdtype(wave.dtype, np.integer):
        limits = np.iinfo(wave.dtype)
        if limits.min == 0:                      # unsigned: silence is the middle
            middle = (int(limits.max) + 1) / 2.0
            wave = ((wave.astype(np.float64) - middle) / middle).astype(precision)
        else:
            wave = (wave.astype(np.float64) / -float(limits.min)).astype(precision)
    else:
        if precision is np.float32:
            # cast, a sample past 3.4e38 is inf, and refused below as not finite
            fits(wave, 'save_wave', AudioIOError, works='float32')
        wave = wave.astype(precision)

    bad = _count_non_finite(wave)
    if bad:
        # Neither subtype family survives this. `FLOAT` writes the NaN out,
        # and every reader of that file gets nan back for the peak, the RMS
        # and the loudness; an integer subtype converts it to a zero, which is
        # worse, because the clip then reads as plain silence and nothing ever
        # says otherwise. One truncated file or one divide by a silent frame
        # upstream is enough, so it stops here with the name of the file.
        raise AudioIOError(
            f"refusing to write {path}: {bad} of {wave.size} sample(s) are "
            f"not finite (NaN or inf). Written as FLOAT they stay, and as an "
            f"integer subtype they become zeros that read back as silence. "
            f"Find what produced them -- a gain computed from a silent frame "
            f"is the usual one -- or drop the clip.")

    if d_sample is not None and d_sample != sr:
        with called_as('save_wave', 'resample'):
            wave = resample(wave, sr, d_sample)    # along the frames, not the channels
        sr = d_sample

    if _is_fixed_point(subtype):
        over = int(np.count_nonzero(np.abs(wave) > 1.0))
        who = _CLIPPING_SAID_BY.get()
        if over and who:
            warn(f"{who}(): {over} of the {wave.size} samples are past full scale, the "
                 f"highest at {float(np.max(np.abs(wave))):.3g}, and are clipped to it in "
                 f"{path} ({subtype})")
        wave = np.clip(wave, -1.0, 1.0)
        bits = _PCM_BITS.get(str(subtype).upper())
        if bits:
            # Rounded here to the subtype's own step and handed over as the
            # integer type that holds it, shifted to the top bits. libsndfile
            # keeps the top bits of an integer, so nothing is floored on the
            # way out -- flooring would leave PCM_24 and PCM_U8 a third and a half
            # of a step low on average.
            width = 16 if bits <= 16 else 32
            full = 2.0 ** (bits - 1)
            steps = np.clip(np.round(wave.astype(np.float64) * full), -full, full - 1)
            wave = (steps * 2.0 ** (width - bits)).astype(
                np.int16 if width == 16 else np.int32)

    Path(path).parent.mkdir(exist_ok=True, parents=True)
    try:
        if container not in sf.available_formats():
            raise TypeError(f"there is no format to take from the extension {suffix!r}")
        def write(name: str) -> None:
            try:
                if str(subtype).upper() == 'VORBIS' and len(wave) > _VORBIS_AT_ONCE:
                    with sf.SoundFile(name, 'w', sr, channels, subtype, format=container) as f:
                        for at in range(0, len(wave), _VORBIS_AT_ONCE):
                            f.write(wave[at:at + _VORBIS_AT_ONCE])
                else:
                    sf.write(name, wave, sr, subtype=subtype, format=container)
            except Exception as e:
                if getattr(e, 'error_string', None) != 'Format not recognised.':
                    raise
                raise ValueError(_not_written(container, subtype, sr, channels)) from None
            _check_written(name, container, subtype, sr, wave)

        _put_in_place(Path(path), container, write)
    except MemoryError:
        raise
    except Exception as e:
        raise _not_put(path, e) from e


def copy_waves(path: PathLike, wave_: Any) -> List[Path]:
    """Copy wave files into directory *path* and return where they went.

    Note the order: the destination comes first. *wave_* is anything
    :func:`check_input` accepts -- a file, a folder, a ``.txt`` list, or a list
    of those. Files land flat in *path*; a name already taken there gets a free
    one (:func:`check_file`), so two talkers' ``sx133.wav`` both arrive.

    :param path: the folder to copy into; it is created if need be.
    :param wave_: the files to copy, as :func:`check_input` takes them.
    :returns: the paths of the copies, in the order the files were found.
    :raises ValueError: when *path* is a file, or is called ``.wav`` and is no
        folder: the two arguments the other way round. And for either given
        as '', before any folder is made.

    >>> kudio.save_wave("raw/spk1/a.wav", np.zeros(160), 16000)
    >>> kudio.save_wave("raw/spk2/a.wav", np.zeros(160), 16000)
    >>> [p.as_posix() for p in kudio.copy_waves("picked", "raw")]
    ['picked/a.wav', 'picked/a2.wav']
    """
    path = given_path(path, 'path', 'copy_waves')
    wave_ = given_path(wave_, 'wave_', 'copy_waves', PATHS)
    for name, value in (('path', path), ('wave_', wave_)):
        if empty(value):
            raise ValueError(f"copy_waves(): {name}={EMPTY}")
    path = Path(path)
    if path.is_file() or (path.suffix.lower() == '.wav' and not path.is_dir()):
        raise ValueError(f"copy_waves(): the folder to copy to comes first, and {path} is "
                         f"{'a file' if path.is_file() else 'no folder'}")
    blocker = file_in_the_way(path)
    if blocker is not None:
        raise ValueError(f"copy_waves(): the folder to copy to, {path}, cannot be made: "
                         f"{blocker} is a file, not a folder")

    with called_as('copy_waves', 'check_input'):
        files, skipped = check_input(wave_)
    for item in skipped:
        log.warning("Not copied, not an existing .wav file: %s", item)
    if not files:
        # before the folder is made: it was, empty, beside a [] for a typo
        _source_there(wave_, 'copy_waves', 'wave_')
        raise AudioIOError(f"copy_waves(): no audio files found in {wave_!r}")
    path.mkdir(exist_ok=True, parents=True)
    copied = []
    for w in tqdm(files, desc=f"[kudio] Copying waves to {path.resolve()}",
                  disable=len(files) < 2):
        target = Path(check_file(path / w.name, rename=True))
        shutil.copy(str(w), target)
        copied.append(target)
    return copied


@dataclass(frozen=True)
class ConvertResult:
    """What :func:`convert_folder` did: ``written`` files of ``total``, the
    ``outputs`` written, and ``failed`` as ``(path, reason)`` pairs. It is false
    when anything failed, so ``if not result:`` catches a partial run."""
    written: int
    total: int
    outputs: List[Path]
    failed: List[Tuple[Path, str]]

    def __bool__(self) -> bool:
        return not self.failed

    def __str__(self) -> str:  # pragma: no cover - presentation only
        return f"{self.written}/{self.total} written, {len(self.failed)} failed"


def convert_folder(src: Any, dst: PathLike, *,
                   sr: Optional[int] = None,
                   mono: bool = True,
                   subtype: str = 'PCM_16',
                   trim_db: Optional[float] = None,
                   peak: Optional[float] = None,
                   lufs: Optional[float] = None,
                   overwrite: bool = False,
                   progress: Optional[Callable[[int, int, Path], None]] = None,
                   on_error: str = 'collect',
                   root: Optional[PathLike] = None) -> ConvertResult:
    """Resample / re-encode / trim / normalise every ``.wav`` file under *src*.

    *src* is anything :func:`check_input` accepts — a folder, a file, a ``.txt``
    manifest, or a list of those. The output mirrors the input's directory
    structure below *dst*, so two files with the same name in different
    subfolders do not collide. A folder is mirrored from itself; a list or a
    manifest from the deepest folder its files share, or from *root*.

    >>> tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(44100) / 44100)
    >>> kudio.save_wave("raw/spk1/a.wav", tone, 44100)
    >>> kudio.save_wave("raw/spk2/a.wav", tone, 44100)
    >>> result = kudio.convert_folder("raw/", "16k/", sr=16000, lufs=-23.0)
    >>> print(result)
    2/2 written, 0 failed
    >>> [p.as_posix() for p in result.outputs]
    ['16k/spk1/a.wav', '16k/spk2/a.wav']

    :param src: the files to convert, as :func:`check_input` takes them.
    :param dst: the folder the outputs go to.
    :param sr: the rate to write at, in Hz; None, the default, keeps each
        file's own.
    :param mono: mix to one channel. True by default; False keeps the
        channels.
    :param subtype: the sample format written, ``'PCM_16'`` by default.
    :param trim_db: ``top_db`` for :func:`kudio.trim_silence`; ``None`` skips it.
    :param peak: peak-normalise target (e.g. ``0.99``).
    :param lufs: loudness-normalise target in LUFS (e.g. ``-23.0``). Mutually
        exclusive with *peak* — normalising twice would undo the first one.
    :param overwrite: by default an existing output is renamed rather than
        replaced (:func:`check_file`).
    :param progress: optional ``callback(done, total, path)``.
    :param on_error: ``'collect'`` (default) records the failure and carries on;
        ``'raise'`` stops at the first one. A missing package
        (:class:`~kudio.exceptions.DependencyError`, soxr for *sr*) is raised
        either way: it would fail every file the same way.
    :param root: the folder the output layout is measured from. Every input
        has to be inside it.
    :raises ValueError: before the first file is read, for an *sr* that is not
        a positive whole rate, a *subtype* a WAV file does not hold, a *trim_db*
        or *peak* that is not a finite number above 0, a *lufs* that is not a
        finite number, *peak* and *lufs* together, an unknown *on_error*, or a
        *dst* or *root* given as ''. Met file by file it would fail every file
        the same way. And for a *dst* that is *src* itself, where the files
        written would land on the ones read.
    :returns: a :class:`ConvertResult`, false when any file failed.
    """
    src = given_path(src, 'src', 'convert_folder', PATHS)
    dst = given_path(dst, 'dst', 'convert_folder')
    root = given_path(root, 'root', 'convert_folder')
    mono = flag(mono, 'mono', 'convert_folder', ValueError)
    overwrite = flag(overwrite, 'overwrite', 'convert_folder', ValueError)
    sr = _check_rate(sr, optional=True, where='convert_folder')
    _check_subtype(subtype, 'convert_folder')
    for name, value, span in (('trim_db', trim_db, dict(above=0, of=' of dB')),
                              ('peak', peak, dict(above=0)),
                              ('lufs', lufs, dict(of=' of LUFS'))):
        if value is not None:
            within(value, name, 'convert_folder', ValueError, **span)
    if peak is not None and lufs is not None:
        raise ValueError("convert_folder(): pass peak= or lufs=, not both")
    if on_error not in ('collect', 'raise'):
        raise ValueError(f"convert_folder(): on_error must be 'collect' or 'raise', "
                         f"got {on_error!r}")
    _progress(progress, 'convert_folder')

    _output_folder(dst, 'convert_folder')
    if empty(root):
        raise ValueError(f"convert_folder(): root={EMPTY}")
    if empty(src):
        raise AudioIOError(f"convert_folder(): no audio files found in {EMPTY}")
    _source_there(src, 'convert_folder')
    _not_into_itself(src, dst, 'convert_folder')
    with called_as('convert_folder', 'check_input'):
        files, skipped = check_input(src)
    files = _not_in_dst(files, src, dst, 'convert_folder')
    if not files:
        raise AudioIOError(f"convert_folder(): no audio files found in {src!r}")

    root = _source_root(src, files, root)
    out_root = Path(dst)
    out_root.mkdir(parents=True, exist_ok=True)

    outputs: List[Path] = []
    # an entry check_input could not use is a failure like any other, not
    # something to drop: a typo in a list would leave "1/1 written"
    failed: List[Tuple[Path, str]] = [
        (Path(str(item)), "not an existing .wav file") for item in skipped]

    for n, f in enumerate(files, 1):
        try:
            with layout_known():
                y, rate = file_load(f, sr=sr, mono=mono)
                # empty before trimming is said as that: "empty after
                # trimming" sent the reader looking at trim_db
                if y.size == 0:
                    raise AudioIOError(f"convert_folder(): {f} holds no samples")
                if trim_db is not None:
                    from kudio.effects.silence import trim_silence
                    y = trim_silence(y, top_db=trim_db)[0]
                    if y.size == 0:
                        raise AudioIOError(f"convert_folder(): nothing is left of {f} after "
                                           f"trimming at trim_db={trim_db:g}")
                if peak is not None:
                    from kudio.effects.augment import normalize
                    y = normalize(y, peak=peak)
                elif lufs is not None:
                    from kudio.core.loudness import normalize_lufs
                    y = normalize_lufs(y, rate, lufs=lufs)

                target = (out_root / _relative(f, root)).with_suffix(WAVE_SUFFIX)
                target = Path(check_file(target, rename=not overwrite))
                with _clipping_said_by('convert_folder'):
                    save_wave(target, y, rate, subtype=subtype)
            outputs.append(target)
        except (DependencyError, MemoryError):
            raise
        except Exception as e:
            if on_error == 'raise':
                raise
            failed.append((Path(f), f"{type(e).__name__}: {e}"))
        if progress is not None:
            progress(n, len(files), Path(f))

    return ConvertResult(written=len(outputs), total=len(files) + len(skipped),
                         outputs=outputs, failed=failed)


class LoadAudio:
    """Iterate over the ``.wav`` files found (recursively) in a directory,
    collected the way :func:`check_input` collects them.

    The loaders of this module come along as static methods, so one object
    gives a GUI both the list and the means to read it.

    :param waves_dirs: the folder to collect from.
    :raises NotADirectoryError: for a folder that is not there, or a path
        that is empty.

    >>> kudio.save_wave("raw/a.wav", np.zeros(160), 16000)
    >>> kudio.save_wave("raw/sub/b.wav", np.zeros(160), 16000)
    >>> takes = kudio.LoadAudio("raw")
    >>> len(takes), [p.as_posix() for p in takes]
    (2, ['raw/a.wav', 'raw/sub/b.wav'])
    """

    def __init__(self, waves_dirs: PathLike):
        waves_dirs = given_path(waves_dirs, 'waves_dirs', 'LoadAudio', PATHS)
        if empty(waves_dirs):
            raise NotADirectoryError(f"Folder not found: {EMPTY}")
        self.sr_pth = Path(waves_dirs)
        if self.sr_pth.is_file():
            raise NotADirectoryError(f"Folder not found: {self.sr_pth.absolute()} (it is a "
                                     f"file, not a folder)")
        if not self.sr_pth.is_dir():
            raise NotADirectoryError(f"Folder not found: {self.sr_pth.absolute()}")
        self.files = check_input(self.sr_pth)[0]
        self.nf = len(self.files)

    def __iter__(self):
        return iter(self.files)

    def __len__(self) -> int:
        return self.nf

    check_input = staticmethod(check_input)
    file_load = staticmethod(file_load)
    load_wave = staticmethod(load_wave)
    load_waves = staticmethod(load_waves)
    copy_waves = staticmethod(copy_waves)
