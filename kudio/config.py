# -*- coding: utf-8 -*-
"""YAML-backed configuration with attribute access.

>>> cfg = kudio.KudioConfig()
>>> cfg.train.clean = 'data/train/clean'
>>> cfg.write_config('TrainConfig.yaml')
True
>>> kudio.KudioConfig.load_config('TrainConfig.yaml').train.clean
'data/train/clean'
"""
from __future__ import annotations

import copy
import logging
import warnings
from pathlib import Path, PurePath
from typing import Any, Optional

import numpy as np
import yaml

from kudio._paths import given_path
from kudio._numbers import flag
from kudio import _textfile
from kudio._textfile import plain

__all__ = ['KudioConfig', 'KC']

log = logging.getLogger(__name__)


class Dict(dict):
    """dict subclass with attribute access and recursive conversion.

    Vendored from the `addict <https://github.com/mewwts/addict>`_ project
    (MIT license), trimmed to what kudio needs.
    """

    def __init__(__self, *args, **kwargs):
        object.__setattr__(__self, '__parent', kwargs.pop('__parent', None))
        object.__setattr__(__self, '__key', kwargs.pop('__key', None))
        object.__setattr__(__self, '__frozen', False)
        for arg in args:
            if not arg:
                continue
            if isinstance(arg, dict):
                for key, val in arg.items():
                    __self[key] = __self._hook(val)
            elif isinstance(arg, tuple) and (not isinstance(arg[0], tuple)):
                __self[arg[0]] = __self._hook(arg[1])
            else:
                for key, val in iter(arg):
                    __self[key] = __self._hook(val)

        for key, val in kwargs.items():
            __self[key] = __self._hook(val)

    def __setattr__(self, name, value):
        if hasattr(self.__class__, name):
            raise AttributeError(
                f"'Dict' object attribute {name!r} is read-only")
        self[name] = value

    def __setitem__(self, name, value):
        is_frozen = (hasattr(self, '__frozen') and
                     object.__getattribute__(self, '__frozen'))
        if is_frozen and name not in super().keys():
            raise KeyError(name)
        super().__setitem__(name, value)
        try:
            p = object.__getattribute__(self, '__parent')
            key = object.__getattribute__(self, '__key')
        except AttributeError:
            p = None
            key = None
        if p is not None:
            p[key] = self
            object.__delattr__(self, '__parent')
            object.__delattr__(self, '__key')

    @classmethod
    def _hook(cls, item):
        if isinstance(item, dict):
            return cls(item)
        if isinstance(item, (list, tuple)):
            return type(item)(cls._hook(elem) for elem in item)
        return item

    def __getattr__(self, item):
        return self.__getitem__(item)

    def __missing__(self, name):
        if object.__getattribute__(self, '__frozen'):
            raise KeyError(name)
        return self.__class__(__parent=self, __key=name)

    def __delattr__(self, name):
        del self[name]

    def to_dict(self) -> dict:
        """The config as plain dicts, however deep in lists they sit."""
        base = {}
        for key, value in self.items():
            if isinstance(value, (list, tuple)):
                base[key] = type(value)(_undict(item) for item in value)
            else:
                base[key] = _undict(value)
        return base

    def copy(self):
        return copy.copy(self)

    def deepcopy(self):
        return copy.deepcopy(self)

    def __deepcopy__(self, memo):
        other = self.__class__()
        memo[id(self)] = other
        for key, value in self.items():
            other[copy.deepcopy(key, memo)] = copy.deepcopy(value, memo)
        return other

    def update(self, *args, **kwargs):
        other = {}
        if args:
            if len(args) > 1:
                raise TypeError("update expected at most 1 argument")
            other.update(args[0])
        other.update(kwargs)
        for k, v in other.items():
            if ((k not in self) or
                    (not isinstance(self[k], dict)) or
                    (not isinstance(v, dict))):
                self[k] = v
            else:
                self[k].update(v)

    def __getnewargs__(self):
        return tuple(self.items())

    def __getstate__(self):
        return self

    def __setstate__(self, state):
        self.update(state)

    def __or__(self, other):
        if not isinstance(other, (Dict, dict)):
            return NotImplemented
        new = Dict(self)
        new.update(other)
        return new

    def __ror__(self, other):
        if not isinstance(other, (Dict, dict)):
            return NotImplemented
        new = Dict(other)
        new.update(self)
        return new

    def __ior__(self, other):
        self.update(other)
        return self

    def setdefault(self, key, default=None):
        if key in self:
            return self[key]
        self[key] = default
        return default

    def freeze(self, should_freeze: bool = True):
        object.__setattr__(self, '__frozen', should_freeze)
        for val in self.values():
            if isinstance(val, Dict):
                val.freeze(should_freeze)

    def unfreeze(self):
        self.freeze(False)


def _undict(value: Any) -> Any:
    """*value* with every :class:`Dict` in it a plain dict. A container with
    none in it is handed back as it is, so that a list used twice is still one
    list, which YAML writes once and refers to."""
    if isinstance(value, Dict):
        return value.to_dict()
    if isinstance(value, dict):
        made = {k: _undict(v) for k, v in value.items()}
        return made if any(made[k] is not v for k, v in value.items()) else value
    if isinstance(value, (list, tuple)):
        items = [_undict(v) for v in value]
        return type(value)(items) if any(a is not b for a, b in zip(items, value)) else value
    return value


class _Dumper(yaml.SafeDumper):
    """yaml's safe dumper, with numpy's numbers and paths as plain values."""

    def ignore_aliases(self, data: Any) -> bool:
        # a number used twice is written twice, not as a reference to itself
        return super().ignore_aliases(plain(data))

    def _represent_plain(self, data: Any):
        value = plain(data)
        return self.represent_undefined(data) if value is data else \
            self.represent_data(value)


for _kind in (np.bool_, np.integer, np.floating, np.str_, np.ndarray, PurePath):
    _Dumper.add_multi_representer(_kind, _Dumper._represent_plain)


class KudioConfig(Dict):
    """Attribute-style config with YAML load/save and audio-centric defaults.

    Made like a dict, from a dict or keywords; a nested dict becomes a
    section read by attribute. A key that is not there reads as an empty
    section, so ``cfg.a.b = 1`` builds one; after :meth:`freeze` a missing key
    raises ``KeyError`` instead. :data:`KC` is the same class.

    >>> cfg = kudio.KudioConfig({'train': {'snr': [-5, 0, 5]}})
    >>> cfg.train.snr
    [-5, 0, 5]
    >>> cfg.freeze()
    >>> cfg.trian
    Traceback (most recent call last):
    ...
    KeyError: 'trian'
    """

    def write_config(self, file: str = 'cfg.yaml', exist_ok: bool = False) -> bool:
        """Dump the config to *file*; refuses to overwrite unless ``exist_ok``.

        A ``Path`` goes in as its text, with forward slashes, and a numpy
        number as the number it is.

        :param file: where to write it, ``cfg.yaml`` by default.
        :param exist_ok: overwrite a file that is there.
        :returns: True once written; False when *file* exists and *exist_ok*
            is False, with a warning in the log.
        :raises ValueError: for a value YAML has no plain form for, and an
            *exist_ok* that is not True or False. A config already at *file*
            is left as it was.
        :raises OSError: for a *file* that cannot be written.

        >>> cfg = kudio.KudioConfig(train={'clean': 'data/train/clean'})
        >>> cfg.write_config('cfg.yaml'), cfg.write_config('cfg.yaml')
        (True, False)
        """
        file = given_path(file, 'file', 'KudioConfig.write_config')
        exist_ok = flag(exist_ok, 'exist_ok', 'KudioConfig.write_config', ValueError)
        if Path(file).exists() and not exist_ok:
            log.warning("Config exists, not overwritten: %s", file)
            return False
        try:
            text = yaml.dump(self.to_dict(), Dumper=_Dumper, allow_unicode=True)
        except yaml.representer.RepresenterError as e:
            value = e.args[-1]
            raise ValueError(f"KudioConfig.write_config(): the config holds {value!r}, and YAML "
                             f"has no plain form for a {type(value).__name__}") from None
        _textfile.write(str(file), text, parents=True, what='config file')
        log.info("Config written to %s", file)
        return True

    @classmethod
    def load_config(cls, cfg_dir: str = '') -> Optional['KudioConfig']:
        """Load a YAML config file.

        *cfg_dir* may be a file, or a directory containing exactly one
        ``cfg.yaml`` at any depth. Anything else falls back to
        :meth:`default_config`, with a ``UserWarning`` when a path was named
        or a search found more than one file: otherwise a misspelt file name
        would come back as the defaults with nothing said.

        A key the file does not have reads as an empty section, which is what
        lets ``cfg.a.b = 1`` build a new one. Call :meth:`freeze` on the result
        to make a misspelt key raise ``KeyError`` instead.

        :param cfg_dir: a file or a folder; ``''`` (the default) looks for one
            ``cfg.yaml`` under the working folder.
        :returns: a :class:`KudioConfig`; :meth:`default_config` when there is
            no file to read, or the file is empty.
        :raises yaml.YAMLError: for a file that is not YAML.

        >>> cfg = kudio.KudioConfig.load_config('missing.yaml')   # warns, and
        >>> cfg.waveform.default_rate                             # the defaults
        16000
        """

        cfg_dir = given_path(cfg_dir, 'cfg_dir', 'KudioConfig.load_config')
        def _load(f_: Path):
            log.info("Load config -> %s", f_.absolute())
            with open(str(f_.absolute()), encoding="utf-8") as f:
                found = yaml.safe_load(f)
            if found is None:
                warnings.warn(f"KudioConfig.load_config(): {str(f_)!r} is empty; using the "
                              f"defaults", UserWarning, stacklevel=3)
                return cls.default_config()
            return found

        _file = Path(cfg_dir)
        if _file.is_file():
            return cls(_load(_file))
        if _file.is_dir():
            candidates = list(_file.rglob("cfg.yaml"))
            if len(candidates) == 1:
                return cls(_load(candidates[0]))
            if candidates or cfg_dir:
                warnings.warn(f"KudioConfig.load_config(): {len(candidates)} cfg.yaml "
                              f"file(s) under {str(cfg_dir) or '.'}, and load_config "
                              f"needs exactly one; using the defaults",
                              UserWarning, stacklevel=2)
        elif cfg_dir:
            warnings.warn(f"KudioConfig.load_config(): no config at {str(cfg_dir)!r}; using "
                          f"the defaults", UserWarning, stacklevel=2)
        log.info("No config file found, using defaults")
        return cls(**cls.default_config())

    @staticmethod
    def default_config() -> dict:
        """Audio-only defaults. Training/model settings live in the
        application layer, not in the audio library.

        Nothing in kudio reads these keys: they are a starting point for a
        script's own settings.

        :returns: a plain dict with the sections ``waveform``, ``device`` and
            ``f_mfe``.

        >>> sorted(kudio.KudioConfig.default_config())
        ['device', 'f_mfe', 'waveform']
        """
        return {
            'waveform': {
                'type': '.wav',
                'default_rate': 16000,
                'common_rate': [192000, 96000, 88200, 64000, 48000, 44100,
                                32000, 22050, 16000, 11025, 8000, 6000],
                'resample_rate': 16000,
                'channels': 'mono',
                'format': '16bit'},
            'device': {
                'pool_max': 200, 'cpu_cores': 8},
            'f_mfe': {
                'n_mels': 40,
                'bank': 1,
                'f0': 0,
                'f1': 48000},
        }

    def show(self, key: Optional[str] = None) -> None:
        """Print one key (or the whole config) to the log, at INFO.

        :param key: the top-level key; ``None`` (the default) shows them all.
            A key that is not there is a warning in the log.
        """
        if key is None:
            for k, value in self.items():
                log.info("%s: %s", k, value)
        elif key in self:
            log.info("%s: %s", key, self.get(key))
        else:
            log.warning("Unknown config key: %s", key)


KC = KudioConfig
