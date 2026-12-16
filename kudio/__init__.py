# -*- coding: utf-8 -*-
"""kudio — a lightweight, composable toolkit for audio, speech most of all.

Audio I/O, streaming/recording, feature extraction, noisy-data synthesis,
effects/augmentation, enhancement, and evaluation metrics.

>>> import kudio
>>> import numpy as np
>>> kudio.save_wave('some.wav', 0.3 * np.sin(np.arange(16000) / 8), 16000)
>>> y, sr = kudio.file_load('some.wav')
>>> spec = kudio.waveform_to_spectrogram(y)
>>> clean = kudio.trim_silence(y)[0]

Heavy/niche features are optional extras and are *not* imported here:
plotting (`kudio.util.visual`, needs ``kudio[viz]``), Excel export
(`kudio.util.conv`, needs ``kudio[data]``), and live audio
(`kudio[audio]`).
"""
import logging as _logging

from kudio._fast import fast_info, use_fast
from kudio._version import __author__, __version__
from kudio.config import KC, KudioConfig
from kudio.exceptions import (
    AudioIOError,
    DependencyError,
    DeviceError,
    FeatureError,
    KudioError,
    SynthesisError,
    UnsupportedFormatError,
)

from kudio import core, effects, enhance, util  # noqa: E402, F401
from kudio.core import *  # noqa: F401,F403  (curated __all__)
from kudio.effects import *  # noqa: F401,F403
from kudio.enhance import *  # noqa: F401,F403  (curated __all__)
# kudio.util without its console colours: at the top level `error`, `info` and
# `warn` would read as part of kudio's error handling, and a star import would
# lay them over a script's own names
from kudio.util import (  # noqa: E402
    CheckDevice,
    Timer,
    check_device,
    find_duplicate,
    is_available,
    list_devices,
    lowercase,
    map_waves,
    timer,
    uppercase,
)

_logging.getLogger(__name__).addHandler(_logging.NullHandler())

__all__ = [
    '__version__', '__author__', 'KudioConfig', 'KC', 'use_fast', 'fast_info',
    # exceptions
    'KudioError', 'AudioIOError', 'UnsupportedFormatError', 'DeviceError',
    'FeatureError', 'SynthesisError', 'DependencyError',
]
__all__ += core.__all__
__all__ += effects.__all__
__all__ += enhance.__all__
__all__ += ['CheckDevice', 'Timer', 'check_device', 'find_duplicate', 'is_available',
            'list_devices', 'lowercase', 'map_waves', 'timer', 'uppercase']
