# -*- coding: utf-8 -*-
"""How loud the background of a recording is, and how far the talker stands above it, from
the recording alone.

:func:`kudio.vad` tells the pauses from the speech. What is in the pauses is the noise, and
what is in the speech, less the noise, is the voice.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np

from kudio._numbers import whole
from kudio._samples import finite, fits, one_channel
from kudio.core._framing import by_blocks, frame_view
from kudio.core._policy import sample_rate
from kudio.core.blocks import Block
from kudio.core.vad import _decided, _settings, _sizes
from kudio.core.vad import _measured as _by_vad
from kudio.exceptions import FeatureError

__all__ = ['BackgroundNoise', 'background_noise']

#: The bands end here, in Hz: hum and rumble are under the first, and hiss over the second.
_BANDS = 300.0, 4000.0
#: Frames measured in one go, 10 s of them. Always the same ones, however the samples come:
#: numpy adds up a few frames and many in another order, and the last bit would tell.
_IN_ONE_GO = 1000
#: Under this rate a frame has less than 30 samples, and there is nothing of a voice.
_LEAST_HZ = 1000
#: The shortest clip, in seconds, that has a floor, and that can be told from no speech.
_SHORTEST, _SPEECH_SHORTEST = 1.0, 2.0
#: The least of a clip that is pauses for them to be the noise, and that is speech for it to
#: be the voice.
_PAUSES, _SPEECH = 0.15, 0.25
#: How far a frame is over the median level of the pauses, in dB, where it is a knock, and how
#: many seconds of the pauses a knock lasts at the most. What is as loud for longer is noise,
#: and a lull of so many seconds does not end it: rain and a frying pan sway. The pauses are
#: put end to end for this, so a knock on either side of a word is one that lasts for both.
_KNOCK_DB, _KNOCK, _LULL = 12.0, 1.0, 0.2
#: Speech goes from vowels to consonants, and how often it crosses zero with it: one SD is so
#: many crossings a sample at the least, or so many a second where that is less, from 30 kHz
#: up. A voice has little over 10 kHz, so at a higher rate it crosses zero no more often a
#: second, and that is less and less a sample. A hum or a beep over a rumble stays where it
#: is; over a hiss the frames between two beeps are enough to pass.
_CROSSINGS, _CROSSINGS_A_SECOND = 0.05, 1500.0
#: Syllables come 2 to 8 times a second. At least so much of what the loudest 15 dB of the
#: middle band do between 0.5 and 16 times a second is there. Both thresholds are from 26
#: talkers at 16 and 48 kHz: the two turn down 7% of their single sentences, and 8% of the
#: clips of noise alone get past them. At 0.35 and 0.45 it is 4 and 11%, and 10 and 4%.
_SYLLABLES, _LOUDEST_DB = 0.40, 15.0


@dataclass(frozen=True)
class BackgroundNoise:
    """What :func:`background_noise` found.

    New in 5.5, and may still change in the next minor version.

    :param floor_dbfs: the level of the noise in the pauses, RMS, on the scale of
        ``audio_report``'s ``rms_dbfs``.
    :param low_dbfs: what of it is under 300 Hz.
    :param mid_dbfs: what of it is from 300 to 4000 Hz.
    :param high_dbfs: what of it is from 4000 Hz up. nan at a rate that holds nothing there.
    :param snr_db: how far the voice is above the noise while somebody is talking.
    :param floor_reason: why there is no floor, and with it no SNR: ``'too short'``,
        ``'digital silence'`` or ``'no pauses'``. ``''`` where there is one.
    :param snr_reason: why there is no SNR: one of those, or ``'no clear speech'``. ``''``
        where there is one.
    """

    floor_dbfs: float
    low_dbfs: float
    mid_dbfs: float
    high_dbfs: float
    snr_db: float
    floor_reason: str
    snr_reason: str

    @classmethod
    def from_blocks(cls, blocks: Iterable[Block], *, channel: Optional[int] = None
                    ) -> BackgroundNoise:
        """The background of a file that is read in blocks, the same as
        :func:`background_noise` gives for the whole of it.

        :param blocks: what :func:`file_blocks` gives for one file, in order. A *margin* is
            not measured.
        :param channel: which channel of a file with several, counted from 0.
        :returns: one :class:`BackgroundNoise` for all of them.
        :raises FeatureError: for blocks that do not go on from one another, because they are
            those of two files or in another order; for a file with several channels and no
            *channel*; and for samples that are not finite.
        """
        where = 'BackgroundNoise.from_blocks'
        return _background(*_measured(_one_channel_of(blocks, channel, where), where))


def _one_channel_of(blocks: Iterable[Block], channel: Optional[int], where: str
                    ) -> Iterable[Tuple[np.ndarray, float]]:
    """The samples of *channel* in each of *blocks*, their margins aside."""
    which = 0 if channel is None else whole(channel)
    if which is None or which < 0:
        raise FeatureError(f"{where}(): channel must be a whole number of 0 or more, got "
                           f"{channel!r}")
    end = sr = None
    for block in blocks:
        y = np.asarray(block.own)
        y = y if y.ndim == 2 else y[:, None]
        if which >= y.shape[1]:
            raise FeatureError(f"{where}(): there is no channel {which} in a file with "
                               f"{y.shape[1]} channel(s); the first is 0")
        if channel is None and y.shape[1] > 1:
            raise FeatureError(f"{where}(): the file has {y.shape[1]} channels; say which one "
                               f"with channel=0, and call it once for each")
        begin = block.offset + block.before
        if end is not None and begin != end:
            raise FeatureError(f"{where}(): a block begins at sample {begin}, and the one before "
                               f"ended at {end}; give it the blocks of one file in order, all of "
                               f"them")
        if sr is not None and block.sr != sr:
            raise FeatureError(f"{where}(): the rate goes from {sr:g} to {block.sr:g} Hz; give it "
                               f"the blocks of one file")
        end, sr = begin + len(y), block.sr
        yield y[:, which], sr


def background_noise(y: np.ndarray, sr: int) -> BackgroundNoise:
    """How loud the background of *y* is, and how far the talker is above it.

    New in 5.5, and may still change in the next minor version.

    >>> t = np.arange(8 * 16000) / 16000
    >>> hiss = 0.01 * np.random.default_rng(0).standard_normal(t.size)
    >>> noise = kudio.background_noise(hiss, 16000)
    >>> round(noise.floor_dbfs, 1), noise.snr_db, noise.snr_reason
    (-40.0, nan, 'no clear speech')

    The pauses are what :func:`kudio.vad` leaves, and the floor is the mean power in them,
    without the knocks: what is 12 dB over their median level for a second or less, lulls of up
    to 0.2 s counted in, is left out. The SNR is the mean power while somebody talks, less the
    floor, over the floor. Read it as a number from 5 to 20 dB. With 26 talkers of
    VoiceBank-DEMAND's training set, its ten noises and white noise, and no reverberation, it
    gave one for 83% of the clips, and 99.5% of those were within 5 dB of what I had added. The
    thresholds were chosen on the same talkers. On four others it was 98.8%, in clips of 10 s
    or more. In single sentences, most of them 2 to 4 s long, it was 94%, and the others all
    read too high, one of 2.3 s by 19 dB, so a short clip with a high SNR may be a noisy one.
    Under 5 it says that the noise is loud, and no more: it is 5 dB too high at 0, so just over 5
    may be 0 too. Over 20 it says that the clip is clean, and it is too low there, by 2 dB on
    average at 30, because the breath and the ends of the words are in the pauses too. I would
    expect the same of a speaker who leaves no pause between the sentences, and of a room that
    rings on.

    What cannot be told is nan, and a reason says why. Digital silence does not count in the
    shares:

    * ``'too short'``: under 1 s for the floor, and under 2 s for the SNR;
    * ``'digital silence'``: there are more zeros between the sounds than pauses with noise in
      them, as a noise gate leaves it;
    * ``'no pauses'``: under 15% of the clip is pauses, so what is in them is no measure of
      the noise;
    * ``'no clear speech'``: there is none, or for under a quarter of the clip, the pauses
      between the words counted as pauses, or the noise is over it. Which of these it is cannot
      be told, and there may be speech in the floor that was not made out.

    What is taken for speech goes from vowels to consonants and has syllables. Talkers in the
    background do too, and so do beeps and notes that come 2 to 8 times a second over a hiss.
    A sound that goes on evenly from end to end, a chord or a hum, is the background, because
    nothing in the clip tells an organ from a fan.

    The floor is too low where the noise comes and goes and nobody talks: by 4 to 8 dB on
    average in a car, a kitchen, a meeting, an office, a bus and a metro, where the louder part
    was taken for speech.

    For a file too long to hold there is :meth:`BackgroundNoise.from_blocks`.

    :param y: mono audio.
    :param sr: its rate, in Hz.
    :returns: a :class:`BackgroundNoise`, where what cannot be told is nan and has a reason.
    :raises FeatureError: on audio that is not mono, samples that are not finite or so large
        that the power of a frame is past what float64 holds, and a rate under 1000 Hz.
    """
    return _background(*_measured([(y, sr)], 'background_noise'))


def _measured(pieces: Iterable[Tuple[np.ndarray, float]], where: str
              ) -> Tuple[np.ndarray, int, float]:
    """What is kept of each frame of a file that comes in *pieces*, how many samples it has
    and its rate.

    The frames are those of :func:`kudio.vad`, 30 ms every 10. Each has six numbers: the RMS,
    the flatness and the zero-crossing rate, which vad decides by, and the power in the three
    bands."""
    kept: List[np.ndarray] = []
    rest, length, sr, bands = np.zeros(0), 0, 1.0, None
    for y, rate in pieces:
        if bands is None:
            sr = sample_rate(rate, where, FeatureError)
            if sr < _LEAST_HZ:
                raise FeatureError(f"{where}(): takes a sample rate of {_LEAST_HZ} Hz or more, "
                                   f"got {sr:g}")
            size, step = _sizes(sr)
            hz = np.fft.rfftfreq(size, 1.0 / sr)
            high = (hz >= _BANDS[1]) & (sr / 2.0 > _BANDS[1])
            bands = [hz < _BANDS[0], (hz >= _BANDS[0]) & ~high, high]
            go = (_IN_ONE_GO - 1) * step + size
        y = one_channel(y, where, FeatureError)
        if y.ndim != 1:
            raise FeatureError(f"{where}(): takes mono audio, got shape {y.shape}; give it one "
                               f"channel at a time")
        y = finite(y, where, FeatureError)
        fits(y, where, FeatureError, works='float64', power=size)
        length += len(y)
        at = 0
        while len(rest) + len(y) - at >= go:
            more = go - len(rest)
            part = np.concatenate((rest, y[at:at + more])).astype(np.float64)
            kept.append(_of_frames(frame_view(part, size, step), bands))
            rest, at = part[_IN_ONE_GO * step:], at + more
        rest = np.concatenate((rest, y[at:]))
    if bands is not None and len(rest) >= size:
        kept.append(_of_frames(frame_view(rest.astype(np.float64), size, step), bands))
    return np.concatenate(kept or [np.zeros((6, 0))], axis=1), length, sr


def _of_frames(frames: np.ndarray, bands: List[np.ndarray]) -> np.ndarray:
    def look(part):
        rms, flatness, crossings = _by_vad(part, None)
        power = np.abs(np.fft.rfft((part - part.mean(axis=-1, keepdims=True))
                                   * np.hanning(part.shape[-1]), axis=-1)) ** 2
        # the window weighs the middle of a frame more, so the three share out its RMS
        power *= (rms ** 2 / np.maximum(power.sum(axis=-1), 1e-300))[:, None]
        return np.stack([rms, flatness, crossings] + [power[:, band].sum(axis=-1)
                                                      for band in bands])
    return by_blocks(look, frames)


def _dbfs(power: float) -> float:
    return 10.0 * math.log10(power) if power > 0 else -math.inf


def _background(measured: np.ndarray, length: int, sr: float) -> BackgroundNoise:
    rms, _, crossings, *bands = measured
    nothing = math.nan, math.nan, math.nan, math.nan, math.nan
    heard = np.flatnonzero(rms)
    if length < _SHORTEST * sr or not len(rms):
        return BackgroundNoise(*nothing, 'too short', 'too short')
    if not len(heard):
        return BackgroundNoise(*nothing, 'digital silence', 'digital silence')
    speech = _speech(measured, length, sr)
    # zeros before the first sound and after the last are padding; those between are a gate,
    # or samples that were lost, and no noise can be read from them
    dead = rms == 0.0
    pauses = ~speech & ~dead
    if np.count_nonzero(dead[heard[0]:heard[-1]]) > np.count_nonzero(pauses):
        return BackgroundNoise(*nothing, 'digital silence', 'digital silence')
    share = np.count_nonzero(speech) / np.count_nonzero(speech | pauses)
    if 1.0 - share < _PAUSES:
        return BackgroundNoise(*nothing, 'no pauses', 'no pauses')
    # a knock in a pause is no part of the noise, nor is a whole drum kit
    calm = rms[pauses]
    loud, step = np.flatnonzero(calm > np.median(calm) * 10 ** (_KNOCK_DB / 20)), _sizes(sr)[1]
    knock = np.zeros(len(calm), bool)
    for one in np.split(loud, np.flatnonzero((np.diff(loud) - 1) * step > _LULL * sr) + 1):
        knock[one] = (one[-1:] - one[:1] + 1) * step <= _KNOCK * sr
    calm = np.flatnonzero(pauses)[~knock]
    noise = float(np.mean(rms[calm] ** 2))
    levels = [_dbfs(float(np.mean(band[calm]))) for band in bands]
    for i, low in enumerate(_BANDS):
        if low >= sr / 2.0:
            levels[i + 1] = math.nan
    snr, reason = math.nan, ''
    if length < _SPEECH_SHORTEST * sr:
        reason = 'too short'
    elif (share < _SPEECH
          or np.std(crossings[speech]) < min(_CROSSINGS, _CROSSINGS_A_SECOND / sr)
          or _syllables(bands[1], _sizes(sr)[1] / sr) < _SYLLABLES):
        reason = 'no clear speech'
    else:
        over = float(np.mean(rms[speech] ** 2)) / noise - 1.0
        snr, reason = (_dbfs(over), '') if over > 0 else (math.nan, 'no clear speech')
    return BackgroundNoise(_dbfs(noise), *levels, snr, '', reason)


def _speech(measured: np.ndarray, length: int, sr: float) -> np.ndarray:
    """Which of the frames :func:`kudio.vad` has in its spans, by their middle."""
    settings = _settings({}, 'vad')
    del settings['band']                                    # it was for the measuring
    size, step = _sizes(sr)
    middle = (np.arange(measured.shape[1]) * step + size / 2) / sr
    speech = np.zeros(len(middle), bool)
    for start, end in _decided(measured[:3], length, sr, '', **settings):
        speech[slice(*np.searchsorted(middle, (start, end)))] = True
    return speech


def _syllables(power: np.ndarray, hop: float) -> float:
    """How much of what the level of *power*, frames *hop* seconds apart, does between 0.5 and
    16 times a second it does 2 to 8 times a second. The pauses go: their depth is that of
    the noise, and they come once a sentence."""
    heard = power[power > 0]
    if not len(heard):
        return 0.0
    least = np.percentile(heard, 95) * 10 ** (-_LOUDEST_DB / 10)
    level = 10.0 * np.log10(np.maximum(power, max(least, 1e-300)))
    size = int(round(_SPEECH_SHORTEST / hop))
    # quiet is put before and after, up to a whole number of windows: a word at either end then
    # weighs as much as one between
    half = size // 2
    level = np.pad(level, (half, half + -len(level) % half), mode='minimum')
    frames = frame_view(level, size, half)
    frames = (frames - frames.mean(axis=-1, keepdims=True)) * np.hanning(frames.shape[-1])
    power = np.sum(np.abs(np.fft.rfft(frames, axis=-1)) ** 2, axis=0)
    hz = np.fft.rfftfreq(frames.shape[-1], hop)
    of = float(np.sum(power[(hz >= 0.5) & (hz < 16)]))
    return float(np.sum(power[(hz >= 2) & (hz < 8)])) / of if of > 0 else 0.0
