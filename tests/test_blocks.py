# -*- coding: utf-8 -*-
"""file_load and file_blocks: what soundfile gives, in one go and a block at a time."""
import contextlib
import gc
import importlib.util
import io
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import tracemalloc
import types
import warnings

import numpy as np
import pytest
import soundfile as sf

import kudio
from kudio.core import blocks
from kudio.core import io as audio_io
from kudio.core.blocks import file_blocks
from kudio.exceptions import AudioIOError

SR = 16000


def _sound(n, sr=SR, channels=1, seed=0):
    """Noise with a sweep in it: nothing in it is the same a little earlier or later."""
    t = np.arange(n) / sr
    sweep = 0.2 * np.sin(2 * np.pi * (100 + sr * t / 60) * t)
    noise = 0.1 * np.random.default_rng(seed).standard_normal((n, channels))
    return (noise + sweep[:, None]).astype(np.float32)[:, 0 if channels == 1 else slice(None)]


def _bytes(form, subtype, y, sr=SR):
    out = io.BytesIO()
    sf.write(out, y, sr, subtype, format=form)
    return out.getvalue()


def _length(wav, n):
    """The bytes of a WAV with *n* as the length of its samples."""
    at = wav.index(b'data') + 4
    return wav[:at] + struct.pack('<I', n) + wav[at + 4:]


def _flac(frames, y=None):
    """A FLAC whose header gives *frames* samples: 36 bits from the middle of byte 21."""
    data = _bytes('FLAC', 'PCM_16', _sound(5 * SR) if y is None else y)
    word = int.from_bytes(data[18:26], 'big') >> 36 << 36 | frames
    return data[:18] + word.to_bytes(8, 'big') + data[26:]


# -- MP3 taken apart -----------------------------------------------------------------------

KBITS = {3: (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
         2: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)}
RATES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}


def _taken_apart(mp3):
    """The frames of an MP3 that begins with one, the one that holds its length first."""
    at, frames = 0, []
    while at + 4 <= len(mp3):
        version = mp3[at + 1] >> 3 & 3
        rate = RATES[version][mp3[at + 2] >> 2 & 3]
        kbits = KBITS[3 if version == 3 else 2][mp3[at + 2] >> 4]
        size = (144 if version == 3 else 72) * 1000 * kbits // rate + (mp3[at + 2] >> 1 & 1)
        frames.append(mp3[at:at + size])
        at += size
    assert b'Xing' in frames[0] or b'Info' in frames[0]
    return frames


def _mp3(seconds=5, sr=SR, channels=1, seed=0):
    return _bytes('MP3', 'MPEG_LAYER_III', _sound(int(seconds * sr), sr, channels, seed), sr)


def _silent(frame, kbits):
    """A silent frame of the kind of *frame*, at the *kbits*-th bit rate of KBITS."""
    version, rate = frame[1] >> 3 & 3, frame[2] >> 2 & 3
    size = (144 if version == 3 else 72) * 1000 * KBITS[max(version, 2)][kbits]
    head = bytes((255, frame[1] | 1, kbits << 4 | rate << 2, frame[3] & 0xC0))
    return head + bytes(size // RATES[version][rate] - 4)


def _no_length(sr=SR, channels=1, kbits=14):
    """An MP3 at a varying bit rate that does not say how long it is. Its first frame is as
    large as there are, so a guess from that one is far too short; with *kbits* 1 it is as
    small as there are, and the guess too long."""
    frames = _taken_apart(_mp3(5, sr, channels))[1:]
    return b''.join([_silent(frames[0], kbits)] + frames)


def _uncounted(frames):
    """Those frames, with the first one saying nothing of how many there are."""
    tag = frames[0]
    at = max(tag.find(b'Xing'), tag.find(b'Info')) + 7
    return b''.join([tag[:at], bytes([tag[at] & ~1]), tag[at + 5:], bytes(4)] + frames[1:])


def _mp2(n):
    """*n* silent frames of MPEG Layer II at 44.1 kHz and 128 kbit/s. All but the first are a
    byte longer, which is how 417.96 bytes a frame come out."""
    head = bytes((0xFF, 0xFD, 0x80, 0xC0)), bytes((0xFF, 0xFD, 0x82, 0xC0))
    return head[0] + bytes(413) + (head[1] + bytes(414)) * (n - 1)


def _tagged(frames, n):
    """Those frames, with the first one saying that there are *n*."""
    at = max(frames[0].find(b'Xing'), frames[0].find(b'Info')) + 8
    return b''.join([frames[0][:at] + struct.pack('>I', n) + frames[0][at + 4:]] + frames[1:])


#: the files of KINDS there is something to say of
WARNED = 'zero.wav', 'zero ima.wav', 'cut.wav', 'cut.mp3'

ID3 = b'ID3\x03\0\0\0\0\x20\0' + b'\xff\xfb\x90\x44' * 1024           # 4 KB that look like MP3

KINDS = {
    'pcm16.wav': lambda: _bytes('WAV', 'PCM_16', _sound(5 * SR)),
    'pcm24.wav': lambda: _bytes('WAV', 'PCM_24', _sound(5 * SR)),
    'stereo.wav': lambda: _bytes('WAV', 'PCM_16', _sound(5 * SR, channels=2)),
    'six.wav': lambda: _bytes('WAV', 'PCM_16', _sound(3 * SR, channels=6)),
    'float.wav': lambda: _bytes('WAV', 'FLOAT', _sound(5 * SR)),
    'double.wav': lambda: _bytes('WAV', 'DOUBLE', _sound(5 * SR)),
    'ulaw.wav': lambda: _bytes('WAV', 'ULAW', _sound(5 * SR)),
    'alaw.wav': lambda: _bytes('WAV', 'ALAW', _sound(5 * SR)),
    'ima.wav': lambda: _bytes('WAV', 'IMA_ADPCM', _sound(5 * SR)),
    'ms.wav': lambda: _bytes('WAV', 'MS_ADPCM', _sound(5 * SR)),
    'gsm.wav': lambda: _bytes('WAV', 'GSM610', _sound(5 * 8000, 8000), 8000),
    'zero.wav': lambda: _length(_bytes('WAV', 'PCM_16', _sound(5 * SR, channels=2)), 0),
    'zero ima.wav': lambda: _length(_bytes('WAV', 'IMA_ADPCM', _sound(5 * SR)), 0),
    'cut.wav': lambda: _bytes('WAV', 'PCM_16', _sound(5 * SR))[:100001],
    'a.flac': lambda: _bytes('FLAC', 'PCM_16', _sound(5 * SR, channels=2)),
    'a.aiff': lambda: _bytes('AIFF', 'PCM_16', _sound(5 * SR)),
    'vorbis.ogg': lambda: _bytes('OGG', 'VORBIS', _sound(5 * 44100, 44100, 2), 44100),
    'vorbis 8 kHz.ogg': lambda: _bytes('OGG', 'VORBIS', _sound(5 * 8000, 8000), 8000),
    'opus.ogg': lambda: _bytes('OGG', 'OPUS', _sound(5 * 48000, 48000, 2), 48000),
    'a.mp3': lambda: _mp3(channels=2, sr=44100),
    '48 kHz.mp3': lambda: _mp3(sr=48000),
    '16 kHz.mp3': lambda: _mp3(),
    '8 kHz.mp3': lambda: _mp3(sr=8000),
    'id3.mp3': lambda: ID3 + _mp3(),
    'guessed too long.mp3': lambda: _no_length(kbits=1),
    'cut.mp3': lambda: _mp3()[:12000],
    'a.mp2': lambda: _mp2(383),
    # libsndfile takes 2048 numbers at a time, and does not give what is left of these two
    'a.sds': lambda: _bytes('SDS', 'PCM_16', _sound(39 * 2048 + 3)),
    'a.paf': lambda: _bytes('PAF', 'PCM_24', _sound(39 * 2048 + 3, channels=2)),
}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Each of KINDS as ``(path, what soundfile gives, its rate, what file_load says)``."""
    folder, made = tmp_path_factory.mktemp("blocks"), {}

    def get(kind):
        if kind not in made:
            path = folder / kind
            data = KINDS[kind]()
            path.write_bytes(data)
            if kind.startswith('zero'):
                data = _length(data, len(data) - data.index(b'data') - 8)
                whole, sr = sf.read(io.BytesIO(data), dtype='float32')
            else:
                whole, sr = sf.read(str(path), dtype='float32')
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                kudio.file_load(path)
            assert len(said) == (kind in WARNED), (kind, [str(w.message) for w in said])
            made[kind] = path, whole, sr, [str(w.message) for w in said]
        return made[kind]
    return get


def _write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _joined(path, **times):
    """The blocks of a file without their margins, joined, and where the first begins."""
    parts, at, begin = [], None, None
    for block in file_blocks(path, **times):
        assert block.samples.dtype == np.float32
        own = block.own
        assert len(own) and at in (None, block.offset + block.before)
        begin = block.offset + block.before if begin is None else begin
        at = block.offset + block.before + len(own)
        parts.append(own)
    return (np.concatenate(parts), begin) if parts else (None, None)


# -- the whole file ------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.filterwarnings("ignore")
def test_file_load_gives_what_soundfile_gives(files, kind):
    path, whole, sr, _ = files(kind)
    y, rate = kudio.file_load(path, mono=False)
    assert rate == sr and y.dtype == np.float32 and np.array_equal(y, whole)
    # with a rate it does without the seek to the first sample, and in an MP3 at a low rate
    # that is another step of float32 here and there
    if not kind.startswith('zero') and kind != 'gsm.wav':
        with sf.SoundFile(str(path)) as f:
            whole = f.read(dtype='float32')
    y, rate = kudio.file_load(path, sr=sr, mono=False)
    assert rate == sr and np.array_equal(y, whole)


def test_a_file_that_is_as_long_as_it_says_is_read_in_one_piece(files, monkeypatch):
    """An array that has to grow is there twice for a while, and what is left over of a
    larger one takes time, for libsndfile fills it with 0."""
    asked, room = [], audio_io._Source.room
    monkeypatch.setattr(audio_io, "_ROOM", 1000)
    monkeypatch.setattr(audio_io._Source, "room",
                        lambda self, frames: asked.append(frames) or room(self, frames))
    for kind in ('pcm16.wav', 'six.wav', 'ms.wav', 'a.flac', 'a.mp3'):
        path, whole, *_ = files(kind)
        asked.clear()
        assert len(kudio.file_load(path, mono=False)[0]) == len(whole)
        assert max(asked) == len(whole) and sorted(asked)[-2] <= 4096, kind


@pytest.mark.parametrize("seconds, margin", [(0.037, 0), (1, 0), (1, 0.15), (0.6, 1), (99, 9)])
@pytest.mark.parametrize("kind", KINDS)
def test_the_blocks_joined_are_what_file_load_gives(files, kind, seconds, margin):
    path, whole, sr, said = files(kind)
    end, more = 0, round(margin * sr)
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        for block in file_blocks(path, seconds=seconds, margin=margin):
            assert block.sr == sr and block.offset + block.before == end
            assert np.array_equal(block.samples,
                                  whole[block.offset:block.offset + len(block.samples)])
            assert block.before == min(more, end)
            end = block.offset + len(block.samples) - block.after
            assert block.after == min(more, len(whole) - end)
            assert 0 < end - block.offset - block.before <= round(seconds * sr)
    assert end == len(whole)
    assert [str(w.message) for w in heard] == said
    assert {w.filename for w in heard} <= {__file__}


def test_the_blocks_are_equally_long(files):
    path = files('pcm16.wav')[0]                            # 80000 samples
    for seconds, wanted in ((1.6, [20000] * 4), (4.999, [40000] * 2), (5, [80000]),
                            (1.3, [20000] * 4), (0.71, [10000] * 8)):
        assert [len(block.samples) for block in file_blocks(path, seconds=seconds)] == wanted


def test_without_a_length_they_are_as_long_as_asked(tmp_path):
    path = _write(tmp_path, "piped.flac", _flac(0))
    lengths = [len(block.samples) for block in file_blocks(path, seconds=1.3)]
    assert lengths == [20800] * 3 + [17600]
    whole = kudio.file_load(_write(tmp_path, "a.flac", _flac(5 * SR)))[0]
    assert np.array_equal(_joined(path, seconds=1.3, margin=0.2)[0], whole)
    assert np.array_equal(_joined(path, start=4.2)[0], whole[67200:])


def test_own_is_the_block_without_its_margins(files):
    path, whole, _, _ = files('pcm16.wav')
    read = list(file_blocks(path, seconds=2, margin=0.5))
    assert [len(block.own) for block in read] == [26666, 26667, 26667]
    assert np.array_equal(np.concatenate([block.own for block in read]), whole)
    with pytest.raises(AttributeError):
        read[0].own = whole


def test_a_block_is_yours_to_write_into(files):
    path, whole, _, _ = files('pcm16.wav')
    for block in file_blocks(path, seconds=1, margin=0.5):
        assert np.array_equal(block.samples, whole[block.offset:block.offset + len(block.samples)])
        block.samples[:] = 7


def test_a_block_holds_no_more_than_its_samples(tmp_path):
    """The room for a file of unknown length is 64 MB, and a list of short ones keeps it."""
    path = _write(tmp_path, "piped.flac", _flac(0, _sound(SR)))
    block, = file_blocks(path, margin=30)
    assert len(block.samples) == SR and block.samples.base is None


def test_a_file_without_samples_has_no_blocks(tmp_path):
    path = _write(tmp_path, "empty.wav", _bytes('WAV', 'PCM_16', np.zeros(0)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # its length is 0, and right
        assert list(file_blocks(path)) == list(file_blocks(path, start=1, margin=1)) == []


# -- a part of it --------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.filterwarnings("ignore")
def test_a_part_is_that_part_of_the_whole(files, kind):
    path, whole, sr, _ = files(kind)
    n = len(whole)
    for start, end in ((1, None), (sr // 3, n // 3), (sr - 1, sr + 1), (sr + 7, None),
                       (n // 2, n // 2 + sr), (n // 2 + 11, None), (n - sr, None),
                       (n - sr // 3, n), (n - 2, n + sr), (0, n - 1)):
        for margin in (0, 0.2):
            y, begin = _joined(path, seconds=0.9, margin=margin, start=start / sr,
                               end=None if end is None else end / sr)
            part = whole[start:end]
            assert begin == start and np.array_equal(y, part)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.filterwarnings("ignore")
def test_what_is_lossy_is_decoded_from_the_beginning(files, monkeypatch, kind):
    """And only that: the rest is read from *start* on."""
    dropped = []
    drop = audio_io._Source.drop
    monkeypatch.setattr(audio_io._Source, "drop",
                        lambda self, frames: (dropped.append(frames), drop(self, frames)))
    path, _, sr, _ = files(kind)
    next(file_blocks(path, start=0.5))
    lossy = kind.endswith(('.mp3', '.mp2', '.ogg', '.sds', '.paf')) or kind == 'gsm.wav'
    assert dropped == [round(0.5 * sr) if lossy else 0]


def test_the_margins_reach_beyond_start_and_end(files):
    path, whole, sr, _ = files('pcm16.wav')
    block, = file_blocks(path, start=2, end=3, margin=0.25)
    assert (block.offset, len(block.samples), block.before, block.after) == (28000, 24000,
                                                                            4000, 4000)
    assert np.array_equal(block.samples, whole[28000:52000])


@pytest.mark.parametrize("kind", ['pcm16.wav', 'gsm.wav', 'vorbis.ogg', '8 kHz.mp3'])
def test_a_start_past_the_end_has_no_blocks(files, kind):
    path, whole, sr, _ = files(kind)
    assert list(file_blocks(path, start=1e305, margin=1e305)) == []
    assert list(file_blocks(path, start=len(whole) / sr)) == []
    assert list(file_blocks(path, start=1000, margin=1, seconds=3)) == []


@pytest.mark.parametrize("kind", ['pcm16.wav', 'vorbis.ogg', '8 kHz.mp3'])
def test_as_long_as_can_be_is_the_whole_file(files, kind):
    """1e305 seconds are more samples than a float can say."""
    path, whole, _, _ = files(kind)
    block, = file_blocks(path, seconds=1e305, margin=1e305, end=1e305)
    assert np.array_equal(block.samples, whole) and (block.before, block.after) == (0, 0)


# -- MP3 that libsndfile does not read to its end ------------------------------------------

@pytest.mark.parametrize("sr, channels", [(44100, 2), (48000, 1), (16000, 1), (8000, 1)])
def test_an_mp3_that_does_not_say_how_long_it_is_is_read_to_its_end(tmp_path, sr, channels):
    each = 1152 if sr > 24000 else 576
    data = _no_length(sr=sr, channels=channels)
    frames = 1 + len(_taken_apart(_mp3(5, sr, channels))[1:])
    path = _write(tmp_path, "a.mp3", data)
    y, _ = _joined(path, seconds=1, margin=0.1)
    assert len(y) == frames * each

    assert np.array_equal(kudio.file_load(path, mono=False)[0], y)
    guessed = sf.read(str(path), dtype='float32')[0]
    assert len(guessed) < 0.7 * len(y), "guessed well, or this tests nothing"
    assert np.array_equal(y[:len(guessed)], guessed)
    # with a small frame in front the guess is too long, and libsndfile gets to the end itself
    small = _write(tmp_path, "c.mp3", _no_length(sr=sr, channels=channels, kbits=1))
    assert np.array_equal(y, sf.read(str(small), dtype='float32')[0])
    # and what comes after is the sound: 1105 samples late, as every MP3 is, and one frame
    whole = kudio.file_load(_write(tmp_path, "b.mp3", _mp3(5, sr, channels)), mono=False)[0]
    late = each + 1105
    n = min(len(whole), len(y) - late)
    assert n > 4.8 * sr and np.max(np.abs(y[late:late + n] - whole[:n])) <= 1e-6

    n = len(y)
    for start in (100, 529, sr // 3, len(guessed), n // 2, n - sr, n - 300):
        part, begin = _joined(path, seconds=1, start=start / sr)
        assert begin == start and np.array_equal(part, y[start:])


def test_an_mp3_cut_out_of_the_middle_begins_as_soundfile_has_it(tmp_path):
    """Its first frames want bits of ones that are gone, and what the decoder makes of them
    depends on what it was given before."""
    frames = _taken_apart(_mp3(8, 48000))[1:]
    for first in range(20, 140, 10):
        path = _write(tmp_path, f"{first}.mp3", b''.join([_silent(frames[0], 14)]
                                                         + frames[first:]))
        whole = sf.read(str(path), dtype='float32')[0]
        y, _ = _joined(path, seconds=0.5)
        assert np.array_equal(kudio.file_load(path)[0], y)
        assert len(y) == (1 + len(frames) - first) * 1152 > len(whole)
        assert np.array_equal(y[:len(whole)], whole)


@pytest.mark.parametrize("said", [0, 40, 200, 10 ** 6, 2 ** 32 - 1])
def test_a_wrong_number_of_frames_is_put_right(tmp_path, said):
    frames = _taken_apart(_mp3())
    right = kudio.file_load(_write(tmp_path, "right.mp3", b''.join(frames)))[0]
    path = _write(tmp_path, "a.mp3", _tagged(frames, said))
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        y, _ = _joined(path, seconds=1)
        assert np.array_equal(kudio.file_load(path)[0], y)
    assert len(right) <= len(y) <= (len(frames) - 1) * 576
    assert np.array_equal(y[:len(right)], right)
    assert [str(w.message) for w in heard] == ([] if said < len(frames) else 2 * [
        f"{path}: the header says {said * 576 / SR:.2f} s and {(len(frames) - 1) * 576 / SR:.2f} "
        f"s are there. The file may have been cut short."])


def test_an_mp3_says_so_from_two_missing_frames_on(tmp_path):
    """One more or less is how encoders count."""
    frames = _taken_apart(_mp3())
    for gone, told in ((1, 0), (2, 1), (30, 1)):
        path = _write(tmp_path, f"{gone}.mp3", b''.join(frames[:-gone]))
        with warnings.catch_warnings(record=True) as heard:
            warnings.simplefilter("always")
            next(file_blocks(path))
        assert len(heard) == told


def test_an_mp3_whose_header_gives_no_frames_begins_where_the_sound_does(tmp_path):
    """ffmpeg leaves 0 there when it is stopped. libsndfile then takes the file for one
    without a header, and keeps what the encoder put before the sound."""
    path = _write(tmp_path, "a.mp3", _tagged(_taken_apart(_mp3()), 0))
    y, kept = _joined(path)[0], sf.read(str(path), dtype='float32')[0]
    assert np.array_equal(kudio.file_load(path)[0], y)
    n = len(kept) - 1105
    assert n > SR and np.max(np.abs(kept[1105:] - y[:n])) <= 1e-6


def test_an_mp3_whose_header_does_not_speak_of_frames(tmp_path):
    """The frame that holds the header is no sound there either."""
    frames = _taken_apart(_mp3(5, 44100))
    path = _write(tmp_path, "a.mp3", _uncounted(frames))
    bare = _write(tmp_path, "b.mp3", b''.join(frames[1:]))
    assert sf.info(str(path)).frames < 2 * 44100, "guessed well, or this tests nothing"
    y, expected = _joined(path)[0], _joined(bare)[0]
    assert len(y) == len(expected) == (len(frames) - 1) * 1152
    assert np.array_equal(y, expected)
    assert np.array_equal(kudio.file_load(path)[0], y)
    assert kudio.audio_info(path, peak=False).frames == len(y)


@pytest.mark.parametrize("tagged", [True, False])
def test_an_mp3_of_more_frames_than_mpg123_believes_is_read_to_its_end(tmp_path, tagged):
    """Where a C long has 32 bits, as on Windows, it takes no more than 932,067 from a header.
    The sound is not decoded here: it is 6.2 hours."""
    tag, one = _taken_apart(_mp3(1, 24000))[:2]
    n = 932_068
    quiet = _silent(one, 1) * (n - 1)
    data = _tagged([tag, one, quiet], n) if tagged else _silent(one, 14) + quiet
    path = _write(tmp_path, "a.mp3", data)
    with contextlib.closing(audio_io._source(path)) as source:
        assert 0 <= n * 576 - source.frames < (3000 if tagged else 1)
        # where a C long has 64 bits, the first 529 samples were read before the header was made
        assert len(source.front) + source.fh.frames >= source.frames


@pytest.mark.parametrize("sr, channels", [(44100, 2), (16000, 1), (8000, 1)])
def test_a_very_long_mp3_is_the_same_sound(tmp_path, monkeypatch, sr, channels):
    """A frame of silence goes before it, for the decoder. These are short, and read both ways."""
    one, two = _mp3(4, sr, channels), _mp3(2, sr, channels, seed=1)
    frames = _taken_apart(one)
    files = {"whole": one, "joined": one + two, "cut": one[:len(one) // 2],
             "gap": one + bytes(1024) + two, "one more": _tagged(frames, len(frames)),
             "zero": _tagged(frames, 0), "no count": _uncounted(frames),
             "bare": _silent(frames[1], 14) + b''.join(frames[1:])}
    for name, data in files.items():
        path, heard = _write(tmp_path, f"{name}.mp3", data), []
        for most in (audio_io._MPG123_MOST, 10):
            monkeypatch.setattr(audio_io, "_MPG123_MOST", most)
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                heard.append((kudio.file_load(path, mono=False)[0], _joined(path, start=1)[0],
                              kudio.audio_info(path), kudio.audio_info(path, peak=False).frames,
                              [str(w.message) for w in said]))
        (y, late, info, counted, told), (y2, late2, info2, counted2, told2) = heard
        assert len(y2) == len(y) and np.max(np.abs(y2 - y)) < 1e-6, name
        assert np.array_equal(late2, y2[sr:]) and len(late2) == len(late), name
        assert (info2.frames, info2.missing_seconds) == (info.frames, info.missing_seconds), name
        # what is taken off the ends is known without the samples being read
        assert len(y2) <= counted2 <= counted and told2 == told, name
        # and of a gap `peak=False` says nothing, for it does not get there
        assert len(told) == {"cut": 4, "gap": 3}.get(name, 0), name


def test_an_mp3_of_one_frame(tmp_path):
    """libsndfile has less than nothing left of it, and says 2 ** 64 samples or so."""
    frames = _taken_apart(_mp3(5, 44100))
    path = _write(tmp_path, "a.mp3", _tagged(frames, 1)[:len(frames[0]) + len(frames[1])])
    assert sf.info(str(path)).frames > 2 ** 62, "or this tests nothing"
    assert list(file_blocks(path)) == []
    # and where the header only says so, all of it is there
    whole = kudio.file_load(_write(tmp_path, "b.mp3", b''.join(frames)))[0]
    path = _write(tmp_path, "c.mp3", _tagged(frames, 1))
    assert np.array_equal(_joined(path, seconds=1)[0][:len(whole)], whole)
    assert np.array_equal(_joined(path, start=2)[0][:len(whole) - 88200], whole[88200:])


@pytest.mark.parametrize("share", [0.5, 0.999])
def test_an_sds_that_was_cut_is_refused(tmp_path, share):
    """As file_load does. libsndfile gives as many samples as the header says all the same."""
    data = _bytes('SDS', 'PCM_16', _sound(5 * SR))
    path = _write(tmp_path, "a.sds", data[:int(share * len(data))])
    for read in (kudio.file_load, lambda path: next(file_blocks(path))):
        with pytest.raises(AudioIOError, match=r"a\.sds"):
            read(path)


@pytest.mark.parametrize("kind", ['a.sds', 'a.paf'])
def test_the_end_libsndfile_leaves_out_is_no_damage(files, kind):
    path, whole, _, said = files(kind)
    assert 0 < sf.info(str(path)).frames - len(whole) < 60, "all given, or this tests nothing"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(_joined(path)[0]) == len(whole) and said == []


def test_the_length_of_an_mp2_is_a_guess(files):
    """Its first frame is a byte shorter than the rest, so there seem to be more of them."""
    path, whole, _, _ = files('a.mp2')
    assert sf.info(str(path)).frames > len(whole), "guessed well, or this tests nothing"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(_joined(path)[0]) == len(whole)


def test_two_mp3_files_in_one_are_read_to_the_end_of_the_second(tmp_path):
    one, two = _mp3(3), ID3 + _mp3(2, seed=1)
    frames = len(_taken_apart(one)) + len(_taken_apart(_mp3(2, seed=1)))
    path = _write(tmp_path, "a.mp3", one + two)
    y, _ = _joined(path, seconds=1)
    first = sf.read(str(path), dtype='float32')[0]
    # all but the frame with the length, what the encoder came late by and the decoder's delay
    assert len(y) == (frames - 1) * 576 - 1105
    assert len(first) == 3 * SR and np.array_equal(y[:3 * SR], first)
    assert np.array_equal(kudio.file_load(path)[0], y)


@pytest.mark.parametrize("before", [ID3, bytes(5000), bytes(range(1, 250)) * 9])
def test_what_stands_before_the_first_frame_is_not_counted(tmp_path, before):
    data = _no_length()
    y, _ = _joined(_write(tmp_path, "a.mp3", data))
    assert np.array_equal(_joined(_write(tmp_path, "b.mp3", before + data))[0], y)


@pytest.mark.parametrize("part", [1 << 20, 4099, 4096])
def test_the_frames_of_an_mp3_are_counted_one_by_one(monkeypatch, part):
    """However much of the file is read at a time."""
    monkeypatch.setattr(audio_io, "_MP3_PART", part)
    frames = _taken_apart(_mp3(3))[1:]
    data, half, n = b''.join(frames), b''.join(frames[:50]), len(frames)

    def count(mp3):
        return audio_io._mp3_frames(io.BytesIO(mp3), len(mp3))

    assert count(data) == (0, n, n) and count(ID3 + data) == (len(ID3), n, n)
    assert count(b'') == count(bytes(100)) == count(b'\xff' * 100) == (0, 0, 0)
    # the last one has to be whole
    assert count(data[:-1]) == count(data[:-len(frames[-1]) + 4]) == (0, n - 1, n - 1)
    # a tag in the middle, with a few frames in it that are not to be heard
    inside = b''.join(frames[7:12])
    tag = b'ID3\x03\0\0\0\0' + bytes(divmod(len(inside), 128)) + inside
    ape = b'APETAGEX\xd0\x07\0\0' + struct.pack('<I', len(inside)) + bytes(16) + inside
    for tags in (tag, ape, b'TAG' + bytes(125), ape + b'TAG' + bytes(125) + tag):
        assert count(half + tags + data[len(half):]) == (0, n, n)
    # one that is by itself, among bytes that are something else: the decoder takes it, but it
    # is not one to begin with
    assert count(half + b'junk' + frames[7] + b'junk' + data[len(half):]) == (0, n + 1, n + 1)
    assert count(b'junk' + frames[7] + b'junk' + data) == (8 + len(frames[7]), n, n)
    # far behind, or behind a tag that is longer than what is read at a time
    assert count(half + b'junk' * 5000 + data[len(half):]) == (0, 50, n)
    assert count(half + b'\xff' * 20001 + data[len(half):]) == (0, 50, n)
    # where it begins in what is read at one time and goes on in the next
    for n_bytes in range(4090, 4102):
        assert count(half + b'a' * n_bytes + data[len(half):]) == (0, 50, n), n_bytes
    long = b'ID3\x03\0\0\0\0' + bytes(divmod(len(data), 128)) + data
    assert len(long) > 8192 and count(half + long + data[len(half):]) == (0, n, n)
    # behind those of another rate, or with another number of channels, it does not come
    for other in (_mp3(1, 24000), _mp3(1, channels=2)):
        assert count(half + b''.join(_taken_apart(other)) + data[len(half):]) == (0, 50, n)


GAP_ENDS = r"a\.mp3: 3\.00 s could be read of the 5\.\d\d s there should be\. The file is damaged"


@pytest.mark.parametrize("sr, channels, fill", [
    (44100, 2, b'\0'), (44100, 2, b'\xff'), (16000, 1, b'\0'), (16000, 1, b'\xff'),
    (16000, 1, b'a'), (8000, 1, b'\0')])
def test_a_gap_is_read_over_as_far_as_the_decoder_looks(tmp_path, sr, channels, fill):
    """mpg123 looks through 1023 bytes for the next frame and takes one more for an error,
    also in a file that says it has no more frames than there are before the gap."""
    one, two = _mp3(3, sr, channels), _mp3(2, sr, channels, seed=1)
    first = sf.read(io.BytesIO(one), dtype='float32', always_2d=True)[0]
    path = _write(tmp_path, "a.mp3", one + fill * 1023 + two)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y, _ = _joined(path, seconds=1)
        assert len(y) > 4.9 * sr
        assert np.array_equal(kudio.file_load(path, mono=False)[0], y)
    for rest in (fill * 1024 + two, fill * 200000 + two, fill * 1024 + two + fill * 1024):
        path = _write(tmp_path, "a.mp3", one + rest)
        with pytest.warns(UserWarning, match=GAP_ENDS) as said:
            y, _ = _joined(path, seconds=1)
        assert len(said) == 1 and np.array_equal(y.reshape(first.shape), first)
        with pytest.warns(UserWarning, match=GAP_ENDS) as said:
            assert np.array_equal(kudio.file_load(path, mono=False)[0], y)
        assert len(said) == 1


def test_an_mp3_is_left_as_it_is_where_libsndfile_reads_all_of_it(tmp_path):
    frames = _taken_apart(_mp3())
    n = (len(frames) - 1) * 576                             # the first of them is no sound
    path = _write(tmp_path, "a.mp3", b''.join(frames))
    assert audio_io._mp3_length(path, 5 * SR) == (5 * SR, None, 0, 0, True, 5 * SR, 0)
    path = _write(tmp_path, "b.mp3", _tagged(frames, 40))
    assert audio_io._mp3_length(path, 40 * 576)[0] == n
    path = _write(tmp_path, "c.mp3", b''.join(frames[1:]))
    assert audio_io._mp3_length(path, n + 1000) == (n, None, 0, 0, True, 0, 0)
    assert audio_io._mp3_length(path, n - 1)[1] is not None


def test_an_mp3_on_a_card_that_does_not_read_is_an_error(tmp_path, monkeypatch):
    class Card(io.FileIO):
        def read(self, size=-1):
            if self.tell() + size > 5000:
                raise OSError(5, "Input/output error")
            return super().read(size)

    path = _write(tmp_path, "a.mp3", _mp3())
    monkeypatch.setattr(audio_io, "_MP3_PART", 4096)
    monkeypatch.setattr(audio_io, "open", lambda path, mode: Card(path), raising=False)
    for read in (kudio.file_load, kudio.audio_info, lambda path: next(file_blocks(path))):
        with pytest.raises(AudioIOError, match=r"a\.mp3.*Input/output error"):
            read(path)


def test_an_mp3_that_cannot_be_read_to_its_end_says_so(tmp_path):
    frames = _taken_apart(_mp3(10, 44100, 2))
    junk = b'\xff\xfb\x90\x00junk' * 20
    path = _write(tmp_path, "a.mp3", b''.join(frames[:200]) + junk + b''.join(frames[200:]))
    with pytest.warns(UserWarning, match=r"a\.mp3: \d\.\d\d s could be read of the 1\d\.\d\d s "
                                         r"there should be\. The file is damaged") as said:
        assert len(_joined(path, seconds=2)[0]) < 7 * 44100
    assert len(said) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _joined(path, seconds=2, end=4)                     # not read that far


@pytest.mark.parametrize("behind", [1023, 1024, 200000])
def test_what_stands_behind_the_last_frame_is_nothing_that_is_missing(tmp_path, behind):
    y, _ = sf.read(io.BytesIO(_mp3(3)), dtype='float32')
    for fill in (b'\0', b'\xff', b'a'):
        path = _write(tmp_path, "a.mp3", _mp3(3) + fill * behind)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.array_equal(_joined(path, seconds=1)[0], y)
            assert np.array_equal(kudio.file_load(path)[0], y)


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize("hole", [2000, 9000])
def test_an_mp3_with_a_hole_in_it_is_read_up_to_there(tmp_path, hole, tagged):
    whole = _mp3(6, 44100, 2) if tagged else b''.join(_taken_apart(_mp3(6, 44100, 2))[1:])
    middle = len(whole) // 2
    path = _write(tmp_path, "b.mp3", whole)
    expected, _ = _joined(path, seconds=1)
    path = _write(tmp_path, "a.mp3", whole[:middle] + bytes(hole) + whole[middle + hole:])
    says = r"a\.mp3: [23]\.\d\d s could be read of the [56]\.\d\d s there should be"
    with pytest.warns(UserWarning, match=says) as said:
        y, _ = _joined(path, seconds=1)
    assert len(said) == 1 and 2.9 * 44100 < len(y) < 3.1 * 44100
    # the frame the hole begins in is no sound any more, and the decoder blends two frames
    assert np.array_equal(y[:-3 * 1152], expected[:len(y) - 3 * 1152])
    with pytest.warns(UserWarning, match=says):
        assert np.array_equal(kudio.file_load(path, mono=False)[0], y)


def test_an_mp3_ends_where_another_kind_begins(tmp_path):
    one, other, two = _mp3(3), _mp3(2, 24000), _mp3(2, seed=1)
    path = _write(tmp_path, "a.mp3", one + other)
    first, _ = sf.read(io.BytesIO(one), dtype='float32')
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.array_equal(_joined(path, seconds=1)[0], first)
    # 0xFF before a frame at 8 kHz looks like one of another layer
    slow = _mp3(3, 8000), b'\xff', _mp3(2, 8000, seed=1)
    for parts in ((one, other, two), slow):
        path = _write(tmp_path, "a.mp3", b''.join(parts))
        first, _ = sf.read(io.BytesIO(parts[0]), dtype='float32')
        with pytest.warns(UserWarning, match=GAP_ENDS):
            assert np.array_equal(_joined(path, seconds=1)[0], first)
        with pytest.warns(UserWarning, match=GAP_ENDS):
            assert np.array_equal(kudio.file_load(path)[0], first)


# -- headers that promise what is not there ------------------------------------------------

def _peak(path, **times):
    tracemalloc.start()
    try:
        frames = sum(len(block.samples) for block in file_blocks(path, **times))
        return frames, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _loaded(path):
    tracemalloc.start()
    try:
        return kudio.file_load(path)[0], tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _wav_with(rate, channels, y, length=None):
    data = bytearray(_bytes('WAV', 'PCM_16', y))
    struct.pack_into('<HIIH', data, 22, channels, rate, 0, 2 * channels)
    return bytes(data) if length is None else _length(bytes(data), length)


@pytest.mark.parametrize("length", [None, 0, 0x7FFFF000, 0xFFFFFFFF])
@pytest.mark.filterwarnings("ignore:.*length of its samples as 0")
def test_the_header_does_not_decide_how_much_memory_is_asked_for(tmp_path, length):
    """A minute at the largest rate there is, of 1024 channels, would be 500 TB."""
    path = _write(tmp_path, "a.wav", _wav_with(2 ** 31 - 1, 1024, _sound(1024 * 50), length))
    frames, peak = _peak(path)
    assert frames == 50 and peak < 200e6
    path = _write(tmp_path, "b.wav", _wav_with(2 ** 31 - 1, 1, _sound(5000), length))
    frames, peak = _peak(path, start=1e-6, margin=60)
    assert frames == 5000 and peak < 200e6


@pytest.mark.parametrize("frames", [5 * SR + 1, 2 ** 36 - 1])
def test_a_flac_shorter_than_its_header_ends_where_it_ends(tmp_path, frames):
    path = _write(tmp_path, "a.flac", _flac(frames))
    with pytest.warns(UserWarning, match=r"a\.flac: 5\.00 s could be read of the \d+\.\d\d s "
                                         r"there should be") as said:
        read, peak = _peak(path, seconds=1e8)
    assert len(said) == 1 and read == 5 * SR and peak < 200e6
    with pytest.warns(UserWarning, match="5.00 s could be read of the") as said:
        y, peak = _loaded(path)
    assert len(said) == 1 and peak < 200e6
    assert np.array_equal(y, _loaded(_write(tmp_path, "whole.flac", _flac(5 * SR)))[0])


@pytest.mark.parametrize("start", [0.5, 3, 4.99, 5, 6, 7.99])
def test_a_flac_shorter_than_its_header_is_read_from_a_place_on(tmp_path, start):
    path = _write(tmp_path, "a.flac", _flac(8 * SR))
    with pytest.warns(UserWarning, match=r"5\.00 s could be read of the 8\.00 s") as said:
        blocks = list(file_blocks(path, seconds=1, start=start))
    assert len(said) == 1
    y = kudio.file_load(_write(tmp_path, "whole.flac", _flac(5 * SR)))[0][round(start * SR):]
    assert len(blocks) == int(np.ceil(len(y) / SR))
    assert np.array_equal(np.concatenate([y[:0]] + [block.own for block in blocks]), y)


@pytest.mark.parametrize("missing", [slice(40, 52), slice(42, 82)], ids=str)
def test_a_damaged_flac_is_read_with_a_rate_if_it_is_without(tmp_path, missing):
    """libsndfile 1.2.0 reads the first of the two and not the second, 1.2.2 neither."""
    data = _flac(5 * SR)
    path = _write(tmp_path, "a.flac", data[:missing.start] + data[missing.stop:])
    try:
        frames = len(kudio.file_load(path)[0])
    except kudio.AudioIOError:
        with pytest.raises(kudio.AudioIOError):
            kudio.file_load(path, sr=SR)
    else:
        assert frames == len(kudio.file_load(path, sr=SR)[0]) == 5 * SR


@pytest.mark.parametrize("length", [0, 5 * SR])
@pytest.mark.parametrize("behind", ['nothing', 'zeros', 'half a frame'])
def test_a_flac_without_a_sample_is_refused(tmp_path, length, behind):
    """Nor with a rate to read it at, where nothing seeks in the file."""
    data = _flac(length)
    first = data.index(b'\xff\xf8')  # what every frame begins with
    data = data[:first] + {'nothing': b'', 'zeros': bytes(900),
                           'half a frame': data[first:first + 900]}[behind]
    path = _write(tmp_path, "a.flac", data)
    for read in (kudio.file_load, lambda path: kudio.file_load(path, sr=8000),
                 lambda path: list(file_blocks(path)),
                 lambda path: list(file_blocks(path, start=3))):
        with pytest.raises(kudio.AudioIOError):
            read(path)


@pytest.mark.parametrize("sr", [None, SR, 8000])
def test_file_load_reads_a_flac_without_a_length(tmp_path, sr):
    """As an encoder leaves it that writes to a pipe, or that was stopped."""
    whole = _write(tmp_path, "a.flac", _flac(5 * SR))
    piped = _write(tmp_path, "piped.flac", _flac(0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.array_equal(kudio.file_load(piped, sr=sr)[0], kudio.file_load(whole, sr=sr)[0])


def test_a_cut_mp3_does_not_take_the_memory_its_header_asks_for(tmp_path):
    """The header says 5 hours, which is 1.2 GB, and there are 3 s in the file."""
    path = _write(tmp_path, "a.mp3", _tagged(_taken_apart(_mp3()), 500000)[:12000])
    with pytest.warns(UserWarning, match=r"the header says 18000\.00 s and 2\.9\d s are there"):
        y, peak = _loaded(path)
    assert 2 * SR < len(y) < 4 * SR and y.base is None and peak < 200e6


@pytest.mark.parametrize("form, subtype", [('WAV', 'GSM610'), ('AIFF', 'DWVW_16')])
def test_what_soundfile_cannot_seek_in_is_read_at_a_rate_too(tmp_path, form, subtype):
    path = _write(tmp_path, "a." + form.lower(), _bytes(form, subtype, _sound(SR, 8000), 8000))
    y, _ = kudio.file_load(path)
    assert len(y) >= SR and np.array_equal(kudio.file_load(path, sr=8000)[0], y)
    assert np.array_equal(kudio.file_load(path, sr=SR)[0], kudio.resample(y, 8000, SR))


def test_a_block_larger_than_the_first_room_is_read_whole(files, monkeypatch):
    path, whole, _, _ = files('stereo.wav')
    monkeypatch.setattr(audio_io, "_ROOM", 2 * 1000)
    asked = []
    room = audio_io._Source.room
    monkeypatch.setattr(audio_io._Source, "room",
                        lambda self, frames: asked.append(frames) or room(self, frames))
    assert np.array_equal(_joined(path, seconds=2, margin=0.3)[0], whole)
    # by twice what was filled, and after the first block at once what that one held
    grown = [n for n in asked if n > 999]
    assert grown[:6] == [1000, 2000, 4000, 8000, 16000, 26666 + 4800]
    assert min(grown[6:]) > 26666 and len(grown) == 10


@pytest.mark.parametrize("length", [0, None])
def test_memory_follows_the_block_and_not_the_file(tmp_path, length):
    peaks = []
    for seconds in (10, 60):
        data = _bytes('WAV', 'PCM_16', _sound(seconds * SR))
        path = _write(tmp_path, f"{seconds}.wav", data if length is None else _length(data, 0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frames, peak = _peak(path, seconds=2)
        assert frames == seconds * SR
        peaks.append(peak)
    assert peaks[1] < 1.1 * peaks[0] < 2.6 * 4 * 2 * SR


def test_a_large_chunk_before_the_samples_is_not_held(tmp_path):
    data = _length(_bytes('WAV', 'PCM_16', _sound(SR)), 0)
    at = data.index(b'data')
    picture = struct.pack('<4sI', b'pict', 9_000_001) + bytes(9_000_002)
    path = _write(tmp_path, "a.wav", data[:at] + picture + data[at:])
    with pytest.warns(UserWarning, match="length of its samples as 0"):
        frames, peak = _peak(path)
    assert frames == SR and peak < 2e6


def test_a_header_put_before_a_file_reads_like_one_file(tmp_path):
    path = _write(tmp_path, "a", bytes(range(100, 200)))
    with audio_io._Headed(path, b"a new head", 7) as file:
        data = b"a new head" + bytes(range(107, 200))
        for at in (0, 3, 9, 10, 11, 60, 103, 200):
            for n in (0, 1, 5, 40, 500):
                assert file.seek(at) == file.tell() == at
                assert file.read(n) == data[at:at + n]
        assert file.seek(0, os.SEEK_END) == 103 and file.seek(-4, os.SEEK_CUR) == 99
        assert file.read(9) == data[99:]


# -- what is left to ffmpeg ----------------------------------------------------------------

@pytest.fixture
def audioread(monkeypatch):
    """A stand-in for audioread, which hands out *y* seven bytes at a time, so that a sample
    is split between two parts, and then raises *error*."""
    def install(y, sr, duration=0.0, error=None):
        module = types.ModuleType("audioread")
        module.DecodeError = type("DecodeError", (Exception,), {})
        module.closed = 0

        class Reader:
            samplerate, channels = sr, 1 if y.ndim == 1 else y.shape[1]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                module.closed += 1

            def __iter__(self):
                data = y.astype('<i2').tobytes()
                yield from (data[at:at + 7] for at in range(0, len(data), 7))
                if error:
                    raise module.DecodeError()

        Reader.duration = duration
        module.available_backends = lambda flush_cache=False: [Reader]
        module.audio_open = lambda path, backends=None: Reader()
        monkeypatch.setitem(sys.modules, "audioread", module)
        return module
    return install


@pytest.mark.parametrize("duration", [0.0, 0.9, 0.5, 30.0])
@pytest.mark.parametrize("channels", [1, 2])
def test_what_ffmpeg_decodes_is_the_same_in_blocks(tmp_path, audioread, channels, duration):
    y = np.round(20000 * _sound(9973, 10000, channels))
    audioread(y, 10000, duration)
    path = _write(tmp_path, "a.m4a", b'\0\0\0\x18ftypM4A ' + bytes(200))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        whole, _ = kudio.file_load(path, mono=False)
        assert np.array_equal(whole, y.astype(np.float32) / 32768)
        before = len(said)
        for times in (dict(seconds=0.2), dict(seconds=0.3, margin=0.05), dict()):
            assert np.array_equal(_joined(path, **times)[0], whole)
    assert before == (duration == 30.0)                     # half of what the header promises
    assert len({str(w.message) for w in said}) == before and len(said) == 4 * before
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.array_equal(_joined(path, start=0.31, end=0.72, margin=0.1)[0],
                              whole[3100:7200])


def test_getting_to_start_takes_no_more_memory_with_many_channels(tmp_path, audioread):
    audioread(np.zeros((300, 64)), 1000)
    path = _write(tmp_path, "a.m4a", b'\0\0\0\x18ftypM4A ' + bytes(200))
    frames, peak = _peak(path, start=1e6, seconds=1e-3)
    assert frames == 0 and peak < 10e6


def test_the_length_ffmpeg_gives_is_used_for_blocks_of_one_length(tmp_path, audioread):
    audioread(np.zeros(9973), 10000, 0.9)                   # 0.9973 s, rounded down
    path = _write(tmp_path, "a.m4a", b'\0\0\0\x18ftypM4A ' + bytes(200))
    assert [len(b.samples) for b in file_blocks(path, seconds=0.8)] == [5000, 4973]


def test_ffmpeg_that_stops_with_an_error_is_an_error(tmp_path, audioread):
    module = audioread(np.zeros(10000), 10000, error=True)
    path = _write(tmp_path, "a.m4a", b'\0\0\0\x18ftypM4A ' + bytes(200))
    reading = file_blocks(path, seconds=0.4)
    assert [len(next(reading).samples) for _ in range(2)] == [4000, 4000]
    with pytest.raises(AudioIOError, match=r"a\.m4a .*could not be decoded either"):
        next(reading)
    assert module.closed == 1


def test_ffmpeg_waits_for_whoever_reads(tmp_path, audioread, monkeypatch):
    """audioread's own thread takes in all that ffmpeg gives, however long that is."""
    monkeypatch.setattr(audio_io, "_AHEAD", 50)
    module = audioread(np.zeros(4), SR)
    given, part = queue.Queue(), bytes(4096)
    killed = threading.Event()

    def fill():
        for _ in range(10 ** 6):                            # 2000 s of sound
            if killed.is_set():
                break
            given.put(part)
        given.put(b"")

    thread = threading.Thread(target=fill, daemon=True)

    class Reader:
        samplerate, channels, duration = SR, 1, 0.0
        stdout_reader = types.SimpleNamespace(queue=given)

        def __enter__(self):
            thread.start()
            return self

        def __exit__(self, *args):
            killed.set()
            thread.join(10)                                 # audioread waits without an end
            module.closed += 1

        def __iter__(self):
            return iter(given.get, b"")

    module.audio_open = lambda path, backends=None: Reader()
    path = _write(tmp_path, "a.m4a", b'\0\0\0\x18ftypM4A ' + bytes(200))
    read = file_blocks(path, seconds=1)
    assert len(next(read).samples) == SR
    ahead = max(given.qsize(), 50)                          # it had begun before it was told
    thread.join(0.3)
    assert given.qsize() <= ahead and thread.is_alive()
    read.close()
    assert module.closed == 1 and not thread.is_alive()


def test_a_header_with_nothing_behind_it_is_an_error(tmp_path, audioread):
    audioread(np.zeros(0), 10000, 1.0)
    path = _write(tmp_path, "a.m4a", b'\0\0\0\x18ftypM4A ' + bytes(200))
    with pytest.raises(AudioIOError, match="holds no audio"):
        next(file_blocks(path))


def test_a_name_that_is_wrong_is_said_once(tmp_path, audioread):
    audioread(np.zeros(9973), 10000)
    path = _write(tmp_path, "a.flac", b'\0\0\0\x18ftypM4A ' + bytes(200))
    with pytest.warns(UserWarning, match="its extension is wrong") as said:
        assert len(_joined(path, seconds=0.2)[0]) == 9973
    assert len(said) == 1
    # not read to its end there is only the header to go by
    audioread(np.zeros(9973), 10000, 0.9)
    with pytest.warns(UserWarning, match=r"ffmpeg reads 0\.9 s off its header"):
        list(file_blocks(path, seconds=0.2, end=0.1))


@pytest.mark.parametrize("extension, codec", [("m4a", "aac"), ("webm", "libopus")])
def test_the_real_ffmpeg(tmp_path, extension, codec):
    if not (shutil.which("ffmpeg") and importlib.util.find_spec("audioread")):
        if os.environ.get("KUDIO_REQUIRE_FFMPEG") == "1":
            pytest.fail("ffmpeg or audioread not installed, and KUDIO_REQUIRE_FFMPEG=1")
        pytest.skip("ffmpeg or audioread not installed")
    path = tmp_path / f"a.{extension}"
    subprocess.run([shutil.which("ffmpeg"), '-loglevel', 'error', '-f', 's16le', '-ar', '48000',
                    '-ac', '2', '-i', '-', '-c:a', codec, str(path)], check=True,
                   input=np.round(20000 * _sound(5 * 48000, 48000, 2)).astype('<i2').tobytes())
    whole, sr = kudio.file_load(path, mono=False)
    assert len(whole) / sr == pytest.approx(5, abs=0.15)
    assert np.array_equal(_joined(path, seconds=1, margin=0.1)[0], whole)
    assert np.array_equal(_joined(path, seconds=1, start=3)[0], whole[3 * sr:])


# -- audio_info ----------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_audio_info_and_file_load_agree(files, kind):
    path, whole, sr, said = files(kind)
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        info = kudio.audio_info(path)
    assert (info.sr, info.frames, info.duration) == (sr, len(whole), len(whole) / sr)
    assert info.channels == (1 if whole.ndim == 1 else whole.shape[1])
    assert info.peak == np.abs(whole).max()
    assert [str(w.message) for w in heard] == said


#: how many more frames there are for `peak=False`, where a decoder leaves some out
UNSEEN = {'cut.mp3': 1105, 'a.mp2': 1055, 'a.sds': 3, 'a.paf': 8}


@pytest.mark.parametrize("kind", KINDS)
def test_audio_info_without_the_samples(files, kind):
    path, whole, sr, said = files(kind)
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        info = kudio.audio_info(path, peak=False)
    assert info.frames == len(whole) + UNSEEN.get(kind, 0)
    assert (info.sr, info.duration, info.peak) == (sr, info.frames / sr, None)
    assert [str(w.message) for w in heard] == said


@pytest.mark.parametrize("peak", [True, False])
def test_audio_info_counts_what_the_header_does_not_say(tmp_path, peak):
    for name, data, frames in (("piped.flac", _flac(0), 5 * SR),
                               ("no length.mp3", _no_length(kbits=1), None)):
        path = _write(tmp_path, name, data)
        frames = len(kudio.file_load(path)[0]) if frames is None else frames
        info = kudio.audio_info(path, peak=peak)
        assert (info.frames, info.duration) == (frames, frames / SR)
        assert info.missing_seconds is None


def test_audio_info_of_an_ogg_that_was_cut_comes_back(tmp_path):
    """libsndfile 1.2.0 takes it for one without an end. It reads no sample of it for ever,
    so this is done where it can be stopped."""
    whole = _bytes('OGG', 'VORBIS', _sound(5 * 44100, 44100), 44100)
    path = _write(tmp_path, "cut.ogg", whole[:len(whole) * 3 // 5])
    code = ("import sys, kudio\n"
            "for peak in (True, False):\n"
            "    print(kudio.audio_info(sys.argv[1], peak=peak).frames)")
    done = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True,
                          text=True, timeout=120, check=True)
    frames = len(kudio.file_load(path)[0])
    assert 44100 < frames < 4 * 44100
    assert done.stdout.split() == [str(frames)] * 2


def test_audio_info_holds_a_part_of_many_channels(tmp_path):
    path = _write(tmp_path, "a.wav", _bytes('WAV', 'PCM_16', np.zeros((100000, 64), 'int16')))
    tracemalloc.start()
    try:
        assert kudio.audio_info(path).frames == 100000        # 26 MB of float32
        assert tracemalloc.get_traced_memory()[1] < 12e6
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("container, subtype", [
    ('WAV', 'PCM_16'), ('WAV', 'IMA_ADPCM'), ('RF64', 'PCM_24'), ('AIFF', 'PCM_16'),
    ('AU', 'ULAW'), ('MP3', 'MPEG_LAYER_III')])
def test_audio_info_says_how_much_is_missing(tmp_path, container, subtype):
    whole = _mp3() if container == 'MP3' else _bytes(container, subtype, _sound(5 * SR))
    path = _write(tmp_path, "a", whole)
    for peak in (True, False):
        assert kudio.audio_info(path, peak=peak).missing_seconds == 0
    path.write_bytes(whole[:len(whole) * 3 // 5])
    with pytest.warns(UserWarning, match="cut short"):
        info = kudio.audio_info(path)
    # a frame or two at the ends of an MP3 are not sound
    assert info.missing_seconds == pytest.approx(5 - info.duration, abs=0.15)
    with pytest.warns(UserWarning, match="cut short"):
        assert kudio.audio_info(path, peak=False).missing_seconds == info.missing_seconds


def test_what_is_missing_of_a_flac_takes_its_samples(tmp_path):
    whole = _write(tmp_path, "whole.flac", _flac(5 * SR))
    short = _write(tmp_path, "short.flac", _flac(8 * SR))
    assert kudio.audio_info(whole).missing_seconds == 0
    with pytest.warns(UserWarning, match="5.00 s could be read of the 8.00 s"):
        info = kudio.audio_info(short)
    assert (info.duration, info.missing_seconds) == (5, 3)
    for path in (whole, short):
        assert kudio.audio_info(path, peak=False).missing_seconds is None


@pytest.mark.parametrize("container, subtype", [
    ('W64', 'PCM_16'), ('CAF', 'PCM_16'), ('OGG', 'VORBIS'), ('AIFF', 'GSM610')])
def test_audio_info_does_not_know_whether_anything_is_missing(tmp_path, container, subtype):
    path = _write(tmp_path, "a", _bytes(container, subtype, _sound(5 * SR)))
    for peak in (True, False):
        assert kudio.audio_info(path, peak=peak).missing_seconds is None
    assert kudio.audio_info(np.zeros(9), sr=SR).missing_seconds is None


@pytest.mark.filterwarnings("ignore:.*length of its samples as 0")
def test_a_length_of_0_is_not_taken_for_one(files):
    assert kudio.audio_info(files('zero.wav')[0]).missing_seconds is None


# -- closing, warnings, errors -------------------------------------------------------------

@pytest.mark.parametrize("kind", ['pcm16.wav', 'zero.wav', 'cut.mp3'])
@pytest.mark.filterwarnings("ignore")
def test_the_file_is_closed_when_the_loop_is_left(files, monkeypatch, kind):
    path, opened, source = files(kind)[0], [], blocks._source
    monkeypatch.setattr(blocks, "_source", lambda path: opened.append(source(path)) or opened[-1])
    for _ in file_blocks(path, seconds=1):
        break
    reading = file_blocks(path, seconds=1)
    next(reading)
    assert not opened[1].fh.closed
    reading.close()
    list(file_blocks(path, seconds=1))
    assert [one.fh.closed for one in opened] == [True] * 3
    assert [one.headed is None or one.headed.file.closed for one in opened] == [True] * 3


def test_too_little_memory_is_not_the_fault_of_the_file(files, monkeypatch):
    def full(self, out):
        raise MemoryError("no room")

    monkeypatch.setattr(audio_io._Read, "read", full)
    with pytest.raises(MemoryError, match="no room"):
        next(file_blocks(files('pcm16.wav')[0]))


def test_ffmpeg_is_stopped_when_the_loop_is_left(tmp_path, monkeypatch, audioread):
    module, opened, source = audioread(np.zeros(9973), 10000), [], blocks._source
    monkeypatch.setattr(blocks, "_source", lambda path: opened.append(source(path)) or opened[-1])
    path = _write(tmp_path, "a.m4a", b'\0\0\0\x18ftypM4A ' + bytes(200))
    for _ in file_blocks(path, seconds=0.1):
        break
    assert module.closed == 1


@pytest.mark.parametrize("name, data", [("a.au", b"no header at all" * 20),
                                        ("a.mp3", b"no frames at all" * 20),
                                        ("a.wav", _length(_wav_with(0, 1, np.zeros(99)), 0))])
def test_a_file_that_is_refused_is_closed(tmp_path, name, data):
    path = _write(tmp_path, name, data)
    with pytest.raises(AudioIOError) as refused:
        next(file_blocks(path))
    path.unlink()                                           # Windows keeps one that is open
    assert name in str(refused.value) and "object at" not in str(refused.value)


@pytest.mark.parametrize("read_all", [lambda path: list(file_blocks(path)), kudio.file_load],
                         ids=["file_blocks", "file_load"])
@pytest.mark.parametrize("name", ["a.wav", "a.mp3", "a.m4a"])
@pytest.mark.parametrize("n", [0, SR])
@pytest.mark.filterwarnings("ignore:.*does not recognise it")
def test_nothing_is_held_afterwards(tmp_path, audioread, name, n, read_all):
    """What is in a cycle stays until Python looks for those, and the block is in there."""
    audioread(np.zeros(n), SR, error=not n)
    path = _write(tmp_path, name, b'\0\0\0\x18ftypM4A ' + bytes(2000))

    def read():
        try:
            return len(read_all(path)) > 0
        except AudioIOError:
            return n == 0

    assert read()
    gc.collect()
    gc.disable()
    try:
        assert read() and gc.collect() == 0
    finally:
        gc.enable()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("channels", [1, 2])
def test_samples_that_are_not_finite_are_said_once_with_their_place(tmp_path, bad, channels):
    y = _sound(5 * SR, channels=channels)
    y[[40000, 40001, 70000]] = bad
    path = _write(tmp_path, "a.wav", _bytes('WAV', 'FLOAT', y))
    with pytest.warns(UserWarning, match=r"a\.wav: it has samples that are not finite .* the "
                                         r"first at 2\.50 s\.") as said:
        got, _ = _joined(path, seconds=1, margin=0.1)
    assert len(said) == 1 and np.array_equal(got, y, equal_nan=True)


@pytest.mark.parametrize("name, data, reason", [
    ("gone.wav", None, "no such file"),
    ("empty.wav", b"", "the file is empty, 0 bytes"),
    ("text.wav", b"this is text" * 9, "not a valid .wav file|Format not recognised"),
    ("a.raw", bytes(99), "samplerate|channels"),
])
def test_a_file_that_cannot_be_read_is_an_error_that_names_it(tmp_path, monkeypatch, name, data,
                                                              reason):
    monkeypatch.setitem(sys.modules, "audioread", None)
    path = tmp_path / name
    if data is not None:
        path.write_bytes(data)
    reading = file_blocks(path)
    with pytest.raises(AudioIOError, match=reason) as refused:
        next(reading)
    assert name in str(refused.value)


def test_a_file_that_breaks_off_is_never_read_in_silence(tmp_path):
    """libsndfile 1.2.2 has an error for it. 1.2.0 stops there as at the end of any file."""
    data = _bytes('FLAC', 'PCM_16', _sound(5 * SR))
    reading = file_blocks(_write(tmp_path, "a.flac", data[:len(data) * 6 // 10]), seconds=1)
    assert len(next(reading).samples) == SR
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises((AudioIOError, UserWarning), match=r"a\.flac.*(lost sync|could be)"):
            list(reading)


@pytest.mark.parametrize("times, match", [
    (dict(seconds=0), "seconds"), (dict(seconds=-1), "seconds"), (dict(seconds=np.inf), "seconds"),
    (dict(margin=-0.1), "margin"), (dict(start=-1), "start"), (dict(start=np.nan), "start"),
    (dict(start=2, end=2), "end"), (dict(end=0), "end"), (dict(end="1"), "end"),
])
def test_a_time_that_makes_no_sense_is_refused_at_once(files, times, match):
    with pytest.raises(ValueError, match=rf"file_blocks\(\): {match} has to be"):
        file_blocks(files('pcm16.wav')[0], **times)


def test_an_empty_path_is_refused_at_once():
    with pytest.raises(AudioIOError):
        file_blocks("")
