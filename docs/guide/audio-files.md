# Audio files

Every waveform kudio loads is a float32 NumPy array in which ±1.0 is full
scale: 1-D for mono, `(frames, channels)` for more channels. Files go through
[soundfile](https://python-soundfile.readthedocs.io/), with ffmpeg for
[what it does not read](#formats-soundfile-does-not-read). The examples read
the files this block makes; run it in an empty folder.

??? example "Making the files the examples read"

    ```python
    from pathlib import Path

    import numpy as np

    import kudio


    def tone(freq, seconds, sr=16000, amp=0.3):
        t = np.arange(int(seconds * sr)) / sr
        return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


    kudio.save_wave("clip.wav", tone(220, 3.5, amp=0.45), 16000)
    kudio.save_wave("stereo.wav", np.stack([tone(220, 1), tone(880, 1)], axis=1), 16000)
    for name, amp in [("spk1/a", 0.05), ("spk1/b", 0.2), ("spk2/a", 0.6)]:
        y = tone(330, 2.0, 44100, amp)
        kudio.save_wave(f"raw/{name}.wav", np.stack([y, 0.8 * y], axis=1), 44100)
    for name in ["one", "two"]:
        kudio.save_wave(f"incoming/{name}.wav", tone(440, 1.0), 16000)
    Path("incoming/broken.wav").write_bytes(b"this is not a wave file")
    for name in ["rec.wav", "take.wav", "take.v2.wav"]:
        kudio.save_wave(f"takes/{name}", tone(250, 0.5), 16000)
    ```

## When to use it

| To | Use |
|---|---|
| see a file's rate, length, format and peak without loading it | [`audio_info`][kudio.core.io.audio_info] |
| load a file as float32, at its own rate or another | [`file_load`][kudio.core.io.file_load] |
| go through a recording too long to hold, a block at a time | [`file_blocks`][kudio.core.blocks.file_blocks] |
| write an array to a file | [`save_wave`][kudio.core.io.save_wave] |
| change the rate of an array already in memory | [`resample`][kudio.core.io.resample] |
| collect the `.wav` files of folders and lists | [`check_input`][kudio.core.io.check_input], [`load_waves`][kudio.core.io.load_waves], [`copy_waves`][kudio.core.io.copy_waves] |
| resample, normalise or re-encode a whole folder | [`convert_folder`][kudio.core.io.convert_folder] |
| find a file name nothing is using | [`check_file`][kudio.core.io.check_file] |

Whether a recording is any good is [Inspecting a recording](inspection.md);
[Pick a page by the job](index.md#pick-a-page-by-the-job) lists every page.

## Looking before loading

```python
info = kudio.audio_info("clip.wav")
print(info)
print(info.frames, info.duration, info.subtype, info.format)
```

```text
clip.wav: 3.500s, 16000 Hz, 1ch, PCM_16, peak 0.4500
56000 3.5 PCM_16 WAV
```

[`audio_info`][kudio.core.io.audio_info] goes through the samples for the peak,
2^20 of them at a time over all channels, and `frames` and `duration` are then
what `file_load` gives. `peak=False` keeps to the header, except that it reads the
whole of an MP3 to count its frames and decodes a FLAC that gives no length. An
array works too, with `sr=`. `kudio info` prints the same from a shell.

`missing_seconds` is what a file that broke off is short of its header:

```python
data = Path("clip.wav").read_bytes()
Path("cut.wav").write_bytes(data[:len(data) // 2])     # a copy that broke off
info = kudio.audio_info("cut.wav")
print(info.duration, info.missing_seconds)
```

```text
1.7493125 1.7506875
```

It warns as well. A whole WAV, RF64, AIFF or AU has 0.0, and so has a whole MP3
with a count of its frames. None means that it cannot be told, as of an Ogg, a CAF
or a W64. A FLAC shows it only once its samples were read, so not with
`peak=False`.

## Loading a file

```python
y, sr = kudio.file_load("clip.wav")                       # the file's own rate
y8, sr8 = kudio.file_load("clip.wav", sr=8000)            # resampled with soxr_hq
st, _ = kudio.file_load("stereo.wav", mono=False)         # channels kept
print(y.shape, sr, y8.shape, sr8, st.shape)
```

```text
(56000,) 16000 (28000,) 8000 (16000, 2)
```

[`file_load`][kudio.core.io.file_load] reads what libsndfile opens: WAV, FLAC,
OGG, MP3, AIFF and NIST SPHERE among them. `mono=True`, the default, averages
the channels. A file it cannot read raises an
[`AudioIOError`][kudio.exceptions.AudioIOError] naming the path and the reason;
the rest of what it refuses is under [Limits and errors](#limits-and-errors).

!!! warning "Channels last"
    `librosa.load(..., mono=False)` returns `(channels, frames)`. In kudio the
    left channel is `y[:, 0]`. An array of two rows or more with more columns
    than rows is refused with a `ValueError` that says to transpose it.

### Formats soundfile does not read

m4a, mp4, aac, webm, 3gp, amr and wma are decoded with
[audioread](https://github.com/beetbox/audioread) and
[ffmpeg](https://ffmpeg.org/) wherever kudio reads a file. Install the extra and
put ffmpeg on the PATH; without either, the `AudioIOError` says which is
missing:

```bash
pip install "kudio[compressed]"
```

A file named as a format soundfile reads (`.wav`, `.flac`, `.ogg`, `.aiff`, ...)
that soundfile cannot make out is not a valid one, and the error says so with
soundfile's reason, ffmpeg or no ffmpeg. ffmpeg is still tried on it first, as
it reads an m4a that somebody named `.wav`.

An encoder pads its last block, so 2 s of sound comes back as 2.043 s from a
bare AAC stream and 2.000 s from an m4a: [line such files
up](metrics.md#finding-the-delay) before comparing them sample by sample.

### Files cut short or joined

A WAV, RF64, AIFF, AU or MP3 that ends before its header says is read as far as
it goes, with a warning. An Ogg, and an MP3 without a count of its frames, do not
say how long they are, so one that was cut short loads as a shorter clip and
nothing tells you. `file_load` refuses a CAF cut short, and where soundfile has
libsndfile 1.2.2 a FLAC cut in the middle of a frame as well; with 1.2.0 that is
read up to the cut, with a warning.

MP3 files put one behind the other are read to the end of the last, as long as
they have the same rate and the same number of channels. Where the second has
another rate, or one is mono and the other stereo, **only the first is read, and
there is no warning**: look at the duration.

Between two frames of an MP3 the decoder skips tags and up to 1023 bytes of
anything else. A larger hole ends the reading, with a warning if there is more
behind it. Behind the last frame such bytes do no harm where the file says how
many frames it has, in a Xing or Info header. Without one, over 1 kB of them has
a file of constant bit rate refused, and may have one of variable bit rate
refused, though all of its sound is there.

## Reading a long file in blocks

`file_load` puts the whole of a recording in memory, 1.4 GB for an hour of stereo
at 48 kHz. [`file_blocks`][kudio.core.blocks.file_blocks] gives it a block at a
time. It is new in 5.3, and may still change in the next minor version.

```python
for block in kudio.file_blocks("clip.wav", seconds=1, margin=0.1):
    begins = (block.offset + block.before) / block.sr
    rms = np.sqrt(np.mean(block.own ** 2))
    print(f"{begins:.3f} s: {len(block.samples)} samples, {len(block.own)} its own, RMS {rms:.3f}")
```

```text
0.000 s: 15600 samples, 14000 its own, RMS 0.318
0.875 s: 17200 samples, 14000 its own, RMS 0.318
1.750 s: 17200 samples, 14000 its own, RMS 0.318
2.625 s: 15600 samples, 14000 its own, RMS 0.318
```

`seconds` is the most a block may be. Where the length is known the blocks are
equally long, so that the last is no scrap. Their `own` samples, joined, are those
of `file_load(path, mono=False)`: the file's own rate, channels last. `samples`
has the margins too, `margin` seconds of the block before and of the one after,
for a filter or a frame that has to see across the edge. `offset` is the place of
`samples[0]` in the file. [Gaps in a long
file](inspection.md#gaps-in-a-long-file) is an example of it.

`start=` and `end=` take a part of the file, in seconds. An MP3, an Ogg and
whatever goes through ffmpeg are decoded from the beginning even so, since a
decoder that begins in the middle gives other samples for a while. Read a long one
in one go rather than in parts.

## Writing a file

```python
import numpy as np

hot = np.array([1.2, -1.3, 0.5], dtype=np.float32)
kudio.save_wave("out/hot16.wav", hot, 16000)                  # 16-bit PCM
kudio.save_wave("out/hotf.wav", hot, 16000, subtype="FLOAT")  # 32-bit float
kudio.save_wave("out/hot.flac", hot, 16000)                   # FLAC, by extension
print(kudio.file_load("out/hot16.wav")[0])
print(kudio.file_load("out/hotf.wav")[0])
```

```text
[ 0.9999695 -1.         0.5      ]
[ 1.2 -1.3  0.5]
```

Writing `hot16.wav` and `hot.flac` warns once each, with the count and the
highest sample: `save_wave(): 2 of the 3 samples are past full scale, the
highest at 1.3, and are clipped to it in out/hot16.wav (PCM_16)`.

| `subtype` | Stores | Past ±1.0 |
|---|---|---|
| `PCM_16` (default) | integers, 65,536 steps | clipped to full scale, with a warning |
| `PCM_24` | integers, 16,777,216 steps | clipped to full scale, with a warning |
| `FLOAT` | 32-bit floats | kept as written |
| `ALAC_16` to `ALAC_32`, in `.caf` | integers, compressed without loss | clipped to full scale, with a warning |

[`save_wave`][kudio.core.io.save_wave] creates missing folders, replaces an
existing file only once the new one is whole, and resamples first with
`d_sample=`. A process that is killed, a window that is closed or a power cut
can leave a `.kudio-take.wav.3f2a9c01.tmp` beside the file (a shorter name where
that one would make the path too long); it can be deleted. Label files, manifests,
configs, score tables and whatever else kudio saves are replaced the same way. After
that the file belongs to whoever saved it, unless that was root, a hard link to the old
one still has the old content, and an access control list set on the old one alone is
gone. A file that nothing can take the place of, such as one
mounted by itself into a container or one in a folder that takes no new files, has the
new content copied over it. The subtype has to suit the container: FLAC takes `PCM_16` and
`PCM_24`, not `FLOAT`, and one it does not take is refused with the ones it
does. Left out, it is `PCM_16`, or the container's own where it holds no PCM:
`VORBIS` for `.ogg`, `MPEG_LAYER_III` for `.mp3`. kudio clips and rounds every
integer subtype itself; libsndfile's own conversion floors, half a 16-bit step
low on average, and with its clipping off wraps 1.2 round to -0.8:

![Left: a 220 Hz tone peaking at 1.25, read back from a FLOAT file from save_wave (intact), a PCM_16 file from save_wave (flat at plus and minus 1) and a PCM_16 file written with libsndfile's clipping off (the tops wrapped round to the other sign). Right: rounding error of 20,000 random samples written to 16 bits, spread from -1 to 0 steps through soundfile.write and from -0.5 to +0.5 through save_wave.](../images/audio-files-full-scale-light.webp#only-light)
![Left: a 220 Hz tone peaking at 1.25, read back from a FLOAT file from save_wave (intact), a PCM_16 file from save_wave (flat at plus and minus 1) and a PCM_16 file written with libsndfile's clipping off (the tops wrapped round to the other sign). Right: rounding error of 20,000 random samples written to 16 bits, spread from -1 to 0 steps through soundfile.write and from -0.5 to +0.5 through save_wave.](../images/audio-files-full-scale-dark.webp#only-dark)

ALAC is written in `.caf`, from `ALAC_16` to `ALAC_32`, and `ALAC_32` keeps all
32 bits of int32 and float64 input, as `PCM_32` does, where libsndfile writes it
right. Its ALAC encoder writes loud noise wrong, in whole packets: `ALAC_32`
even on one channel, `ALAC_20` and `ALAC_24` on two or more. `save_wave` reads
every ALAC file back and refuses one written wrong, leaving the file at the path
as it was; the message suggests `ALAC_16`, or FLAC or WAV with `PCM_24`. Sines
and square waves come out right, so trying it with them shows nothing.

An integer array is scaled by its own type's full scale everywhere in kudio:
int16 by 1/32768, int32 by 1/2^31, uint8 around 128. int64 is refused, since on
its scale 16-bit samples sit 288 dB down.

## Changing the rate in memory

```python
y8 = kudio.resample(y, orig_sr=sr, target_sr=8000)
print(len(y), len(y8), kudio.resample(y, orig_sr=sr, target_sr=sr) is y)
```

```text
56000 28000 True
```

[`resample`][kudio.core.io.resample] uses `soxr_hq`, as `file_load(path, sr=)`
does, and returns the array itself at equal rates. A `(frames, channels)` array
is resampled along its frames; an integer array comes back in its own type.

## Gathering files

```python
files, rejected = kudio.check_input(["raw/", "takes/rec.wav", "missing.wav"])
print([f.as_posix() for f in files], rejected)
waves, sr, length = kudio.load_waves("raw/", std_len=True)
copied = kudio.copy_waves("picked/", "raw/")       # destination first
print(len(waves), sr, length, [p.name for p in copied])
```

```text
['raw/spk1/a.wav', 'raw/spk1/b.wav', 'raw/spk2/a.wav', 'takes/rec.wav'] ['missing.wav']
3 44100 88200 ['a.wav', 'b.wav', 'a2.wav']
```

[`check_input`][kudio.core.io.check_input] is how every folder tool reads its
input: files, folders at any depth, `.txt` lists (UTF-8, lines relative to the
working directory) and lists of these, and returns the `.wav` files and what it
could not use. In a folder it skips the files whose names start with a dot,
such as the `._take.wav` macOS leaves beside each file it copies to a USB drive;
a file named on its own or in a list is still taken.
[`load_waves`][kudio.core.io.load_waves] loads mono at the native
rate, `std_len=True` cut to the shortest; [`copy_waves`][kudio.core.io.copy_waves]
copies flat by name, so the second `a.wav` arrives as `a2.wav`.

## Converting a whole folder

```python
result = kudio.convert_folder("raw/", "16k/", sr=16000, lufs=-23.0)
print(result)
for path in result.outputs:
    y, sr = kudio.file_load(path)
    print(path.as_posix(), sr, f"{kudio.loudness(y, sr):.1f} LUFS")
```

```text
3/3 written, 0 failed
16k/spk1/a.wav 16000 -23.0 LUFS
16k/spk1/b.wav 16000 -23.0 LUFS
16k/spk2/a.wav 16000 -23.0 LUFS
```

[`convert_folder`][kudio.core.io.convert_folder] loads each file (at `sr=`,
mixed to mono unless `mono=False`), trims silence if `trim_db=` is set,
normalises to `peak=` or `lufs=` (not both), and writes `subtype=`, `PCM_16` by
default, mirroring the tree below `dst`. A list is mirrored below the deepest
folder its files share, or below `root=`. A taken name gets a free one, so empty
`dst` or pass `overwrite=True` to redo a run. A `dst` that is `src` is refused,
also when it leads there through a link, a junction or a symbolic one. With
`dst` inside the folder `src`, what is in `dst` is not taken as input, by
[`enhance_folder`][kudio.enhance.spectral.enhance_folder] as well. `enhance_folder`
takes files named one by one as named, so a list of files with their own folder
as `dst` and `overwrite=True` denoises them in place; `convert_folder` refuses
that call, since all its files lie in `dst`.

```python
result = kudio.convert_folder("incoming/", "clean/")
print(result, bool(result), [path.name for path, reason in result.failed])
```

```text
2/3 written, 1 failed False ['broken.wav']
```

A file that fails goes into `failed` as `(path, reason)` and the run goes on;
the result is falsy then, and `on_error="raise"` stops at the first failure.
The folder tools see `.wav` only. `kudio convert` exits 1 when a file failed.

## Picking a name that is free

```python
from pathlib import Path

for name in ["new.wav", "rec.wav", "take.v2.wav", "take.flac", "take.v2"]:
    print(name, "->", Path(kudio.check_file(Path("takes") / name)).name)
print(Path(kudio.check_file("takes/take.v2.wav", sep="_")).name)
```

```text
new.wav -> new.wav
rec.wav -> rec2.wav
take.v2.wav -> take.v22.wav
take.flac -> take2.wav
take.v2 -> take.v22.wav
take.v2_2.wav
```

[`check_file`][kudio.core.io.check_file] hands back a `.wav` name: an audio
suffix such as `.flac` is replaced, anything else after a dot is part of the
name, and the counter goes above the highest number in the folder. It creates
the parent folders, not the file, so ask right before `save_wave`.
[`check_path`][kudio.core.io.check_path] does the same for folders.

## Clips kept by a GUI

[`AudioDataManager`][kudio.core.manager.AudioDataManager] is the registry a GUI
keeps behind its clip list. `save_all(dst_path=...)` writes every clip, one of
two channels as two mono files `<name>_ch0.wav` and `<name>_ch1.wav`, and
returns `False` without writing when two clips would land on one file.

## Limits and errors

| Function | Refuses | Goes on |
|---|---|---|
| [`file_load`][kudio.core.io.file_load] | a file it cannot read, with the path and the reason (`AudioIOError`): a missing file, an empty path, a folder, a file named `.wav`, `.flac` and so on that is not one, a CAF cut short, a FLAC the decoder gives up on, an MP3 with too much behind its last frame ([which ones](#files-cut-short-or-joined)), m4a and the like without the `compressed` extra or ffmpeg; NaN or inf samples when asked for another rate, since a resampler would spread them, and a clip another rate would make too long, as [`resample`][kudio.core.io.resample] has it (`AudioIOError`); a rate of 0, NaN, `True` or 16000.5 (`ValueError`) | a WAV, RF64, AIFF, AU, FLAC or MP3 that ends before its header says is read as far as it goes, with a warning such as `take.wav: the header says 6.00 s and 3.00 s are there, 96022 bytes fewer`; a WAV, RF64, AIFF, AU or CAF whose header gives the length of the samples as 0, which a recorder that stopped before it could go back to its header leaves, is read to the end of the file, with a warning that says how much was read; the lengths streaming writers leave, 0x7FFFF000 and 0xFFFFFFFF among them, are not held against a file. NaN or inf at the file's own rate load, with a warning that counts them |
| [`audio_info`][kudio.core.io.audio_info] | a file it cannot read, an empty path, a folder (`AudioIOError`) | a file cut short is described as what is there, with the warning `file_load` gives, and `missing_seconds` is the rest |
| [`file_blocks`][kudio.core.blocks.file_blocks] | what `file_load` refuses, at the first block, or at the one where the decoder gives up (`AudioIOError`); a time that is not finite, `seconds` of 0 or less, a negative `margin` or `start`, an `end` that is not after `start` (`ValueError`) | the warnings are those of `file_load`; NaN or inf is given as it is, with a warning that says where the first is; a `start` past the end gives no block |
| [`save_wave`][kudio.core.io.save_wave] | NaN or inf samples, samples past 3.4e38 in a subtype it writes from float32, such as `PCM_16`, `PCM_24` or `FLOAT` (`PCM_32` and `DOUBLE`, written from float64, take them), a subtype the container does not hold, a rate its header cannot hold, more channels than the format takes (FLAC up to 8, with the most it takes in the message), OGG Vorbis with 256 channels or more or above 200000 Hz, a DWVW subtype in any container, RAW included, which libsndfile writes and cannot read, samples libsndfile would write wrong, an empty path, a path that is a folder or lies below a file (`notes/out.wav` where `notes` is a file), an ALAC file libsndfile wrote wrong, as it writes loud noise (`AudioIOError`); int64 samples, channels first, a rate that is not a positive whole number, a `d_sample` that would make the clip too long, as [`resample`][kudio.core.io.resample] has it (`ValueError`) | samples past full scale in an integer subtype are clipped, with a warning that counts them |
| [`resample`][kudio.core.io.resample] | when it changes the rate: NaN or inf, and samples past 3.4e38, which float32, the type it works in, cannot hold; a clip that would become more than 48 times as long and more than 268,435,456 samples, 1.07 GB, as a minute does whose header says 16 Hz for 16000; `res_type='polyphase'` where the larger rate over the greatest common divisor of the two is more than 1,000,000, as with 1000003 and 16000 Hz (`ValueError`) | |
| [`convert_folder`][kudio.core.io.convert_folder] | `peak=` with `lufs=`, `dst` the same folder as `src`, also through a link, a `dst` that is a file, lies below a file or is an empty path (`ValueError`); a source that is not there, has no `.wav` file in it, or is given as an empty path (`AudioIOError`) | a file that fails goes into `failed` with its reason, and the result is falsy; under `lufs=` that is a file shorter than 0.4 s. A quiet file with one loud transient is pushed past full scale, with a warning, and clipped when written |
| [`check_input`][kudio.core.io.check_input] | | what it cannot use comes back in the second list |
| [`load_waves`][kudio.core.io.load_waves], [`copy_waves`][kudio.core.io.copy_waves] | an input in which nothing is found: a path that is not there, `load_waves(): wave 'raw/' does not exist`, or no audio file in it (`AudioIOError`); `copy_waves` makes no folder then | a path of a list that is not there is skipped and logged |
| [`AudioDataManager`][kudio.core.manager.AudioDataManager] | | `save_all` returns `False` and writes nothing when two clips would land on one file |

Whenever `save_wave` refuses, the file already at the path stays as it was.
Which subtypes, rates and channel counts each format takes is in its
[docstring][kudio.core.io.save_wave].

## Further reading

- [Inspecting a recording](inspection.md): whether what you loaded is usable.
- [Editing and effects](editing.md): cutting, filtering and trimming it.
- [`kudio info`](../cli.md#info) and [`kudio convert`](../cli.md#convert): the
  same from a shell.
- [Audio files](../reference/audio-files.md) in the API reference: every
  parameter.
