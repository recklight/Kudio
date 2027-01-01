# Getting started

Installing kudio, one recording taken from a noisy file to a denoised one, and
what kudio raises, warns and logs when something is wrong.

## Installing

```bash
pip install kudio
```

The core install is numpy, scipy, soundfile, soxr, PyYAML and tqdm: files,
features, effects, loudness, denoising, dataset synthesis and every metric
except PESQ and DNSMOS. kudio needs Python 3.9 or newer; CI tests 3.9, 3.11
and 3.13 on Linux and Windows. `import kudio` imports no optional package, so
a missing extra shows up when you call the function that needs it.

### Extras

Quote the brackets, or zsh reads them as a file pattern:

```bash
pip install "kudio[audio,viz]"
```

| Extra | Installs | For |
|---|---|---|
| `audio` | sounddevice | [`record`][kudio.core.stream.record], [`StreamRecorder`][kudio.core.stream.StreamRecorder], [`play_audio`][kudio.core.stream.play_audio], [`list_devices`][kudio.util.check.list_devices]; on Linux it needs the system's PortAudio, `libportaudio2` on Debian and Ubuntu |
| `pesq` | pesq | PESQ (ITU-T P.862 and P.862.2), also inside [`composite`][kudio.core.quality.composite]; PyPI has it as source only, so it needs a C compiler, the MSVC Build Tools on Windows |
| `fast` | kudio-fast | compiled loops for the noise trackers, the decision-directed rules, `specsub` and `multiband`, [`StreamEnhancer`][kudio.enhance.streaming.StreamEnhancer], [`trad_enhance`][kudio.enhance.traditional.trad_enhance], the edit distance of [`wer`][kudio.core.wer.wer] and [`cer`][kudio.core.wer.cer], the pooling of [`min_cllr`][kudio.core.verification.min_cllr], the search of [`f0`][kudio.core.pitch.f0] and the neighbour counts of [`siib`][kudio.core.siib.siib] ([Denoising](guide/enhancement.md#compiled-loops)); installed for CPython on Windows x64 and on x86_64 and arm64 Linux; elsewhere, macOS included, the extra adds nothing, and kudio runs its own Python. There is no wheel for Alpine and other musl Linux, for a 32-bit Python on 64-bit Windows or Linux, nor for the free-threaded CPython 3.14, and there it needs Rust to build |
| `dnsmos` | onnxruntime | [`dnsmos`][kudio.core.dnsmos.dnsmos] and [`dnsmos_p808`][kudio.core.dnsmos.dnsmos_p808]; the weights are Microsoft's, so clone the DNS-Challenge repository and pass its DNSMOS folder as `model_dir=`, or set `KUDIO_DNSMOS_DIR` |
| `viz` | matplotlib | the plotting helpers in [`kudio.util.visual`][kudio.util.visual] |
| `data` | pandas, openpyxl | [`AudioEvaluate.get_df`][kudio.core.evaluator.AudioEvaluate.get_df], [`per_file`][kudio.core.evaluator.AudioEvaluate.per_file], [`data2xlsx`][kudio.util.conv.data2xlsx] |
| `compressed` | audioread | m4a, aac, webm and whatever else ffmpeg decodes ([Audio files](guide/audio-files.md#formats-soundfile-does-not-read)); ffmpeg has to be on the PATH |
| `eval` | nothing | an empty extra: STOI, ESTOI and SDR need nothing beyond the core |
| `all` | `audio`, `eval`, `dnsmos`, `viz`, `data`, `compressed` | every runtime extra except `pesq`, which needs a compiler, and `fast`, which needs one on some platforms |

`[dev]`, `[check]` and `[docs]` are for working on kudio itself.

## A first session

One noisy recording, checked, denoised, scored and saved. Run this block in
an empty folder first: it writes `clean.wav`, two voiced stretches with pauses
around them, and `noisy.wav`, the same under white noise at 2 dB SNR.

??? example "Making `clean.wav` and `noisy.wav`"

    ```python
    import numpy as np

    import kudio

    sr = 16000
    t = np.arange(int(4.5 * sr)) / sr


    def syllables(start, stop, f0):
        """Harmonics of f0 under a 4 Hz syllable envelope, between two times."""
        inside = (t >= start) & (t < stop)
        tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
        envelope = 0.5 - 0.5 * np.cos(2 * np.pi * 4 * (t - start))
        return np.where(inside, tone * envelope / 5, 0.0)


    clean = (syllables(0.5, 1.75, 120) + syllables(2.5, 4.0, 150)).astype(np.float32)
    noise = np.random.default_rng(0).standard_normal(len(t)).astype(np.float32)
    noisy = kudio.add_noise_snr(clean, noise, snr_db=2, seed=0)

    kudio.save_wave("clean.wav", clean, sr)
    kudio.save_wave("noisy.wav", noisy, sr)
    ```

### Load and check

```python
import kudio

y, sr = kudio.file_load("noisy.wav")
print(kudio.audio_info("noisy.wav"))
report = kudio.audio_report(y, sr)
print(report)
for problem in report.problems():
    print(problem)
```

```text
noisy.wav: 4.500s, 16000 Hz, 1ch, PCM_16, peak 0.5430
4.50s @ 16000 Hz · peak -5.3 dBFS · -18.4 LUFS · SNR~9 dB · bandwidth 8000 Hz
estimated SNR around 9 dB — noise close to the content gives that, and so does a steady sound such as hum or a running machine, whose loud and quiet frames hardly differ; the estimate cannot tell the two apart
```

[`file_load`][kudio.core.io.file_load] returns float32 at the file's own rate,
or at `sr=`, mixed to mono unless `mono=False` asks for `(frames, channels)`.
[`audio_report`][kudio.core.report.audio_report] needs no clean reference. Its
SNR compares loud 30 ms frames with quiet ones, so a file mixed at 2 dB reads
about 9: it spots a noisy file, it does not measure the mix.

### Denoise

```python
denoised = kudio.spectral_enhance(y, sr)
```

[`spectral_enhance`][kudio.enhance.spectral.spectral_enhance] defaults to a
log-MMSE gain over an MCRA noise estimate and returns as many samples as it
was given.

![Frame levels of noisy.wav and denoised.wav over 4.5 seconds, with the 95th and 10th percentiles of the noisy levels marked 8.8 dB apart](images/start-levels-light.webp#only-light)
![Frame levels of noisy.wav and denoised.wav over 4.5 seconds, with the 95th and 10th percentiles of the noisy levels marked 8.8 dB apart](images/start-levels-dark.webp#only-dark)

The noise floor drops from -23.6 to -42.8 dBFS, the syllable peaks by about
1 dB. [Denoising](guide/enhancement.md) has the other gain rules and noise
estimators.

### Score against the clean signal

```python
ref, _ = kudio.file_load("clean.wav")
before = kudio.score(ref, y, sr, ["snr", "si_sdr", "segsnr"])
after = kudio.score(ref, denoised, sr, ["snr", "si_sdr", "segsnr"])
for name in before:
    print(f"{name:7s} {before[name]:6.2f} -> {after[name]:6.2f} dB")
```

```text
snr       2.00 ->  11.37 dB
si_sdr    1.99 ->  11.04 dB
segsnr   -3.56 ->   1.01 dB
```

Each call also warns that 105 of the reference's 280 frames are digital
silence, which segmental SNR scores at its -10 dB floor.
[`score`][kudio.core.evaluator.score] with no list runs `snr`, `si_sdr`,
`segsnr`, `sdi`, `stoi`, `estoi` and `sdr`, and `pesq` where `[pesq]` is
installed and the rate is 8 or 16 kHz. It compares sample *i* with sample *i*,
so [`align`][kudio.core.align.align] a pair that may be shifted:
[Measuring quality](guide/metrics.md).

### Save

```python
kudio.save_wave("denoised.wav", denoised, sr)
print(kudio.audio_info("denoised.wav"))
```

```text
denoised.wav: 4.500s, 16000 Hz, 1ch, PCM_16, peak 0.3796
```

[`save_wave`][kudio.core.io.save_wave] writes 16-bit PCM unless `subtype=` says
otherwise (`.ogg` and `.mp3` hold none, so they get Vorbis and MP3), clips past ±1.0 in the integer formats and refuses NaN or inf. From
a shell the session is `kudio report noisy.wav` and `kudio enhance noisy.wav
denoised.wav` ([Command line](cli.md)).

## Errors

kudio's own exceptions derive from [`KudioError`][kudio.exceptions.KudioError]:

| Class | Raised when |
|---|---|
| [`AudioIOError`][kudio.exceptions.AudioIOError] | a file cannot be read or written; [`UnsupportedFormatError`][kudio.exceptions.UnsupportedFormatError] is a subclass kudio does not raise itself |
| [`FeatureError`][kudio.exceptions.FeatureError] | a transform or measurement refuses its input: wrong shape, too short, an unknown method or parameter; also a `ValueError` |
| [`DeviceError`][kudio.exceptions.DeviceError] | no input device records, or sounddevice finds no PortAudio library |
| [`SynthesisError`][kudio.exceptions.SynthesisError] | [`Synthesizer`][kudio.core.synth.Synthesizer] will not empty a folder that holds its inputs, the working directory, your home directory or a filesystem root, or meets a silent file it cannot set an SNR with |
| [`DependencyError`][kudio.exceptions.DependencyError] | an optional package is missing; also an `ImportError`, and its message says how to install it |

Outside `KudioError`:

- Argument checks raise `ValueError` or `TypeError`: an unknown metric, a
  stereo pair for a metric, a rate of 0.
- A missing input is said by what reads it. A function that reads audio, such
  as [`file_load`][kudio.core.io.file_load], [`audio_info`][kudio.core.io.audio_info]
  or [`convert_folder`][kudio.core.io.convert_folder], raises `AudioIOError`;
  [`load_wave`][kudio.core.io.load_wave] and
  [`score_dataset`][kudio.core.dataset_score.score_dataset] a `ValueError`; the
  readers of text files, [`load_labels`][kudio.core.dataset.load_labels],
  [`load_manifest`][kudio.core.dataset.load_manifest],
  [`load_rttm`][kudio.core.diarization.load_rttm] and `Standardizer.load`, and
  [`Synthesizer`][kudio.core.synth.Synthesizer] a `FileNotFoundError`; and
  [`LoadAudio`][kudio.core.io.LoadAudio] a `NotADirectoryError`.
- A path is a `str` or any `os.PathLike`, a `pathlib.Path` or an `os.scandir`
  entry, and a list or tuple of paths may hold any of them. An integer where a
  path goes is a `TypeError` naming the function and what it takes:
  `load_manifest(): path is a path, a str or os.PathLike, got int 3`.
  `open()` reads an integer as a file descriptor, and would read another file
  you have open. Another argument of the wrong kind altogether, `None` for a
  path, can fail inside Python before kudio looks at it: `load_manifest(None)`
  raises Python's own `TypeError: expected str, bytes or os.PathLike object, not
  NoneType`, with no function name in front.
- Every metric refuses NaN, inf and int64 samples with a `ValueError` that
  starts with its name, and scores nan with one `UserWarning` where there is
  nothing to score, such as an empty pair or a silent reference.
- Samples far past ±1 are refused where the work done on them cannot hold
  them: past 3.4e38 where a function works in float32 or gives float32 back,
  and so large that a square or a sum of squares is past what its type, float32
  or float64, holds where a function squares them. The message says how high
  they go and what cannot hold them: `f0(): the samples go as high as 1e+39,
  and float32, which it works in, holds 3.4e+38 at most; audio runs from -1 to
  1`. It is a `FeatureError`, from `resample` a `ValueError` and from
  `save_wave` an `AudioIOError`. A float32 clip that a gain would take past
  3.4e38 is refused the same way. A metric scores a pair whose squares float64
  cannot hold as it scores the pair at full scale, or gives nan with a warning
  that it is too loud to square.
- Memory that runs out is Python's own `MemoryError` everywhere: kudio does not
  say it as a file that cannot be read, nor count it as one item's failure in
  `convert_folder`, `enhance_folder`, `score_dataset` or `compare_enhancers`.
- A buffer that waits past its `timeout=` raises `TimeoutError`.
- [`play_audio`][kudio.core.stream.play_audio] returns a message instead of
  raising when it cannot play something, and `None` when it played; a number
  where the sound goes is still a `TypeError`.

Two rules say what a message holds. One that checks an argument or a value
starts with the name of the function you called, even when the check sits in
a function it calls: `save_wave(): sr must be a positive whole rate, got 0`.
One about a file that cannot be found, read or written names the file and the
reason: `Could not load audio file: take.wav (no such file)`. It is an
`AudioIOError`, a `FileNotFoundError` or another of that kind. The text files
are said the same way, label tracks, manifests, RTTM, `Standardizer` files,
configs and score rows: `Could not write label file: x.json (it is a folder, not
a file)`, an `IsADirectoryError`, or a `PermissionError` where it may not be
written. A `DeviceError` names the device and why it failed.

## Warnings and logging

A `UserWarning` means something is wrong with the audio or the result: NaN in
a file, a clip pushed past full scale, two signals cut to a common length. It
shows with logging off. The log holds bookkeeping, on loggers below `kudio`,
and prints nothing until your program configures `logging`; after
`logging.basicConfig(level=logging.WARNING)`, asking
[`check_file`][kudio.core.io.check_file] for a name that is taken with
`rename=False` logs
`WARNING:kudio.core.io:Existing file will be overwritten: noisy.wav`. By
default it hands back a free name instead, and says so at `INFO`.

The `kudio` command logs at `INFO`, `DEBUG` with `-v`. `TQDM_DISABLE=1` turns
off the progress bars of the batch helpers (tqdm 4.66 or newer).

Silent on purpose: [`pesq`][kudio.core.evaluator.pesq] gives wideband MOS-LQO
at 16 kHz unless `mode=` and `scale=` say otherwise; everything random takes
`seed=`, `None` by default, a fresh draw on each run.

## Threads

Called from several threads at once, the functions keep their results and
their warnings apart: a call's warnings go to the thread that made it, and the
notes of [`score_dataset`][kudio.core.dataset_score.score_dataset] hold its own
call's warnings from kudio, none from another thread or another package. What
is not for two threads at once:

- One object that keeps state: a `Synthesizer`, `AudioDataManager`,
  `Standardizer`, `StreamEnhancer`, `AudioEvaluate`, `NoiseTracker` or
  `DecisionDirected`. Give each thread its own. `AudioBuffer` locks itself, and
  `StreamRecorder`'s level readings are safe from any thread
  ([Live audio](guide/live-audio.md)).
- `kudio.cli.main()`, which sets the warnings, the `kudio` logger's handler and
  level and how standard output encodes, for the whole process. It is the entry
  point of a process; call it from a thread of another program and it changes
  those for everyone.
- `kudio.util.visual`, which draws with matplotlib's pyplot, and pyplot is not
  made for threads.

While `score_dataset` and `enhance_folder` start the processes of a `jobs` above 1,
the BLAS thread variables (`OMP_NUM_THREADS` and the like) are set for them, and a
process another thread of yours starts just then gets those values too: it changes
how fast that one runs, not what it works out.

A thread started inside a kudio call, from a callback you pass it, begins with
none of that call's context, so its warnings do not reach the call's notes;
the threads kudio starts itself take that context along. And Python shows a
warning from one line of code once per process by default, whichever thread
raised it.

### KUDIO_THREADS

[`srmr`][kudio.core.srmr.srmr] and [`ncm`][kudio.core.intelligibility.ncm] work
on several of their bands at once, each on a thread, and score the same to the
bit on any number of them. So does [`siib`][kudio.core.siib.siib] with its
channels, where kudio-fast 0.3 or later is installed. The environment variable
`KUDIO_THREADS` is the most threads one such call takes, a whole number from 1.
Anything else is a `ValueError` from `srmr`, `ncm` and `siib` themselves, `siib`
with kudio-fast or without, and, where one of them is asked for, from `score` and
`score_dataset` before they work anything out. Not set, a call takes
four, or as many as there are CPUs for the process where those are fewer, and
fewer again for a long clip, so that the threads past the first take about 1 GB
between them at the most: at 16 kHz, four up to 144 s, three up to 217 s, two up
to 434 s and one from there on. A number you set is taken whatever the length, and
the docstring of `srmr` says what a long clip then needs. The threads of `siib`
hold next to nothing of their own, and it takes its four at any length.

It does not reach the threads of numpy's BLAS library, which go by
`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` or whatever that library reads, nor the
`jobs` of `score_dataset` and `enhance_folder`, which are processes. In a process
`multiprocessing` started, one of your own pool, of a `ProcessPoolExecutor` or of
kudio's workers, a call keeps to one thread, since the others there share the CPUs
with it; with `KUDIO_THREADS` set, each takes that many. Threads of your own make no
difference to a call, which takes its four in each of them: where several score at
once, set `KUDIO_THREADS=1`.

Processes started any other way, from several terminals, with `subprocess` or by a
job scheduler that ties none of them to CPUs of its own, take four threads each as
well. `KUDIO_THREADS=1` gives each the one thread it would have in a pool. On an
Intel Core i5-13600K, a CPU of 20 threads, four processes working out `srmr` and
`ncm` at the same time finished 23 % sooner on four threads each than on one with
clips of 10 s, and 7 % later with clips of 60 s. Eight processes finished 12 %
later with clips of 10 s. Set `KUDIO_THREADS=1` where the clips are long, or where
four threads for each process come to more than the CPU has.

The [User guide](guide/index.md) picks a page by the job, and the
[API reference](reference/index.md) has every parameter.
