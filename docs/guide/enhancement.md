# Denoising

`kudio.enhance` is single-channel statistical denoising: no model, nothing to
download. It estimates the noise, works out how much speech each time-frequency
bin holds, and turns each bin down accordingly. Seven gain rules run over any of
four noise estimators, and four of the rules also run on a live stream.

??? example "The clip the examples run on"

    Five seconds at 16 kHz: two harmonic "voices" with pauses before, between
    and after them, under white noise at 5 dB SNR over the whole clip.

    ```python
    import numpy as np

    import kudio

    sr = 16000
    t = np.arange(sr * 5) / sr
    rng = np.random.default_rng(0)

    def voice(start, stop, f0):
        """Thirteen harmonics of f0, rising and falling 3.5 times a second."""
        span = (t >= start) & (t < stop)
        tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 14))
        swell = 0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t)
        return np.where(span, tone * swell / 7, 0.0)

    clean = (voice(0.5, 2.0, 140) + voice(2.8, 4.5, 170)).astype(np.float32)
    noisy = kudio.add_noise_snr(clean, rng.standard_normal(len(clean)),
                                snr_db=5, seed=0)
    ```

## When to use it

| You have | Use |
|---|---|
| one noisy clip | [`spectral_enhance`][kudio.enhance.spectral.spectral_enhance] |
| a clip, and the question of which method suits it | [`compare_enhancers`][kudio.enhance.spectral.compare_enhancers] |
| audio that is still arriving | [`StreamEnhancer`][kudio.enhance.streaming.StreamEnhancer] |
| a folder of recordings | [`enhance_folder`][kudio.enhance.spectral.enhance_folder] |

Reverberation and lost packets are not noise, and nothing here undoes them
([Rooms and channels](degradation.md));
[Pick a page by the job](index.md#pick-a-page-by-the-job) lists every page.

## One call

```python
enhanced = kudio.spectral_enhance(noisy, sr)   # log-MMSE, MCRA noise estimate
print(f"SI-SDR {kudio.si_sdr(clean, noisy):.2f} dB -> {kudio.si_sdr(clean, enhanced):.2f} dB")
```

```text
SI-SDR 4.98 dB -> 12.21 dB
```

![Spectrograms of the noisy clip and the log-MMSE output from 0 to 4 kHz. After the first two seconds the noise in the output is about 19 dB lower and the harmonics are intact; before that, horizontal streaks of residual noise remain.](../images/enhancement-before-after-light.webp#only-light)
![Spectrograms of the noisy clip and the log-MMSE output from 0 to 4 kHz. After the first two seconds the noise in the output is about 19 dB lower and the harmonics are intact; before that, horizontal streaks of residual noise remain.](../images/enhancement-before-after-dark.webp#only-dark)

The output is float32 and as long as the input, in step with it sample for
sample. The method's own parameters are keywords, and `hop_length=` is a quarter
of `n_fft` by default; what it refuses is under
[Limits and errors](#limits-and-errors).

## Gain rules and noise estimators

Every rule turns a noise estimate $\lambda_d(k,l)$ into a gain between a floor
and 1 on the complex spectrum, leaving the noisy phase. `wiener`, `mmse_stsa`,
`logmmse` and `omlsa` go through the decision-directed a priori SNR $\xi$ of
Ephraim and Malah[^em84], with $\alpha = 0.98$, $\gamma$ clamped at 40 dB and
$\xi$ floored at −25 dB.

| Method | What it does | Its own parameters |
|---|---|---|
| `specsub` | power spectral subtraction[^boll] with a fixed over-subtraction[^berouti] and a floor | `over_subtraction` 2.0, `spectral_floor` 0.002 |
| `multiband` | subtraction with a factor per band, from that band's SNR[^kamath] | `bands` 6, `spectral_floor` 0.002 |
| `wiener` | gain $\xi/(1+\xi)$ | `alpha` 0.98 |
| `mmse_stsa` | MMSE estimate of the amplitude[^em84] | `alpha` 0.98 |
| `logmmse` | MMSE in the log-amplitude domain[^em85]; the default | `alpha` 0.98 |
| `omlsa` | log-MMSE weighted by a speech-presence probability[^omlsa] | `alpha` 0.98, `q` 0.30 |
| `spectral_gate` | a smoothed threshold mask above the noise estimate's spread | `n_std_thresh` 1.5, `prop_decrease` 1.0, `freq_smooth_hz` 500, `time_smooth_ms` 50 |

All but `spectral_gate` take `gain_floor_db`, −25 dB: how far a bin may be
turned down. [`METHODS`][kudio.enhance.spectral.METHODS] holds every parameter's
default, range, step, unit and a sentence of help, for a GUI to build controls
from.

| Estimator (`noise=`) | Assumes | `noise_kwargs` | Streams |
|---|---|---|---|
| `mcra` (default) | a running average of each bin, held where the bin stands 5 times above its running minimum[^mcra] | `window=100`, `delta=5` | yes |
| `quantile` | a low quantile of each bin over the file, scaled up to the mean of steady noise | `quantile=0.15` | no |
| `initial` | the opening frames are noise alone | `n_frames=6` | yes |
| `minimum` | a sliding minimum of the smoothed spectrum, times a bias | `window=60`, `bias=1.5`, `smoothing=0.85` | yes |

```python
for noise in kudio.NOISE_ESTIMATORS:
    out = kudio.spectral_enhance(noisy, sr, "logmmse", noise=noise)
    print(f"{noise:9} {kudio.si_sdr(clean, out):.2f} dB")
```

```text
mcra      12.21 dB
quantile  14.16 dB
initial   14.86 dB
minimum   6.86 dB
```

`initial` wins here because the clip opens on half a second of noise, its
assumption exactly; [`NOISE_ESTIMATORS`][kudio.enhance.spectral.NOISE_ESTIMATORS]
has a sentence on each. `mcra` starts low and needs about 1.6 s to settle, the
streaks in the figure. [`estimate_noise_psd`][kudio.enhance.spectral.estimate_noise_psd],
[`make_noise_tracker`][kudio.enhance.spectral.make_noise_tracker],
[`DecisionDirected`][kudio.enhance.spectral.DecisionDirected] and
[`make_gain_rule`][kudio.enhance.spectral.make_gain_rule] are the pieces, for a
loop of your own.

## Choosing a method

```python
results = kudio.compare_enhancers(noisy, sr, reference=clean,
                                  noises=list(kudio.NOISE_ESTIMATORS), metrics=False)
ranked = sorted((r for r in results if not r.error), key=lambda r: r.si_sdr_db, reverse=True)
print(len(ranked))
for r in ranked[:3]:
    print(f"{r.label:20} SI-SDR {r.si_sdr_db:+.2f} dB  dSNR {r.delta_snr_db:+.2f} dB")
```

```text
28
wiener + initial     SI-SDR +15.37 dB  dSNR +10.48 dB
omlsa + initial      SI-SDR +15.26 dB  dSNR +10.36 dB
logmmse + initial    SI-SDR +14.86 dB  dSNR +10.00 dB
```

[`compare_enhancers`][kudio.enhance.spectral.compare_enhancers] runs every
(method, estimator) pair asked for and returns an
[`EnhanceResult`][kudio.enhance.spectral.EnhanceResult] each: time, noise floor
and loudness, and with `reference=` SNR, SI-SDR and `delta_snr_db`, the SNR
gained over the input. `metrics=True`, the default, adds STOI and, with
`kudio[pesq]`, PESQ. A run that fails comes back with `error` set. Other
keywords go to the runs that take them. Without a reference you get the floor and loudness only, and the
lowest floor is not the best result.

A function of `(y, sr)`, bare or as `(name, function)`, sits in the same table
with the estimator column `own`
([`CustomEnhancer`][kudio.enhance.spectral.CustomEnhancer]), so a model trained
with [KudioEnhance](https://github.com/recklight/KudioEnhance) is ranked
against these.

## Where it does not help

`delta_snr_db` of every gain rule over MCRA, with the same white noise mixed
into the voices of the clip above at four input SNRs; best and worst are of the
six rules other than `spectral_gate`:

| Input SNR | Best rule | Worst of the other six | `spectral_gate` |
|---|---|---|---|
| -5 dB | +10.5 | +7.1 | +7.1 |
| 5 dB | +7.5 | +6.1 | +1.2 |
| 15 dB | +3.2 | +0.5 | -8.2 |
| 20 dB | -0.3 | -4.0 | -13.4 |

On this clip, over MCRA, the gain shrinks as the input gets cleaner, and at
20 dB every rule leaves the clip worse than it found it. That holds for MCRA on
a clip with few pauses, not for denoising at 20 dB: with a second of noise
alone in front and `noise="initial"`, which takes the noise from that second,
the six rules gain +6.0 to +9.8 dB at 20 dB, where over `mcra` they still lose
2.7 to 7.1. MCRA needs the pauses: with the two voices back to back and none
between them, `logmmse` over `mcra` gains +0.9 dB at 5 dB, against +7.4 with
them. [`tools/validation/enhancement_gains.py`](https://github.com/recklight/Kudio/blob/master/tools/validation/enhancement_gains.py)
makes the table and these figures.

## Audio that is still arriving

```python
enhancer = kudio.StreamEnhancer(sr, "logmmse")
pieces = [enhancer.process(noisy[i:i + 1024])       # one 64 ms block at a time
          for i in range(0, len(noisy), 1024)]
pieces.append(enhancer.flush())
streamed = np.concatenate(pieces)
print(f"latency {enhancer.latency_seconds * 1000:.0f} ms, {len(noisy)} in, {len(streamed)} out,",
      f"SI-SDR {kudio.si_sdr(clean, streamed):.2f} dB")
```

```text
latency 32 ms, 80000 in, 80000 out, SI-SDR 13.45 dB
```

[`StreamEnhancer`][kudio.enhance.streaming.StreamEnhancer] runs the same update
a block of any size at a time. The latency is one frame, `n_fft / sr`, a wait
rather than a shift, so sample *i* of the output lines up with sample *i* of the
input; [`flush`][kudio.enhance.streaming.StreamEnhancer.flush] processes the
last partial frame, and [`reset`][kudio.enhance.streaming.StreamEnhancer.reset]
clears everything for the next take. The first `n_fft - hop_length` samples,
384 at the defaults, come back faded in: only some of the frames over them
have arrived, and dividing by that share of the window would scale them up
instead. The four rules in
[`STREAMABLE_METHODS`][kudio.enhance.streaming.STREAMABLE_METHODS] stream over
`mcra`, `initial` or `minimum`. Feed it [`StreamRecorder.drain()`][kudio.core.stream.StreamRecorder.drain],
never `tail()`, and keep it mono ([Recording and live views](live-audio.md)).

## A whole folder

```python
hiss = np.random.default_rng(1).standard_normal(len(clean))
for name, snr_db in [("day1/take1.wav", 0), ("day1/take2.wav", 5), ("day2/take1.wav", 10)]:
    kudio.save_wave(f"noisy/{name}", kudio.add_noise_snr(clean, hiss, snr_db=snr_db, seed=0), sr)
result = kudio.enhance_folder("noisy", "enhanced", "logmmse", report=True)
print(result)
for path, before, after in result.floors:
    print(f"{path.as_posix()}: floor {before:.1f} -> {after:.1f} dBFS")
```

```text
3/3 written, 0 failed
enhanced/day1/take1.wav: floor -24.4 -> -43.5 dBFS
enhanced/day1/take2.wav: floor -29.4 -> -48.4 dBFS
enhanced/day2/take1.wav: floor -34.4 -> -53.3 dBFS
```

[`enhance_folder`][kudio.enhance.spectral.enhance_folder] mirrors the subfolders
as [`convert_folder`][kudio.core.io.convert_folder] does and returns an
[`EnhanceFolderResult`][kudio.enhance.spectral.EnhanceFolderResult], false when
anything failed, with the floors `report=True` measures. The method and its
parameters are checked once, before the first file. Files are loaded mono and
written as 16-bit PCM; a taken output name gets a free one unless
`overwrite=True`.

`jobs=4` denoises four files at once, each in a process of its own. The files
hold the same samples, and their names, the failures, the warnings and the order
of all of it are the same too, but for a module the method imports only as it runs.
Each process that imports it gives the warnings of its import, so a call can give
them though an earlier one did, and under `always` once from each process; and
where a file is done again in the calling process, a warning such a module gave in
the others can come twice under `default`. The processes need about 0.8 s before
the first file is done, so it is for long files or many: with log-MMSE at 16 kHz and
the BLAS threads as numpy sets them, four processes took 4.95 s instead of 14.66 over
200 files of 10 s, 2.96 times as fast, and 2.35 s instead of 5.45 over 200 files of
3 s, 2.32 times. A few files take longer than without it. A script that passes `jobs` needs the
`if __name__ == '__main__':` guard, and a callable as the method has to pickle,
which a function at the top of a module does and a lambda does not. The processes
import it by name, so one defined in a notebook or at a prompt has to move to a `.py`
file first, and a program read from standard input, `python -`, cannot use `jobs`.

## Two fixed recipes

[`trad_enhance`][kudio.enhance.traditional.trad_enhance] is one recipe from
Loizou's *Speech Enhancement: Theory and Practice*: 512-sample Hamming frames at
50 % overlap, an MCRA noise estimate, power spectral subtraction with an
SNR-dependent factor, then a Wiener-style gain, with nothing to tune; it scores
14.09 dB SI-SDR on this clip.
[`wavelet_low_pass_filter`][kudio.enhance.traditional.wavelet_low_pass_filter]
soft-thresholds the detail coefficients of a `db2` decomposition at `thres`
times the peak, which acts as a heavy low-pass at the default 0.8.

`kudio enhance in.wav out.wav --method omlsa --noise mcra --set q=0.4` and
`kudio compare in.wav --reference clean.wav --noises all` do the same from a
shell ([Command line](../cli.md)).

## Compiled loops

`pip install "kudio[fast]"` adds
[kudio-fast](https://pypi.org/project/kudio-fast/), the loops that go frame by
frame compiled: the `mcra`, `minimum` and `initial` trackers, the four
decision-directed rules, `specsub` and `multiband`, the frames of
[`StreamEnhancer`][kudio.enhance.streaming.StreamEnhancer] and those of
[`trad_enhance`][kudio.enhance.traditional.trad_enhance]. Nothing about the
calls changes, and every check and refusal is still kudio's. On ten seconds at
16 kHz, on an Intel Core i5-13600K under Windows 11 with Python 3.13.9, numpy
2.5.5 and scipy 1.18.1, `spectral_enhance` with log-MMSE takes 25 ms instead of
54, `StreamEnhancer` in 10 ms blocks 26 ms instead of 80, and `trad_enhance`
7.4 ms instead of 47. The offline paths give kudio's results to the bit except
`mmse_stsa`, and where numpy or scipy compute exp, log10 or power otherwise than
the C library (numpy on processors with AVX-512, the Windows wheels of scipy
1.13 and 1.10) except `logmmse`, `omlsa` and `multiband` too; those, the stream
and `trad_enhance` come within one float32 ulp of every sample, apart from
rounding noise under 1e-15 of the clip's peak
([kudio and kudio-fast](../validation.md#kudio-and-kudio-fast)). Installed, it
is used without being asked for; where a result has to match one made without
it to the bit, `use_fast('off')`, below, gives kudio's own Python back.

kudio-fast also has the edit distance behind
[`wer`][kudio.core.wer.wer], [`cer`][kudio.core.wer.cer],
[`word_errors`][kudio.core.wer.word_errors] and
[`char_errors`][kudio.core.wer.char_errors]. The counts are whole numbers and
come out the same. kudio-fast also pools the trials of
[`min_cllr`][kudio.core.verification.min_cllr] into blocks, whole numbers again
and the same ones, and runs the search of [`f0`][kudio.core.pitch.f0] for the
likeliest course through the frames, with the pitch, the voicing and the
probability the same to the bit. From 0.3 on it counts the neighbours behind
[`siib`][kudio.core.siib.siib] too, the channels shared out among as many
threads as [`KUDIO_THREADS`](../getting-started.md#kudio_threads) gives, and the
score is the same to the bit: a channel in which cKDTree could have kept either
of two neighbours as far as each other is counted in Python, as without it.

It has wheels for CPython on Windows x64 and on glibc Linux (manylinux), x86_64
and arm64, and `[fast]` asks for it only there. On any other platform, macOS
included, `pip install "kudio[fast]"` installs kudio alone, without an error, and
the loops run in Python, no faster than without the extra. `[fast]` cannot tell
some machines from one with a wheel, and has pip build kudio-fast from source
there, which needs Rust: musl Linux, Alpine for one, on those two processors; a
32-bit Python on 64-bit Windows or Linux; and the free-threaded build of CPython
3.14. `pip install kudio-fast` builds it too on a platform `[fast]` leaves out, a
Mac for instance, though kudio-fast 0.3 has not been tested on macOS.

A `StreamEnhancer` copies with `copy.deepcopy` and pickles as it does without
kudio-fast (one running `omlsa` copies but, as in 5.0.1, does not pickle either
way), part way through a stream too, and on the same machine the copy goes on
to the bit as the original would: numpy and kudio-fast pick some of their
code by the processor, and on another machine the rounding can differ. From 5.2,
a `StreamEnhancer` pickled by an earlier release of the same major version loads
and goes on; the other way round is not promised. One pickled by 5.0.0 or 5.0.1
goes on in Python, kudio-fast installed or not, until its own `reset()`, and
gives what a new stream running in Python would give fed the same audio from the
start. Loaded on the same machine with the numpy and scipy it was pickled with,
that is to the bit. With others, the window and sums it brings can differ from a
new stream's in the last bits (scipy 1.10 and 1.18 give a Kaiser window a few
ulps apart); the output was still the same to the bit in every case compared,
but that is not promised. One pickled while kudio-fast ran its frames needs
kudio-fast installed where it is loaded, and kudio 5.2 or later: kudio 5.0.1
loads it, and a `process()` too short to fill a frame still returns an empty
array, but its next whole frame or `flush()` stops with a TypeError.

[`use_fast`][kudio._fast.use_fast] chooses for the whole process, and
`KUDIO_FAST` in the environment does the same where nothing was given in code:

| Mode | What it does |
|---|---|
| `auto` | the default: kudio-fast where it is installed and works, Python elsewhere |
| `off` | kudio's own Python, to the bit as if kudio-fast were not installed |
| `require` | kudio-fast or an error: a `DependencyError` where it cannot be used, and a `FeatureError` from a call it would not run as kudio does |

What is given in code beats the environment, and `use_fast(None)` hands the
choice back to it. `KUDIO_FAST` takes `auto`, `off`, `0` for off, and `require`,
in any case, and set to nothing or only white space it is as if not set;
anything else is a `ValueError` from the first call that reads it, `1` too,
which could mean either auto or require. The worker processes kudio starts,
those of `Synthesizer`, `load_waves`, `map_waves`, `score_dataset` and
`enhance_folder`, are given the setting made in code as well.

`spectral_enhance`, `estimate_noise_psd`, `trad_enhance`, `wer`, `cer`,
`word_errors`, `char_errors`, `min_cllr`, `f0` and `siib` look at the mode on
every call;
a `StreamEnhancer` when it is made and on `reset()`, and keeps the loops it took
until then. A copy, or a stream read back from a pickle, is not made: it keeps
the loops of the one it came from until its own `reset()`, whatever the mode.
Under `off`, then, a stream pickled while kudio-fast ran its frames goes on with
kudio-fast, and under `require` one that ran in Python goes on in Python.
[`StreamEnhancer.backend`][kudio.enhance.streaming.StreamEnhancer.backend] says
which, for code that has to be sure.

`require` covers the loops kudio-fast has and no others: the `mcra`, `minimum`
and `initial` trackers, the four decision-directed rules, `specsub`,
`multiband`, the frames of `StreamEnhancer`, those of `trad_enhance`, the edit
distance, the pooling of `min_cllr`, the search of `f0` and the neighbour counts
of `siib`. The quantile noise estimate, the gains of `spectral_gate` and
everything that is not the enhancement, the error rates, `min_cllr`, `f0` or
`siib` run in Python under every mode.
So does `update()` called directly on a tracker from `make_noise_tracker` or on
a `DecisionDirected`: kudio-fast takes over the loop over the frames, not these
classes. In the loops it has, a setting given as a numpy scalar, such as
`q=np.float32(0.4)` for `omlsa`, keeps the loop in Python under `auto`: numpy
then works some steps in another precision, which the compiled loops do not
follow. Under `require` it is a `FeatureError` that says so. The counts kudio
turns into ints itself, `n_frames`, the `minimum` tracker's `window` and
`bands`, go over all the same.

A pair of transcripts with a single token left to align on one side, a word or
for `cer` a character, once the start and the end they share are set aside, is
counted in Python under every mode: Python is just as fast there.

A channel of `siib` in which kudio-fast finds a point whose k-th and (k+1)-th
nearest others are as far from it as each other is counted in Python under every
mode too, and under `require` without an error: the counts there depend on which
of the two cKDTree keeps, and kudio-fast cannot tell which.

[`fast_info()`][kudio._fast.fast_info] gives the mode in force, whether
kudio-fast can be used, its version and, where it cannot be, why:
`'not installed'`, `'no compiled module'`, `'does not import'` or
`'other interface'`. `kudio --version` prints the same on its second line,
`kudio-fast 0.3.0 (auto)` or `kudio-fast not used: not installed (auto)`. A
kudio-fast that is installed and does not import, or is of an interface this
kudio does not know, gets one warning in the log, and its loops run in
Python. A build of kudio-fast without its compiled loops, which comes as a
pure-Python wheel, is left out without one. `[fast]` installs kudio-fast 0.3.x,
the series whose interface this kudio knows: kudio-fast changes it only with a
new minor version.

## Limits and errors

| Function | Refuses | Goes on |
|---|---|---|
| [`spectral_enhance`][kudio.enhance.spectral.spectral_enhance] | two channels, NaN or inf, samples past 3.4e38, which float32, the type it works in, cannot hold, a clip shorter than one frame (`n_fft`, 512); a method, estimator or parameter it does not know, with the ones it does; a parameter outside its range; a hop with too little window overlap ([`FeatureError`][kudio.exceptions.FeatureError]) | |
| [`compare_enhancers`][kudio.enhance.spectral.compare_enhancers] | samples past 3.4e38, which float32 cannot hold; a keyword no run takes, and `noise=` with `noises=`, before anything runs (`FeatureError`); a reference so much longer or shorter than the clip that over half of the longer one would go unmeasured (`ValueError`) | |
| [`StreamEnhancer`][kudio.enhance.streaming.StreamEnhancer] | a rule not in [`STREAMABLE_METHODS`][kudio.enhance.streaming.STREAMABLE_METHODS], with the offline call; `noise="quantile"`, which needs the whole file; a block of two channels, NaN or inf, or samples past 3.4e38, which float32, the type it gives back, cannot hold (`FeatureError`) | |
| [`enhance_folder`][kudio.enhance.spectral.enhance_folder] | `dst` the same folder as `src`, also through a link, a `dst` that is a file, lies below a file or is an empty path (`ValueError`); a method it does not know, a `jobs` that is no whole number from 1, or above 1 a callable that does not pickle or that the processes cannot import, before the first file is written (`FeatureError`); a source that is not there, has no `.wav` file in it, or is given as an empty path (`AudioIOError`); a process of `jobs` that dies (`KudioError`) | a file that fails is counted and the run goes on |
| [`trad_enhance`][kudio.enhance.traditional.trad_enhance], [`wavelet_low_pass_filter`][kudio.enhance.traditional.wavelet_low_pass_filter] | NaN or inf; for `trad_enhance`, two channels, a clip shorter than one 512-sample frame and samples past 3.4e38, which float32, the type it gives back, cannot hold (`FeatureError`) | |

## Further reading

- [Measuring quality](metrics.md): the output scored against the clean signal.
- [Building a noisy dataset](synthesis.md): noisy and clean pairs to compare
  methods on.
- [Recording and live views](live-audio.md): the blocks `StreamEnhancer` is fed.
- [Enhancement](../reference/enhancement.md) in the API reference: every
  parameter, and the ranges in [`METHODS`][kudio.enhance.spectral.METHODS].

[^boll]: S. F. Boll, "Suppression of acoustic noise in speech using spectral subtraction", IEEE Trans. Acoust., Speech, Signal Process. 27(2), pp. 113-120, 1979, doi:10.1109/TASSP.1979.1163209.
[^berouti]: M. Berouti, R. Schwartz and J. Makhoul, "Enhancement of speech corrupted by acoustic noise", Proc. ICASSP 1979, vol. 4, pp. 208-211, doi:10.1109/ICASSP.1979.1170788.
[^kamath]: S. Kamath and P. Loizou, "A multi-band spectral subtraction method for enhancing speech corrupted by colored noise", Proc. ICASSP 2002, p. IV-4164, doi:10.1109/ICASSP.2002.5745591. The proceedings print the abstract only.
[^em84]: Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error short-time spectral amplitude estimator", IEEE Trans. Acoust., Speech, Signal Process. 32(6), pp. 1109-1121, 1984, doi:10.1109/TASSP.1984.1164453.
[^em85]: Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error log-spectral amplitude estimator", IEEE Trans. Acoust., Speech, Signal Process. 33(2), pp. 443-445, 1985, doi:10.1109/TASSP.1985.1164550.
[^omlsa]: I. Cohen and B. Berdugo, "Speech enhancement for non-stationary noise environments", Signal Processing 81(11), pp. 2403-2418, 2001, doi:10.1016/S0165-1684(01)00128-1.
[^mcra]: I. Cohen and B. Berdugo, "Noise estimation by minima controlled recursive averaging for robust speech enhancement", IEEE Signal Process. Lett. 9(1), pp. 12-15, 2002, doi:10.1109/97.988717.
