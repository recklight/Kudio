# Inspecting a recording

A recording from the field has no clean copy to compare with. These functions
judge it on its own.

The examples share one take: a 140 Hz voice switched on and off over hiss.

```python
import numpy as np
import kudio

sr = 16000
rng = np.random.default_rng(0)
t = np.arange(20 * sr) / sr
voice = sum(np.cos(2 * np.pi * 140 * k * t) / k for k in range(1, 55))
words = np.sin(2 * np.pi * 0.7 * t) > -0.3          # talk, pause, talk, ...
take = 0.05 * voice * words + 0.002 * rng.standard_normal(t.size)
```

## When to use it

| Question | Use | Needs |
|---|---|---|
| Is it technically sound? | [`audio_report`][kudio.core.report.audio_report] | the core install |
| Does a hum or a whine stand out? | [`tonal_lines`][kudio.core.lines.tonal_lines] | the core install |
| Were samples lost, and where? | [`find_gaps`][kudio.core.inspection.find_gaps] | the core install |
| Was it clipped, and turned down afterwards? | [`find_flat_tops`][kudio.core.inspection.find_flat_tops] | the core install |
| Does this file go on where the last one ended? | [`seam_ratio`][kudio.core.inspection.seam_ratio] | the core install |
| Is anything in it twice? | [`find_repeats`][kudio.core.repeats.find_repeats] | the core install |
| Are its two channels one recording twice? | [`same_channels`][kudio.core.channels.same_channels] | the core install |
| How loud does it sound? | [`loudness`][kudio.core.loudness.loudness] and the functions beside it | the core install |
| How reverberant is it? | [`srmr`][kudio.core.srmr.srmr] | the core install |
| How loud is the background, and how far is the speech above it? | [`background_noise`][kudio.core.background.background_noise] | the core install |
| When was the gain turned, or when did a noise start? | [`find_changes`][kudio.core.changes.find_changes] | the core install |
| What would the SNR be if the samples were spread as clean speech in Gaussian noise is? | [`wada_snr`][kudio.core.wada.wada_snr] | the core install |
| What would a listener say? | [`dnsmos`][kudio.core.dnsmos.dnsmos] | `kudio[dnsmos]` and the DNS-Challenge weights |

A recording that has its clean original beside it is scored on
[Measuring quality](metrics.md);
[Pick a page by the job](index.md#pick-a-page-by-the-job) lists every page.

## A health check with no reference

```python
report = kudio.audio_report(take, sr)
print(report)
print(report.problems())
```

```text
20.00s @ 16000 Hz · peak -12.6 dBFS · -29.2 LUFS · SNR~28 dB · bandwidth 8000 Hz
[]
```

[`audio_report`][kudio.core.report.audio_report] takes mono audio, in 30 ms
frames at a 15 ms hop, and [`problems()`][kudio.core.report.AudioReport.problems]
puts what is worth acting on into sentences; an empty list is good news. Check a
stereo file a channel at a time.

| Field | Measures | Flagged when |
|---|---|---|
| `peak_dbfs` | the loudest sample, in dBFS | over 0, over -0.5 or under -30 |
| `clipped_samples`, `clipped_ratio` | samples in a flat run at full scale, `clip_run` (3) long or more | any |
| `full_scale_samples` | samples at 0.999 of full scale or more, in a run or not | never |
| `dc_offset` | the mean sample value | size over 0.01 |
| `silence_ratio` | share of frames more than 40 dB below the 95th-percentile frame | over 0.6 |
| `noise_floor_dbfs` | level of the 10th-percentile frame | never |
| `estimated_snr_db` | 95th-percentile frame level minus the 10th | under 10 dB |
| `bandwidth_hz` | highest frequency within 50 dB of the strongest | never |
| `band_limited`, `source_rates`, `mirrored`, `band_edge_hz` | an edge with an empty band above it, or the mirror image linear interpolation leaves | when found |
| `sample_step`, `grid_bits` | the grid every sample sits on | coarser than 16 bits |
| `lufs`, `rms_dbfs` | integrated loudness (`nan` under 0.4 s) and plain RMS | never |
| `non_finite_samples` | samples that are NaN or inf | any, reported alone |

`estimated_snr_db` is how far the loud frames are above the quiet ones, and not an
SNR. It mostly reads higher than one;
[`background_noise`](#how-loud-the-background-is) gives an SNR. Without pauses that hold
noise `estimated_snr_db` reads about 1 dB, which means unknown, not bad. Passing
everything is a technical verdict only;
[DNSMOS](#dnsmos-what-a-listener-would-say) judges how it sounds.

### Clipping and band limits

```python
hot = np.clip(8 * take, -1.0, 1.0)                         # written too hot
narrow = kudio.resample(kudio.resample(take, sr, 8000), 8000, sr)   # 8 kHz audio
for clip in (hot, narrow):
    for problem in kudio.audio_report(clip, sr).problems():
        print(problem)
```

```text
3321 samples clipped (1.04% of the clip) — the recording was already too hot; no processing gets that back
content stops at 3816 Hz, although a 16000 Hz file holds up to 8000 Hz — it was very likely upsampled from 8000 Hz (a codec that cuts there looks the same), and the band above is empty
```

A sample counts as clipped inside a run of `clip_run` (3) or more at 0.999 of
full scale; float audio past 1.0 is still intact and is reported as a peak. A clip
that was turned down after it was clipped has none of them:
[`find_flat_tops`](#clipped-and-turned-down-afterwards) looks for those.

![Average spectrum of the take and of its upsampled copy, with the two bands the report compares at 4 kHz](../images/inspection-bandwidth-light.webp#only-light)
![Average spectrum of the take and of its upsampled copy, with the two bands the report compares at 4 kHz](../images/inspection-bandwidth-dark.webp#only-dark)

An upsampled file has an edge with an empty band above it, 20 dB under the
band below the edge and 40 dB under it all the way to Nyquist; `source_rates`
names the rates it fits. Content less than 40 dB over the floor and an edge
above 0.9 of Nyquist are missed ([the
cases](../validation.md#upsampling-and-band-limits-in-audio_report)). Samples on
a grid coarser than 16 bits give `grid_bits` and a finding.

### Hum and other lines

[`tonal_lines`][kudio.core.lines.tonal_lines] finds the peaks of the averaged
spectrum that stand 20 dB or more above the running median around them, and
groups those on whole multiples of one frequency into a comb, as mains hum is:
on hiss with a 50 Hz hum and a 1 kHz whine it reports `6 lines, the
strongest at 49.9 Hz, 35 dB above its neighbourhood; 50.00 Hz comb, 5 lines
(harmonics 1-5)`. It says which frequencies stand out, not why; a held vowel is
a comb too.

## Gaps, seams and repeats

A report measures the clip as a whole, and half a second of nothing in an hour
moves none of its numbers. These four look for the place itself. They are new in
5.3, `find_flat_tops` in 5.5, and may still change in the next minor version.

### Gaps

```python
lossy = np.round(take * 32768) / 32768          # as a 16-bit file holds it
lossy[5 * sr:5 * sr + 1600] = 0                 # 0.1 s that never arrived
gaps = kudio.find_gaps(lossy, sr)
for gap in gaps.spans:
    print(f"{gap.start:.2f}-{gap.end:.2f} s, held at {gap.value:g}")
```

```text
5.00-5.10 s, held at 0
```

[`find_gaps`][kudio.core.inspection.find_gaps] lists the stretches where the value
does not change for 50 ms (`min_seconds=`) or longer. A microphone and its
preamplifier always hiss, so a value that stays put means that no samples arrived,
or, at full scale, that the input was driven flat. In 16 bits a very quiet
recording rests on one value by itself. Where the 0.1 s beside a stretch moves by
less than one step, the stretch is therefore in `unsure` and not in `spans`. Where
the noise is fainter still the pauses are pure 0, and those are in `spans`: few of
the ones I tried at -106 dBFS, most at -110 dBFS and all from -112 dBFS down.

Load a file with several channels with `mono=False` and pass one of them at a time.
`file_load` averages them otherwise, and a gap in one channel only is gone.

Silence that belongs there, under a noise gate or before a fade, is listed like
any other. Not found are gaps that something filled: a recorder or a call that
plays the last few milliseconds again, an MP3, which decodes silence to values
that are all a little different, dither added later. Samples that were dropped
with nothing put in their place leave no gap either.

### Gaps in a long file

```python
kudio.save_wave("long.wav", lossy, sr)
blocks = kudio.file_blocks("long.wav", seconds=6, margin=0.15)
found = kudio.Gaps.join((block, kudio.find_gaps(block.samples, block.sr)) for block in blocks)
print(found == gaps)
```

```text
True
```

[`Gaps.join`][kudio.core.inspection.Gaps.join] makes the gaps of the blocks those
of the whole file, with a `margin` of `min_seconds` and 0.1 s or more. Blocks that do
not overlap, as they come without a `margin`, are refused, because a gap across an
edge would be missed. So are those of two files in one go: each counts its samples from
0, and the gaps of both would come out as if they were in one. Join each file by itself,
and each channel too: of a file with several pass `block.samples[:, 0]` and so on. With a
`start` and an `end`, what the margins hold past them does not count.

### Clipped, and turned down afterwards

```python
quiet = 0.5 * hot                    # the clipped take from above, 6 dB down
print(kudio.audio_report(quiet, sr).clipped_samples)
tops = kudio.find_flat_tops(quiet, sr)
print(f"{len(tops)} flat tops at {tops.level_dbfs:.1f} dBFS, the first at {tops.times[0]:.3f} s")
```

```text
0
1107 flat tops at -6.0 dBFS, the first at 0.007 s
```

Turning a clipped recording down does not bring back what was cut, but nothing is at
full scale any more, where the report counts it. What stays is that the highest points
of the clip are all at one level, and flat. [`find_flat_tops`][kudio.core.inspection.find_flat_tops]
lists the places where three samples or more in a row are within two steps of 16 bits
of the highest sample, or of the lowest, and the clip falls away steeply on both sides.
Plain dither on the way back to 16 bits, one step wide or triangular, does not hide them;
a noise-shaped one hides some of them or nearly all. It takes two such places. What is
at full scale is left to the report, so no place is told by both.

I have tried it on speech that I cut myself, in a program, and not on recordings that are
known to have been clipped in a recorder and turned down afterwards.

None found does not mean that nothing was clipped. The tops are no longer flat where the
clip was resampled after it was cut, after a filter or MP3, or with noise of more than a step
or two over them, and where a part of the clip was made louder after it was cut, only that
part is looked at.

A square wave with two values and no others is found though nothing was clipped. So is a low
tone in 8 bits or mu-law, or in a soft 16-bit recording that was turned up, where a dither or
a fade came after and filled in the levels, and so is most speech brought to a higher rate by
writing each sample three times. Music that a limiter has pressed against one level may be
found too.

Two kinds of clip cannot be judged, which is not the same as having none, and `reason` is
not empty then. `'too quiet'` is a clip that is all under -40 dBFS, or empty. `'few levels'`
is one whose samples are far apart, as in 8 bits, mu-law and A-law, or in a soft 16-bit
recording that was turned up after it was stored: a round peak rests on one level there as a
flat top does. So in such a clip a top is told only where the clip falls away from it by more
levels than from any round peak. Speech that was cut off in 8 bits mostly has those and is
found, with no `reason`. Where there are no two of them, a clip in 8 bits, mu-law or A-law
always gets `'few levels'`, whether it was cut or not. A 16-bit recording that was turned up
gets it only if two of its peaks do rest on a level; in most speech none do, and `reason` is
empty. A test tone that is the same again after a few samples has few levels too, and may get
it though it was cut.

A long file goes in blocks, as with the gaps, those of one file in order: `margin=0.01`
is enough here, and [`FlatTops.join`][kudio.core.inspection.FlatTops.join] puts them
together. Only then is it known how high the file goes, so join them before you look: a
block by itself can have flat tops that are lower than the top of the file, and are gone
once joined.

### Where one file ends and the next begins

```python
rumble = kudio.lowpass(np.random.default_rng(1).standard_normal(t.size), sr, 200)
first, second = rumble[:8 * sr], rumble[8 * sr:]
print(f"{kudio.seam_ratio(first, second):.1f}")
print(f"{kudio.seam_ratio(first, second[160:]):.1f}")      # 10 ms lost between them
```

```text
0.4
271.9
```

A recorder that starts a new file every few minutes is meant to lose nothing
between two of them. [`seam_ratio`][kudio.core.inspection.seam_ratio] is how
sharply the signal bends at the seam, over the sharpest bend in the 512 samples on
either side. Over 2, most likely samples were lost between the two or they do not
belong together: in speech at 16 kHz with nothing missing, it is over 2 at about
four places in a million.

Under 2 says nothing. How much shows depends on how smooth the sound is: with 137
samples missing at 16 kHz the ratio is over 2 in 99.7% of the seams of noise under
200 Hz, in 75.0% of those of noise under 1 kHz, in 31.6% of those of speech and in
none of white noise ([the counts](../validation.md#seams-seam_ratio)). Most of what
is lost in speech does not show.

### The same passage twice

```python
again = np.concatenate((take[:3 * sr], take[2 * sr:]))     # one second written twice
for repeat in kudio.find_repeats([again], sr):
    print(f"{repeat.duration:.2f} s, at {repeat.first_start:.2f} s "
          f"and again at {repeat.second_start:.2f} s")
```

```text
1.00 s, at 2.00 s and again at 3.00 s
```

Two recordings of one sound never hold the same samples, because the noise in them
is not the same. So half a second (`min_seconds=`) that is equal sample for sample
was copied: a file under two names, a take pasted into another, a recorder that
wrote a buffer again. [`find_repeats`][kudio.core.repeats.find_repeats] takes a list
of arrays, or of paths, and `first` and `second` are the numbers of the clips in
it, from 0. `kudio.find_repeats(sorted(Path("takes").glob("*.wav")))` goes through a
folder, and so does [`kudio repeats takes`](../cli.md#repeats) in a shell.

A copy with other samples is not found: one that was resampled, made louder or
quieter, or stored as MP3. Nor is a passage repeated in one channel only, since the
channels are averaged first. What comes round sooner than `min_seconds` in the same
clip is left out, as silence, a hum and a test tone do, even where another file holds
the same tone; a short buffer written over and over goes with them unless `min_seconds`
is less than its length.

A WAV converted to FLAC holds the same samples, and is found. It is another matter
where the same floats were saved twice, once as a WAV and once as a FLAC of 16 bits:
soundfile rounds the two differently, so that half the samples are one step apart, and
nothing is found. `save_wave` rounds both alike.

WAV, AIFF and FLAC files are read a piece at a time, and the memory it takes grows
with `min_seconds`. In a long file at 48 kHz it is 116 MB for the default 0.5 s,
239 MB for 10 s, 661 MB for 30 s and 940 MB for 43.69 s, the longest it takes. An
MP3 or an Ogg is decoded whole.

## Two channels, or one twice

```python
copy = 0.5 * np.roll(take, 3)                     # 3 samples later, 6 dB down
hiss = 0.002 * np.random.default_rng(1).standard_normal(t.size)
another = 0.025 * np.roll(voice * words, 3) + hiss          # with a noise of its own
for other in (copy, another):
    both = kudio.same_channels(take, other)
    print(f"{both.same}: {both.gain_db:+.1f} dB, {both.delay} samples later, "
          f"{both.residual_db:.0f} dB left")
```

```text
True: -6.0 dB, 3 samples later, -120 dB left
False: -6.0 dB, 3 samples later, -18 dB left
```

A recorder with one microphone often writes stereo all the same, and a mono take exported
as stereo looks like two microphones.
[`same_channels`][kudio.core.channels.same_channels] lines the two up, sets the first to the
level that leaves the least and takes it off the second. They are the same when what is left is
40 dB or more under the second. Of a soft channel, more is left where both were rounded to 16
bits after one was turned down. So in 16 bits 20 dB are enough, if what is left is no more than
one step. `inverted` says that the second is upside down, and a DC offset does not count. It is
new in 5.5, and may still change in the next minor version.

The delay it looks for is 512 samples either way, 11 ms at 48 kHz and 32 at 16, and the first
and the last 512 samples are not compared. Of a steady tone, which is the same again after each
period, it tells the shortest delay that fits. Half a period late is 0 samples and upside down.

It misses a copy that went through something the other did not, an effect, an MP3 or a
resampler, one that is late by a fraction of a sample, and one whose delay or level changes on
the way. The second channel that some recorders write at a lower level, for safety, differs
from the first only where that one clips, so compare a stretch in which `audio_report` counts
no clipped samples. Two microphones are told as one where a hum or a rumble that both picked up
is 40 dB over all the rest, or 20 dB in 16 bits, in a channel under -50 dBFS where the rest is
under one step. `residual_db` says how close two come that are not the same: a voice in the
middle of a stereo mix is the same in both channels but for what is around it. Over -1 dB they
have nothing in common, and `delay` says nothing.

Under 4096 samples, and where both channels are under -70 dBFS RMS, nothing can be told, which
is not the same as two different channels: `reason` is `'too short'` or `'too quiet'` then.
Where only one of them is silent they are not the same, and `reason` is empty.

A long file goes in blocks, without a margin:
`kudio.SameChannels.from_blocks(kudio.file_blocks("long.wav"))` gives what the whole of it
would. With more than two channels, `channels=(0, 2)` says which to compare. Of a recorder that
starts a new file every few minutes, ask for each file by itself.

## How loud it sounds

[`loudness`][kudio.core.loudness.loudness] gives gated integrated loudness in
LUFS, to ITU-R BS.1770-4:[^bs1770] K-weighting, the mean square over 400 ms
blocks every 100 ms, the -70 LUFS and relative -10 LU gates, then the average.
The gates keep pauses out: ten seconds of room tone after the take lower its RMS
from -29.2 to -30.9 dBFS and leave its loudness at -29.2 LUFS. Several channels
go in channels last, up to five, so load a stereo file with `mono=False`.

### Normalising and matching

```python
loud = kudio.normalize_lufs(take, sr, lufs=-14.0)
noisy = take + 0.02 * rng.standard_normal(t.size)
matched = kudio.match_loudness(kudio.spectral_enhance(noisy, sr), noisy, sr)
print(f"{kudio.loudness(loud, sr):.1f} LUFS, peak {np.max(np.abs(loud)):.2f}")
print(f"{kudio.loudness(noisy, sr):.1f} and {kudio.loudness(matched, sr):.1f} LUFS")
```

```text
-14.0 LUFS, peak 1.34
-27.5 and -27.5 LUFS
```

[`normalize_lufs`][kudio.core.loudness.normalize_lufs] applies one gain, to -23
LUFS by default (EBU R 128[^ebu]), and does not limit: samples past full scale
come back past 1.0 with a `UserWarning`. [`match_loudness`][kudio.core.loudness.match_loudness]
scales one clip to the loudness of another before an A/B comparison.

## Loudness over time

```python
drift = take.copy()
drift[8 * sr:13 * sr] *= 10 ** (-12 / 20)          # five seconds facing away
curve = kudio.loudness_over_time(drift, sr)
print(curve)
print(curve.spans_below(curve.max - 6, min_seconds=1.0))
print(f"{kudio.loudness_range(drift, sr):.1f} LU")
```

```text
-29.7 LUFS at 16.30s, -42.1 LUFS at 11.00s (12.4 LU apart)
[(9.1, 11.9)]
12.0 LU
```

![Momentary and short-term loudness of the take with its level dropped by 12 dB from 8 to 13 s](../images/inspection-loudness-light.webp#only-light)
![Momentary and short-term loudness of the take with its level dropped by 12 dB from 8 to 13 s](../images/inspection-loudness-dark.webp#only-dark)

[`loudness_over_time`][kudio.core.loudness.loudness_over_time] measures a 3 s
window, or 400 ms with [`MOMENTARY`][kudio.core.loudness.MOMENTARY], every 100 ms;
`times` are window centres and silence reads `-inf`.
[`loudness_range`][kudio.core.loudness.loudness_range] is EBU Tech 3342's figure,
taken from the 3 s curve.

## True peak

```python
tone = np.sin(2 * np.pi * (sr / 4) * np.arange(sr) / sr + np.pi / 4)  # samples at ±0.707
tricky = kudio.fade(tone, sr, 0.01, 0.01)
peak = 20 * np.log10(np.max(np.abs(tricky)))
print(f"samples {peak:.2f} dBFS, true peak {kudio.true_peak(tricky, sr):+.2f} dBTP")
```

```text
samples -3.01 dBFS, true peak +0.02 dBTP
```

[`true_peak`][kudio.core.loudness.true_peak] oversamples to at least 192 kHz
(BS.1770-4 Annex 2), by 48 times at most, which is what 4 kHz takes;
`oversample=` sets the factor, 1 to 48. EBU R 128 allows -1 dBTP, and `normalize_lufs` warns only
about samples, so measure the true peak after normalising.

## How reverberant: SRMR

```python
syllables = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)      # four a second
talk = 0.05 * voice * words * syllables + 0.002 * rng.standard_normal(t.size)
for rt60 in (0.3, 0.6, 1.0):
    wet = kudio.apply_rir(talk, kudio.rir(sr, rt60=rt60, seed=0))
    print(f"RT60 {rt60:.1f} s  SRMR {kudio.srmr(wet, sr):.2f}")
```

```text
RT60 0.3 s  SRMR 10.08
RT60 0.6 s  SRMR 9.40
RT60 1.0 s  SRMR 8.11
```

[`srmr`][kudio.core.srmr.srmr] is the speech-to-reverberation modulation energy
ratio[^srmr], higher for drier speech, at 8 and 16 kHz. It has no fixed range,
so compare a take only with itself elsewhere; `norm=True` is the variant for
noise and reverberation together. It runs on up to four threads
([`KUDIO_THREADS`](../getting-started.md#kudio_threads)). Over many long files of
different lengths its memory keeps growing under scipy 1.10.1, which holds on to
what it worked out for a length; under 1.18.1 it does not.

## How loud the background is

```python
beat = np.sin(2 * np.pi * 4 * t)                  # an s and a vowel, four times a second
hiss = kudio.highpass(np.random.default_rng(3).standard_normal(t.size), sr, 4000)
talk = words * (0.05 * voice * np.clip(beat, 0, 1) + 0.01 * hiss * np.clip(-beat, 0, 1))
fan = 0.03 * kudio.lowpass(np.random.default_rng(4).standard_normal(t.size), sr, 300)
for clip in (talk + fan, fan):
    noise = kudio.background_noise(clip, sr)
    print(f"{noise.floor_dbfs:.1f} dBFS, SNR {noise.snr_db:.1f} dB, {noise.snr_reason!r}")
```

```text
-45.1 dBFS, SNR 12.1 dB, ''
-45.5 dBFS, SNR nan dB, 'no clear speech'
```

[`background_noise`][kudio.core.background.background_noise] takes what
[`vad`][kudio.core.vad.vad] leaves out as the pauses. `floor_dbfs` is the mean power of
the noise in them, and `low_dbfs`, `mid_dbfs` and `high_dbfs` are what of it is under
300 Hz, up to 4 kHz and over that. `snr_db` is the power while somebody talks, less the
noise, over the noise. It is new in 5.5, and may still change in the next minor version.

From 5 to 20 dB the SNR can be read as a number, in a clip of 10 s or more. I tried it on 26
of the 28 talkers of VoiceBank-DEMAND's training set, with the ten noises that come with it
and white noise added at a known level, and with pauses put between the sentences for up to
70% of the clip, on top of those in them. It was 0.6 dB too high on average, and within 5 dB
in 99.5% of the clips it gave a number for. For 17% it gave none, most of them with the 70%.
The thresholds were chosen on the same talkers. For four others, in clips of about 10 and
40 s, it gave a number for 86%, and 98.8% of those were within 5 dB. There was no
reverberation in any of it.

A single sentence is often too short. Of 1180 noisy ones of these four talkers, most of them
2 to 4 s long, 57% had a number, and 94% of those were within 5 dB. The others all read too
high. The worst, 2.3 s long and at 8 dB, read 27. So a short clip with a high SNR may be a
noisy one.

Under 5 dB it only says that the noise is loud. It reads 5 dB too high at 0, so just over 5
may be 0 as well. At 5 it is 2 dB too high on average, and 2.5 where nobody talks for half of
the clip or more. Where the only pauses are those in the sentences, the floor can be too high
there: by 3 to 4 dB in 1 of 6 clips. Over 20 the SNR only says that the clip is clean, and at
30 it is 2 dB too low on average, and 8 or more in one of twenty. I would expect it to read
too low in a room that rings on, where the ends of the words are in the pauses, and for a
talker who leaves few pauses. [How I checked it](../validation.md#background-noise-background_noise)
has the numbers.

What cannot be told is nan, and `floor_reason` and `snr_reason` say why. Digital silence
before, after and in between is left out of the shares:

| Reason | What it means |
|---|---|
| `'too short'` | under 1 s for the floor, under 2 s for the SNR |
| `'digital silence'` | more zeros between the sounds than pauses with noise in them, as a noise gate leaves it |
| `'no pauses'` | under 15% of the clip is pauses |
| `'no clear speech'` | for the SNR only: nobody talks, or for under a quarter of the clip with the pauses between the words counted as pauses, or the noise is over it |

What it gets wrong:

- With no clear speech, the floor may have speech in it that was not made out.
- Talkers in the background are taken for speech. So are beeps and notes that come 2 to 8
  times a second over a hiss.
- Noise with nobody talking has an SNR now and then: 15 of 180 clips with the noises the
  thresholds were chosen on, and of others 8 of 404 with no voices in them, all of a kitchen,
  and 14 of 268 with voices, 12 of them of a meeting. These 22 read 1 to 8 dB.
- Over the noise of a meeting room the clip reads too clean: 13 of 69 by more than 5 dB, and
  10 at the most.
- One short word is often not enough for an SNR. Of 40 made-up ones, 0.8 s of them in a clip
  of 2.9 s, 24 had one at the start of the clip and 23 at the end, and the same word can have
  one at the start and none at the end.
- A sound that never stops is the background, music as much as a fan.
- Noise that comes and goes reads too low while nobody talks: by 4 to 8 dB on average in a
  car, a kitchen, a meeting, an office, a bus and a metro, because `vad` took the louder part
  of it for speech. By 11 at the most, but for 10 s of an office that read 24 too low.
- A knock in a pause is left out of the floor: whatever is 12 dB over the median level of
  the pauses is, for a second or less. What is as loud for longer is noise, and counts, and
  a lull of up to 0.2 s does not end it. Rain or a frying pan that is there for only a part
  of the clip, some 10 dB over the rest and louder and softer by turns, still has its loudest
  moments left out, and the floor is 1 to 2 dB too low.

A long file goes in blocks, one channel at a time, and gives what the whole of it does:

```python
kudio.save_wave("talk.wav", talk + fan, sr)
blocks = kudio.file_blocks("talk.wav", seconds=7)
print(f"{kudio.BackgroundNoise.from_blocks(blocks, channel=0).snr_db:.1f} dB")
```

```text
12.1 dB
```

## When the recording changes

```python
clip = np.tile(talk + 0.1 * fan, 12)              # four minutes
clip[60 * sr:] *= 0.5                             # the gain is halved after one
clip[180 * sr:] += np.tile(fan, 3)                # and a fan comes on after three
for change in kudio.find_changes(clip, sr).found:
    floor, spoken = change.floor_dbfs, change.speech_dbfs
    print(f"{change.time:5.1f} s: floor {floor[0]:.0f} to {floor[1]:.0f} dBFS, "
          f"voice {spoken[0]:.0f} to {spoken[1]:.0f} dBFS")
```

```text
 60.0 s: floor -66 to -72 dBFS, voice -34 to -40 dBFS
180.0 s: floor -72 to -44 dBFS, voice -40 to -39 dBFS
```

[`find_changes`][kudio.core.changes.find_changes] compares the quiet parts of the two
minutes before a moment with those of the two minutes after it, and tells the moment where
they are 5 dB or more apart. At the ends of a clip 20 s are enough: a change is told there
where the quieter side lasts 9 s or more and the louder one 17. Each change has the level of
the background and of the voice before and after: both move when the gain is turned, and
only the background when a noise starts. The background is the mean of all the pauses on
that side, and the change is found by the quietest parts alone: with breaths or a talker
further off in the pauses, the two levels can be less than 5 dB apart. It is nan where the
zeros on that side last longer than the pauses with noise in them. `find_changes` is new in
5.5, and may still change in the next minor version.

An empty `found` with an empty `reason` says that none was found. A clip under 40 s cannot
be told, and has `'too short'` as its `reason`; one with under 40 s of anything but zeros has
`'digital silence'`.

What is told need not be a fault: a window that is opened is a change too. These are not
told:

- another talker, or one who walks away from the microphone, as long as there is noise in
  the pauses and it stays as it was;
- a change that is taken back, or followed by another, within 100 s or so;
- a slow one, of less than 5 dB from two minutes to the next two. A faster one that goes on
  and on is told once a minute or so;
- a recording that stops, with nothing but zeros from there on. Zeros are left out here, as
  if they were not there; `find_gaps` [has them](#gaps-seams-and-repeats);
- about half of the times the gain is halved or doubled in the two meetings I set it with,
  where the background comes and goes by itself. That is 6 dB, not far over the 5.

Two things are told though the background is the same. Where the pauses are all zeros, as a
noise gate or a call leaves them, there is only the voice to go by, and one who talks 5 dB
louder or more quietly than the one before is a change. And so is the end of a long talk
with hardly a pause in it. With one talker in a steady noise the time was within 1 s in
every recording I tried; in the meetings it is further off in one of six. [How I checked
it](../validation.md#changes-find_changes) has the numbers.

`kudio.Changes.from_blocks` does it for a long file, as `BackgroundNoise.from_blocks` does.

## How noisy: WADA-SNR

```python
speech = 0.05 * voice * words * syllables
noise = np.random.default_rng(2).standard_normal(t.size)
for snr_db in (0, 10, 20):
    noisy = kudio.add_noise_snr(speech, noise, snr_db=snr_db, seed=0)
    print(f"{snr_db:2d} dB  WADA-SNR {kudio.wada_snr(noisy, sr):6.2f}")
```

```text
 0 dB  WADA-SNR   0.55
10 dB  WADA-SNR  10.57
20 dB  WADA-SNR  25.48
```

[`wada_snr`][kudio.core.wada.wada_snr] reads the SNR off how peaked the samples
are.[^wada] Above 20 dB the speech decides more than the noise, so read high
values as "clean". Pauses make it read low: with white noise at 0 to 10 dB and 8 talkers,
by 2.4 to 3.0 dB on average where half of the clip is pauses, and by 4.3 to 4.6 where 70%
is.

## DNSMOS: what a listener would say

[`dnsmos`][kudio.core.dnsmos.dnsmos] runs Microsoft's DNSMOS P.835 model[^dnsmos]
as DNS-Challenge's `dnsmos_local.py` does, and returns SIG, BAK and OVRL on the
1 to 5 scale; `personalized=True` runs the personalised model,[^dns2023] which
also marks down a second talker, and [`dnsmos_p808`][kudio.core.dnsmos.dnsmos_p808]
the P.808 model[^p808], one overall score. Install `kudio[dnsmos]` and clone
[DNS-Challenge](https://github.com/microsoft/DNS-Challenge) for the weights:

```python
score = kudio.dnsmos(take, sr, model_dir="DNS-Challenge/DNSMOS")
print(score.summary())
```

The audio is scored at 16 kHz in 9.01 s windows at a 1 s hop, a shorter clip
repeated until it fills one; `session=` reuses an opened model over a folder.
`dnsmos_p808` follows the script's pinned librosa 0.8.1, `librosa="0.9"` the
later spectrogram ([How the metrics are checked](../validation.md#dnsmos)).

## From the command line

`kudio report take.wav` measures each channel, lists its gaps and exits 1 when it
finds a problem, `kudio repeats takes` when a passage is in the folder twice, `kudio
loudness take.wav --target -23` when the file misses the target; `kudio score` gives a
test set's mean SRMR, WADA-SNR or DNSMOS ([Command line](../cli.md#inspecting-a-recording)).

## Limits and errors

| Function | Refuses | Goes on |
|---|---|---|
| [`audio_report`][kudio.core.report.audio_report] | two channels, an empty clip, a rate that is not a positive number, samples so large that the power of a frame is past what float64 holds ([`FeatureError`][kudio.exceptions.FeatureError]) | NaN or inf samples are measured anyway, with a warning, and their count is the only finding; `lufs` is nan under 0.4 s |
| [`tonal_lines`][kudio.core.lines.tonal_lines] | two channels, NaN or inf, samples so large that the power of a frame is past what float64 holds (`FeatureError`) | |
| [`find_gaps`][kudio.core.inspection.find_gaps] | two channels, NaN or inf; a `min_seconds` under 16 samples, which the default is at 300 Hz and below (`FeatureError`) | |
| [`find_flat_tops`][kudio.core.inspection.find_flat_tops] | two channels, NaN or inf (`FeatureError`) | silence, an empty clip and one too quiet have `'too quiet'` as the `reason`, and one whose samples are far apart `'few levels'`; one that never moves has none |
| [`background_noise`][kudio.core.background.background_noise] | two channels, NaN or inf, a rate under 1000 Hz, samples so large that the power of a frame is past what float64 holds; blocks that are not one file's, in order (`FeatureError`) | nan for what cannot be told, with the reason beside it |
| [`find_changes`][kudio.core.changes.find_changes] | as `background_noise` | a clip under 40 s has `'too short'` as the `reason`, one with under 40 s of anything but zeros `'digital silence'` |
| [`seam_ratio`][kudio.core.inspection.seam_ratio] | two channels, NaN or inf (`FeatureError`) | nan for a clip shorter than 512 samples, and between two clips of silence |
| [`find_repeats`][kudio.core.repeats.find_repeats] | arrays without `sr=`, paths with it, both in one list, an array with NaN or inf; a `min_seconds` under 128 samples or over 2,097,152, 43.69 s at 48 kHz (`FeatureError`); a file that is not there, cannot be read or has NaN or inf in it (`AudioIOError`) | a clip shorter than `min_seconds` is passed over; files of different rates are not compared |
| [`same_channels`][kudio.core.channels.same_channels] | two of different lengths, either of them with channels of its own, NaN or inf, samples so large that the power of a frame is past what float64 holds (`FeatureError`) | under 4096 samples, and where both are near silent, `reason` says so, and the levels are nan |
| [`loudness`][kudio.core.loudness.loudness] | a clip shorter than one 400 ms block, pointing at `block_size=`; more than five channels; samples so large that the sum of their squares over a block is past what float64 holds (`FeatureError`) | NaN or inf give nan, with a warning; silence reads `-inf` |
| [`loudness_over_time`][kudio.core.loudness.loudness_over_time], [`loudness_range`][kudio.core.loudness.loudness_range] | a clip shorter than the 3 s window; samples so large that the sum of their squares over a block is past what float64 holds (`FeatureError`); `loudness_over_time` takes a shorter window for a shorter clip | |
| [`normalize_lufs`][kudio.core.loudness.normalize_lufs] | samples so large that the sum of their squares over a block is past what float64 holds; for a float32 clip, a target that would take it past 3.4e38, which float32 cannot hold (`FeatureError`) | samples it pushes past full scale come back past 1.0, with a warning |
| [`match_loudness`][kudio.core.loudness.match_loudness] | either clip so large that the sum of its squares over a block is past what float64 holds; for a float32 clip, a reference that would take it past 3.4e38, which float32 cannot hold (`FeatureError`) | |
| [`true_peak`][kudio.core.loudness.true_peak] | | NaN or inf give nan, with a warning |
| [`srmr`][kudio.core.srmr.srmr], [`wada_snr`][kudio.core.wada.wada_snr] | two channels; for `srmr`, a rate other than 8 or 16 kHz (`ValueError`) | nan, with a warning, for a clip too short to measure: under one 256 ms window once the silence is cut for `srmr`, under 1 s or with digitally silent pauses for `wada_snr` |
| [`dnsmos`][kudio.core.dnsmos.dnsmos], [`dnsmos_p808`][kudio.core.dnsmos.dnsmos_p808] | weights it cannot find, saying where to get them (`FeatureError`); no `kudio[dnsmos]`, with a [`DependencyError`][kudio.exceptions.DependencyError] naming the extra | |

## Further reading

- [Measuring quality](metrics.md): scores against a clean reference, once
  there is one.
- [Denoising](enhancement.md): what to do about the noise a report finds.
- [How the metrics are checked](../validation.md): what SRMR, WADA-SNR, DNSMOS
  and the loudness meter were compared with.
- [Inspection](../reference/inspection.md) in the API reference: every
  parameter.

[^srmr]: T. H. Falk, C. Zheng and W.-Y. Chan, "A non-intrusive quality and intelligibility measure of reverberant and dereverberated speech", IEEE Trans. Audio, Speech, Lang. Process. 18(7), pp. 1766-1774, 2010, doi:10.1109/TASL.2010.2052247. The normalised variant: J. F. Santos, M. Senoussaoui and T. H. Falk, "An improved non-intrusive intelligibility metric for noisy and reverberant speech", Proc. IWAENC 2014, pp. 55-59, doi:10.1109/IWAENC.2014.6953337.
[^bs1770]: Recommendation ITU-R BS.1770-4 (10/2015), "Algorithms to measure audio programme loudness and true-peak audio level". Annex 1 is the loudness measurement and Annex 2 the true-peak meter.
[^ebu]: EBU R 128 (2023), "Loudness normalisation and permitted maximum level of audio signals"; EBU Tech 3341 (November 2023), "Loudness metering: 'EBU Mode' metering to supplement EBU R 128 loudness normalization"; EBU Tech 3342 (November 2023), "Loudness range: a measure to supplement EBU R 128 loudness normalization".
[^dnsmos]: C. K. A. Reddy, V. Gopal and R. Cutler, "DNSMOS P.835: A non-intrusive perceptual objective speech quality metric to evaluate noise suppressors", Proc. ICASSP 2022, pp. 886-890, doi:10.1109/ICASSP43922.2022.9746108. It was trained on ratings collected to ITU-T Recommendation P.835 (11/2003), "Subjective test methodology for evaluating speech communication systems that include noise suppression algorithm".
[^wada]: C. Kim and R. M. Stern, "Robust signal-to-noise ratio estimation based on waveform amplitude distribution analysis", Proc. Interspeech 2008, pp. 2598-2601, doi:10.21437/Interspeech.2008-644.
[^p808]: C. K. A. Reddy, V. Gopal and R. Cutler, "DNSMOS: A non-intrusive perceptual objective speech quality metric to evaluate noise suppressors", Proc. ICASSP 2021, pp. 6493-6497, doi:10.1109/ICASSP39728.2021.9414878. It was trained on ratings collected with the crowdsourcing method of ITU-T Recommendation P.808 (06/2018), "Subjective evaluation of speech quality with a crowdsourcing approach".
[^dns2023]: H. Dubey, A. Aazami, V. Gopal, B. Naderi, S. Braun, R. Cutler, A. Ju, M. Zohourian, M. Tang, M. Golestaneh and R. Aichner, "ICASSP 2023 Deep Noise Suppression Challenge", IEEE Open Journal of Signal Processing 5, pp. 725-737, 2024, doi:10.1109/OJSP.2024.3378602; first posted as arXiv:2303.11510, 2023.
