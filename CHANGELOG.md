# Changelog

All notable changes to **Kudio** are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [5.5.0] - 2027-01-02

### Added

For recordings nobody has the original of. The names are new in 5.5, and may still change
in the next minor version:

- `find_flat_tops` tells where a clip was clipped and turned down afterwards, which
  `audio_report` cannot see, because it counts at full scale. A `FlatTops` has when each
  of them begins and the level they are at, and is empty where there are none. Where that
  cannot be told, in a clip that is too quiet or whose samples are far apart, as in 8 bits,
  its `reason` says so. I have tried it on speech I cut myself, not on recordings known to
  have been clipped.
- `same_channels` tells whether the two channels of a recording are one recording twice,
  as a recorder with one microphone writes them, or two. It lines them up, by 512
  samples at the most, and takes the first off the second at the level that leaves the
  least: a `SameChannels` has the difference in level, the delay, whether the second is
  upside down and what is left. Where nothing can be told, under 4096 samples or with
  both near silent, its `reason` says so. `SameChannels.from_blocks` does the same for a
  file too long to hold.
- `background_noise` tells how loud the background is, in all and under 300 Hz, up to
  4 kHz and over that, and how far the talker is above it. What it cannot tell is nan, and
  `floor_reason` or `snr_reason` says why. Give it 10 s or more: a noisy sentence of 2 to 4 s
  can come out as a clean one. `BackgroundNoise.from_blocks` does it for a file too long to
  hold.
- `find_changes` tells when the gain of a recording is turned, or a noise starts or stops
  and stays, with the level of the background and of the voice before and after. It goes by
  the quiet parts, so another talker over the same noise is not told. Where the pauses are
  all zeros, one is. It takes 40 s or more, whole or in blocks (`Changes.from_blocks`).

### Changed

- With kudio-fast 0.3 installed, `siib` hands the nearest neighbours and the
  counts of its 420 channels to it in one call, the channels shared out among as
  many threads as `KUDIO_THREADS` gives: four by default, or the CPUs the
  process may run on where those are fewer, and one in a process
  `multiprocessing` started, as for `srmr` and `ncm`, but at any length, since
  these threads hold next to nothing of their own. The score is the same to the
  bit on any number of threads. A channel in which some point's k-th and
  (k+1)-th nearest others are as far from it as each other is counted in Python,
  under every mode and under `require` without an error, the same as without
  kudio-fast: the counts there depend on which of the two cKDTree keeps, and that
  comes from the tree it builds. siib's dither makes such a channel rare; none of
  the speech, sine and repeated clips I tried had one. A recording of 30 s, 26 of
  them speech, takes 0.49 s on four threads instead of 2.09, 4.3 times as fast, and
  one of two minutes, 105 s of them speech, 3.2 s instead of 21.8, 6.9 times; on one
  thread it is 1.9 and 2.3 times. The times are the middle of five runs on an Intel
  Core i5-13600K under Windows 11 with Python 3.13.9, numpy 2.5.5 and scipy 1.18.1.
- `[fast]` asks for kudio-fast 0.3.x. Beside a 0.2, which has no `ksg_counts`,
  `siib` keeps to Python without a word under `auto`, and under `require` it is a
  `DependencyError`. So it is under `require` with no kudio-fast installed at all, where
  5.4.0 worked it out in Python.
- `siib` reads `KUDIO_THREADS` with kudio-fast or without and refuses one that is
  no number of threads, as `srmr` and `ncm` do; where `siib` is asked for,
  `score` and `score_dataset` refuse it before they work anything out. They look
  for kudio-fast's counts there as well, so that a `KUDIO_FAST` that is none of
  the modes, or `require` beside a kudio-fast without the counts, stops them
  before anything is scored rather than at each pair.
  `siib_gauss` has no neighbours to count and is as it was.

### Fixed

- `Gaps.join` takes the blocks of one file, each of them once. Given those of two files, one
  after the other, it laid them over each other and gave the gaps of both as if they were in
  one, and a file given twice came out like one given once. That is a `FeatureError` now. The
  blocks of one file may come in any order, as before.
- `Gaps.join` leaves out what lies before the *start* and after the *end* that `file_blocks`
  was given. The blocks there have a *margin* past them, and it gave the gaps in that margin
  too, a gap across the edge at its full length, and a `step` and an `around_std` that took in
  the samples outside. It gives what `find_gaps` gives for that part of the file now.
  For that it looks at the blocks at the two edges again, so with a *start* or an *end* the
  gaps have to be those of one channel. Found in a mean of the channels they are refused there.

### Documentation

- `estimated_snr_db` of `audio_report` is described as what it is, how far the loud frames
  are above the quiet ones. It is not an SNR. What it gives has not changed.

## [5.4.0] - 2026-12-28

### Added

- `kudio repeats FOLDER` finds the passages that are twice in the recordings of a
  folder, sample for sample, and prints a line for each with the files and the places
  (`find_repeats`). It exits 1 when it finds one. `--min-seconds` is the shortest to
  tell, 0.5 as it comes.

### Changed

What gives something else than 5.3.0 did:

- `kudio report` measures each channel of a file by itself. It measured the mean of
  them, in which a channel that is silent or clipped does not show. So a file with two
  channels or more that it passed can exit 1 now: mostly one with a silent side, or
  with one side clipped. A file with two channels has a line for each. With more, the
  channels with something to say have one and the others are counted. The first line of
  such a file has its length, rate and number of channels, and no longer the peak and
  the LUFS, so a script that takes them from there has to change. It all takes longer:
  3.4 s instead of 0.5 for a minute of eight channels at 48 kHz.
- `kudio report` also lists where a channel stops at one value for 50 ms or more, as
  `find_gaps` finds it, ten places at the most. They leave the exit code alone. The
  rest of what it prints for a file with one channel is the same.
- `stoi` and `estoi` are nan at a rate under 268 Hz, with a warning that says why. Their
  lowest band begins at 134 Hz, so there was nothing in what they compared, and they
  gave a score all the same.
- `reverb` differs in the last digits where the delay is so long that its eight echoes
  come to more than 1,048,576 samples and to more than the clip. At 48 kHz that takes a
  delay of more than 2.7 s.
- `resample` does not take a clip more than 48 times up to more than 268,435,456
  samples, 1.07 GB. With 16 in its header for 16000, a minute of sound would be 3.8 GB
  at 16 kHz. Nor do `file_load`, `convert_folder`, `score_dataset`, `dnsmos` and the
  rest that go through it. `Synthesizer` says so before it empties the folder it
  writes to, where the header gives the length. A day at 8 kHz still goes to 48, and
  sensor data at 100 Hz to 16000.
- `resample` with `res_type='polyphase'` does not take two rates of which the larger, over
  their greatest common divisor, is more than 1,000,000, such as 1000003 and 16000 Hz.
  `stoi` and `estoi`, which have a filter of their own to 10 kHz, do not where that is more
  than 100,000. The filters would take over 1.3 and 0.9 GB.
- `rir` makes a response of 33,554,432 samples at the most, 11 minutes at 48 kHz.
- `save_wave` keeps the group a file is shared with, where the new file had the group of
  whoever wrote it. A file that nothing can take the place of has the new content copied
  over it, where it was refused: one mounted by itself into a container, one in a folder
  that takes no new files, and on Windows a name with a colon such as `10:30.wav`.

What takes less memory or time:

- `vad` and what is built on it take 13 bytes for each sample of a clip at 16 kHz
  instead of 72, about 2 GB for an hour at 48 kHz instead of 12.
- `find_repeats` reads a WAV, RF64, AIFF, AU or CAF whose header gives the length as 0
  a piece at a time, as it reads a whole one. Half an hour at 48 kHz takes 239 MB
  instead of 793.
- `audio_report` counts the clipped samples of a badly clipped take at once: a minute at
  48 kHz with 22 % of its samples clipped takes 0.32 s instead of 0.84.
- `spectral_enhance` with `spectral_gate`, at a rate of a few hertz, smooths over the bins
  there are and not over hundreds of thousands past them: 160,000 samples at 1 Hz take
  0.05 s instead of 8.8.
- `csii`, `reverb` and the channel of `Synthesizer` no longer take memory by the rate a
  header gives, however short the clip.

The times are from an Intel Core i5-13600K under Windows 11 with Python 3.13.9,
numpy 2.5.5 and scipy 1.18.1, each the middle of five runs.

### Fixed

- A file kudio saves takes the place of the old one only when it is whole. A full disk,
  or a program that was stopped, left half a file or an empty one where the old one had
  been. That goes for `save_labels`, `save_manifest`, `write_config`, `save_rows`,
  `Standardizer.save`, `Recorder.save`, `data2xlsx` and `kudio score --bib`; `save_wave`
  did so already. A link stays a link, and the file keeps its permissions and its
  group. It belongs to whoever saved it, unless that was root, and a hard link to the old
  one keeps the old content. All but `Recorder.save` and `save_wave` also wait until the
  new file is on the disk, so that a label file of a hundred lines takes 1.9 ms to save
  instead of 0.5.

## [5.3.0] - 2026-12-27

### Added

- `enhance_folder` takes `jobs`, the files denoised at once, each in a process of
  its own, and `kudio enhance --recursive` takes `--jobs`. The files hold the same
  samples as with 1, the default, and their names, the failures, the warnings, the
  calls of `progress` and the order of them all are the same too. Not so for a module
  the method imports only as it runs: each process that imports it gives the
  warnings of its import, so a call can give them though an earlier call did, under
  `always` once from each process, and where a file is done again in the calling
  process a warning of that module can come twice under `default`. The processes need
  about 0.8 s before the first file is done. With log-MMSE at 16 kHz, four of them and
  the BLAS threads as numpy sets them, 200 files of 10 s take 4.95 s instead of 14.66,
  2.96 times as fast, and 200 files of 3 s take 2.35 s instead of 5.45, 2.32 times. A
  few files take longer than without.
- `KUDIO_THREADS` in the environment is the most threads one call of `srmr` or
  `ncm` takes. It says nothing to the BLAS library, nor to `jobs`. Not set, a call
  takes four, or as many as the process has CPUs where those are fewer; fewer for a
  long clip, by the memory they need; and one in a process `multiprocessing`
  started, whether kudio's own worker or one of a pool of yours. Threads of your own
  are not counted, nor are processes started any other way, from several terminals,
  with `subprocess` or by a job scheduler that ties none of them to CPUs of its own:
  where several score at once, each call takes its four, and `KUDIO_THREADS=1` keeps
  them to one, as in a pool. Four such processes working out both scores finish 23 %
  sooner on four threads each than on one with clips of 10 s, and 7 % later with
  clips of 60 s; eight finish 12 % later with clips of 10 s.

For recordings too long to hold, and what goes wrong in them. `file_blocks`,
`Block`, `find_gaps`, `Gaps`, `seam_ratio` and `find_repeats` are new in 5.3, and
may still change in the next minor version:

- `file_blocks` reads a file a block at a time, where `file_load` takes 1.4 GB for
  an hour of stereo at 48 kHz. A `Block` has its `samples`, where in the file they
  are, and, with `margin=`, some of the blocks on either side. The `own` samples of
  the blocks, joined, are what `file_load(path, mono=False)` gives, to the bit.
- `find_gaps` lists the stretches of 50 ms or more where the value does not change,
  because no samples arrived or the input was driven flat. What a quiet recording in
  16 bits does by itself is kept apart, in `Gaps.unsure`, unless its noise is so faint
  that the pauses are pure 0. A `Gaps` is true when there are `spans`. `Gaps.join`
  makes what was found in blocks the same as in the whole file, and refuses blocks
  that do not overlap, because a gap across an edge would be missed. A `min_seconds`
  is 16 samples or more.
- `seam_ratio` tells how sharply the signal bends where one file takes over from
  the last. Over 2, most likely samples were lost between them or they do not belong
  together: speech at 16 kHz with nothing missing is over 2 at about four places in a
  million. Under 2 says nothing.
- `find_repeats` finds the passages that are in a list of files or arrays twice,
  sample for sample: a file under two names, a buffer written again. The memory
  grows with `min_seconds`. In a long file at 48 kHz it is 116 MB for 0.5 s, the
  default, 239 MB for 10 s, 661 MB for 30 s and 940 MB for 43.69 s. That is
  2,097,152 samples, the most it takes; the least is 128.
- `AudioInfo.missing_seconds` is how much shorter a file is than its header says: 0.0
  for a whole WAV, RF64, AIFF, AU or MP3 with a count of its frames, and for a FLAC
  once its samples were read; None where that cannot be told, as of an Ogg or a CAF.

### Changed

What a file gives, for whoever comes from 5.2.0. A whole one with sound in it gives the
same samples, but for some MP3 files, and some WAV and AIFF files of more than 2 GB that
a program wrote to a pipe:

- `frames` and `duration` of `audio_info` are what is in the file. For an MP3 that
  was cut short they were what its header says. That is now `duration +
  missing_seconds`, and a little too long, because some of the silence the encoder
  puts around the sound is in it: at 8 kHz up to 0.15 s, or 0.22 s with
  `peak=False`, and half of that at the most from 16 kHz on. For an MP3 without a
  count of its frames they were a guess.
- `audio_info(path, peak=False)` goes through the whole of an MP3 to count its frames,
  and decodes a FLAC that gives no length. It looked at the header only, and for any
  other file soundfile reads it still does. An MP3 of 5 minutes, stereo at 44.1 kHz
  and 112 kbit/s, takes 4.7 ms instead of 0.3, one of an hour 50 ms instead of 0.4,
  and a folder with 200 of 5 minutes 0.96 s instead of 0.05. That is with the files
  in the system's cache: the first time the whole of each comes off the disk, and a
  slow one or a network drive takes as long over it as over reading the file.
- An MP3 is read to its end, so some come out longer: one without a count of its
  frames, which stopped where the guess did; on Windows one of more than 932,067
  frames, 6.8 h at 44.1 kHz and 9.3 h at 16, whose count was guessed as well, whatever
  its header says; and several put one behind the other, of which only the first was
  read. One from an encoder that was stopped, with a count of 0 in its header, also
  begins earlier, by 529 samples in those I made with ffmpeg, since the encoder's
  delay is now taken off. MP3 files of different rates, or one mono and one stereo,
  are still read only as far as the first goes, without a warning.
- More files that are shorter than their header says give the warning a WAV gave:
  RF64, AIFF, AU, a WAV of 2 GB or more by its header, and an MP3. Where warnings
  are errors, that stops the program.

Refused now:

- `audio_info(path, peak=False)` refuses a FLAC that gives no length and cannot be
  decoded. It gave 2^63 - 1 frames.
- With soundfile 0.12.1, `file_load(path, sr=...)` refuses a FLAC whose damaged
  header gives it nothing to read, as it did without `sr`. It gave 0 samples and no
  warning.

What takes less time:

- `srmr` and `ncm` work on their bands on several threads. On four, a clip of 10 s
  at 16 kHz takes `srmr` 223 ms instead of 549, 2.46 times as fast, and `ncm` 173
  instead of 556, 3.22 times; one of 60 s takes them 1.85 s instead of 4.30, 2.33
  times, and 2.12 instead of 5.08, 2.39 times. With Python 3.9.13, numpy 1.24.4
  and scipy 1.10.1 it is 1.94 and 1.36 times for `srmr`, 1.94 and 1.26 for `ncm`.
  These clips are 1,005 samples longer than 10 and 60 s: few recordings last a whole
  number of seconds, and a whole number is the length an FFT likes best. The BLAS
  threads are as numpy sets them. The scores are 5.2.0's to the bit. On a long clip
  the threads past the first take up to about 1 GB more.
- `Synthesizer.syn` and `syn_extra_mode` no longer read a noise again for every
  file made with it. The noises that fit stay in memory, up to 256 MB for the run,
  which the processes of a pool share out; of the noises that do not fit, and of
  the clean files, the one read last stays. The samples written are the same. What
  goes is the reading and the resampling, so long noises and noises at another rate
  gain the most: on one thread, sixty files of 3 s at 16 kHz made with three noises
  of three minutes take 604 ms instead of 3,716 where the noises are at 48 kHz, and
  451 instead of 828 where they are at 16. With noises of ten seconds it is 445
  instead of 618 at 48 kHz, and as long as before at 16. Under an `always` filter a
  warning about an input file now comes each time the file is read, not for each
  file made from it.
- `sdr` and `bss_eval` work out each projection of BSS Eval once. With a single
  source the projection onto it is the one onto all of them, and with several an
  estimate's projection onto all is the same whichever source it is scored
  against, and so is the mixture's. `score` with both `stoi` and `estoi` cuts the
  pair into their segments once. At 16 kHz, ten seconds and one BLAS thread, `sdr`
  is 1.71 times as fast, `bss_eval` on two sources 1.51, `score` with `stoi` and
  `estoi` 1.47, and `score` as it comes, with pesq installed, 1.28. Scores, warnings
  and errors are 5.2.0's, the scores to the bit.
- `mcd` analyses its frames 32 at a time instead of 2,048, so that what its matrix
  products read and write stays in the processor's cache. With the BLAS threads as
  numpy sets them, ten seconds are 1.47 times as fast at 16 kHz and 1.28 at 48;
  one second at 16 kHz takes as long as before. Products of another size are rounded
  otherwise, so a score can differ from 5.2.0's in its last digits: by 7.1e-15 dB
  at the most in the pairs tried.

The times are from an Intel Core i5-13600K under Windows 11 with Python 3.13.9,
numpy 2.5.5 and scipy 1.18.1 where no others are named, each the middle of
several runs: eleven for the Synthesizer, seven for `audio_info`, for `srmr` and
`ncm` and for `sdr` and the rest of its entry, five for `enhance_folder` and `mcd`.

### Fixed

- Two calls of `score_dataset` with `jobs` above 1 that overlapped, on two threads,
  could leave `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` set
  for the rest of the process: the second took what the first had set for what had
  been there, and put that back. Calls now take turns at setting them, and do so only
  while their workers start.
- Files `file_load` refused are read: a FLAC without a length, as an encoder writes
  it to a pipe; one with fewer samples than its header says, with a warning, though
  not one cut in the middle of a frame where soundfile brings libsndfile 1.2.2; a CAF
  ffmpeg wrote to a pipe; DWVW in an AIFF; GSM 6.10 in a WAV when asked for another
  rate; and an MP3 with a hole in it, up to the hole, with a warning.
- With soundfile 0.12.1, which has libsndfile 1.2.0, an Ogg that was cut short was
  refused by `file_load`, and `audio_info` never came back from one. It is read as
  far as it goes, as with later versions. There is no warning, because an Ogg does
  not say how long it is.
- An RF64, AIFF, AU or CAF from a recorder that stopped before it could write the
  length into its header is read to its end, with a warning, as a WAV was. It gave
  0 samples without a word, or was refused. An AU that gives a length of 2 GB or
  more is read as well, where it gave 0 samples.
- A WAV of PCM or float whose header gives 0 or 0xFFFFFFFF for the length is read to
  its end past 4 GB too, and a WAV or AIFF that sox wrote to a pipe past 2 GB. The
  reading stopped there, and nothing said that there was more. `audio_info` calls
  such a WAV of more than 4 GB an RF64, after the header it is read with.
- `save_wave` writes a long Ogg Vorbis. On Windows 12 s at 44.1 kHz ended the program
  with Python 3.9, and 18 s with 3.13, without an error. More than 262,144 samples
  a channel, 5.9 s, are now written in parts. That may change the first 256 of them,
  by less than the encoding does.
- A whole WAV of 24 bits or six channels whose header has the length some programs
  leave when they write to a pipe, 0x7FFFF000 rounded down to a whole frame, is no
  longer said to be cut short.
- An empty WAV with a LIST chunk behind it has 0 samples. The chunk was read as
  sound, with a warning: 17 samples of noise where it held the name of a program.
- `audio_info` reads 2^20 samples at a time over all channels, where it was 2^20 for
  each of them. An MP3 of 40 KB whose header says five hours is no longer given the
  memory for five hours.

## [5.2.0] - 2026-12-16

### Added

- `pip install "kudio[fast]"` adds kudio-fast 0.2.x, compiled loops for the
  enhancement, the error rates, `min_cllr` and `f0`. kudio uses it when it is
  installed and keeps every check and refusal its own. The extra asks for it
  where it has wheels, for CPython on Windows x64 and on glibc Linux x86_64 and
  aarch64. Elsewhere, macOS included, the command installs kudio alone, without
  an error, and the loops run in Python as they do without it;
  `pip install kudio-fast` builds it there from source, which needs Rust. The
  extra cannot tell musl Linux on those two processors, a 32-bit Python on 64-bit
  Windows or Linux, or the free-threaded CPython 3.14 from what has a wheel, and
  builds it there too. The times below are from an Intel Core i5-13600K under
  Windows 11 with Python 3.13.9, numpy 2.5.5 and scipy 1.18.1.
- With kudio-fast, the enhancement that goes frame by frame runs compiled: the
  `mcra`, `minimum` and `initial` trackers, the four decision-directed rules,
  `specsub`, `multiband`, the frames of `StreamEnhancer` and those of
  `trad_enhance`. On ten seconds at 16 kHz, `spectral_enhance` with log-MMSE
  takes 25 ms instead of 54, `StreamEnhancer` in 10 ms blocks 26 ms instead of 80
  and `trad_enhance` 7.4 ms instead of 47.
  The offline paths give the same results to the bit except `mmse_stsa`, which,
  like the stream and `trad_enhance`, comes within one float32 ulp of each
  sample, apart from rounding noise under 1e-15 of the clip's peak; so do
  `logmmse`, `omlsa` and `multiband` where numpy or scipy compute exp, log10 or
  power otherwise than the C library, as numpy does on processors with AVX-512
  and the Windows wheels of scipy 1.13 and 1.10 do for E1. `docs/validation.md`
  has the comparison. A `StreamEnhancer` copies and pickles as it does without
  kudio-fast (one running `omlsa` copies but, as in 5.0.1, does not pickle
  either way), part way through a stream too, and on the same machine the copy
  goes on to the bit as the original would. One pickled while kudio-fast ran its
  frames works only where kudio-fast is installed and kudio is 5.2 or later;
  kudio 5.0.1 loads it but stops with a TypeError at its next whole frame or
  `flush()`. One pickled by an earlier 5.x has no core of its own and goes on in
  Python, kudio-fast installed or not, until its own `reset()`.
- With kudio-fast, `wer`, `cer`, `word_errors` and `char_errors` fill their
  edit-distance tables compiled. The checks, the splitting into words or
  characters and the counting stay in kudio, and the counts are the same: they
  are whole numbers. With the usual desktop programs open, the middle of three
  runs: `wer` takes 9.7 ms instead of 108 for 100 pairs of 300 words and 4.1 ms
  instead of 8.0 for 2,000 pairs of 12, and `word_errors` called on those 2,000
  one at a time 6.3 ms instead of 8.5. A pair with a single token left to align
  on one side stays in Python, which is as fast there.
- With kudio-fast, `min_cllr` pools its blocks compiled. The sort and the ties
  stay in numpy, and the value is the same to the bit: the blocks are whole
  numbers. On one thread, the middle of five runs, 55,000 trials take 4.4 ms
  instead of 11.4 and 1,000 take 0.056 ms instead of 0.176.
- With kudio-fast, `f0` searches for the likeliest course through the frames
  compiled, and the pitch, the voicing and the probability are the same to the
  bit. How likely each pitch is in each frame is still worked out in numpy. At
  16 kHz, timed as `min_cllr` is, ten seconds of clean voice take 62 ms instead
  of 100 and a minute 309 instead of 534. Ten seconds of the same voice under
  white noise at 5 dB SNR gain less, 108 ms instead of 141: noise leaves more
  troughs in a frame to weigh, and over half of that call is the part that stays
  in numpy.
- `use_fast('auto' | 'off' | 'require')` chooses whether kudio hands those
  loops to kudio-fast, for the whole process and the worker processes kudio
  starts; `KUDIO_FAST` in the environment does the same where nothing was given
  in code, and takes `auto`, `off`, `0` and `require` (anything else, `1`
  included, is a `ValueError`). `off` is kudio's own Python, to the bit.
  `require` stops with a `DependencyError` where kudio-fast cannot be used, and
  with a `FeatureError` from a call that would go to Python, one given a
  setting as a numpy scalar say, where `auto` runs it in Python. Calls with no
  compiled loop run in Python under every mode. `spectral_enhance`,
  `estimate_noise_psd`, `trad_enhance`, the four functions of the error rates,
  `min_cllr` and `f0` look on every call, a `StreamEnhancer` when it is made and
  on `reset()`; a copy, or a stream read back from a pickle, keeps the loops of
  the one it came from until its own `reset()`, whatever the mode.
- `fast_info()` gives the mode in force and whether kudio-fast can be used, its
  version, and why not: `'not installed'`, `'no compiled module'`,
  `'does not import'` or `'other interface'`. `StreamEnhancer.backend` says
  which runs a stream's frames, and `kudio --version` prints a second line on
  kudio-fast. A kudio-fast that is installed and does not import, or is of
  another interface, gets one warning in the log, and kudio goes on in Python;
  a build of kudio-fast without its compiled loops, a pure-Python wheel, is left
  out without one.
- `DependencyError` takes `needs=`, the versions that will do, and `found=`, the
  one installed where it is none of them.

### Changed

- Where kudio-fast is not installed, looking for it makes each call of `wer`,
  `cer`, `word_errors` and `char_errors` about a microsecond longer and of
  `min_cllr` about three; `f0` takes as long as it did.

### Fixed

- From 5.2, a `StreamEnhancer` pickled by an earlier release of the same major
  version loads and goes on; the other way round is not promised. One pickled by
  5.0.0 loads in 5.0.1 but stops with an AttributeError the first time it has
  audio to give back, `reset()` or not: 5.0.1 divides by the window overlap at
  each position of the hop and looks for it on the stream. From 5.2 that overlap
  is worked out from the stream's own window when it loads, and a stream pickled
  by 5.0.0 or 5.0.1 goes on by 5.2's arithmetic, as a new stream running in
  Python would fed the same audio from the start. 5.0.0 divided each sample by
  its overlap or by one number for the whole hop, whichever was larger. Where
  the window's squares did not overlap to a constant, about half of each hop
  fell short of that number, which left a ripple at the hop rate; a stream it
  pickled goes on without it.

## [5.0.1] - 2026-12-04

### Added

- `rt60(band=(low, high))` measures one band. It pads the response and filters
  it with `band_filter`'s zero-phase Butterworth band-pass inside, which keeps
  the filter's ringing ahead of the direct sound; a response filtered from its
  peak beforehand has the peak's mirror image folded in front of it, and its EDT
  and DRR come out far off. In a band the DRR takes the direct sound of the
  whole band, and the docstring gives how close each octave reads on a room
  whose figures are known.
- `Reverberation.tail_db` is how far the T30 line, carried on, has fallen by the
  last sample of the response. Under `MIN_TAIL_DB`, 45 dB, `reliable()` says
  False, and with a straight fit `rt60` warns that the response was cut off
  while it still rang, which leaves T30 short. A whole response sunk in a noise
  floor falls little too, 18 to 23 dB in 48 rooms over floors 40 to 60 dB down,
  with a fit under 0.9, and gets no such warning. `summary()` holds `tail_db`
  too, so a CSV of rooms, read with the fit, shows which responses were cut
  short.

### Changed

- `rt60` counts C50 and C80 from the onset, the arrival of the direct sound and
  ISO 3382-1's t = 0: the first sample within 20 dB of the peak, where T30 and
  EDT start too. 5.0.0 counted them from the peak, so a response whose onset
  comes before its peak reads otherwise than in 5.0.0, in the whole band too;
  one whose direct sound arrives in a single sample, as `rir` makes it, reads
  the same. The noisy speech of the rooms guide, which is no response, reads
  12.7 dB lower.

### Fixed

- `StreamRecorder`, `LocalStreamReader` and `CheckDevice.input_device` given a
  sample rate the device refuses raise a `DeviceError` that names the device
  and the rate, as `record()` and `Recorder` do, instead of opening the device
  at another rate. With no rate given, the rate is the first of 16000, 22050
  and 44100 Hz the device takes, else its own default.
- The docstrings of `StreamRecorder` and `LocalStreamReader` say which input
  they take when given none: the system's default input, or with none, the
  last input that opens and starts.

Files:

- `save_wave` leaves the file at the path as it was whenever it refuses or
  fails, SVX, MPC2K and SD2 included, which libsndfile writes by name. It reads
  every file it writes back, and refuses a header that holds another rate than
  the clip's (96 kHz in SVX came back as 30464 Hz), fewer frames or other
  channels than were written, and samples libsndfile wrote wrong: some SDS and
  PAF subtypes, and ALAC with loud noise, which its encoder writes wrong in
  whole packets, ALAC_32 even on one channel and ALAC_20 and ALAC_24 on two or
  more; the message then suggests ALAC_16, or FLAC or WAV with PCM_24. DWVW,
  which libsndfile writes and cannot read back, is refused in any container
  before anything is written, RAW included.
- `save_wave` writes PCM_32 from float64 and int32 input with all 32 bits, and
  ALAC_32 too where libsndfile writes it right.
  Given no `subtype`, `.ogg` and `.mp3` get their own codec, so the commands
  with no `--subtype` write them; a subtype the container does not hold, and a
  path that is a folder, are refused with the reason.
- A file named as a format soundfile reads (`.wav`, `.flac`, ...) that is not
  one is refused with soundfile's reason, not with a hint to install ffmpeg,
  and a text file named `.au` or `.snd` for want of a header, not read as
  8 kHz mu-law.
- `audio_info` and `kudio info` read the encodings libsndfile cannot seek in,
  GSM 6.10 and NMS ADPCM in WAV, G.721 in AU and DPCM in XI, as `file_load`
  does, and refuse an empty path.
- `convert_folder` and `enhance_folder` refuse to write into the folder they
  read from, also when `dst` leads there through a link. With `dst` inside the
  folder `src`, neither reads what is in `dst`, so a second run does not take
  the first one's output for input; `enhance_folder` still takes files named
  one by one, so a list of files with their own folder as `dst` and
  `overwrite=True` denoises them in place.
- `convert_folder` and `enhance_folder` say that a `src` that is not there does
  not exist, and `load_waves` and `copy_waves` refuse an input in which they
  find nothing with an `AudioIOError`; `copy_waves` then makes no folder.
- Walking a folder, `check_input`, `load_waves`, `copy_waves`,
  `convert_folder`, `enhance_folder`, `Synthesizer` and the command line skip
  files whose names start with a dot, such as the `._take.wav` macOS leaves
  beside each file it copies to a USB drive. A file named on its own or in a
  list is still taken.
- `Synthesizer` with `out_path` inside the clean or the noise folder does not
  take the mixes of an earlier run for input.
- `file_load`, `audio_info`, `kudio info`, `convert_folder` and `Synthesizer`
  read a WAV whose header gives the length of its samples as 0 to the end of
  the file, with a warning that says how much was read. A recorder that stopped
  before it could go back to its header leaves such a file.
- `save_wave` writes beside the file under a name such as
  `.kudio-take.wav.3f2a9c01.tmp`, which says whose it is if a killed process
  leaves it behind, and under a name as short as the file's own where that one
  would make the path too long, so a path the file fits in takes its temporary
  one too.
- `load_wave` given a single path reads it as one file, and refuses `num` with
  it: `num` picks one file of a list.
- `save_wave` given more channels than libsndfile writes in a format says
  which format, subtype and count it was and how many the format takes: "does
  not write FLAC PCM_16 with 9 channels; it writes it with up to 8 channels",
  where libsndfile says only "Format not recognised".
- `save_wave` refuses OGG Vorbis with 256 channels or more, or at a rate above
  200000 Hz, before it writes anything. libsndfile does not refuse those: it
  crashes the Python process.
- A path given as `''` is refused by every function that takes a path, with
  "(the path is empty)", and by every path option of the command line, with
  exit 2 and nothing written. `''` was read as the working folder:
  `enhance_folder(src, '')` wrote into it, and `kudio synth --out ''` emptied
  the folder `mixed`.
- `save_wave` warns when it clips samples past full scale into a fixed-point
  subtype, ALAC included, with the count and the highest sample; it clipped
  them without a word. `convert_folder`, `enhance_folder` and `save_spectrogram_as_wave` give
  that warning in their own names, and `Synthesizer` gives one for the whole
  run, with the files in `.clipped`.

Transforms and enhancement:

- `spectral_enhance`, `trad_enhance` and `denoise_spec2wav` pad the end of the
  clip until every sample is under full window overlap and cut back after, so
  the last samples come back processed, not as zeros. `STFT.synthesise(length=)`
  and `spectrogram_to_waveform` warn, with the count, when asked for samples no
  window covers, and `spectrogram_to_waveform` and `STFT.inverse` refuse a
  geometry whose windows leave gaps, as `STFT.synthesise` does.
- `StreamEnhancer` divides by the window overlap of its own window and hop at
  each position of the hop, so a gain of 1 gives the input back at any hop the
  window allows. The first `n_fft - hop_length` samples fade in, and its
  docstring says how far the stream is from `spectral_enhance`, and why.
- `make_gain_rule` and `DecisionDirected` check their settings as
  `spectral_enhance` does.
- `STFT`, `SpectrogramStream` and `StreamEnhancer` check the window name when
  they are made.
- `waveform_to_spectrogram`, `STFT.forward` and `analyse`, `melspectrogram`,
  `spectrogram_to_waveform` and `mfcc` refuse an empty clip, where `mfcc` gave
  one frame of -1131.
- `map_waves` refuses a `chunksize` that is not a whole number of 1 or more,
  which with several workers gave an empty list.
- `logspec_from_files(sequence=True)` refuses files of different lengths with
  a `FeatureError` that names the file and both frame counts, as
  `mfcc_from_files` does, instead of numpy's error from stacking them.
- `vad` refuses a `band` whose upper edge is above half the rate.
- `logspec_from_files` and `mfcc_from_files` refuse a file at another rate than
  the first, naming both rates: a frequency bin is another frequency at another
  rate.
- `STFT.forward`, `waveform_to_spectrogram`, `melspectrogram`, `mfcc`,
  `spectral_enhance` and `f0` refuse float32 samples so large that the power of
  a frame is past what float32 holds, and `add_noise_snr` a clip whose power
  float64 cannot hold, rather than give inf or NaN; a noise of any finite size
  it scales down to its peak first and mixes at the SNR asked for.
  `STFT.analyse`, which works out no power, refuses only samples whose frame
  spectrum float32 cannot hold, from about 6.6e35 with `n_fft=512`.
- Samples far past ±1 are refused, with how high they go and what cannot hold
  them, by the functions that work in float32 or give float32 back, past
  3.4e38, and by those that square them, where a square or a sum of squares is
  past what float64 holds, `vad`, `loudness`, `rt60` and `align` among them.
  `f0`, `resample` and `save_wave` called such samples not finite, which
  `resample` says of NaN and inf alone, and `melspectrogram` and `apply_rir`
  gave NaN or inf; `vad` found no speech, `loudness` read -inf,
  `normalize_lufs` gave the clip back as it was and `align` said the two did
  not look like one recording. `gain`, `random_gain`,
  `normalize`, `normalize_lufs`, `match_loudness`, `crossfade` and `splice`
  refuse a float32 clip whose result float32 cannot hold, where `gain` and
  `normalize` gave inf, and `AudioDataManager.play_audio` a volume that would
  take it there.
- Float32 input near 3.4e38, finite but with sums float32 cannot hold, is
  worked out in float64 and given back in float32: `Standardizer.fit`,
  `transform` and `inverse`, the mean `spec_augment` masks with, and
  `wavelet_low_pass_filter`, which gave inf or NaN. `Standardizer.fit` refuses
  features past 3.4e38, and `wavelet_low_pass_filter` samples whose filtered
  result is. `telephone` refuses in its own name a clip under 3.4e38 that its
  band filter and resampler take past it, and `apply_rir` a clip and a
  response, finite each, whose convolution is past float64, where all of it
  came back NaN; with `normalise`, the default, it scales the response to its
  peak first.
- `DecisionDirected` refuses a `gain_fn` it cannot call when it is made, and
  `convert_folder` and `enhance_folder` a `progress` they cannot call before
  they write a file.
- `spec_augment` gives an empty spectrogram back as it is, and `reverse` never
  returns the caller's memory.
- `vad`, `vad_frames`, `vad_split`, `vad_trim` and `speech_ratio` take each
  frame's own mean out before they measure its level, flatness and zero
  crossings, so a DC offset is not taken for level: a clip offset by 0.03 gives
  the spans it gives without the offset.
- They warn when they find no speech in a clip with no quiet part to take a
  floor from, a held vowel or speech cut to the words, and name
  `threshold_db=-inf`, which judges each frame on the flatness test alone. A
  steady hum or fan, which that test takes for harmonic too, warns as well.

Metrics:

- `mcd` with a silent reference and `si_sdr` with a constant output score nan
  with a warning, not 0 dB.
- `AudioEvaluate.get_df` takes the Baseline over every noisy file and each
  method over the files it scored, whatever order `eval()` ran in, and warns
  when the rows were not scored on the same files.
- STOI and ESTOI at a rate that is not whole raise a `ValueError` naming the
  metric.
- `find_delay` warns about a pair of unequal length whose shorter signal is
  under 3 s, where the peak of the cross-correlation can fall on a loud passage
  of the longer one; its docstring gives the error rates measured on recorded
  speech.
- The SIIB docstrings give the shortest pair it scores, 87401 samples at
  16 kHz (5.4626 s).
- `composite` checks the pair before it asks for `pesq`.
- `true_peak` oversamples by 48 times at most, which takes 4 kHz to 192 kHz,
  and refuses an `oversample` above 48: a rate given in kHz, 16 for 16000,
  would have taken it 12,000 times up.
- Called from several threads at once, kudio keeps each call's warnings with
  it: no function but the command line's touches the warning filters, so
  `c_primary` and `score_dataset` hear only their own call's warnings, and a
  warning shows as the caller's filters say, by default once from a line of
  code. `score_dataset`'s notes hold the warnings kudio gave in that call; a
  warning from another package goes to the caller as it would.
- `load_rttm` gives `{}`, with a warning, for a file with no `SPEAKER` line,
  and reads a `SPEAKER` line up to its 8th field, the speaker; one of 7 fields
  or fewer is refused with a message that says so.

Rooms, editing and datasets:

- `rir` warns, with the DRR `rt60` will read, when a sample of its tail is as
  large as the direct sound; `seconds=` too short for the DRR asked for is
  refused for that reason, with the length it takes.
- `apply_rir` refuses an impulse response of zeros.
- `Reverberation.reliable(edt_ratio=)` takes a factor of 1 or more.
- `rt60` and `kudio room` say so when a DRR of 35 dB or more leaves no decay to
  time, and print a ratio that rounds to zero as +0.0, not -0.0.
- `crossfade` and `splice` warn when the overlap is longer than a part and
  shrink it to the part, and check `duration` and `shape` with an empty part
  too.
- `add_noise_snr` warns on digital silence, and `Synthesizer` names the silent
  clean file it cannot set an SNR with.
- `loudness_range` under 3 s raises a `FeatureError` naming itself, the length
  it needs and the length it got.
- `syn_extra_mode` keeps its first stage's mixtures in `out_path/NOISE_MIX/`,
  and a row it returns made from one names the file there as its noise. The
  path was a file in a temporary folder, deleted before the call returned.
- `add_noise_snr` and `Synthesizer` loop a noise shorter than the clean signal
  from a sample the seed draws, each seam an equal-power crossfade: 160 samples
  in `add_noise_snr`, 10 ms in `Synthesizer`. The loop started at sample 0
  whatever the seed.

Messages and the command line:

- Refusals name the function that was called, not one it calls inside, and
  `score()` does so when a metric it runs refuses the rate.
- Every message that checks an argument or a value starts with that name and a
  colon, `find_delay(): ...`, the ones a check shared by several functions
  gives included. `DatasetScore.save_rows` names itself, not `score_dataset`.
  Warnings start with the name of the function called as well, `align(): ...`
  for one `find_delay` gives inside it, and `score(): stoi: ...` for a metric
  `score` or `eval_metrics` runs, and so do the `RuntimeError`s of
  `AudioBuffer` and `FetchBuffer`. `spectral_enhance`, `StreamEnhancer` and
  `enhance_folder` name a setting in `noise_kwargs` as `noise_kwargs['window']`.
- `Standardizer.load` given a file that is not the `.npz` `Standardizer.save`
  writes says so, and `write_config` makes the folder it writes into.
- Every refusal of `AudioDataManager` starts with `AudioDataManager.<method>()`.
  `add_wave` checks a clip as `add_new_file` does. It, `add_sr`, `add_ch` and
  `add_dir` give a name that is not there the same `KeyError`, `no clip named
  'nope'; add_new_file makes one`, and the manager's `play_audio` takes a
  volume that is a finite number.
- Every function that takes a path refuses an integer, `True` and `False`
  included, with a `TypeError` naming the function and what it takes, and
  leaves a descriptor of that number as it was: `load_manifest(3)` read the
  file the caller had open on descriptor 3, and closed it. Any `os.PathLike` is
  taken as the path it gives, an `os.scandir` entry included, and so is a list
  or tuple of them: `file_load` and `convert_folder` refused one, and
  `check_input` put it among the files it could not use.
- Memory that runs out is Python's own `MemoryError` everywhere, where
  `file_load` said `Could not load audio file: take.wav (Unable to allocate
  ...)`; `convert_folder`, `enhance_folder`, `score_dataset` and
  `compare_enhancers` do not count it as one item's failure, as
  `convert_folder` did.
- `normalize_lufs` and `match_loudness` given a clip too short to measure say
  `normalize_lufs(): loudness() needs at least 0.400 s ...`, so a script that
  picks those files out of `convert_folder(lufs=)`'s failures by the words
  `loudness() needs at least` still finds them.
- A label file, manifest, RTTM, `Standardizer` file, config or score rows that
  cannot be read or written are said as an audio file is, `Could not write
  label file: x.json (it is a folder, not a file)`, with an `IsADirectoryError`
  or a `PermissionError`, not in the operating system's words. An output
  folder that is a file, and an output path below a file (`notes/out.wav` with
  `notes` a file), are refused before anything is written: by `save_wave`,
  `check_file`, `copy_waves`, `convert_folder`, `enhance_folder`,
  `Synthesizer.syn` and the writers of label, row and statistics files. And
  `save_labels` given something that is not a `kudio.Label` raises a
  `TypeError` naming it.
- `kudio compare` exits 1 when a method failed. An error exits 2 with `-v` as
  without it, and an output option given a file where it needs a folder, or a
  folder where it needs a file, is refused before anything runs.
- An error a command did not see coming exits 2 on one line that gives its
  type, `kudio info: RuntimeError: ...`; running out of memory in Python exits 2
  with the size of the file and about how much memory the command takes for it,
  for `convert` about 7 times what it writes, one channel at `--rate`, or what
  reading the file and mixing its channels to one take where that is more. So
  does running out while it reads the file, which gave `Could not load audio
  file`; Ctrl+C exits 130. Every error line starts with `kudio COMMAND: `, the
  command line's own refusals included. Memory that runs out inside OpenBLAS
  ends the process there and then, with exit 1 and `OpenBLAS error` on standard
  error, before kudio hears of it. `pitch`, `vad` and `align` refuse an output
  path below a file before they work anything out.

### Documentation

- Every guide page opens with *When to use it*, its functions by job, and ends
  with *Limits and errors*, what they refuse or warn about, and *Further
  reading*.
- The README is shorter and points to the site for the rest, and
  `README.zh-TW.md` is the same in Traditional Chinese.
- The command line page says what each output does to a file already there,
  and leaves out `vad --labels`, `convert --peak` and `synth --subtype` and
  `--rate`, which the commands do not have.
- The enhancement guide's table of where denoising does not help comes from
  `tools/validation/enhancement_gains.py`, and the sentence under it says when
  it holds: over MCRA, on a clip with few pauses.
- Getting started gives the two rules a message follows: an argument check
  starts with the name of the function called, and a file that cannot be
  found, read or written is named with the reason.
- Docstrings give each parameter, what comes back and what is raised, and the
  examples in them run as written; the ones that need a sound device,
  `kudio[pesq]` or a DNSMOS model are marked to skip. The fields of a result
  record are in its docstring, so `help()` shows them as the site does.
- `kudio --help` and each command's `--help` say what the command line page
  says, and when the command exits 1.
- Getting started says which objects and functions are not for two threads at
  once.
- The docstrings of the transforms say which type they return for which input,
  and the MMSE-STSA gain's where it hands over to the Wiener gain.
- `telephone`'s docstring says at which rates and with which codec
  `audio_report` flags its output as band-limited, and the rooms and channels
  guide gives the edges.
- Docstrings say what `save_spectrogram_as_wave`'s `wave_out_dir`,
  `syn_extra_mode`'s `_n0` copies, `AudioDataManager`, `denoise_spec2wav`,
  `enhance_folder`'s keywords and `Synthesizer`'s guard on emptying a folder
  do. The validation page compares `loudness` with pyloudnorm, and the features
  guide gives the round-trip error measured in float32.
- Every number on the validation page can be worked out again: those of the
  PyWavelets and mir_eval tables, and of the pystoi table but its two rows of
  20 calls, by `tests/test_against_*.py`, and the rest by a script in
  `tools/validation/`, `loudness.py` and `stoi.py` among them. The scripts exit
  as the command line does: 0 when every difference is within its tolerance, 1 when
  one is past it, 2 when there is nothing to compare or an error stops them,
  130 on Ctrl+C.

## [5.0.0] - 2026-11-28

kudio reads, writes, measures and enhances speech audio, on Python 3.9 and
later.

- The core install is numpy 1.24, scipy 1.10, soundfile 0.12, soxr 0.3.2,
  PyYAML 6.0 and tqdm 4.60 or later.
- kudio computes its spectral and pitch analysis itself, on librosa's
  conventions: the short-time transform and its inverse, mel filters, mel
  spectrograms and MFCC, cutting at silence, pYIN and resampling through soxr.
  The results are librosa's to the bit except where
  [the validation page](https://recklight.github.io/Kudio/validation/#kudio-and-librosa)
  lists a difference on purpose: the length of a clip resampled from the
  11025 Hz family, pYIN's search against librosa 1.0's default, and the time
  stretch and pitch shift, which are a phase vocoder of its own.
- The wavelet denoiser, BSS Eval's SDR, SIR and SAR, STOI and ESTOI, and the
  BS.1770 loudness meter are kudio's own as well.
- `tests/test_against_*.py` hold them to librosa 0.11 and 1.0, PyWavelets,
  mir_eval 0.8.2 and pystoi 0.4.1, and `test_loudness` to pyloudnorm.
  `[check]` installs these, and CI runs the comparison so that it cannot skip;
  [How the metrics are checked](https://recklight.github.io/Kudio/validation/)
  has the numbers.
- Extras:
  - `[audio]`: sounddevice, for recording, playback and the device list;
  - `[pesq]`: PESQ, which compiles;
  - `[dnsmos]`: onnxruntime;
  - `[viz]`: matplotlib;
  - `[data]`: pandas and openpyxl;
  - `[compressed]`: audioread, for m4a, aac and webm with ffmpeg;
  - `[eval]`: an empty extra, so that `pip install "kudio[eval]"`
    installs;
  - `[all]`: every one of these but `[pesq]`.
- `kudio` on the command line reads, converts, scores, enhances and
  synthesises datasets; `kudio devices` lists the sound devices by the one
  index every recording function takes.
- `kudio.cite()` gives the Zenodo concept DOI, 10.5281/zenodo.24219274.

[Unreleased]: https://github.com/recklight/Kudio/compare/v5.5.0...HEAD
[5.5.0]: https://github.com/recklight/Kudio/releases/tag/v5.5.0
[5.4.0]: https://github.com/recklight/Kudio/releases/tag/v5.4.0
[5.3.0]: https://github.com/recklight/Kudio/releases/tag/v5.3.0
[5.2.0]: https://github.com/recklight/Kudio/releases/tag/v5.2.0
[5.0.1]: https://github.com/recklight/Kudio/releases/tag/v5.0.1
[5.0.0]: https://github.com/recklight/Kudio/releases/tag/v5.0.0
