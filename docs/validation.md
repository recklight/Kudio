# How the metrics are checked

Each metric in the table below was compared with the implementation its
published numbers come from, or, where there is none, with its definition
worked out a second way; `tonal_lines`, `find_gaps`, `find_flat_tops`, `seam_ratio`,
`find_repeats`, `same_channels`, `background_noise`, `find_changes` and the band limit,
clipping count and sample grid of `audio_report` have neither and are checked on signals
whose answer is known.
The sections under the table say where each definition comes from, and the last
ones how to run the scripts in `tools/validation/`.
Differences are absolute unless marked relative.

The tests store the reference implementations' numbers for pairs of their own,
so `pytest` holds kudio to them without the references installed; SRMRToolbox's
ratios, PESQ's conformance test and pySIIB's demo figures are left to the
scripts, since their recordings are not committed.

| Metric | Compared with | Largest difference |
|---|---|---|
| `llr`, `cepstral_distance`, `wss`, `fw_segmental_snr` | pysepm_evo 0.1.1 | 1.1e-11 relative |
| `itakura_saito` | comp_is.m restated; the Itakura-Saito divergence of the two LPC spectra | 4.1e-11 relative |
| `composite` | the regression on pysepm_evo 0.1.1's parts and pesq 0.0.4 | 3.3e-11 relative |
| `lsd` | URGENT 2025's and `ssr_eval`'s definitions, restated on librosa's STFT | 1.1e-10 relative |
| `mcd` | URGENT 2025's MCD on pysptk 1.0.1 and fastdtw 0.3.4 | 7.1e-15 dB |
| `srmr` | the four ratios SRMRToolbox stores for its test recording | 4.5e-13 relative |
| `wada_snr` | the model computed another way | 2.3e-11 in the curve it reads the SNR from |
| `loudness` | BS.1770-4 worked out from its tables at 48 kHz; pyloudnorm 0.2.0 | 0 from the tables; pyloudnorm, through its filters, from 0.043 LU lower to 0.021 LU higher by the spectrum and the rate |
| `pesq` | ITU-T P.862 Annex A, conformance test 2(b) | 5.0e-4, the table's rounding |
| `dnsmos`, `dnsmos_p808` | DNS-Challenge's `dnsmos_local.py` under the packages it pins; torchmetrics 1.9.0 | 6.8e-7; 0 against torchmetrics |
| `ncm` | pysepm_evo 0.1.1; two copies of ANSI S3.5-1997's tables | 2.2e-6 at 16 kHz, 8.3e-9 at 8 kHz; none in the tables |
| `csii` | pysepm_evo 0.1.1; two copies of ANSI S3.5-1997's tables | 4.4e-16 with float64 eps added for pysepm as CSII.m adds it, 7.4e-15 without; none in the tables |
| `siib`, `siib_gauss` | both measures worked out a second way; pySIIB at commit 226c2f3; the points pySIIB's demo figures plot | at 16 kHz, SIIB^Gauss under 1e-12 relative from both, SIIB 1.4e-5 relative, the noise that breaks ties; elsewhere pySIIB's resampler, a few bit/s; all 15 points within the figures' reading, SIIB's with the pair taken to 16 kHz by pySIIB's filter |
| `wer`, `cer` | every alignment enumerated; full edit-distance tables | 0 |
| `eer`, `min_dcf`, `det_curve` | an exact sweep in fractions; scikit-learn; the VoxSRC and NIST scorers | EER: 0 against the sweep, 1.1e-16 against NIST's script, 1.9e-12 against VoxSRC's, its `brentq` tolerance; min DCF: 2.2e-16 against the sweep and scikit-learn, 1.0e-15 against VoxSRC's; the DET points 1.1e-16 |
| `cllr`, `min_cllr`, `act_dcf`, `c_primary` | 40-digit arithmetic; PYLLR's rules; scikit-learn's isotonic regression; exact fractions | 3.3e-16 bits; 2.8e-14 in the cost |
| F0 measures | mir_eval 0.8.2; a frame-by-frame count | 0 in the counts; 1.1e-16 in the rates; 6.9e-18 in FPE; 4.5e-13 cents in the RMSE |
| `der`, `jer`, `detection_error_rate` | pyannote.metrics 4.2.0; dscore's JER; a count on 1 ms frames | DER 8.9e-16 against pyannote.metrics, 5.3e-15 against the 1 ms count; JER 6.7e-16; the detection error rate 4.4e-16 |
| `pit_si_sdr`, `si_sdr_improvement`, `bss_eval`, `sdr_improvement` | torchmetrics 1.9.0; every permutation; mir_eval 0.8.2 | 8.9e-11 dB in SI-SDR; 0 for BSS Eval |
| `bootstrap_ci`, `paired_ci`, `rate_ci`, `paired_rate_ci`, `permutation_test`, `holm` | scipy's `bootstrap` and `permutation_test` (1.13.1 and 1.18.1) on the same resamples and patterns; exact fractions; the definitions restated | 0 for percentile ends read off scipy's resamples and for exact p-values, 1.0e-15 of the width against scipy 1.18.1's own ends; 2.4e-14 of the width for BCa, but where some resamples hold each item once, which kudio counts as ties with the estimate, 7.7e-2 at 5 items |
| `audio_report`'s `band_limited`, `source_rates`, `mirrored` | no implementation; 720 upsampled files, 10 codec cuts and 470 recordings of known history | at 0 and -20 dB 468 of 480 flagged, the 12 left linear interpolation by a ratio that is not a whole number; none named wrong; none of the 470 flagged |
| `tonal_lines` | no implementation; 720 sines, 90 noise clips, 40 pairs of combs | 0.162 Hz and 0.52 dB on the sines; no line in noise; 40 of 40 combs grouped right |
| `audio_report`'s `clipped_samples`, `full_scale_samples` | no implementation; 1000 smooth peaks, 409 cut sines, an overdriven voice | no smooth peak counted; every plateau of a sine driven 1.01 times or more counted in full |
| `audio_report`'s `sample_step`, `grid_bits` | no implementation; 7 known grids and 4 clips without one | 0 |
| `find_gaps` | no implementation; 200 gaps put into noise, 90 minutes of noise without one; the same files whole and in blocks | all 200 found and nothing else; none in the 90 minutes, but up to 2290 stretches in six of them are `unsure` where the noise is under half a step; 0 between blocks and whole |
| `find_flat_tops` | no implementation; the 10,802 clean clips of VoiceBank-DEMAND's training set at 16 and at 48 kHz, as they are, turned down to a peak of -30 and -39.5 dBFS, and stored at -36 and -30 dBFS and turned up to -3; 520 and 208 of them cut, turned down by 6 to 30 dB and dithered. I settled the limits on these clips, and I cut them in a program, so recordings may do worse | none is found in them as they are; of the clips turned down or up, 0.02% at the most, but for a peak of -39.5 dBFS at 48 kHz, where it is 0.34%; cut at 0.7 of the peak, 95.8% are found at 16 kHz and 99.5% at 48, and cut at 0.9, where a cut often leaves fewer than the two it takes, 25% and 79 to 88% |
| `seam_ratio` | no implementation; 6000 cuts in each of three noises, with 0, 1 and 137 samples missing; the same in speech, clean and in noise, with 0 missing at all of its 65 million places | with none missing 1.36 at the most in noise, and over 2 at 224 of the 65 million places in speech; with 137 missing over 2 in 99.7% of the seams under 200 Hz, 75.0% under 1 kHz, 30.7% in speech, none in white noise |
| `find_repeats` | no implementation; 1800 passages of exactly `min_seconds` copied from one clip into another; 2 hours of noise without a copy | all 1800 found in the right place and nothing else; none in the 2 hours |
| `same_channels` | no implementation; the six microphones of each of two meetings in the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), two by two, in 911 stretches of 30 s; 156 clips of VoiceBank-DEMAND's training set, each beside a copy that is upside down, 3 samples later, up to 20 dB softer and rounded to 16 bits by itself. I settled the limits on these recordings, so others may do worse | no two microphones told as one, and -8.9 dB left between the closest two; with the first at -35 to -60 dBFS RMS every copy is found, but for one at -80 dBFS with dither, where none is |
| `background_noise` | no implementation; 4160 clips of 26 talkers of VoiceBank-DEMAND's training set at 16 kHz with noise at 0 to 20 dB, and 720 at 48 kHz; 180 stretches of noise alone. The thresholds were settled on these. At 5 to 20 dB also 2160 clips of four other talkers and 1180 single sentences of theirs, and 672 stretches of noise alone | at 5 to 20 dB and 16 kHz a number for 83% of the clips, 0.6 dB too high on average and within 5 dB in 99.5%; of the other talkers 86% and 98.8%, and of the single sentences 57% and 93.7%, the rest too high; a number for 15 of the 180 and 22 of the 672 |
| `find_changes` | no implementation; 1344 changes put into 5.3 hours of recordings: two meetings of the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), and 26 talkers of VoiceBank-DEMAND's training set one at a time. The thresholds were chosen on the same two meetings, so others may do worse | all 624 found with one talker, within 1 s; 570 of 720 in the meetings, 91 of them more than 1 s off; told of the recordings as they are: once in 3.15 hours of the meetings, never in the other 2.18; 4 times in 6.08 hours of two meetings the thresholds were not chosen on |

## Hu and Loizou's measures and the composite

Defined by
:   Hu and Loizou 2008:[^hl08] LLR eq. 4, IS eq. 5, CEP eqs. 6-7 (eq. 7 is
    the LPC cepstrum distance of Kitawaki et al.,[^kit88] their eq. 1),
    fwSegSNR eqs. 8-9 and WSS eq. 10 (after
    Klatt[^klatt82]); the composite's regressions in Hu and Loizou 2006,[^hl06]
    Sec. 4.1. Window, eps, frame count and rounding follow Loizou's MATLAB
    files (comp_llr.m, comp_is.m, comp_cep.m, comp_wss.m, comp_fwseg.m,
    composite.m).[^l13]

## Log-spectral distance

Defined by
:   `lsd_metric` in the scoring script of URGENT 2025[^urgent]
    (`evaluation_metrics/calculate_intrusive_se_metrics.py`, last changed in
    commit 93e16aa of 2024-11-19), and `AudioMetrics.lsd` in NVSR's
    `ssr_eval`[^nvsr] (`ssr_eval/metrics.py`, last changed in commit 907395c
    of 2022-03-28), both read on 2026-11-13.

## Mel-cepstral distortion

Defined by
:   `mcd_utils.py` and `mcd_metric` of URGENT 2025's scoring script[^urgent]
    (commits c726558 and 93e16aa), which port ESPnet's MCD: SPTK's `mcep`,
    the mel-cepstral analysis of Fukada et al.,[^ftki92] and FastDTW.[^sc07]

## SRMR

Defined by
:   Falk, Zheng and Chan,[^srmr] and Santos, Senoussaoui and Falk for the
    normalised variant,[^srmrnorm] as the authors' SRMRToolbox computes them
    in `SRMR.m` (github.com/MuSAELab/SRMRToolbox, head 690bdd1 of
    2023-05-23).

## WADA-SNR

Defined by
:   Kim and Stern,[^wada] Eqs. 1, 6, 8 and 17, with speech gamma-distributed
    of shape 0.4 and the noise Gaussian.

## Loudness

Defined by
:   ITU-R BS.1770-4,[^bs1770] Annex 1. At 48 kHz its Tables 1 and 2 give the
    two filters of the K-weighting as coefficients, so the measurement can be
    worked out with nothing designed: those two biquads, 400 ms blocks every
    100 ms, the gate at -70 LKFS and the one 10 LU under the gated mean. On
    speech, noise, a 1 kHz tone at -20 dBFS and a stereo pair, `loudness` gives
    the same number to the last bit.

pyloudnorm 0.2.0 reads otherwise, through its filters, and by how much follows
the spectrum and the rate. On 175 clips at seven rates from 8 to 48 kHz (noise,
chirps, tones from 60 Hz to 3 kHz, an impulse train, a harmonic tone and a
stereo pair) it read from 0.043 LU lower to 0.021 LU higher. At 48 kHz it reads
0.041 to 0.043 LU lower on all but the low tones, 0.038 on one at 100 Hz and
0.030 at 60 Hz. At 8 kHz the gap goes both ways: 0.038 LU lower on a 3 kHz
tone, 0.005 to 0.009 lower on noise and the impulse train, and higher on the
chirps, by up to 0.005 LU, and on a 1 kHz tone, by 0.021. Put its filters in the
computation above, and cut the blocks as it cuts them, and it gives pyloudnorm's
numbers to 2.7e-15 at every rate from 8 to 96 kHz. How the blocks are cut
matters only at 11.025 kHz, where 100 ms is 1102.5 samples: pyloudnorm starts
block j at 1102.5 j rounded down and kudio every 1102 samples, which
alone moves the reading by up to 0.0015 LU. pyloudnorm's blocks, with the
tables' filters, give the tables' number to 3.6e-15 at 48 kHz. pyloudnorm
designs its high-pass from a corner frequency and a Q, at 0 dB at the top of
the band; the high-pass of Table 2 stands 0.043 dB above that there, the size
of the gap on broadband clips at 48 kHz. Why the gap moves as it does at the
lower rates I have not traced. `tools/validation/loudness.py` makes the clips
and works out every number in this section.

## DNSMOS

Defined by
:   The three models DNS-Challenge distributes, `DNSMOS/sig_bak_ovr.onnx`
    (P.835),[^dnsmos835] `pDNSMOS/sig_bak_ovr.onnx` (personalised) and
    `DNSMOS/model_v8.onnx` (P.808),[^dnsmos808] as of commit 785ab12, run as
    `DNSMOS/dnsmos_local.py` runs them (commit 6412bc5 of 2023-01-10) under
    the packages its `requirements.txt` pins: numpy 1.22.4, librosa 0.8.1 and
    onnxruntime 1.13.1.

## PESQ

Defined by
:   ITU-T P.862, with P.862.1's mapping to MOS-LQO and P.862.2's wideband
    extension.[^p862] The C code of P.862's Annex A as Amendment 2 revised it
    in 2005, version 2.0, is part of the Recommendation and takes precedence
    over the text where the two differ (A.1.1).

## NCM and CSII

Defined by
:   Ma, Hu and Loizou[^mhl09] for both, Kates and Arehart[^ka05] for CSII,
    as NCM.m and CSII.m compute them (F. Chen and P. C. Loizou, 2011 and
    2012, in the code that comes with Loizou's book[^l13]). The band tables
    are those of ANSI S3.5-1997,[^ansi] checked against the CRAN package SII
    1.3.0[^siir] and the C program of the standard's working group.[^siic]

## SIIB

Defined by
:   Van Kuyk, Kleijn and Hendriks: SIIB in their letter,[^vkh18a] Eqs. 2
    and 8 to 12, and SIIB^Gauss in their evaluation of intrusive
    measures,[^vkh18b] Sec. IV-C, with each SIIB channel's information taken
    by the second estimator of Kraskov, Stögbauer and Grassberger,[^ksg04]
    their Eq. 9.
    Where the papers leave a detail open or the code does it otherwise,
    kudio follows SIIB.m, SIIB_Gauss.m and MILCA's MIxnyn; the
    [API reference][kudio.core.siib] lists each place.

## WER and CER

Defined by
:   The Levenshtein distance between the two word or character sequences,
    every edit costing 1, and WER as Jurafsky and Martin define it on that
    distance.[^jm] A corpus is pooled as Kaldi's `compute-wer` and jiwer pool
    it.

## EER, minimum DCF and the DET curve

Defined by
:   The operating points of the DET curve;[^det] the EER by straight lines
    between successive operating points, as the VoxSRC 2020-2023 scorer and
    NIST's SRE 2016 scoring script (version 4.1, as WeSpeaker distributes
    it) read it, or by the convex hull, the ROCCH-EER of BOSARIS[^bosaris]
    (Sec. 2.6.2); the detection cost and its normalisation as NIST's
    evaluation plans define them, minDCF being the lowest normalised cost over
    all thresholds.[^nist]

## Calibration: C_llr, min C_llr, the actual DCF and C_Primary

Defined by
:   Brümmer and du Preez[^bd06] for C_llr and for min C_llr through the
    pool-adjacent-violators fit; actDCF, the cost at the threshold log(beta),
    and C_Primary, its mean at p_target 0.01 and 0.005, from NIST's SRE 2016
    plan, Sec. 3.1.[^nist]

## Diarization: DER, JER and the detection error rate

Defined by
:   DER as NIST's RT-09 plan, Sec. 6.1,[^rt09] defines it and md-eval.pl
    (version 22, as dscore carries it) scores it: the speakers mapped on all
    the time evaluated, collars of the given seconds on each side of every
    reference boundary and the overlap taken out afterwards. JER as dscore,
    the DIHARD scorer,[^dihard] computes it; the detection error rate as
    pyannote.metrics' `DetectionErrorRate`.

## F0 errors

Defined by
:   Chu and Alwan[^ca09] for GPE, VDE and FFE (eqs. 1-5), Drugman and
    Alwan[^da11] for FPE, the four cases of Rabiner et al.,[^r76] and the
    RMSE of `1200 log2(est / ref)` in cents.

## Separation: SI-SDRi, PIT and BSS Eval

Defined by
:   SI-SDR as `si_sdr` computes it, both signals taken to zero mean as
    Conv-TasNet's SI-SNR is (Luo and Mesgarani, eq. 15[^convtasnet]); the
    assignment with the highest mean SI-SDR over the sources, the criterion
    of utterance-level PIT;[^upit] SDR, SIR and SAR by BSS Eval;[^bss] and
    the improvement as the score of the estimate minus that of the mixture
    against the same source.

## Confidence intervals and the sign-flip test

Defined by
:   The percentile and BCa intervals of Efron 1987[^e87] and Efron and
    Tibshirani 1993[^et93] (Ch. 14), the acceleration from the jackknife
    over the units resampled; the cluster bootstrap, whole groups resampled
    with replacement, as Field and Welsh study it;[^fw07] error rates
    resampled as ratios of sums, as Bisani and Ney do for the WER;[^bn04]
    the sign-flip test, with Phipson and Smyth's (b + 1)/(B + 1) for
    patterns drawn at random;[^ps10] Holm's step-down adjustment.[^h79]

## Upsampling and band limits in `audio_report`

Defined by
:   kudio itself; no published test says whether a file was upsampled. An
    edge is a frequency where the Welch spectrum (8192-sample Hann segments,
    half overlapped, median-smoothed over 2% of the edge) stands at least
    20 dB higher at 0.70-0.88 of the edge than at 1.05-1.25 of it, and at
    least 40 dB higher than the median of everything from 1.05 of the edge to
    0.97 of Nyquist. The content ends at the last frequency within 10 dB of
    the band under the edge, and each common rate whose Nyquist frequency it
    ends 0.95-1.06 of is named. Linear interpolation is tested apart: by a
    whole factor, its image above the old Nyquist frequency fc stands
    `40 log10 |sin(pi (fc - x) / sr) / sin(pi (fc + x) / sr)|` dB under the
    band it mirrors, and the measured difference has to follow that curve to
    a median absolute deviation of 0.3 dB, with its median within 1 dB of it.

## Narrowband lines: `tonal_lines`

Defined by
:   kudio itself. A line is a local peak of the Welch spectrum (Hann
    segments, half overlapped, the longest power of two up to
    `sr / resolution_hz`, 5 Hz by default) standing `min_prominence_db`,
    20 dB, above the median of the 101 bins around it; its frequency and
    level are read off a parabola through the peak's three bins in dB. A comb
    is three lines or more on one unbroken run of whole multiples of a
    frequency, broken where three multiples in a row have no line, and is
    scored one for each line it explains and minus a half for each multiple
    from 1 to its highest member that has none.

## Clipping in `audio_report`

Defined by
:   kudio itself. Samples at 0.999 of full scale or more make runs, and the
    plateau of a run is its samples within 1e-4 of its top. A plateau counts
    when it is `clip_run` samples long or more, three by default, and holds
    at least twice the share of its run that a smooth peak of the same
    height keeps within 1e-4 of its top: `sqrt(1e-4 / (m - 0.999))` for a
    top at m, 0.32 at full scale, so 0.63 there. A run whose top is within
    1e-4 of 0.999 is not judged. `full_scale_samples` counts every sample at
    0.999 or more.

## The sample grid of `audio_report`

Defined by
:   kudio itself. Every finite sample is read at 24-bit resolution. When all
    of them are whole numbers there and 16 distinct values or more remain
    once the two values at full scale are left out, the step is the greatest
    common divisor of the gaps between neighbouring values; `sample_step` is
    the step as a fraction of full scale and `grid_bits` is
    `log2(2 / sample_step)`. Under 15.95 bits is a finding.

## Gaps: `find_gaps`

Defined by
:   kudio itself. A gap is `min_seconds` or more of samples with one value. It
    is held against the step of the clip, the smallest difference between two
    neighbouring samples that are not equal: the standard deviation of the
    0.1 s before the gap and that of the 0.1 s after it are taken, and where
    the lesser is a step or more the gap is in `spans`, else in `unsure`. A
    side cut short by the end of the clip, or held at one value itself, is
    left out, and where neither is left the gap is in `spans`.

`tools/validation/recording_checks.py` puts 200 gaps of 50.5 to 500 ms into
noise of 30 steps, 48 kHz and 16 bits: white, under 1 kHz and under 200 Hz. All
200 are in `spans`, and nothing else is told. Six minutes of each noise with no
gap in it give no `spans` at any of these five levels. The low ones do rest on
one value for 50 ms where they are faint, and those stretches are in `unsure`:

| Standard deviation of the noise, in steps | 0.2 | 0.3 | 0.5 | 1 | 30 |
|---|---|---|---|---|---|
| white | 0 | 0 | 0 | 0 | 0 |
| under 1 kHz | 1125 | 0 | 0 | 0 | 0 |
| under 200 Hz | 2290 | 602 | 0 | 0 | 0 |

A gap of 100 ms in white noise of one step is in `spans` 100 times out of 100,
and in noise of half a step in `unsure` 100 times out of 100. Last, 300 files
with 2498 gaps in all are read whole and in blocks of 0.3 to 4 s:
`Gaps.join` gives the same start, end, value, surroundings and step for each.

## Flat tops: `find_flat_tops`

Defined by
:   kudio itself. A flat top is three samples or more in a row, each within 2.5
    steps of 16 bits of the one before and all of them within 5, whose highest is
    within 2.5 steps of the highest sample of the clip, with the clip 40 steps or
    more under it within two samples of either end. The bottoms are held against
    the lowest sample. It takes two. Where the steps of the clip itself are larger,
    as in 8 bits, it has to fall by (4/3 (n + 3) / (n - 1))² of those on both sides of
    n samples: a round peak that rests on one step for n samples falls by
    ((n + 3) / (n - 1))² at the most.

Whatever is found in the 10,802 clean training clips of VoiceBank-DEMAND I count as
wrong, though I have not checked that none of them was clipped when it was recorded. So
many of them have any:

| Clean clips | 16 kHz | 48 kHz |
|---|---|---|
| as they are | 0 | 0 |
| turned down to a peak of -30 dBFS, in 16 bits | 1 | 1 |
| turned down to a peak of -39.5 dBFS, in 16 bits | 1 | 37 |
| stored in 16 bits at a peak of -36 dBFS, then turned up to -3 | 0 | 2 |
| stored in 16 bits at a peak of -30 dBFS, then turned up to -3 | 0 | 0 |

And so many are found of those I cut in a program, turned down by 6, 20 or 30 dB and
stored in 16 bits with triangular dither:

| Cut at, of the peak | 16 kHz, 520 clips | 48 kHz, 208 clips |
|---|---|---|
| 0.9 | 25% | 79 to 88% |
| 0.7 | 95.8% | 99.5% |
| 0.5 | 99.6% | 100% |

That is of all the clips I cut, also of those in which fewer than two places came out flat
for three samples, and there is nothing to find in them: cut at 0.9 they are 391 of the 520
and 26 of the 208. Of the others at 16 kHz 98 to 99% are found.

The limits were settled on the clips of these two tables. On recordings that had no part in
that, 1594 sentences of four other talkers of VoiceBank-DEMAND and two other meetings of the
[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), nothing is found in them as
they are, and something in 3 of 1648 copies at 48 kHz turned down by 30 dB. I cut the
sentences at 16 kHz, clean and in noise, and turned them down by 6 and 20 dB, with dither and
without: of those in which two places or more came out flat, 99.9% are found at 0.7 and 97.8%
or more at 0.9. At 48 kHz, and for 30 dB, I have only the clips of the table, on which the
limits were settled: cut at 0.9 and turned down by 30 dB, 165 of 182 are found there, 91%.
A program cuts more cleanly than a recorder, so a clip from one may do worse, and no script
of `tools/validation/` works these numbers out.

## Two channels: `same_channels`

Defined by
:   kudio itself. Two channels are one recording when, lined up by 512 samples at
    the most, and the first set to the level that leaves the least, what is left is
    40 dB or more under the second. Where every sample of both is in steps of 16
    bits, 20 dB are enough if what is left is no more than one step.

Each of two meetings of the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/),
ES2004a and IS1009a, has four headsets and two microphones on the table here. Two by two,
in stretches of 30 s, they make 911 pairs in which both can be heard, and none is told as
one recording. The closest are the two on the table, with -8.9 dB left.

The copies are of 156 clips of VoiceBank-DEMAND's training set, 104 at 16 kHz and 52 at
48: upside down, 3 samples later, as loud or 6 or 20 dB softer, each of the two rounded to
16 bits by itself, with and without dither, and the first at -35, -40, -50 or -60 dBFS RMS.
All are found but those at -80 dBFS with dither, of which none is: there the rounding is
only 16 dB under the channel.

The limits were settled on these recordings too, and no script works these numbers out.

## Seams: `seam_ratio`

Defined by
:   kudio itself. The last 512 samples of one clip and the first 512 of the
    next are put together. The larger of the two second differences that have
    samples of both, over the largest of the other 1020.

The script cuts a minute of noise at 16 kHz in 6000 places and leaves out none,
1 or 137 samples there. With `--speech DIR` it does so in recordings too. I gave
it the test set of VoiceBank-DEMAND,[^vbd] 824 sentences of two speakers, clean
and in noise, which it resamples from 48 to 16 kHz: 20 places in each file for 1
and for 137 samples, and with nothing missing every place it can be cut at, 32
million in the clean files and as many in the noisy ones. These are the seams
with a ratio over 2:

| Signal | nothing missing | 1 sample | 137 samples | largest with nothing missing |
|---|---|---|---|---|
| white noise | 0 | 0 | 0 | 1.36 |
| noise under 1 kHz | 0 | 8.65% | 74.97% | 1.12 |
| noise under 200 Hz | 0 | 73.32% | 99.73% | 1.02 |
| speech | 0.0004% | 0.25% | 31.58% | 3.27 |
| speech in noise | 0.0003% | 0.21% | 29.80% | 3.06 |

The two small ones are 142 and 82 places, four and three in a million. So a ratio
over 2 most likely comes from a loss, or from two clips that do not belong
together, and one under 2 says nothing: most of what is lost in speech does not
show.

## Repeats: `find_repeats`

Defined by
:   kudio itself. A repeat is `min_seconds` or more of samples equal to those
    of an earlier place, in the same clip or in another, that change from one
    sample to the next at least 64 times. What comes round sooner than
    `min_seconds` in one clip is left out. The places are looked up by the
    rolling hash of Karp and Rabin[^kr87] over 64 samples, thinned out by
    winnowing[^sch03], and then compared sample for sample, so a hash that
    agrees by chance is never told.

The script copies passages of exactly `min_seconds` from one clip of 2 s at 48 kHz
into another, 300 each at 500, 300, 100 and 21.3 ms, and 600 of 500 ms of which
20, 50 or 90% is silence. All 1800 are found where they were put, and nothing
else is told. Of 100 passages one sample short of 500 ms none is told. A buffer
written 2, 17 or 30 times is one passage. Nothing is told in silence, in tones of
50, 441 and 1000 Hz, and in 30 minutes each of noise of 0.1, 0.12, 0.2 and 0.5
steps, where most samples are 0 and long stretches are equal by chance.

## Background noise: `background_noise`

Defined by
:   kudio itself. The frames that [`vad`][kudio.core.vad.vad] leaves out are the pauses,
    and the floor is their mean power, without the stretches of a second or less that are
    12 dB over their median. A lull of up to 0.2 s does not end a stretch. The SNR is the
    mean power of the other frames less the floor, over the floor. It is given where the clip
    has speech for a quarter of it or more, and where that has the syllables and the changes
    from vowel to consonant of speech.

The talkers are 26 of the 28 of VoiceBank-DEMAND's training set.[^vbd] Of each I put some
sentences together, 20 s or more, with pauses of none, 30, 50 or 70% of the clip between them,
and added one of the ten noises that come with it, or white noise. The level of the voice is
taken from the clean clip, over what is within 25 dB of its loud parts. At 16 kHz, with
two sets of sentences at 0 to 20 dB and one at 30:

| SNR, in dB | 0 | 5 | 10 | 15 | 20 | 30 |
|---|---|---|---|---|---|---|
| clips with a number | 30% | 67% | 87% | 88% | 89% | 98% |
| off by, on average | +4.7 | +1.7 | +0.7 | +0.3 | -0.3 | -2.2 |
| 90% of them are off by | +2.5 to +6.3 | -0.6 to +4.4 | -1.1 to +3.4 | -1.1 to +2.7 | -1.9 to +2.1 | -8.2 to +1.3 |

| Pauses put in, 5 to 20 dB | none | 30% | 50% | 70% |
|---|---|---|---|---|
| clips with a number | 96% | 94% | 90% | 49% |
| off by, on average | +0.1 | +0.9 | +0.7 | +0.5 |

At 48 kHz, with every third talker, all of the 458 numbers at 5 to 20 dB are within 5 dB, and
80% of the clips have one. The floor is 1 dB too low on average, and by 5 dB or more in 6% of
the clips at 16 kHz. Of 15 s of noise with nobody talking 15 in 180 have an SNR, 8 of them the
noise of a meeting room. The thresholds were settled on these talkers.

Four talkers of the corpus had no part in that, the other two of the training set and the two
of the test set. I put their sentences together in clips of about 10 and 40 s, as they are or
with pauses between them, so that nobody talks for half or 70% of the clip, and added white
noise and the noises of the corpus, five of which were new as well. The single sentences are
the noisy files of the corpus as they come, at 16 kHz. At 5 to 20 dB:

| | Clips | With a number | Within 5 dB | On average | The worst |
|---|---|---|---|---|---|
| 16 kHz, 10 and 40 s | 2160 | 86.3% | 98.8% | +0.7 | +10.1 |
| 48 kHz, 10 s, the two of the test set | 720 | 86.9% | 99.4% | +0.9 | +5.2 |
| single sentences | 1180 | 56.5% | 93.7% | +1.4 | +19.0 |

Every clip that is further off than 5 dB reads too high. At 16 kHz there are 22 of them, 13
with the noise of a meeting room, where 56 of 69 are within 5 dB. None of the 282
sentences under 2 s has a number, and 74% of the 800 of 2 to 4 s have one. The worst lasts
2.3 s and reads 27.2 dB for 8.2. The SNRs the corpus gives for its files are 0.6 dB lower on
average than mine, and by those 90.1% of 674 numbers are within 5 dB.

At 5 dB the SNR is 2.0 dB too high on average, and 2.5 where nobody talks for half of the clip
or more. With only the pauses of the sentences the floor is 3 dB or more too high in 31 of 180
clips, and 3.9 at the most.

Of 672 stretches of noise alone, of 10 and 40 s, 8 of the 404 with no voices in them have an
SNR, all of a kitchen, and 14 of the 268 with voices, 12 of them of a meeting. They read 1 to
8 dB. The floor is too low by 4.4 dB on average in the car, 5.3 in the meeting, 5.6 in the bus,
6.0 in the metro, 6.9 in the kitchen and 7.9 in the office, where one of 10 s is 24 too low,
and by 3 or less in the others. I put these stretches together from pieces and brought each
piece to the same level, which makes a lone sound louder than it was.

There was no reverberation in any of these clips, and no script of `tools/validation/` works
the numbers out.

## Changes: `find_changes`

Defined by
:   kudio itself. The quietest tenth of every 10 s is taken, each second. A change is where
    the medians of that over the two minutes before and the two minutes after are 5 dB or
    more apart, and the 80th percentile of the quieter side is 2.5 dB or more under the
    20th of the louder one.

I put changes into recordings at 16 kHz, one at a time, at moments drawn at random 40 s or
more from either end: the gain turned by -6, +6 or -12 dB, or white noise that comes on 6, 10
or 15 dB above the quietest tenth of the frames and stays. The meetings are
ES2004a and IS1009a of the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/),
each recorded by four headsets and two microphones on the table. The talkers are 26 of
VoiceBank-DEMAND's training set,[^vbd] their clean sentences put one after another with 0.2 to
2 s between them, over white noise 30 dB under the voice. These were told within 20 s of where
they are, out of 120 in the meetings and 104 in the talkers:

| | -6 dB | +6 dB | -12 dB | noise, 6 dB | noise, 10 dB | noise, 15 dB |
|---|---|---|---|---|---|---|
| meetings | 62 | 56 | 114 | 101 | 118 | 119 |
| one talker | 104 | 104 | 104 | 104 | 104 | 104 |

With one talker all are within 1 s. In the meetings 91 of the 570 are not. Before anything was
put in, one change was told in 3.15 hours of the meetings and none in 2.18 hours of the talkers.
The thresholds were chosen on the same two meetings, so expect less of others.

Two meetings that had no part in that are TS3003a and EN2002a, again with four headsets and
two microphones on the table. Left as they are, 4 changes were told in 6.08 hours, which is
0.66 an hour: one in each of four of the six recordings of EN2002a, 45 to 64 s from the start.
At two of them a low sound does stop. `tools/validation/` has no script for `find_changes`.

## SNR, SI-SDR, STOI and SDR

`snr`, `si_sdr`, `segmental_snr` and `sdi` are a few lines of numpy each,
defined on [Measuring quality](guide/metrics.md#what-each-metric-sees).
`stoi` and `estoi` are pystoi, and `sdr` is BSS Eval as mir_eval has it. kudio cuts
the pair to the length it shares and passes it on, so their numbers are those
packages' numbers but for two things, both under
[kudio and pystoi](#kudio-and-pystoi): ESTOI's last digits, which pystoi itself
moves from call to call, and a pair with too little speech, which pystoi scores
1e-5 and kudio nan.

## kudio and librosa

The resampling, the short-time transform and its inverse, the mel filters, the
mel spectrogram and MFCC, cutting at silence, pYIN and the time stretch follow
librosa[^librosa], and kudio computes them itself, on numpy, scipy and soxr. The
conventions are librosa's, down to how a frame is padded and how a mel filter is
scaled, and I owe them to its authors; librosa is under the ISC licence. The
algorithms go back to where they were published: the inverse transform is
Griffin and Lim's least-squares estimate[^gl84], the mel scale Slaney's[^s98],
the cepstrum Davis and Mermelstein's[^dm80], the pitch tracker pYIN[^pyin], which
is built on YIN[^yin], and the time stretch a phase vocoder[^fg66][^ld99].

`tools/validation/against_librosa.py` compares kudio with librosa on the cases of
`tests/test_against_librosa.py`, made from the same seeds. A difference of 0 is
to the bit: the same shape, the same type and the same bits, a NaN in the same
place.

| Compared with | Cases | Largest difference |
|---|---|---|
| `librosa.resample` and `librosa.load(sr=...)`: 13 pairs of rates, 8 resamplers, 1, 2 and 6 channels, 12 sample types, 5 layouts in memory, 6 kinds of file | 1626 | 0 |
| `librosa.stft`: 16 geometries, 8 windows, float16, float32 and float64, from one sample to 5001 | 1062 | 0 |
| `librosa.istft`: 15 geometries, 3 windows, 1 to 40 frames, complex64 and complex128 | 1644 | 0 |
| the spectrogram functions on top of the two | 128 | 0 |
| `librosa.filters.mel`: 7 rates, 6 frames, 1 to 256 bands, 4 lowest and 5 highest frequencies | 5880 | 0 |
| `librosa.mel_frequencies` | 30 | 0 |
| `librosa.feature.mfcc` and `librosa.feature.melspectrogram`: 8 kinds of clip, 2 precisions, 3 rates | 720 and 192 | 0 |
| `librosa.effects.trim` and `librosa.effects.split`: 25 clips, 2 precisions, 6 thresholds, 7 frames | 2100 each | 0 |
| `librosa.pyin`, its whole search: 528 hard signals and 1243 more over hops, frames, ranges, rates and lengths | 1771 | 0 |
| `librosa.effects.time_stretch`: two seconds of a voice at 8, 16 and 44.1 kHz, 6 rates, the end left out | 18 | 0.47 % of the peak against 0.11, 4.3 parts in a million against 1.0 |

kudio works out a resampled clip's length in whole numbers. From a rate of the
11025 Hz family to 12, 24, 48, 96 or 192 kHz, librosa's floating-point
`ceil(n * target_sr / orig_sr)` comes out a sample longer, a zero, and the
table compares the samples without it.

kudio's pYIN searches every transition, as librosa 0.11 does; librosa 1.0 skips
those under `transition_min_prob=1e-4` unless passed `None`, and the table
compares its whole search. Frames its default voices otherwise, by hop, in a
minute of a voice with pauses (16 kHz, 65-400 Hz) over white noise:

| Hop (ms) | 5 | 10 | 15 | 20 | 25 | 30 | 40 | 45 | 50 | 60 | 70 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| floor 60 dB down | 0/12001 | 0/6001 | 0/4001 | 0/3001 | 0/2401 | 0/2001 | 1/1501 | 5/1334 | 267/1201 | 63/1001 | 21/858 |
| floor 40 dB down | 0/12001 | 0/6001 | 0/4001 | 0/3001 | 0/2401 | 0/2001 | 1/1501 | 5/1334 | 267/1201 | 63/1001 | 20/858 |

Below scipy 1.12, `voiced_prob` is librosa's but for its last bits; the pitch
and the voicing are still the same to the bit. There `scipy.special.betainc`,
which kudio takes the weights of the 100 thresholds from, and
`scipy.stats.beta`, which librosa does, are two pieces of code: with scipy
1.10.1, 17 of the weights differ, by up to 1e-15. With numpy 1.24.4 and scipy
1.10.1, `voiced_prob` parts in 361 of the 1769 tracks compared, by up to
7.8e-16; the script gives it a row of its own there, held to the tests' 2e-15,
and every other row of the table is as above.

The time stretch is not meant to be librosa's. kudio keeps the phases in float64
and past the last frame holds the magnitudes and turns the phases on, so at the
end a voice differs by up to 0.8 % of the peak from librosa 0.11 and 1.1 % from
1.0. A tone at 48 kHz in float32, stretched, is measured second by second as
the best sine with its frequency left free; each cell gives how far that is from
the tone at the end, in cents, and the SINAD at the end and in its worst second:

| Tone, stretched by 1.25 | librosa 0.11.0 | librosa 1.0.1 | kudio |
|---|---|---|---|
| 187.3 Hz, 10 s | -0.032 cents; 98.1 / 58.5 dB | 0.000 cents; 99.0 / 93.8 dB | 0.000 cents; 99.1 / 93.8 dB |
| 3001.7 Hz, 10 s | +0.033 cents; 70.3 / 29.1 dB | 0.000 cents; 121.4 / 113.5 dB | 0.000 cents; 140.5 / 139.3 dB |
| 187.3 Hz, 300 s | +1.314 cents; 75.1 / 20.1 dB | 0.000 cents; 93.1 / 91.6 dB | 0.000 cents; 93.1 / 91.6 dB |
| 3001.7 Hz, 300 s | -1.514 cents; 64.4 / 3.9 dB | 0.000 cents; 97.7 / 97.6 dB | 0.000 cents; 117.7 / 117.7 dB |
| 20640 Hz, 300 s | +0.868 cents; 43.0 / -4.3 dB | 0.000 cents; 68.3 / 68.1 dB | 0.000 cents; 130.6 / 129.4 dB |

## kudio and PyWavelets

`wavelet_low_pass_filter` takes a clip apart and puts it back together with a
discrete wavelet transform of kudio's own, in periodization mode, and the filters
of the 106 discrete wavelets of PyWavelets[^pywt], copied from it. PyWavelets is
under the MIT licence, whose notice is at the head of
`kudio/enhance/_wavelet_filters.py`, and I thank its authors. Every sum runs in
the order PyWavelets' C code runs it, and for the coiflets kudio keeps the float32
filters PyWavelets computes in float32 from tables of its own, which are not its
float64 filters rounded; so the results are PyWavelets' to the bit.
`tests/test_against_pywavelets.py` holds kudio to it, and the comparison job on CI
sets `KUDIO_REQUIRE_PYWAVELETS=1`, which stops the run where PyWavelets does not
import instead of letting the tests skip.

| Compared with PyWavelets | Cases | Difference |
|---|---|---|
| the four filters of each discrete wavelet, in float64 and in float32 | 106 | 0 |
| `dwt` and `idwt`, one level each: every length from 1 to 20 samples, and 31, 101 and 1001, in float32 and float64 | 4876 each | 0 |
| `wavedec`, `threshold(mode='soft')` and `waverec` against `wavelet_low_pass_filter`: 14 lengths from 1 to 4097 samples, two thresholds in turn, float32 and float64 | 2862 | 0 |
| the same with float16, big-endian float32 and float64, int16 and uint8 samples | 40 | 0 |
| a `pywt.Wavelet`, and one made from the same filters under another name | 20 | 0 |

## kudio and mir_eval

`sdr` in `score`, [`bss_eval`][kudio.core.separation.bss_eval] and
[`sdr_improvement`][kudio.core.separation.sdr_improvement] run BSS Eval[^bss]
as mir_eval[^mireval] 0.8.2's `bss_eval_sources` runs it, step for step, except that
a projection mir_eval repeats is made once. The numbers are mir_eval's to the bit,
and mir_eval is not needed. It is under the MIT licence, whose notice is at the head of
`kudio/core/_bss.py`, and I thank its authors. Where the references make the
normal equations singular, two references of two samples, one twice the other,
for instance, mir_eval 0.8.2 goes on by least squares; with numpy 2.5 the name
it catches the error by is gone and it raises `AttributeError` instead, so the
comparison puts that name back first. `tests/test_against_mir_eval.py` holds kudio to it, and the
comparison job on CI sets `KUDIO_REQUIRE_MIR_EVAL=1`.

| Compared with mir_eval 0.8.2 (numpy 2.5.5) | Cases | Difference |
|---|---|---|
| `bss_eval_sources`, one source: 1 to 3000 samples, float32 and float64 | 12 | 0 |
| two sources, with and without the permutation search, 5 to 1500 samples | 12 | 0 |
| three sources, 600 samples | 4 | 0 |
| two references that make the normal equations singular, by least squares | 1 | 0 |
| `bss_eval` with the mixture, `score(['sdr'])`, `sdr_improvement` | 4 | 0 |

## kudio and pystoi

`stoi` and `estoi` in `score` are pystoi[^pystoi] 0.4.1's steps, one for one: its
resampler to 10 kHz, its removal of silent frames, its one-third-octave bands and
its 30-frame segments. pystoi is under the MIT licence, whose notice is at the
head of `kudio/core/_stoi.py`, and I thank its author. One step is left out:
pystoi's ESTOI adds noise of machine-epsilon size, drawn from numpy's global
random state, before each of its two normalisations, which moves a seeded
script's other random numbers and ESTOI's last digits from one call to the next.
`tests/test_against_pystoi.py` holds kudio to pystoi with that noise put to
zeros, and against pystoi as it is; the comparison job on CI sets
`KUDIO_REQUIRE_PYSTOI=1`.

| Compared with pystoi 0.4.1 | Cases | Difference |
|---|---|---|
| STOI and ESTOI, its noise put to zeros: 8 to 48 kHz, 0.5 to 4 s, float32 and float64 | 72 | 0 |
| the same at the edges: exactly 30 frames left, pauses 42 dB under the peak | 4 | 0 |
| STOI, pystoi as it is | 1 | 0 |
| ESTOI, pystoi as it is, 20 calls on each pair: 8 to 48 kHz, 2 to 4 s, pauses on a noise floor | 24 | 8.3e-17 |
| the same with digitally silent pauses, float32 and float64 | 24 | 1.6e-13 |
| `score(['stoi', 'estoi'])` | 2 | 0 |

The ESTOI differences are pystoi's noise alone: over those 20 calls pystoi's
own ESTOI parts by up to 1.4e-16 with the noise floor and 2.8e-13 with silent
pauses, while kudio, which leaves the noise out, gives one value each time.

With fewer than 30 frames left once the silent ones are out, about 0.4 s of
speech, pystoi warns and returns 1e-5; `score` warns and gives nan, since a real
score can be 1e-5 or less and so 1e-5 cannot say that the pair was too short.
`tools/validation/stoi.py` checks it on half-silent 0.5 s pairs at 8, 16, 22.05
and 48 kHz, for STOI and ESTOI, and makes the pairs of the two rows of 20 calls;
it seeds numpy's global random state, so a run gives these numbers again.

## kudio and kudio-fast

This section is about the enhancement. The edit distance of `wer` and `cer`,
which kudio-fast also has, is whole numbers throughout, and the tests of both
packages hold its counts equal to kudio's. So is the pooling of `min_cllr`,
and they hold its blocks equal and the value the same to the bit. The search of
`f0` adds and compares float64 numbers in the order numpy does, and they hold
the pitch, the voicing and the probability the same to the bit. The neighbour
counts of `siib` are whole numbers too, and the tests hold the score worked out
from them the same to the bit as in Python, on one to four threads. Where some
point's k-th and (k+1)-th nearest others in a channel are as far from it as each
other, the counts depend on which of the two cKDTree keeps, which comes from the
tree it builds; kudio-fast marks such a channel and kudio counts it in Python.
siib's dither makes that rare: none of the speech, sine and repeated clips I
tried had one.

With [kudio-fast](https://pypi.org/project/kudio-fast/) installed, the loops of
the noise trackers, the decision-directed rules, `specsub`, `multiband`,
`StreamEnhancer` and `trad_enhance` run compiled
([Denoising](guide/enhancement.md#compiled-loops)). The figures in this section
come from one machine, an Intel Core i5-13600K under Windows 11 (x64, no
AVX-512), and three sets of packages: Python 3.13.9 with numpy 2.5.5
and scipy 1.18.1; Python 3.9.13 with numpy 2.0.2 and scipy 1.13.1; and
Python 3.9.13 with numpy 1.24.4 and scipy 1.10.1. A figure that holds
for only some of these says which. Linux, macOS and processors with
AVX-512 have not been measured. Each loop does kudio's arithmetic in
kudio's order and precision: float32 where numpy works in float32, numpy's
pairwise summation for the band sums, a buffer of 8192 elements at a time where
numpy sums that way (2.0 and 1.24 do; it shows in bands wider than that), and E1
as scipy computes it, with the Euler constant of the scipy installed (1.15 and
later take the double nearest it, earlier releases the one below). Two parts are
computed differently. I0 and I1 for `mmse_stsa` come from their power and
asymptotic series instead of AMOS. Against values worked out to 60 digits, on
every twentieth point of the test grids, they are within 9 ulps, where scipy's
are within 5 except I1 under 1, up to 27 ulps off; on the test spectrograms the
gains come within 14 ulps of kudio's, 13 in float32 with all three scipy
releases, and in float64 12 with scipy 1.18.1 and 1.13.1 and 14 with 1.10.1.
Calling scipy's `ive` from the loop instead would cost what it costs here. The
MMSE-STSA stream in Python calls it twice a frame, for I0 and I1 at 257 bins
each, and those two calls, timed on their own, take 42.9 µs a frame (the middle
of three runs, with Python 3.13.9, numpy 2.5.5 and scipy 1.18.1). In
kudio-fast's speed table, on the same machine and packages, a whole frame of
that stream takes 14.2 µs with kudio-fast and 95.1 µs in Python (17.7 and
118.9 ms for 1250 frames). The two calls take three times the 14.2, and calling
them from Rust only adds to that, so with scipy's `ive` the stream could be at
most 2.2 times as fast as in Python, where the table has 6.7: a bound worked out
from these figures, not measured. And the stream and `trad_enhance`
take their FFT from realfft rather than numpy. kudio-fast takes exp, log10 and
power from the C library, as numpy does on processors without AVX-512; with
AVX-512 numpy has versions of its own, and `logmmse`, `omlsa` and `multiband`
can then differ in the last bit of a gain as well. scipy's E1 does too in scipy
1.18.1 on Windows; the Windows wheels of scipy 1.13.1 and 1.10.1 take its
exp(-x) from an exp an ulp off the C library's for about one x in seven above 1,
which puts E1 up to 2 ulps off and, on the test spectrograms, the `logmmse`
gains up to 4 ulps and the `omlsa` gains up to 8. The float32 outputs of those
two in the table below were still equal to the bit when it was run again with
numpy 2.0.2 and scipy 1.13.1. kudio-fast's `tools/compare_with_kudio.py` runs
every call both ways on the same input: seven sample rates from 8 to 192 kHz,
speech-like clips, white noise, digital silence, noise at 1e-30, clipped noise
and a single click in float32 or float64, eight frame geometries, blocks of 1 to
3000 samples and 16 lengths from 0 to 4097 samples. With seed 5, Python 3.13.9,
numpy 2.5.5 and scipy 1.18.1:

| Compared with `KUDIO_FAST=off` | Cases | Difference |
|---|---|---|
| `spectral_enhance` with `specsub`, `multiband`, `wiener`, `logmmse`, `omlsa` and `spectral_gate`, each over the four noise estimators | 488 each | 0 |
| `spectral_enhance` with `mmse_stsa` | 488 | 13 differ, all the click: at most 2.4e-16 of the peak |
| `StreamEnhancer`, each rule over the three trackers | 370 each | 66 or 67 differ: one float32 ulp of a sample, at most 9.9e-11 of the peak, or rounding noise under 1e-15 of the peak that moves by up to 3.3e-16 of it |
| `trad_enhance` | 58 | 7 differ, all the click: at most 1.4e-16 of the peak |
| clips shorter than a frame, which `spectral_enhance` and `trad_enhance` refuse | 64 | 0: the same type and message |

kudio-fast's `tests/test_with_kudio.py` adds 22 other refusals, from NaN samples
to an unknown noise estimator, with the same result, and holds each output
sample of the paths that are not equal to the bit to one float32 ulp of kudio's,
or to 2e-15 of the clip's peak where the sample is rounding noise.
`tests/test_fast.py` checks the hand-over on every install, with a stand-in for
kudio-fast written in Python on kudio's own code: which calls go over, with
which settings, that numpy-scalar settings stay in Python, and what `auto`,
`off` and `require` each do with them. Where kudio-fast is installed it also
holds the real one to the bounds above, and a stream copied or pickled part way
through to the bit; `KUDIO_REQUIRE_FAST=1` stops the run where kudio cannot use
kudio-fast, for any of the reasons `kudio.fast_info()` gives.

## Running the scripts

From the top of a checkout:

```bash
python tools/validation/quality.py
```

Each script imports the kudio of its checkout and prints every comparison with
its largest difference and tolerance. It exits with 0 when every difference is
within its tolerance, with 1 when one is past it, and with 2 when it has nothing
to compare: a file or folder named on its command line is not there, the
reference interpreter of `dnsmos.py` fails, or every comparison it makes needs
a package that is missing, as for `against_librosa.py` without librosa,
`melcepstrum.py` without pysptk, `dnsmos.py` without onnxruntime and `srmr.py`
without SRMRpy or a `--toolbox-test` folder; it says which in one line, under
argparse's usage where the command line itself is wrong. Where
only some rows need a missing package, those rows are skipped and named and
the rest are compared. An error it did not see coming, a ZIP that is not the
one it asks for say, also ends it with 2, on one line that names the script,
the exception and its message; `-v`, or `KUDIO_TRACEBACK=1` in the
environment, prints the traceback above that line. Ctrl+C ends it with 130.
pysepm and pySIIB are GPL-3.0 and only run beside kudio; none of either is in
kudio.

| Script | Checks | Needs besides kudio | Time |
|---|---|---|---|
| `quality.py` | LLR, IS, CEP, WSS, fwSegSNR, composite | pysepm_evo, pesq; mpmath for the 60-digit LLR | 17 s; 4 s without them |
| `lsd.py` | `lsd` | librosa | 5 s |
| `melcepstrum.py` | `mcd` | pysptk, fastdtw | 2 minutes |
| `srmr.py [--toolbox-test DIR]` | `srmr` | SRMRpy; DIR is the `test` folder of an SRMRToolbox checkout | 53 s with DIR, 49 s without; 1 s without SRMRpy |
| `wada.py [--table FILE]` | `wada_snr` | nothing; FILE is snreval's `Alpha0.400000.txt` | 14 s |
| `loudness.py` | `loudness` | nothing; pyloudnorm if installed | 15 s |
| `stoi.py` | `stoi`, `estoi` against pystoi with its noise | pystoi | 16 s |
| `pesq_conformance.py --annex-a ZIP [--corrigendum-2 ZIP]` | `pesq` | pesq; ZIP, ITU's P.862 Amendment 2 software file and Corrigendum 2 file, as ITU gives them out | 5 s |
| `dnsmos.py --reference-python PY [--models DIR]` | `dnsmos`, `dnsmos_p808` | onnxruntime; PY, an interpreter with the packages `dnsmos_local.py` pins; DIR, a DNS-Challenge checkout's `DNSMOS` folder; torchmetrics and a librosa of 0.9 or later, if installed | 2 minutes; 5 s without DIR |
| `intelligibility.py [--loizou-examples DIR]` | `ncm`, `csii` | pysepm_evo; DIR holds NCM.m's example pair | about 4 minutes |
| `sii_tables.py --cran TARBALL --sii-c ZIP` | the ANSI S3.5-1997 numbers in `ncm` and `csii` | xlrd; TARBALL, the CRAN package SII 1.3.0, and ZIP, the C program developer's kit from sii.to, as they are given out | 1 s |
| `siib.py [--all]` | `siib`, `siib_gauss` against the second way and against pySIIB, and how far a sharper resampler moves them; not pySIIB's figures, which need its demo recording | nothing; pySIIB if installed, `pip install git+https://github.com/kamo-naoyuki/pySIIB.git`, which compiles C code | 2 minutes; 11 minutes with `--all` |
| `wer.py` | `wer`, `cer` | nothing; nltk if installed | 32 s, 23 of them one pair of 100,000 words |
| `verification.py` | `eer`, `min_dcf`, `det_curve` | scikit-learn | 9 s |
| `calibration.py` | `cllr`, `min_cllr`, `act_dcf`, `c_primary` | scikit-learn; mpmath for the 40-digit C_llr | 1 s |
| `diarization.py` | `der`, `jer`, `detection_error_rate` | pyannote.metrics; scipy | 4 s |
| `f0eval.py` | the F0 measures | mir_eval | 2 s |
| `separation.py` | `pit_si_sdr`, `si_sdr_improvement`, `bss_eval` | torchmetrics, mir_eval | 70 s; 3 minutes on newer numpy |
| `stats.py [--repetitions N]` | `bootstrap_ci`, `paired_ci`, `rate_ci`, `paired_rate_ci`, `permutation_test`, `holm` | scipy | 85 s; 30 s with `--repetitions 500` |
| `band_limit.py` | the band limit of `audio_report` | nothing | 2 minutes |
| `report_checks.py` | `tonal_lines`, and the clipping count and sample grid of `audio_report` | nothing | 2 minutes |
| `recording_checks.py [--speech DIR]` | `find_gaps`, `seam_ratio`, `find_repeats` | nothing; DIR, a folder of recordings, VoiceBank-DEMAND's test set for the numbers here | 2 minutes |
| `enhancement_gains.py` | the table and figures under [Where it does not help](guide/enhancement.md#where-it-does-not-help) on the Denoising page | nothing | 5 s |
| `against_librosa.py [--all] [--long]` | resampling, the transform and its inverse, mel bands and MFCC, cutting at silence, `f0`, `time_stretch` | librosa | 1 minute with librosa 0.11, 1.5 with 1.0; 6 and 4.5 with `--all --long` |

The numbers on this page come from seven environments:

- Python 3.9.13, numpy 2.0.2, scipy 1.13.1, librosa 0.11.0, soxr 1.1.0 and
  scikit-learn 1.6.1: `lsd.py`, `wada.py`, `wer.py`, `verification.py`,
  `stats.py`, `siib.py`, `band_limit.py` and `report_checks.py`, and the rows
  of `quality.py` and `srmr.py` that need no reference package.
- Python 3.10.22, numpy 2.2.6, scipy 1.15.2, librosa 0.11.0, pysepm_evo 0.1.1
  (with numba 0.67.0), pesq 0.0.4, SRMRpy 1.0 (with Gammatone 1.0.3),
  pySIIB at commit 226c2f3 and scikit-learn 1.7.2: every script but
  `wer.py`, `f0eval.py`, `separation.py`, `diarization.py`, `dnsmos.py` and
  `stats.py`; for `melcepstrum.py`, pysptk 1.0.1 built from source and
  fastdtw 0.3.4.
- Python 3.13.9, numpy 2.3.5, scipy 1.16.3, librosa 1.0.0, mir_eval 0.8.2,
  scikit-learn 1.7.2, mpmath 1.3.0, onnxruntime 1.32.0 and torchmetrics 1.9.0
  on torch 2.14.1: `lsd.py`, `f0eval.py`, `separation.py`, `calibration.py`,
  `dnsmos.py` and the 60-digit rows of `quality.py`.
- Python 3.13.9, numpy 2.5.4, scipy 1.18.1 and pyannote.metrics 4.2.0:
  `diarization.py`, and `stats.py` and the default run of `siib.py` again.
- Python 3.9.13 with the pins of DNS-Challenge's `requirements.txt`, numpy
  1.22.4, librosa 0.8.1 and onnxruntime 1.13.1, and scipy 1.9.3: the
  reference half of `dnsmos.py`.
- Python 3.9.13, numpy 1.24.4, scipy 1.10.1, pyloudnorm 0.2.0 and pystoi
  0.4.1: `loudness.py`, whose output is the same on Python 3.13.9 with numpy
  2.5.4 and scipy 1.18.1, and `stoi.py`, whose output on Python 3.13.9 with
  numpy 2.5.5 differs only in the spread of pystoi's own calls on a noise floor,
  1.1e-16 there.
- Python 3.13.9, numpy 2.5.5 and scipy 1.18.1: `recording_checks.py`, whose
  counts are the same on Python 3.9.13 with numpy 1.24.4 and scipy 1.10.1.

`against_librosa.py` ran with librosa 0.11.0 on Python 3.9.13 and librosa 1.0.1
on Python 3.13.9, and with librosa 0.11.0 on numpy 1.24.4 and scipy 1.10.1 for
the paragraph on scipy before 1.12. The times are from a desktop CPU.

## The input rule and the import without optional packages

`tests/test_metric_policy.py` holds the
[input rule](guide/metrics.md#input-a-metric-cannot-score) as two lists of
cases. Every malformed case, such as a rate a measure is not defined at, two
channels, a NaN sample or labels that are not booleans, has to raise
`ValueError` with a message starting `<function>(): `. Every case that is
well formed but leaves nothing to score, such as an empty pair, a clip
shorter than one frame, a silent reference or a trial list with one kind of
trial, has to give nan and exactly one `UserWarning` of the form
`<function>(): ...; scored nan`, whose file is the test file itself: the
warning names the caller's line. One more test calls `score` and checks that
its warnings name the line that called `score`. `pesq` is held to the rule with a stand-in for the `pesq`
package, which CI does not build. `tests/test_evaluator.py` works out `snr`,
`si_sdr`, `segmental_snr` and `sdi` from their formulas on 40 random pairs
and requires the same numbers to the last bit, so the rule changes nothing
on a pair that has something to score.

[^hl08]: Y. Hu and P. C. Loizou, "Evaluation of objective quality measures for speech enhancement", IEEE Trans. Audio, Speech, Lang. Process. 16(1), pp. 229-238, 2008, doi:10.1109/TASL.2007.911054.
[^hl06]: Y. Hu and P. C. Loizou, "Evaluation of objective measures for speech enhancement", Proc. Interspeech 2006, doi:10.21437/Interspeech.2006-84.
[^kit88]: N. Kitawaki, H. Nagabuchi and K. Itoh, "Objective quality evaluation for low-bit-rate speech coding systems", IEEE J. Sel. Areas Commun. 6(2), pp. 242-248, 1988, doi:10.1109/49.601.
[^klatt82]: D. Klatt, "Prediction of perceived phonetic distance from critical-band spectra: a first step", Proc. ICASSP 1982, vol. 7, pp. 1278-1281, doi:10.1109/ICASSP.1982.1171512.
[^urgent]: K. Saijo, W. Zhang, S. Cornell, R. Scheibler, C. Li, Z. Ni, A. Kumar, M. Sach, Y. Fu, W. Wang, T. Fingscheidt and S. Watanabe, "Interspeech 2025 URGENT speech enhancement challenge", Proc. Interspeech 2025, pp. 858-862, doi:10.21437/Interspeech.2025-1363. Code: <https://github.com/urgent-challenge/urgent2025_challenge>.
[^nvsr]: H. Liu, W. Choi, X. Liu, Q. Kong, Q. Tian and D. Wang, "Neural vocoder is all you need for speech super-resolution", Proc. Interspeech 2022, pp. 4227-4231, doi:10.21437/Interspeech.2022-11017, Eq. 7. Code: <https://github.com/haoheliu/ssr_eval>.
[^srmr]: T. H. Falk, C. Zheng and W.-Y. Chan, "A non-intrusive quality and intelligibility measure of reverberant and dereverberated speech", IEEE Trans. Audio, Speech, Lang. Process. 18(7), pp. 1766-1774, 2010, doi:10.1109/TASL.2010.2052247.
[^srmrnorm]: J. F. Santos, M. Senoussaoui and T. H. Falk, "An improved non-intrusive intelligibility metric for noisy and reverberant speech", Proc. IWAENC 2014, pp. 55-59, doi:10.1109/IWAENC.2014.6953337.
[^bs1770]: Recommendation ITU-R BS.1770-4 (10/2015), "Algorithms to measure audio programme loudness and true-peak audio level". Annex 1 is the loudness measurement and Annex 2 the true-peak meter.
[^wada]: C. Kim and R. M. Stern, "Robust signal-to-noise ratio estimation based on waveform amplitude distribution analysis", Proc. Interspeech 2008, pp. 2598-2601, doi:10.21437/Interspeech.2008-644.
[^mhl09]: J. Ma, Y. Hu and P. C. Loizou, "Objective measures for predicting speech intelligibility in noisy conditions based on new band-importance functions", J. Acoust. Soc. Am. 125(5), pp. 3387-3405, 2009, doi:10.1121/1.3097493.
[^ka05]: J. M. Kates and K. H. Arehart, "Coherence and the speech intelligibility index", J. Acoust. Soc. Am. 117(4), pp. 2224-2237, 2005, doi:10.1121/1.1862575.
[^l13]: P. C. Loizou, *Speech Enhancement: Theory and Practice*, 2nd ed., CRC Press, 2013, doi:10.1201/b14529. The MATLAB code that comes with it holds the comp_*.m files, composite.m, NCM.m and CSII.m. composite.m alone is also in composite.zip on the author's page, <https://ecs.utdallas.edu/loizou/speech/composite.zip>.
[^ansi]: ANSI S3.5-1997, "American National Standard Methods for Calculation of the Speech Intelligibility Index", American National Standards Institute, New York, 1997.
[^siir]: G. R. Warnes and M. Shaver, "SII: Calculate ANSI/ASA S3.5-1997 (R2024) Speech Intelligibility Index", R package version 1.3.0, 2026, https://CRAN.R-project.org/package=SII.
[^siic]: C. Pavlovic, SII.C, in the C program developer's kit on the site of ASA working group S3-79, http://sii.to/programs.html.
[^jm]: D. Jurafsky and J. H. Martin, *Speech and Language Processing*, 3rd ed., draft of 19 August 2026: Ch. 2, "Words and Tokens", Sec. 2.9, "Minimum Edit Distance", pp. 28-32; Ch. 16, "Automatic Speech Recognition", Sec. 16.6, "ASR Evaluation: Word Error Rate", pp. 21-24. <https://web.stanford.edu/~jurafsky/slp3/>
[^det]: A. Martin, G. Doddington, T. Kamm, M. Ordowski and M. Przybocki, "The DET curve in assessment of detection task performance", Proc. Eurospeech 1997, pp. 1895-1898, doi:10.21437/Eurospeech.1997-504.
[^bosaris]: N. Brümmer and E. de Villiers, "The BOSARIS Toolkit: Theory, Algorithms and Code for Surviving the New DCF", NIST SRE'11 Analysis Workshop, Atlanta, December 2011. arXiv:1304.2865.
[^nist]: NIST, "The NIST Year 2008 Speaker Recognition Evaluation Plan" (3 April 2008); "The NIST Year 2010 Speaker Recognition Evaluation Plan" (version r6, 21 April 2010); "NIST 2016 Speaker Recognition Evaluation Plan" (4 August 2016); "NIST 2019 Speaker Recognition Evaluation: CTS Challenge" (22 July 2019); "NIST 2019 Speaker Recognition Evaluation Plan" (16 August 2019, the audio-visual evaluation).
[^ca09]: W. Chu and A. Alwan, "Reducing F0 frame error of F0 tracking algorithms under noisy conditions with an unvoiced/voiced classification frontend", Proc. ICASSP 2009, pp. 3969-3972, doi:10.1109/ICASSP.2009.4960497.
[^da11]: T. Drugman and A. Alwan, "Joint robust voicing detection and pitch estimation based on residual harmonics", Proc. Interspeech 2011, pp. 1973-1976, doi:10.21437/Interspeech.2011-519.
[^r76]: L. R. Rabiner, M. J. Cheng, A. E. Rosenberg and C. A. McGonegal, "A comparative performance study of several pitch detection algorithms", IEEE Trans. Acoust., Speech, Signal Process. 24(5), pp. 399-418, 1976, doi:10.1109/TASSP.1976.1162846.
[^mireval]: C. Raffel, B. McFee, E. J. Humphrey, J. Salamon, O. Nieto, D. Liang and D. P. W. Ellis, "mir_eval: a transparent implementation of common MIR metrics", Proc. ISMIR 2014, pp. 367-372, doi:10.5281/zenodo.1416528.
[^bss]: E. Vincent, R. Gribonval and C. Févotte, "Performance measurement in blind audio source separation", IEEE Trans. Audio, Speech, Lang. Process. 14(4), pp. 1462-1469, 2006, doi:10.1109/TSA.2005.858005.
[^pystoi]: M. Pariente, pystoi, <https://github.com/mpariente/pystoi>, under the MIT licence; STOI after C. H. Taal, R. C. Hendriks, R. Heusdens and J. Jensen, IEEE Trans. Audio, Speech, Lang. Process. 19(7), pp. 2125-2136, 2011, and ESTOI after J. Jensen and C. H. Taal, IEEE/ACM Trans. Audio, Speech, Lang. Process. 24(11), pp. 2009-2022, 2016.
[^upit]: M. Kolbæk, D. Yu, Z.-H. Tan and J. Jensen, "Multitalker speech separation with utterance-level permutation invariant training of deep recurrent neural networks", IEEE/ACM Trans. Audio, Speech, Lang. Process. 25(10), pp. 1901-1913, 2017, doi:10.1109/TASLP.2017.2726762.
[^convtasnet]: Y. Luo and N. Mesgarani, "Conv-TasNet: surpassing ideal time-frequency magnitude masking for speech separation", IEEE/ACM Trans. Audio, Speech, Lang. Process. 27(8), pp. 1256-1266, 2019, doi:10.1109/TASLP.2019.2915167.
[^bd06]: N. Brümmer and J. du Preez, "Application-independent evaluation of speaker detection", Computer Speech and Language 20(2-3), pp. 230-275, 2006, doi:10.1016/j.csl.2005.08.001.
[^ftki92]: T. Fukada, K. Tokuda, T. Kobayashi and S. Imai, "An adaptive algorithm for mel-cepstral analysis of speech", Proc. ICASSP 1992, vol. 1, pp. 137-140, doi:10.1109/ICASSP.1992.225953.
[^sc07]: S. Salvador and P. Chan, "Toward accurate dynamic time warping in linear time and space", Intelligent Data Analysis 11(5), pp. 561-580, 2007, doi:10.3233/IDA-2007-11508.
[^p862]: ITU-T Recommendation P.862 (02/2001), "Perceptual evaluation of speech quality (PESQ): An objective method for end-to-end speech quality assessment of narrow-band telephone networks and speech codecs"; P.862.1 (11/2003), "Mapping function for transforming P.862 raw result scores to MOS-LQO"; P.862.2 (11/2007), "Wideband extension to Recommendation P.862 for the assessment of wideband telephone networks and speech codecs". P.862 Amendment 2 (11/2005), "Revised Annex A – Reference implementations and conformance testing for ITU-T Recs P.862, P.862.1 and P.862.2", whose A.2 sets the sampling rates and whose C code, version 2.0, is the reference program; P.862 Corrigendum 2 (03/2018). ITU withdrew P.862, P.862.1, P.862.2 and P.862.3 on 5 January 2024 and points to P.863 instead.
[^dnsmos835]: C. K. A. Reddy, V. Gopal and R. Cutler, "DNSMOS P.835: A non-intrusive perceptual objective speech quality metric to evaluate noise suppressors", Proc. ICASSP 2022, pp. 886-890, doi:10.1109/ICASSP43922.2022.9746108.
[^dnsmos808]: C. K. A. Reddy, V. Gopal and R. Cutler, "DNSMOS: A non-intrusive perceptual objective speech quality metric to evaluate noise suppressors", Proc. ICASSP 2021, pp. 6493-6497, doi:10.1109/ICASSP39728.2021.9414878.
[^e87]: B. Efron, "Better bootstrap confidence intervals", J. Amer. Statist. Assoc. 82(397), pp. 171-185, 1987, doi:10.1080/01621459.1987.10478410.
[^et93]: B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993, doi:10.1007/978-1-4899-4541-9.
[^fw07]: C. A. Field and A. H. Welsh, "Bootstrapping clustered data", J. R. Statist. Soc. B 69(3), pp. 369-390, 2007, doi:10.1111/j.1467-9868.2007.00593.x.
[^bn04]: M. Bisani and H. Ney, "Bootstrap estimates for confidence intervals in ASR performance evaluation", Proc. ICASSP 2004, vol. 1, pp. I-409-412, doi:10.1109/ICASSP.2004.1326009.
[^ps10]: B. Phipson and G. K. Smyth, "Permutation p-values should never be zero: calculating exact p-values when permutations are randomly drawn", Stat. Appl. Genet. Mol. Biol. 9(1), Article 39, 2010, doi:10.2202/1544-6115.1585.
[^h79]: S. Holm, "A simple sequentially rejective multiple test procedure", Scand. J. Statist. 6, pp. 65-70, 1979.
[^vkh18a]: S. Van Kuyk, W. B. Kleijn and R. C. Hendriks, "An instrumental intelligibility metric based on information theory", IEEE Signal Process. Lett. 25(1), pp. 115-119, 2018, doi:10.1109/LSP.2017.2774250.
[^vkh18b]: S. Van Kuyk, W. B. Kleijn and R. C. Hendriks, "An evaluation of intrusive instrumental intelligibility metrics", IEEE/ACM Trans. Audio, Speech, Lang. Process. 26(11), pp. 2153-2166, 2018, doi:10.1109/TASLP.2018.2856374.
[^ksg04]: A. Kraskov, H. Stögbauer and P. Grassberger, "Estimating mutual information", Phys. Rev. E 69(6), 066138, 2004, doi:10.1103/PhysRevE.69.066138.
[^librosa]: B. McFee, C. Raffel, D. Liang, D. P. W. Ellis, M. McVicar, E. Battenberg and O. Nieto, "librosa: Audio and music signal analysis in Python", Proc. 14th Python in Science Conference (SciPy 2015), pp. 18-24, doi:10.25080/Majora-7b98e3ed-003. Code: <https://github.com/librosa/librosa>, under the ISC licence.
[^pywt]: G. R. Lee, R. Gommers, F. Wasilewski, K. Wohlfahrt and A. O'Leary, "PyWavelets: A Python package for wavelet analysis", Journal of Open Source Software 4(36), 1237, 2019, doi:10.21105/joss.01237. Code: <https://github.com/PyWavelets/pywt>, under the MIT licence.
[^gl84]: D. W. Griffin and J. S. Lim, "Signal estimation from modified short-time Fourier transform", IEEE Trans. Acoust., Speech, Signal Process. 32(2), pp. 236-243, 1984, doi:10.1109/TASSP.1984.1164317.
[^s98]: M. Slaney, "Auditory Toolbox, version 2", Technical Report 1998-010, Interval Research Corporation, 1998.
[^dm80]: S. B. Davis and P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences", IEEE Trans. Acoust., Speech, Signal Process. 28(4), pp. 357-366, 1980, doi:10.1109/TASSP.1980.1163420.
[^yin]: A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator for speech and music", J. Acoust. Soc. Am. 111(4), pp. 1917-1930, 2002, doi:10.1121/1.1458024.
[^pyin]: M. Mauch and S. Dixon, "pYIN: A fundamental frequency estimator using probabilistic threshold distributions", Proc. ICASSP 2014, pp. 659-663, doi:10.1109/ICASSP.2014.6853678.
[^fg66]: J. L. Flanagan and R. M. Golden, "Phase vocoder", Bell System Technical Journal 45(9), pp. 1493-1509, 1966, doi:10.1002/j.1538-7305.1966.tb01706.x.
[^vbd]: C. Valentini-Botinhao, "Noisy speech database for training speech enhancement algorithms and TTS models", University of Edinburgh, 2017, doi:10.7488/ds/2117.
[^kr87]: R. M. Karp and M. O. Rabin, "Efficient randomized pattern-matching algorithms", IBM J. Res. Dev. 31(2), pp. 249-260, 1987, doi:10.1147/rd.312.0249.
[^sch03]: S. Schleimer, D. S. Wilkerson and A. Aiken, "Winnowing: local algorithms for document fingerprinting", Proc. ACM SIGMOD 2003, pp. 76-85, doi:10.1145/872757.872770.
[^ld99]: J. Laroche and M. Dolson, "Improved phase vocoder time-scale modification of audio", IEEE Trans. Speech Audio Process. 7(3), pp. 323-332, 1999, doi:10.1109/89.759041.
