# Kudio

[![Kudio, audio processing](https://raw.githubusercontent.com/recklight/Kudio/master/docs/assets/banner.webp)](https://recklight.github.io/Kudio/)

[![PyPI](https://img.shields.io/pypi/v/kudio.svg)](https://pypi.org/project/kudio/)
[![Python](https://img.shields.io/pypi/pyversions/kudio.svg)](https://pypi.org/project/kudio/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.txt)
[![Docs](https://img.shields.io/badge/docs-recklight.github.io%2FKudio-blue.svg)](https://recklight.github.io/Kudio/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24219274.svg)](https://doi.org/10.5281/zenodo.24219274)

English | [繁體中文](README.zh-TW.md)

Kudio is a Python library for audio, speech most of all: files, features, checks
on a recording that has no clean original, effects, rooms and phone lines,
noisy-data synthesis, denoising, recording, and the metrics speech papers report.

The [documentation](https://recklight.github.io/Kudio/) has a guide to each
part, the command line, the API reference, and
[how each metric is checked](https://recklight.github.io/Kudio/validation/)
against its reference implementation.

## Install

```bash
pip install kudio
pip install "kudio[audio,viz]"    # extras go in brackets, by name
```

Python 3.9 or newer. The core install reads WAV, FLAC, OGG, MP3 and AIFF;
recording, PESQ, DNSMOS, plots, dataframes, m4a and the compiled loops come as
extras, listed under
[Getting started](https://recklight.github.io/Kudio/getting-started/#extras).

## Quick start

A clean signal, the same under white noise, then a check, a denoiser and a
score:

```python
import numpy as np
import kudio

sr = 16000
t = np.arange(4 * sr) / sr
phase = 2 * np.pi * np.cumsum(120 + 20 * np.sin(np.pi * t)) / sr
voice = sum(np.sin(k * phase) / k for k in range(1, 20))
clean = (0.1 * voice * np.clip(np.sin(3 * np.pi * t), 0, None)).astype(np.float32)
noisy = kudio.add_noise_snr(clean, np.random.default_rng(7).standard_normal(len(t)),
                            snr_db=0, seed=0)
kudio.save_wave("noisy.wav", noisy, sr)

y, sr = kudio.file_load("noisy.wav")            # float32, at the file's own rate
print(kudio.audio_report(y, sr))                # no clean reference needed
denoised = kudio.spectral_enhance(y, sr)        # log-MMSE over an MCRA noise estimate
s = kudio.score(clean, denoised, sr, ["si_sdr", "stoi"])
print(f"SI-SDR {s['si_sdr']:.2f} dB, STOI {s['stoi']:.3f}")
kudio.save_wave("denoised.wav", denoised, sr)
```

```text
4.00s @ 16000 Hz · peak -10.1 dBFS · -22.8 LUFS · SNR~7 dB · bandwidth 8000 Hz
SI-SDR 8.34 dB, STOI 0.725
```

## Citing Kudio

Zenodo archives the releases under
[10.5281/zenodo.24219274](https://doi.org/10.5281/zenodo.24219274), which
resolves to the newest one, and `CITATION.cff` holds what GitHub shows under
"Cite this repository". `kudio.cite` writes the BibTeX for Kudio and for the
works behind the metrics you report, Kudio first:

```python
import kudio

print(kudio.cite(["pesq", "stoi", "si_sdr"]))
```

`kudio.metric_info("pesq").variants` lists the settings that change a metric's
number, such as PESQ's mode and scale; put them next to the number.

## License

MIT — see [LICENSE.txt](LICENSE.txt).
