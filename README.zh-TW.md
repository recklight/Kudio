# Kudio

[![Kudio, audio processing](https://raw.githubusercontent.com/recklight/Kudio/master/docs/assets/banner.webp)](https://recklight.github.io/Kudio/)

[![PyPI](https://img.shields.io/pypi/v/kudio.svg)](https://pypi.org/project/kudio/)
[![Python](https://img.shields.io/pypi/pyversions/kudio.svg)](https://pypi.org/project/kudio/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.txt)
[![Docs](https://img.shields.io/badge/docs-recklight.github.io%2FKudio-blue.svg)](https://recklight.github.io/Kudio/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24219274.svg)](https://doi.org/10.5281/zenodo.24219274)

[English](README.md) | 繁體中文

Kudio 是處理音訊的 Python 函式庫，以語音為主：檔案、特徵、檢查沒有乾淨版本可比對的錄音、效果、
房間與電話線路、含雜訊資料的合成、降噪、錄音，以及語音論文會回報的指標。

[文件](https://recklight.github.io/Kudio/zh-TW/)裡有每個部分的指南、命令列、API 參考，以及
[每個指標怎麼和它的參考實作比對](https://recklight.github.io/Kudio/zh-TW/validation/)。

## 安裝

```bash
pip install kudio
pip install "kudio[audio,viz]"    # extras go in brackets, by name
```

需要 Python 3.9 以上。核心安裝讀得了 WAV、FLAC、OGG、MP3 和 AIFF；錄音、PESQ、DNSMOS、繪圖、
資料表、m4a 和編譯版迴圈屬於套件組，列在[入門](https://recklight.github.io/Kudio/zh-TW/getting-started/#extras)。

## 快速上手

一段乾淨訊號、同一段加上白雜訊，接著檢查、降噪、評分：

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

## 引用 Kudio

Zenodo 以 [10.5281/zenodo.24219274](https://doi.org/10.5281/zenodo.24219274) 收錄每一版，這個
DOI 指向最新的一版；GitHub 的「Cite this repository」顯示的是 `CITATION.cff` 的內容。
`kudio.cite` 寫出 Kudio 和你回報的指標所依據文獻的 BibTeX，Kudio 排第一：

```python
import kudio

print(kudio.cite(["pesq", "stoi", "si_sdr"]))
```

`kudio.metric_info("pesq").variants` 列出會改變指標數字的設定，例如 PESQ 的模式和刻度；把它們寫在
數字旁邊。

## 授權

MIT，見 [LICENSE.txt](LICENSE.txt)。
