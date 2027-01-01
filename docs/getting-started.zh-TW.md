# 入門 {#getting-started}

安裝 kudio、把一段有雜訊的錄音處理成降噪後的檔案，以及出問題時 kudio 會丟出什麼、警告
什麼、記錄什麼。

## 安裝 {#installing}

```bash
pip install kudio
```

核心安裝是 numpy、scipy、soundfile、soxr、PyYAML 和 tqdm：檔案、特徵、效果、響度、
降噪、資料集合成，以及 PESQ 和 DNSMOS 以外的所有指標。kudio 需要 Python 3.9 以上；CI
在 Linux 和 Windows 上測 3.9、3.11 和 3.13。`import kudio` 不會匯入任何選用套件，所以
缺了哪個選用套件組，要到呼叫需要它的函式時才會發現。

### 選用套件組 {#extras}

方括號要加引號，不然 zsh 會把它當成檔名萬用字元：

```bash
pip install "kudio[audio,viz]"
```

| 套件組 | 會安裝 | 用途 |
|---|---|---|
| `audio` | sounddevice | [`record`][kudio.core.stream.record]、[`StreamRecorder`][kudio.core.stream.StreamRecorder]、[`play_audio`][kudio.core.stream.play_audio]、[`list_devices`][kudio.util.check.list_devices]；Linux 上要有系統的 PortAudio，Debian 和 Ubuntu 是 `libportaudio2` |
| `pesq` | pesq | PESQ（ITU-T P.862 和 P.862.2），[`composite`][kudio.core.quality.composite] 裡也用到；PyPI 上只有原始碼，所以要有 C 編譯器，Windows 上是 MSVC Build Tools |
| `fast` | kudio-fast | 雜訊追蹤器、decision-directed 規則、`specsub` 和 `multiband`、[`StreamEnhancer`][kudio.enhance.streaming.StreamEnhancer]、[`trad_enhance`][kudio.enhance.traditional.trad_enhance]，以及 [`wer`][kudio.core.wer.wer] 和 [`cer`][kudio.core.wer.cer] 的編輯距離、[`min_cllr`][kudio.core.verification.min_cllr] 的區塊合併、[`f0`][kudio.core.pitch.f0] 的搜尋和 [`siib`][kudio.core.siib.siib] 的近鄰計數，這些迴圈的編譯版（[降噪](guide/enhancement.md#compiled-loops)）；用 CPython 時，在 Windows x64 和 x86_64、arm64 的 Linux 上安裝；其他平台，包括 macOS，這個套件組什麼都不加，kudio 用自己的 Python 跑。Alpine 這類 musl Linux、64 位元 Windows 或 Linux 上的 32 位元 Python，以及 free-threaded 的 CPython 3.14 沒有 wheel，要有 Rust 才能建置 |
| `dnsmos` | onnxruntime | [`dnsmos`][kudio.core.dnsmos.dnsmos] 和 [`dnsmos_p808`][kudio.core.dnsmos.dnsmos_p808]；權重是 Microsoft 的，把 DNS-Challenge 的 repository clone 下來，再把裡面的 DNSMOS 資料夾傳給 `model_dir=`，或設 `KUDIO_DNSMOS_DIR` |
| `viz` | matplotlib | [`kudio.util.visual`][kudio.util.visual] 裡的畫圖工具 |
| `data` | pandas、openpyxl | [`AudioEvaluate.get_df`][kudio.core.evaluator.AudioEvaluate.get_df]、[`per_file`][kudio.core.evaluator.AudioEvaluate.per_file]、[`data2xlsx`][kudio.util.conv.data2xlsx] |
| `compressed` | audioread | m4a、aac、webm，以及 ffmpeg 能解碼的其他格式（[音訊檔案](guide/audio-files.md#formats-soundfile-does-not-read)）；ffmpeg 要在 PATH 上 |
| `eval` | 不裝任何東西 | 空的套件組：STOI、ESTOI 和 SDR 只用核心安裝就能算 |
| `all` | `audio`、`eval`、`dnsmos`、`viz`、`data`、`compressed` | `pesq` 和 `fast` 以外的所有執行期套件組；`pesq` 要編譯器，`fast` 在有些平台也要 |

`[dev]`、`[check]` 和 `[docs]` 是開發 kudio 本身用的。

## 第一次使用 {#a-first-session}

一段有雜訊的錄音：檢查、降噪、評分、存檔。先在空資料夾裡執行下面這段：它會寫出
`clean.wav`，兩段有聲的片段，前後有停頓；以及 `noisy.wav`，同樣的訊號混上 2 dB SNR
的白雜訊。

??? example "產生 `clean.wav` 和 `noisy.wav`"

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

### 載入並檢查 {#load-and-check}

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

[`file_load`][kudio.core.io.file_load] 傳回 float32，取樣率是檔案本身的，或 `sr=`
指定的；多聲道會混成單聲道，除非 `mono=False`，那時形狀是 `(frames, channels)`。
[`audio_report`][kudio.core.report.audio_report] 不需要乾淨的參考訊號。它的 SNR 是拿
響的 30 ms 音框和安靜的比，所以 2 dB 混出來的檔案會讀到大約 9 dB：用來找出吵的檔案，
不是用來量混音的 SNR。

### 降噪 {#denoise}

```python
denoised = kudio.spectral_enhance(y, sr)
```

[`spectral_enhance`][kudio.enhance.spectral.spectral_enhance] 預設是 MCRA 雜訊估計加
log-MMSE 增益，傳回的樣本數和輸入一樣。

![noisy.wav 和 denoised.wav 在 4.5 秒內的音框位準，標出 noisy 位準的第 95 和第 10 百分位，相差 8.8 dB](images/start-levels-light.webp#only-light)
![noisy.wav 和 denoised.wav 在 4.5 秒內的音框位準，標出 noisy 位準的第 95 和第 10 百分位，相差 8.8 dB](images/start-levels-dark.webp#only-dark)

雜訊底從 -23.6 降到 -42.8 dBFS，音節的峰值只降了大約 1 dB。
[降噪](guide/enhancement.md)有其他的增益規則和雜訊估計方法。

### 跟乾淨訊號比對評分 {#score-against-the-clean-signal}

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

兩次呼叫都會警告參考訊號 280 個音框裡有 105 個是數位靜音，segmental SNR 把這些音框算成
它的下限 -10 dB。[`score`][kudio.core.evaluator.score] 不給清單時會算 `snr`、
`si_sdr`、`segsnr`、`sdi`、`stoi`、`estoi` 和 `sdr`，裝了 `[pesq]` 且取樣率是 8 或
16 kHz 時再加上 `pesq`。它拿第 *i* 個樣本和第 *i* 個樣本比，所以可能錯開的一對要先
[`align`][kudio.core.align.align]：見[品質評估](guide/metrics.md)。

### 存檔 {#save}

```python
kudio.save_wave("denoised.wav", denoised, sr)
print(kudio.audio_info("denoised.wav"))
```

```text
denoised.wav: 4.500s, 16000 Hz, 1ch, PCM_16, peak 0.3796
```

[`save_wave`][kudio.core.io.save_wave] 預設寫 16 位元 PCM，`subtype=` 可以改（`.ogg` 和 `.mp3` 裝不了 PCM，各寫 Vorbis 和 MP3）；整數格式
會把超過 ±1.0 的部分削掉，NaN 或 inf 則直接拒絕。在 shell 裡，這一段就是
`kudio report noisy.wav` 和 `kudio enhance noisy.wav denoised.wav`（[命令列](cli.md)）。

## 錯誤 {#errors}

kudio 自己的例外都繼承 [`KudioError`][kudio.exceptions.KudioError]：

| 類別 | 什麼時候丟出 |
|---|---|
| [`AudioIOError`][kudio.exceptions.AudioIOError] | 檔案讀不了或寫不了；[`UnsupportedFormatError`][kudio.exceptions.UnsupportedFormatError] 是它的子類別，kudio 本身不會丟 |
| [`FeatureError`][kudio.exceptions.FeatureError] | 轉換或量測拒絕輸入：形狀不對、太短、方法或參數不認得；它也是 `ValueError` |
| [`DeviceError`][kudio.exceptions.DeviceError] | 沒有能錄音的輸入裝置，或 sounddevice 找不到 PortAudio 函式庫 |
| [`SynthesisError`][kudio.exceptions.SynthesisError] | [`Synthesizer`][kudio.core.synth.Synthesizer] 不肯清空放著輸入檔的資料夾、工作目錄、家目錄或檔案系統根目錄，或遇到沒辦法設定 SNR 的靜音檔 |
| [`DependencyError`][kudio.exceptions.DependencyError] | 缺選用套件；它也是 `ImportError`，訊息裡寫著怎麼安裝 |

`KudioError` 以外的情況：

- 參數檢查丟 `ValueError` 或 `TypeError`：不認得的指標、給指標的立體聲對、取樣率 0。
- 輸入不存在時，丟什麼要看是誰在讀。讀音訊的函式，例如
  [`file_load`][kudio.core.io.file_load]、[`audio_info`][kudio.core.io.audio_info]、
  [`convert_folder`][kudio.core.io.convert_folder]，丟 `AudioIOError`；
  [`load_wave`][kudio.core.io.load_wave] 和 [`score_dataset`][kudio.core.dataset_score.score_dataset]
  丟 `ValueError`；讀文字檔的 [`load_labels`][kudio.core.dataset.load_labels]、
  [`load_manifest`][kudio.core.dataset.load_manifest]、[`load_rttm`][kudio.core.diarization.load_rttm]、
  `Standardizer.load`，以及 [`Synthesizer`][kudio.core.synth.Synthesizer]，丟 `FileNotFoundError`；
  [`LoadAudio`][kudio.core.io.LoadAudio] 丟 `NotADirectoryError`。
- 路徑可以是 `str` 或任何 `os.PathLike`，`pathlib.Path`、`os.scandir` 的項目都行；路徑的清單或
  tuple 裡也可以放這些。整數放在路徑的位置，一律是 `TypeError`，訊息寫出函式和它要的東西：
  `load_manifest(): path is a path, a str or os.PathLike, got int 3`。`open()` 會把整數當成檔案
  描述元，不擋的話會讀到你開著的另一個檔。其他型別完全不對的參數，例如把 `None` 當路徑，可能在
  kudio 檢查之前就在 Python 本身出錯：`load_manifest(None)` 丟的是 Python 自己的 `TypeError:
  expected str, bytes or os.PathLike object, not NoneType`，前面沒有函式名稱。
- 每個指標都會拒絕 NaN、inf 和 int64 樣本，丟出以指標名稱開頭的 `ValueError`；沒有東西
  可算時，例如空的一對或靜音的參考訊號，給 nan 並發一次 `UserWarning`。
- 樣本遠超過 ±1、大到計算放不下時會被拒絕：用 float32 計算或傳回 float32 的函式，超過 3.4e38
  就拒絕；要把樣本平方的，平方或平方和放不進它的型別（float32 或 float64）就拒絕。訊息寫出樣本到多大、哪一步放不下：
  `f0(): the samples go as high as 1e+39, and float32, which it works in, holds 3.4e+38 at most;
  audio runs from -1 to 1`。例外是 `FeatureError`，`resample` 丟 `ValueError`，`save_wave` 丟
  `AudioIOError`。float32 的片段乘上增益後會超過 3.4e38 的，也一樣拒絕。平方 float64 放不下的
  一對，度量不是照滿刻度時一樣評分，就是給 nan，並警告它太大聲、平方放不下。
- 記憶體不夠一律是 Python 自己的 `MemoryError`：kudio 不把它說成檔案讀不了，`convert_folder`、
  `enhance_folder`、`score_dataset`、`compare_enhancers` 也不把它記成某一項的失敗。
- 緩衝區等超過 `timeout=` 時丟 `TimeoutError`。
- [`play_audio`][kudio.core.stream.play_audio] 播不了時不丟例外，而是傳回一段說明；播成功
  傳回 `None`；把數字放在聲音的位置仍是 `TypeError`。

訊息怎麼寫有兩條規則。檢查參數和數值的訊息，以你呼叫的函式名稱開頭，檢查寫在它內部呼叫的
函式裡也一樣：`save_wave(): sr must be a positive whole rate, got 0`。檔案找不到、讀不了、
寫不了的訊息，寫明是哪一個檔和原因：`Could not load audio file: take.wav (no such file)`，
例外是 `AudioIOError`、`FileNotFoundError` 這類。文字檔也是同樣的說法，包括標籤軌、manifest、
RTTM、`Standardizer` 的檔、設定檔和逐筆分數：`Could not write label file: x.json (it is a folder,
not a file)`，例外是 `IsADirectoryError`，沒有寫入權限時是 `PermissionError`。`DeviceError`
寫明是哪個裝置、為什麼失敗。

## 警告與記錄 {#warnings-and-logging}

`UserWarning` 表示音訊或結果本身有問題：檔案裡有 NaN、片段被推過滿刻度、兩個訊號被裁到
相同長度。不開 logging 也看得到。記錄裡是例行的事，寫在 `kudio` 底下的 logger，程式
沒設定 `logging` 之前什麼都不會印出來；`logging.basicConfig(level=logging.WARNING)`
之後，以 `rename=False` 向 [`check_file`][kudio.core.io.check_file] 要一個已被佔用的檔名，會記下
`WARNING:kudio.core.io:Existing file will be overwritten: noisy.wav`。預設則是換一個沒被佔用的
名字給你，並在 `INFO` 記一筆。

`kudio` 指令的記錄等級是 `INFO`，加 `-v` 是 `DEBUG`。`TQDM_DISABLE=1` 會關掉批次工具的
進度條（tqdm 4.66 以上）。

刻意不出聲的地方：[`pesq`][kudio.core.evaluator.pesq] 在 16 kHz 預設給寬頻 MOS-LQO，
`mode=` 和 `scale=` 可以改；所有用到亂數的地方都收 `seed=`，預設 `None`，每次執行重新抽。

## 執行緒 {#threads}

多個執行緒同時呼叫時，各自的結果和警告互不影響：一次呼叫的警告送到發出這次呼叫的執行緒，
[`score_dataset`][kudio.core.dataset_score.score_dataset] 的 notes 只收它這次呼叫裡 kudio 自己的
警告，不收別的執行緒或別的套件的。不能讓兩個執行緒同時用的：

- 有狀態的同一個物件：`Synthesizer`、`AudioDataManager`、`Standardizer`、`StreamEnhancer`、
  `AudioEvaluate`、`NoiseTracker` 或 `DecisionDirected`。每個執行緒用自己的一個。`AudioBuffer`
  自己有鎖；`StreamRecorder` 讀音量的方法在任何執行緒都能呼叫（[即時音訊](guide/live-audio.md)）。
- `kudio.cli.main()`：它會改整個行程的警告設定、`kudio` logger 的 handler 和等級，以及標準輸出的
  編碼處理。它是一個行程的入口；在別的程式的執行緒裡呼叫，這些設定會改到所有人。
- `kudio.util.visual`：它用 matplotlib 的 pyplot 畫圖，pyplot 不是設計給多執行緒用的。

`score_dataset` 和 `enhance_folder` 的 `jobs` 大於 1 時，啟動子行程的那一段會暫時設定 BLAS 執行緒數的
環境變數（`OMP_NUM_THREADS` 這類）。你的其他執行緒剛好在這時候開行程，也會拿到這些值，影響的是它的速度，
不是算出來的東西。

在 kudio 呼叫裡另開的執行緒（例如你傳進去的 callback 開的），一開始沒有那次呼叫的 context，
所以它裡面的警告不會進那次呼叫的 notes；kudio 自己開的執行緒會帶著那份 context。另外，同一行
程式碼發出的警告，Python 預設在整個行程只顯示一次，不管是哪個執行緒發的。

### KUDIO_THREADS {#kudio_threads}

[`srmr`][kudio.core.srmr.srmr] 和 [`ncm`][kudio.core.intelligibility.ncm] 會同時算好幾個頻帶，一個
執行緒算一個，開幾個執行緒分數都逐位元相同。裝了 kudio-fast 0.3 以上時，[`siib`][kudio.core.siib.siib] 的通道
也這樣分。環境變數 `KUDIO_THREADS` 是一次呼叫最多開幾個執行緒，收 1 以上的整數。其他的值會丟
`ValueError`：`srmr`、`ncm`、`siib` 本身會丟，`siib` 有沒有裝 kudio-fast 都一樣；指標裡有這三個其中之一時，
`score` 和 `score_dataset` 在開始算之前就丟。沒設時開 4 個，這個行程能用的 CPU 不到 4 個就照 CPU 數；
檔案長的時候再少開，讓第一個以外的執行緒合計最多多用約 1 GB
記憶體：16 kHz 下，144 秒以內 4 個，217 秒以內 3 個，434 秒以內 2 個，再長就 1 個。自己設了數字就照那個
數字，不看長度；長檔那時要用多少記憶體，`srmr` 的 docstring 有寫。`siib` 的執行緒幾乎不另外佔記憶體，
多長都開 4 個。

它管不到 numpy 的 BLAS 函式庫開的執行緒，那邊看的是 `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS` 或那個
函式庫自己讀的變數；也不管 `score_dataset` 和 `enhance_folder` 的 `jobs`，那是行程數。在
`multiprocessing` 開的行程裡，不管是你自己的行程池、`ProcessPoolExecutor` 還是 kudio 的子行程，一次呼叫
只用 1 個執行緒，因為 CPU 要和其他行程分；設了 `KUDIO_THREADS`，每個行程就各開那麼多。你自己開的執行緒不算，
在裡面呼叫一樣各開 4 個；要同時評好幾個檔，就設 `KUDIO_THREADS=1`。

用別的方法另外開的行程，例如開好幾個終端機各跑一個腳本、用 `subprocess` 起的、由沒有綁核心的排程起的，也是
每個各開 4 個；要像在行程池裡那樣各開 1 個，就設 `KUDIO_THREADS=1`。在 Intel Core i5-13600K（20 個執行緒）
上，四個行程同時算 `srmr` 和 `ncm`，各開 4 個比各開 1 個，10 秒的檔早 23% 做完，60 秒的檔晚 7%。八個行程
算 10 秒的檔，晚 12%。檔案長，或行程數乘以 4 超過 CPU 的執行緒數時，就設 `KUDIO_THREADS=1`。

[使用指南](guide/index.md)依工作挑頁面，[API 參考](reference/index.md)有每個參數。
