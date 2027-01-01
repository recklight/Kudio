# 降噪 {#denoising}

`kudio.enhance` 是單聲道的統計式降噪：不用模型，不用下載任何東西。它估計雜訊，算出每個
時頻 bin 裡有多少語音，再依此把每個 bin 調小。七種增益規則可以配四種雜訊估計方法中的任何一種，
其中四種規則也能在即時串流上執行。

??? example "範例使用的片段"

    16 kHz、五秒：兩個諧波「人聲」，前、中、後都有停頓，整段混上 5 dB SNR 的白雜訊。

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

## 什麼時候用 {#when-to-use-it}

| 你手上有 | 用 |
|---|---|
| 一段有雜訊的片段 | [`spectral_enhance`][kudio.enhance.spectral.spectral_enhance] |
| 一段片段，想知道哪個方法適合它 | [`compare_enhancers`][kudio.enhance.spectral.compare_enhancers] |
| 還在進來的音訊 | [`StreamEnhancer`][kudio.enhance.streaming.StreamEnhancer] |
| 一整個資料夾的錄音 | [`enhance_folder`][kudio.enhance.spectral.enhance_folder] |

殘響和掉的封包不是雜訊，這裡沒有東西能還原它們（[房間與通道](degradation.md)）；所有頁面列在
[依工作挑頁面](index.md#pick-a-page-by-the-job)。

## 一行呼叫 {#one-call}

```python
enhanced = kudio.spectral_enhance(noisy, sr)   # log-MMSE, MCRA noise estimate
print(f"SI-SDR {kudio.si_sdr(clean, noisy):.2f} dB -> {kudio.si_sdr(clean, enhanced):.2f} dB")
```

```text
SI-SDR 4.98 dB -> 12.21 dB
```

![有雜訊的片段和 log-MMSE 輸出在 0 到 4 kHz 的頻譜圖。前兩秒之後，輸出的雜訊低了大約 19 dB，諧波完好；在那之前還留著一條條水平的殘餘雜訊。](../images/enhancement-before-after-light.webp#only-light)
![有雜訊的片段和 log-MMSE 輸出在 0 到 4 kHz 的頻譜圖。前兩秒之後，輸出的雜訊低了大約 19 dB，諧波完好；在那之前還留著一條條水平的殘餘雜訊。](../images/enhancement-before-after-dark.webp#only-dark)

輸出是 float32，長度和輸入相同，逐樣本對齊。方法自己的參數用關鍵字傳，`hop_length=` 預設是
`n_fft` 的四分之一；會拒絕的情形見[邊界與錯誤](#limits-and-errors)。

## 增益規則與雜訊估計 {#gain-rules-and-noise-estimators}

每種規則都把雜訊估計 $\lambda_d(k,l)$ 變成介於下限和 1 之間、乘在複數頻譜上的增益，相位
維持有雜訊的那個。`wiener`、`mmse_stsa`、`logmmse` 和 `omlsa` 會經過 Ephraim 和 Malah 的
決策導向先驗 SNR $\xi$[^em84]，$\alpha = 0.98$，$\gamma$ 上限 40 dB，$\xi$ 下限 −25 dB。

| 方法 | 做什麼 | 自己的參數 |
|---|---|---|
| `specsub` | 功率譜相減[^boll]，固定的過度相減[^berouti] 加上下限 | `over_subtraction` 2.0、`spectral_floor` 0.002 |
| `multiband` | 依各頻帶的 SNR 決定相減係數[^kamath] | `bands` 6、`spectral_floor` 0.002 |
| `wiener` | 增益 $\xi/(1+\xi)$ | `alpha` 0.98 |
| `mmse_stsa` | 振幅的 MMSE 估計[^em84] | `alpha` 0.98 |
| `logmmse` | 對數振幅域的 MMSE[^em85]；預設 | `alpha` 0.98 |
| `omlsa` | 以語音存在機率加權的 log-MMSE[^omlsa] | `alpha` 0.98、`q` 0.30 |
| `spectral_gate` | 高於雜訊估計變動幅度的平滑門檻遮罩 | `n_std_thresh` 1.5、`prop_decrease` 1.0、`freq_smooth_hz` 500、`time_smooth_ms` 50 |

除了 `spectral_gate` 都收 `gain_floor_db`，預設 −25 dB：一個 bin 最多能調小多少。
[`METHODS`][kudio.enhance.spectral.METHODS] 存著每個參數的預設、範圍、步距、單位和一句說明，
GUI 可以直接拿來建控制項。

| 估計方法（`noise=`） | 假設 | `noise_kwargs` | 串流 |
|---|---|---|---|
| `mcra`（預設） | 每個 bin 的滑動平均，在 bin 比滑動最小值高 5 倍時停住[^mcra] | `window=100`、`delta=5` | 可 |
| `quantile` | 每個 bin 在整個檔案上的低分位數，放大到穩定雜訊的平均 | `quantile=0.15` | 不可 |
| `initial` | 開頭的音框只有雜訊 | `n_frames=6` | 可 |
| `minimum` | 平滑頻譜的滑動最小值乘上偏差係數 | `window=60`、`bias=1.5`、`smoothing=0.85` | 可 |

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

這裡 `initial` 最好，因為片段開頭剛好是半秒只有雜訊，完全符合它的假設；
[`NOISE_ESTIMATORS`][kudio.enhance.spectral.NOISE_ESTIMATORS] 對每種方法各有一句說明。`mcra`
一開始估得太低，大約要 1.6 s 才穩定，就是圖裡那些條紋。
[`estimate_noise_psd`][kudio.enhance.spectral.estimate_noise_psd]、
[`make_noise_tracker`][kudio.enhance.spectral.make_noise_tracker]、
[`DecisionDirected`][kudio.enhance.spectral.DecisionDirected] 和
[`make_gain_rule`][kudio.enhance.spectral.make_gain_rule] 是組成這些方法的零件，可以拿去寫自己
的迴圈。

## 挑選方法 {#choosing-a-method}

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

[`compare_enhancers`][kudio.enhance.spectral.compare_enhancers] 執行要求的每一組（方法、估計方法），
各傳回一個 [`EnhanceResult`][kudio.enhance.spectral.EnhanceResult]：時間、底噪和響度；有
`reference=` 時再加上 SNR、SI-SDR 和 `delta_snr_db`，也就是比輸入多賺的 SNR。預設
`metrics=True` 會加上 STOI，裝了 `kudio[pesq]` 再加上 PESQ。失敗的那一組會帶著 `error` 傳回。
其他關鍵字只交給收它的那幾組。沒有參考訊號時
只有底噪和響度，而底噪最低的不一定最好。

`(y, sr)` 的函式，單獨給或以 `(name, function)` 給，也能放進同一張表，估計方法欄寫 `own`
（[`CustomEnhancer`][kudio.enhance.spectral.CustomEnhancer]），所以用
[KudioEnhance](https://github.com/recklight/KudioEnhance) 訓練的模型可以和這些方法一起排名。

## 幫不上忙的情況 {#where-it-does-not-help}

同樣的白雜訊以四種輸入 SNR 混進上面那段片段的人聲，每種增益規則都配 MCRA，以 `delta_snr_db`
計分；最好和最差指的是 `spectral_gate` 以外的六種規則：

| 輸入 SNR | 最好的規則 | 其他六種裡最差的 | `spectral_gate` |
|---|---|---|---|
| -5 dB | +10.5 | +7.1 | +7.1 |
| 5 dB | +7.5 | +6.1 | +1.2 |
| 15 dB | +3.2 | +0.5 | -8.2 |
| 20 dB | -0.3 | -4.0 | -13.4 |

在這段片段上配 MCRA，輸入越乾淨，能改善的越少，到 20 dB 時每種規則都讓片段變得更差。這只對 MCRA
和這種停頓不多的片段成立，不是 20 dB 就不能降噪：前面先有一秒只有雜訊、用 `noise="initial"`
從那一秒取雜訊時，六種規則在 20 dB 多 +6.0 到 +9.8 dB，配 `mcra` 則仍少 2.7 到 7.1 dB。MCRA
需要停頓：兩段人聲一句接一句、中間沒有停頓時，`logmmse` 配 `mcra` 在 5 dB 只多 +0.9 dB，有停頓
時是 +7.4。[`tools/validation/enhancement_gains.py`](https://github.com/recklight/Kudio/blob/master/tools/validation/enhancement_gains.py) 產生這張表和
這些數字。

## 還在進來的音訊 {#audio-that-is-still-arriving}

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

[`StreamEnhancer`][kudio.enhance.streaming.StreamEnhancer] 用同樣的更新方式，一次處理任意大小的
區塊。延遲是一個音框，`n_fft / sr`，是等待而不是位移，所以輸出的第 *i* 個樣本和輸入的第 *i*
個對齊；[`flush`][kudio.enhance.streaming.StreamEnhancer.flush] 處理最後不滿一個音框的部分，
[`reset`][kudio.enhance.streaming.StreamEnhancer.reset] 為下一段錄音清掉所有狀態。最前面
`n_fft - hop_length` 個樣本（預設是 384 個）會淡入：蓋在它們上面的音框只到了一部分，若除以那一部分的
窗能量，反而會把它們放大。
[`STREAMABLE_METHODS`][kudio.enhance.streaming.STREAMABLE_METHODS] 裡的四種規則能配 `mcra`、
`initial` 或 `minimum` 串流。請餵它
[`StreamRecorder.drain()`][kudio.core.stream.StreamRecorder.drain]，不要用 `tail()`，並保持
單聲道（[錄音與即時檢視](live-audio.md)）。

## 整個資料夾 {#a-whole-folder}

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

[`enhance_folder`][kudio.enhance.spectral.enhance_folder] 像 [`convert_folder`][kudio.core.io.convert_folder]
一樣保留子資料夾結構，傳回 [`EnhanceFolderResult`][kudio.enhance.spectral.EnhanceFolderResult]：
有檔案失敗時為假，`report=True` 時附上量到的底噪。方法和參數在第一個檔案之前就檢查一次。檔案以
單聲道載入、寫成 16 位元 PCM；輸出檔名已被佔用時會換一個，除非 `overwrite=True`。

`jobs=4` 同時處理四個檔案，一個行程一個。寫出的樣本逐位元相同，檔名、失敗清單、警告和它們的順序也都
一樣，只有方法執行時才 import 的模組例外。它 import 時發的警告，每個 import 它的行程都會發，所以前一次
呼叫發過了，這次還可能再發，在 `always` 下每個行程各發一次；有檔案在主行程重做時，這種模組在子行程發過的
警告，在 `default` 下也可能說兩次。子行程大約 0.8 秒才做完第一個檔，所以適合長檔或檔案很多的時候：16 kHz、log-MMSE、四個行程，BLAS 的
執行緒數照 numpy 的預設，200 個 10 秒的檔從 14.66 秒變 4.95 秒，是 2.96 倍；200 個 3 秒的檔從 5.45 秒變
2.35 秒，是 2.32 倍。只有幾個檔時反而比較慢。用到 `jobs` 的腳本要有 `if __name__ == '__main__':`；拿 callable 當方法時
它要能 pickle，模組最外層的函式可以，lambda 不行。子行程是照名字去 import 它，所以在筆記本或互動模式裡定義的
函式要先搬進 `.py` 檔；用 `python -` 從標準輸入跑的程式不能用 `jobs`。

## 兩個固定配方 {#two-fixed-recipes}

[`trad_enhance`][kudio.enhance.traditional.trad_enhance] 是取自 Loizou《Speech Enhancement:
Theory and Practice》的一個配方：512 樣本的 Hamming 音框、50 % 重疊、MCRA 雜訊估計、依 SNR
決定係數的功率譜相減，最後是 Wiener 式的增益，沒有任何參數可調；在這段片段上 SI-SDR 是
14.09 dB。
[`wavelet_low_pass_filter`][kudio.enhance.traditional.wavelet_low_pass_filter] 對 `db2` 分解的
細節係數，以峰值的 `thres` 倍做軟閾值，預設 0.8 時等於很重的低通。

`kudio enhance in.wav out.wav --method omlsa --noise mcra --set q=0.4` 和
`kudio compare in.wav --reference clean.wav --noises all` 在 shell 裡做同樣的事
（[命令列](../cli.md)）。

## 編譯版迴圈 {#compiled-loops}

`pip install "kudio[fast]"` 會加裝 [kudio-fast](https://pypi.org/project/kudio-fast/)，
也就是逐幀那些迴圈的編譯版：`mcra`、`minimum`、`initial` 三個追蹤器，四種 decision-directed
規則，`specsub` 和 `multiband`，[`StreamEnhancer`][kudio.enhance.streaming.StreamEnhancer]
的每一幀，以及 [`trad_enhance`][kudio.enhance.traditional.trad_enhance] 的每一幀。呼叫方式完全
不變，所有檢查和拒絕也還是 kudio 自己做。在一台 Intel Core i5-13600K、Windows 11，配 Python 3.13.9、
numpy 2.5.5、scipy 1.18.1 上，十秒、16 kHz 的音訊，`spectral_enhance` 用 log-MMSE 從 54 ms 變成
25 ms，`StreamEnhancer` 以 10 ms 區塊從 80 ms 變成 26 ms，`trad_enhance` 從 47 ms 變成 7.4 ms。
離線路徑除了 `mmse_stsa` 都和 kudio 逐位元相同；numpy 或 scipy 的 exp、log10、power
不是 C 函式庫的時候（有 AVX-512 的處理器上的 numpy，scipy 1.13 和 1.10 的 Windows wheel），
`logmmse`、`omlsa` 和 `multiband` 也會例外。這些、串流和 `trad_enhance` 每個樣本最多差一個
float32 ulp，低於片段峰值 1e-15 的捨入雜訊不算（[kudio 和 kudio-fast](../validation.md#kudio-and-kudio-fast)）。
裝了就會用，不用另外開；要和沒裝時算出來的逐位元相同，用下面講的 `use_fast('off')` 換回 kudio 自己的 Python。

kudio-fast 也有 [`wer`][kudio.core.wer.wer]、[`cer`][kudio.core.wer.cer]、
[`word_errors`][kudio.core.wer.word_errors] 和 [`char_errors`][kudio.core.wer.char_errors] 用的編輯距離。
次數都是整數，和 Python 算的相同。[`min_cllr`][kudio.core.verification.min_cllr] 把試驗合併成區塊的
那個迴圈它也有，區塊也都是整數，同樣相同。[`f0`][kudio.core.pitch.f0] 在各幀之間找最可能的走法，
這段搜尋也有編譯版，音高、有聲無聲的判斷和機率都逐位元相同。從 0.3 起，[`siib`][kudio.core.siib.siib]
的近鄰計數它也有，通道分給 [`KUDIO_THREADS`](../getting-started.md#kudio_threads) 給的執行緒數一起算，分數
逐位元相同：cKDTree 可能留下兩個一樣遠的鄰居其中任一個的通道，照沒裝時一樣用 Python 算。

Windows x64，以及 x86_64 和 arm64 的 glibc Linux（manylinux）上的 CPython 有 wheel，`[fast]` 也只在這些平台上裝
kudio-fast。在其他平台，包括 macOS，`pip install "kudio[fast]"` 只裝 kudio，不會報錯，迴圈照樣用 Python 跑，
不會比沒加 `[fast]` 快。有些環境沒有 wheel，`[fast]` 卻分不出來，會讓 pip 從原始碼建置 kudio-fast，要有 Rust：
同樣是這兩種處理器的 musl Linux，例如 Alpine；64 位元 Windows 或 Linux 上的 32 位元 Python；free-threaded 的
CPython 3.14。`[fast]` 不裝的平台，例如 Mac，要用就 `pip install kudio-fast`，也是從原始碼建置；kudio-fast 0.3
沒有在 macOS 上測過。

`StreamEnhancer` 和沒裝 kudio-fast 時一樣可以 `copy.deepcopy`、可以 pickle（`omlsa` 的串流例外：
可以複製，但和 5.0.1 一樣不能 pickle，裝不裝 kudio-fast 都是），串流做到一半也行；在同一台機器
上，副本接下去的輸出和原本的逐位元相同。numpy 和 kudio-fast 有些程式會依處理器選用，換一台機
器，捨入可能不一樣。從 5.2 起，同一個主版本內，舊版存的 `StreamEnhancer` 新版讀得回來、接著算；
反方向不保證。kudio 5.0.0 和 5.0.1 pickle 的串流讀回來以後用 Python 接著算，裝不裝 kudio-fast 都
一樣，直到它自己 `reset()`；算出來的和走 Python 的新串流從頭餵同一段音訊一樣。在同一台機器上、用存
的時候那版 numpy 和 scipy 讀回來，就逐位元相同；版本不同時，它帶來的視窗和累加值可能和新串流差在最
後幾位（scipy 1.10 和 1.18 算出來的 Kaiser 視窗就差幾個 ulp），比過的例子輸出都還是逐位元相同，但
這點不保證。kudio-fast 跑著的時候 pickle 的串流，讀回來的地方也要裝 kudio-fast，
而且要 kudio 5.2 以上；kudio 5.0.1 讀得進來，湊不滿一幀的 `process()` 也照常回空陣列，但到下一個整
幀或 `flush()` 就會丟 TypeError。

[`use_fast`][kudio._fast.use_fast] 決定整個行程用不用；程式裡沒有設時，環境變數 `KUDIO_FAST` 做同一件事：

| 模式 | 做什麼 |
|---|---|
| `auto` | 預設：裝了而且能用就用 kudio-fast，否則用 Python |
| `off` | 用 kudio 自己的 Python，和沒裝 kudio-fast 時逐位元相同 |
| `require` | 一定用 kudio-fast，不然就報錯：用不了時丟 `DependencyError`；某個呼叫 kudio-fast 沒辦法照 kudio 的做法跑時，丟 `FeatureError` |

程式裡設的蓋過環境變數，`use_fast(None)` 把決定交回環境變數。`KUDIO_FAST` 收 `auto`、`off`、`0`（等於
off）和 `require`，大小寫都可以，設成空字串或只有空白就當作沒設；其他的值，第一個讀到它的呼叫就丟
`ValueError`，`1` 也一樣，因為它分不出是 auto 還是 require。kudio 自己開的子行程，`Synthesizer`、
`load_waves`、`map_waves`、`score_dataset` 和 `enhance_folder` 的 workers，也會拿到程式裡設的值。

`spectral_enhance`、`estimate_noise_psd`、`trad_enhance`、`wer`、`cer`、`word_errors`、`char_errors`、
`min_cllr`、`f0` 和 `siib` 每次呼叫都看一次模式；`StreamEnhancer` 只在建立和 `reset()` 時看，在那之前一直用
當初選的迴圈。複製出來的串流，或從 pickle 讀回來的，不算新建立：不管現在是哪個模式，都沿用原本那條串流的迴圈，直到它自己 `reset()`。所以在 `off` 之下，kudio-fast 跑著時
pickle 的串流讀回來還是用 kudio-fast；在 `require` 之下，原本用 Python 跑的讀回來還是 Python。要確定的話，
看 [`StreamEnhancer.backend`][kudio.enhance.streaming.StreamEnhancer.backend]。

`require` 只管 kudio-fast 有的那幾個迴圈：`mcra`、`minimum`、`initial` 三個追蹤器，四種
decision-directed 規則，`specsub`、`multiband`，`StreamEnhancer` 和 `trad_enhance` 的每一幀，
編輯距離，`min_cllr` 的區塊合併，`f0` 的搜尋，以及 `siib` 的近鄰計數。quantile 的雜訊估計、`spectral_gate`
的增益，以及增強、錯誤率、`min_cllr`、`f0` 和 `siib` 以外的東西，在哪個模式下都用 Python 跑。直接呼叫 `make_noise_tracker`
給的追蹤器或 `DecisionDirected` 的 `update()` 也一樣：kudio-fast 換掉的是外面逐幀的那層迴圈，不是這兩個
類別。在 kudio-fast 有的迴圈裡，設定給的是 numpy 純量時，例如 `omlsa` 的 `q=np.float32(0.4)`，`auto`
會讓那個迴圈留在 Python：這時 numpy 有些步驟會換成另一種精度，編譯版迴圈不照這個走。`require` 時則丟
`FeatureError` 講明原因。kudio 自己轉成整數的那幾個，`n_frames`、`minimum` 追蹤器的 `window` 和 `bands`，
照樣交出去。

一對逐字稿去掉相同的頭尾後，有一邊只剩一個詞（`cer` 是一個字）要對齊時，在哪個模式下都用 Python 算，
這時 Python 一樣快。

`siib` 的通道裡，kudio-fast 找到某個點的第 k 和第 k+1 近的其他點一樣遠時，那個通道在哪個模式下也都用 Python 算，
`require` 時也不丟錯：這時的計數要看 cKDTree 留下兩個裡的哪一個，kudio-fast 沒辦法知道。

[`fast_info()`][kudio._fast.fast_info] 回傳現在的模式、kudio-fast 能不能用、它的版本，不能用時還有原因：
`'not installed'`、`'no compiled module'`、`'does not import'` 或 `'other interface'`。`kudio --version`
的第二行印的是同樣的內容，例如 `kudio-fast 0.3.0 (auto)` 或 `kudio-fast not used: not installed (auto)`。
裝了 kudio-fast 卻匯入不了，或是這個 kudio 不認得它的介面，記錄裡會有一次警告，迴圈改用 Python 跑。不含
編譯迴圈的 kudio-fast，也就是純 Python 的 wheel，則不警告，安靜地不用。`[fast]` 只裝 kudio-fast 0.3.x，
也就是這個 kudio 認得介面的那個系列：kudio-fast 只在次版本變動時才改介面。

## 邊界與錯誤 {#limits-and-errors}

| 函式 | 拒絕 | 照做 |
|---|---|---|
| [`spectral_enhance`][kudio.enhance.spectral.spectral_enhance] | 兩個聲道、NaN 或 inf、超過 3.4e38、float32（它計算用的型別）放不下的樣本、短於一個音框（`n_fft`，512）的片段；不認得的方法、估計方法或參數，並列出它認得的；超出範圍的參數；視窗重疊太少的跳距（[`FeatureError`][kudio.exceptions.FeatureError]） | |
| [`compare_enhancers`][kudio.enhance.spectral.compare_enhancers] | 超過 3.4e38、float32 放不下的樣本；沒有任何一組收的關鍵字，以及 `noise=` 和 `noises=` 一起給，都在執行之前（`FeatureError`）；參考訊號和片段長度差太多，較長那段有一半以上量不到（`ValueError`） | |
| [`StreamEnhancer`][kudio.enhance.streaming.StreamEnhancer] | 不在 [`STREAMABLE_METHODS`][kudio.enhance.streaming.STREAMABLE_METHODS] 裡的規則，並給出離線的呼叫方式；要整個檔案才算得出來的 `noise="quantile"`；兩個聲道、NaN 或 inf，或樣本超過 3.4e38、float32（它傳回的型別）放不下的區塊（`FeatureError`） | |
| [`enhance_folder`][kudio.enhance.spectral.enhance_folder] | `dst` 和 `src` 是同一個資料夾（經連結通到也算）、`dst` 是檔案、上一層是檔案或是空的路徑（`ValueError`）；不認得的方法、不是 1 以上整數的 `jobs`，或 `jobs` 大於 1 時不能 pickle 或子行程 import 不到的 callable，在寫出第一個檔案之前（`FeatureError`）；來源不存在、裡面沒有 `.wav` 檔，或給了空的路徑（`AudioIOError`）；`jobs` 的子行程中途死掉（`KudioError`） | 失敗的檔案記下來，其他檔案照做 |
| [`trad_enhance`][kudio.enhance.traditional.trad_enhance]、[`wavelet_low_pass_filter`][kudio.enhance.traditional.wavelet_low_pass_filter] | NaN 或 inf；`trad_enhance` 還拒絕兩個聲道、短於一個 512 樣本音框的片段，以及超過 3.4e38、float32（它傳回的型別）放不下的樣本（`FeatureError`） | |

## 延伸閱讀 {#further-reading}

- [品質評估](metrics.md)：拿輸出和乾淨訊號比對評分。
- [建立含雜訊資料集](synthesis.md)：比較方法用的含雜訊與乾淨配對。
- [錄音與即時檢視](live-audio.md)：餵給 `StreamEnhancer` 的區塊從哪裡來。
- API 參考的[增強](../reference/enhancement.md)：每個參數，範圍在
  [`METHODS`][kudio.enhance.spectral.METHODS]。

[^boll]: S. F. Boll, "Suppression of acoustic noise in speech using spectral subtraction", IEEE Trans. Acoust., Speech, Signal Process. 27(2), pp. 113-120, 1979, doi:10.1109/TASSP.1979.1163209.
[^berouti]: M. Berouti, R. Schwartz and J. Makhoul, "Enhancement of speech corrupted by acoustic noise", Proc. ICASSP 1979, vol. 4, pp. 208-211, doi:10.1109/ICASSP.1979.1170788.
[^kamath]: S. Kamath and P. Loizou, "A multi-band spectral subtraction method for enhancing speech corrupted by colored noise", Proc. ICASSP 2002, p. IV-4164, doi:10.1109/ICASSP.2002.5745591. The proceedings print the abstract only.
[^em84]: Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error short-time spectral amplitude estimator", IEEE Trans. Acoust., Speech, Signal Process. 32(6), pp. 1109-1121, 1984, doi:10.1109/TASSP.1984.1164453.
[^em85]: Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error log-spectral amplitude estimator", IEEE Trans. Acoust., Speech, Signal Process. 33(2), pp. 443-445, 1985, doi:10.1109/TASSP.1985.1164550.
[^omlsa]: I. Cohen and B. Berdugo, "Speech enhancement for non-stationary noise environments", Signal Processing 81(11), pp. 2403-2418, 2001, doi:10.1016/S0165-1684(01)00128-1.
[^mcra]: I. Cohen and B. Berdugo, "Noise estimation by minima controlled recursive averaging for robust speech enhancement", IEEE Signal Process. Lett. 9(1), pp. 12-15, 2002, doi:10.1109/97.988717.
