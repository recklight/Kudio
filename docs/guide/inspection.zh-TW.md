# 檢查錄音 {#inspecting-a-recording}

現場的錄音沒有乾淨的版本可以比對。這些函式只看錄音本身。

範例共用一段錄音：一個 140 Hz 的聲音在嘶聲上時有時無。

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

## 什麼時候用 {#when-to-use-it}

| 問題 | 用 | 需要 |
|---|---|---|
| 技術上有沒有毛病？ | [`audio_report`][kudio.core.report.audio_report] | 核心安裝 |
| 有沒有突出的嗡聲或尖鳴？ | [`tonal_lines`][kudio.core.lines.tonal_lines] | 核心安裝 |
| 有沒有掉樣本，掉在哪裡？ | [`find_gaps`][kudio.core.inspection.find_gaps] | 核心安裝 |
| 是不是削峰了，之後才調小聲？ | [`find_flat_tops`][kudio.core.inspection.find_flat_tops] | 核心安裝 |
| 這個檔接得上前一個檔嗎？ | [`seam_ratio`][kudio.core.inspection.seam_ratio] | 核心安裝 |
| 有沒有一段出現兩次？ | [`find_repeats`][kudio.core.repeats.find_repeats] | 核心安裝 |
| 兩個聲道是不是同一份？ | [`same_channels`][kudio.core.channels.same_channels] | 核心安裝 |
| 聽起來多大聲？ | [`loudness`][kudio.core.loudness.loudness] 和旁邊的函式 | 核心安裝 |
| 殘響多重？ | [`srmr`][kudio.core.srmr.srmr] | 核心安裝 |
| 背景多大聲，語音比它高多少？ | [`background_noise`][kudio.core.background.background_noise] | 核心安裝 |
| 增益是什麼時候被轉動的，雜訊是什麼時候開始的？ | [`find_changes`][kudio.core.changes.find_changes] | 核心安裝 |
| 把樣本當成高斯雜訊裡的乾淨語音，SNR 是多少？ | [`wada_snr`][kudio.core.wada.wada_snr] | 核心安裝 |
| 聽的人會怎麼說？ | [`dnsmos`][kudio.core.dnsmos.dnsmos] | `kudio[dnsmos]` 和 DNS-Challenge 的權重 |

旁邊有乾淨原始錄音的，請到[品質評估](metrics.md)評分；所有頁面列在
[依工作挑頁面](index.md#pick-a-page-by-the-job)。

## 不需參考訊號的健康檢查 {#a-health-check-with-no-reference}

```python
report = kudio.audio_report(take, sr)
print(report)
print(report.problems())
```

```text
20.00s @ 16000 Hz · peak -12.6 dBFS · -29.2 LUFS · SNR~28 dB · bandwidth 8000 Hz
[]
```

[`audio_report`][kudio.core.report.audio_report] 收單聲道音訊，以 30 ms 音框、15 ms
跳距分析；[`problems()`][kudio.core.report.AudioReport.problems] 把值得處理的發現寫成句子，
空清單就是好消息。立體聲檔案請一個聲道一個聲道檢查。

| 欄位 | 量的是 | 何時列為問題 |
|---|---|---|
| `peak_dbfs` | 最大的樣本，單位 dBFS | 超過 0、超過 -0.5 或低於 -30 |
| `clipped_samples`、`clipped_ratio` | 在滿刻度上連續平坦、長度至少 `clip_run`（3）的樣本 | 有就列 |
| `full_scale_samples` | 達到滿刻度 0.999 以上的樣本，不論是否連續 | 不列 |
| `dc_offset` | 樣本平均值 | 大小超過 0.01 |
| `silence_ratio` | 比第 95 百分位音框低 40 dB 以上的音框比例 | 超過 0.6 |
| `noise_floor_dbfs` | 第 10 百分位音框的位準 | 不列 |
| `estimated_snr_db` | 第 95 百分位音框位準減第 10 百分位 | 低於 10 dB |
| `bandwidth_hz` | 在最強頻率 50 dB 以內的最高頻率 | 不列 |
| `band_limited`、`source_rates`、`mirrored`、`band_edge_hz` | 上方頻帶全空的邊緣，或線性內插留下的鏡像 | 找到就列 |
| `sample_step`、`grid_bits` | 所有樣本落在的格點 | 比 16 位元粗 |
| `lufs`、`rms_dbfs` | 整合響度（短於 0.4 s 是 `nan`）和單純的 RMS | 不列 |
| `non_finite_samples` | NaN 或 inf 的樣本 | 有就列，而且只列這一項 |

`estimated_snr_db` 是大聲的音框比安靜的高多少，不是 SNR，通常比真的 SNR 高。要 SNR 請用
[`background_noise`](#how-loud-the-background-is)。沒有含雜訊的停頓時，`estimated_snr_db` 會讀到
大約 1 dB，意思是不知道，不是很差。全部通過只是技術上的結論；聽起來如何要看 [DNSMOS](#dnsmos-what-a-listener-would-say)。

### 削峰與頻寬受限 {#clipping-and-band-limits}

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

樣本要在滿刻度 0.999 以上、連續 `clip_run`（3）個以上，才算被削峰；超過 1.0 的浮點音訊
其實還完整，只會列為峰值問題。削峰之後又調小聲的，這裡數不到，要用
[`find_flat_tops`](#clipped-and-turned-down-afterwards) 找。

![錄音和它升取樣後的版本的平均頻譜，標出報告在 4 kHz 比較的兩個頻帶](../images/inspection-bandwidth-light.webp#only-light)
![錄音和它升取樣後的版本的平均頻譜，標出報告在 4 kHz 比較的兩個頻帶](../images/inspection-bandwidth-dark.webp#only-dark)

升取樣過的檔案會有一道邊緣，上方頻帶是空的：比邊緣下方的頻帶低 20 dB，一路到 Nyquist
都低 40 dB；`source_rates` 列出符合的取樣率。內容比底噪高不到 40 dB、或邊緣在 Nyquist
的 0.9 以上時抓不到（[驗證過的情況](../validation.md#upsampling-and-band-limits-in-audio_report)）。
樣本格點比 16 位元粗時，會給出 `grid_bits` 並列為問題。

### 嗡聲和其他窄頻線 {#hum-and-other-lines}

[`tonal_lines`][kudio.core.lines.tonal_lines] 找出平均頻譜裡比周圍滑動中位數高 20 dB 以上的
峰，再把落在同一頻率整數倍上的峰歸成一組梳狀結構，市電嗡聲就是這樣：嘶聲加上 50 Hz 嗡聲
和 1 kHz 尖鳴時，它回報 `6 lines, the strongest at 49.9 Hz, 35 dB above its
neighbourhood; 50.00 Hz comb, 5 lines (harmonics 1-5)`。它只說哪些頻率突出，不說為什麼；
拉長的母音也是梳狀結構。

## 空白、接縫和重複 {#gaps-seams-and-repeats}

報告量的是整段錄音，一小時裡少了半秒，它的數字一個都不會動。這四個函式找的是位置。它們是 5.3
新加的，`find_flat_tops` 是 5.5，下一個次版本還可能改。

### 空白 {#gaps}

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

[`find_gaps`][kudio.core.inspection.find_gaps] 列出值連續 50 ms（`min_seconds=`）以上都沒變的
地方。麥克風和前級一定有嘶聲，值停住不動，就是樣本沒有進來；停在滿刻度的話，是輸入被推平了。
很安靜的錄音存成 16 位元時，自己就會停在同一個值上，所以旁邊 0.1 s 的起伏不到一階的，放在
`unsure`，不放在 `spans`。底噪再小下去，停頓會變成純粹的 0，這些放在
`spans`：我試的結果，-106 dBFS 只有少數，-110 dBFS 大多是，-112 dBFS 以下全部都是。

多聲道的檔案要用 `mono=False` 載入，一次傳一個聲道；`file_load` 預設會平均，只有一個聲道斷掉就
看不出來了。

本來就該有的靜音，像是噪音閘之下、淡入之前，也一樣會列出來。被補過的空白找不到：錄音機或通話
軟體把前幾毫秒再播一次、MP3（靜音解出來的值都差一點點）、事後加的 dither。樣本掉了又沒有補上
任何東西的，不會留下空白，也找不到。

### 長檔裡的空白 {#gaps-in-a-long-file}

```python
kudio.save_wave("long.wav", lossy, sr)
blocks = kudio.file_blocks("long.wav", seconds=6, margin=0.15)
found = kudio.Gaps.join((block, kudio.find_gaps(block.samples, block.sr)) for block in blocks)
print(found == gaps)
```

```text
True
```

[`Gaps.join`][kudio.core.inspection.Gaps.join] 把各塊的空白合起來，和整個檔一次找的結果相同，
條件是 `margin` 至少有 `min_seconds` 加 0.1 s。沒給 `margin` 時各塊不重疊，跨在接縫上的空白會
漏掉，所以會拒絕。兩個檔的塊一起給也會拒絕：每個檔都從 0 開始數，兩邊的空白會混成一個檔的樣子，所以
一個檔合併一次。多聲道的檔案請傳 `block.samples[:, 0]` 這樣的一欄，每個聲道各自合併。有給 `start` 和
`end` 時，`margin` 超出去的部分不算。

### 削峰之後又調小聲 {#clipped-and-turned-down-afterwards}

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

削峰的錄音調小聲，被削掉的不會回來，只是樣本不在滿刻度上了，報告就數不到。留下來的是：整段最高
的地方都在同一個位準，而且是平的。[`find_flat_tops`][kudio.core.inspection.find_flat_tops] 列出
這種地方：連續三個以上的樣本，和整段最高（或最低）的樣本差在 16 位元的兩階以內，兩側又很快就掉
下去。存回 16 位元時加的是一般的 dither（一階寬的或三角的），還是找得到；帶噪音整形的會蓋掉一部分，
重的幾乎全蓋掉。要有兩處以上才算。在滿刻度上的留給報告數，同一處不會兩邊都報。

我是用程式把語音削平來試的，沒有用真的在錄音機裡錄爆、之後又調小聲的檔試過。

沒有找到，不代表沒有削峰。削峰之後又重新取樣、濾波、存成 MP3，或上面多了一兩階以上的雜訊，頂端就
不平了；削峰之後有一段又被調大聲的，只看得到那一段。

只有兩種值的方波沒有削峰也會列出來。8 位元、μ-law 或小聲錄完再調大的低音，後來又加過 dither 或淡入淡出
的也會；用每個樣本重複三次的方式升取樣的語音，大半也會。被限幅器壓在同一個位準的音樂可能會。

有兩種檔是看不出來，不是沒有，這時 `reason` 不是空的。`'too quiet'` 是整段都在 -40 dBFS 以下，或是
空的。`'few levels'` 是樣本的值隔得很開的檔，像 8 位元、μ-law、A-law，還有很小聲存成 16 位元、之後
再調大聲的：正常的波峰也會停在同一階上，和削平的分不開。所以這種檔裡，只有兩側掉得比正常波峰能掉的還多階
的才列出來。在 8 位元裡削平的語音大多有這種地方，照樣找得到，`reason` 是空的。8 位元、μ-law、A-law 沒有
兩處以上的一律回 `'few levels'`，不管有沒有削過；調大聲的 16 位元檔，要真的有波峰停在同一階上才回，語音
大多沒有，`reason` 是空的。幾個樣本就重複一次的測試音，值也只有幾種，削過的也可能回 `'few levels'`。

長檔和空白一樣分塊讀，同一個檔的塊照順序給，這裡 `margin=0.01` 就夠，再用
[`FlatTops.join`][kudio.core.inspection.FlatTops.join] 接起來。整支讀完才知道最高到哪裡，所以要接
起來再看：單獨一塊可能會有比整支的頂端低的平頂，接起來就不算了。

### 一個檔的結尾和下一個檔的開頭 {#where-one-file-ends-and-the-next-begins}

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

每隔幾分鐘換一個新檔的錄音機，兩個檔之間應該一個樣本都不少。
[`seam_ratio`][kudio.core.inspection.seam_ratio] 是接縫上的彎折，除以兩邊各 512 個樣本裡最大的
彎折。超過 2，多半是中間掉了樣本，或兩段本來就不相連：16 kHz 的語音什麼都沒少時，一百萬個位置裡
約有 4 個超過 2。

沒超過 2 不代表沒掉東西。看不看得出來，要看聲音有多平滑：16 kHz 少 137 個樣本時，200 Hz 以下的
雜訊有 99.7% 的接縫超過 2，1 kHz 以下的雜訊有 75.0%，語音有 31.6%，白雜訊一個都沒有
（[實際的個數](../validation.md#seams-seam_ratio)）。語音掉的東西大多看不出來。

### 同一段出現兩次 {#the-same-passage-twice}

```python
again = np.concatenate((take[:3 * sr], take[2 * sr:]))     # one second written twice
for repeat in kudio.find_repeats([again], sr):
    print(f"{repeat.duration:.2f} s, at {repeat.first_start:.2f} s "
          f"and again at {repeat.second_start:.2f} s")
```

```text
1.00 s, at 2.00 s and again at 3.00 s
```

同一個聲音錄兩次，樣本不會相同，因為裡面的雜訊不同。所以半秒（`min_seconds=`）逐個樣本都相同
的，就是複製來的：同一個檔有兩個名字、一段被貼進另一段、錄音機把緩衝區又寫了一次。
[`find_repeats`][kudio.core.repeats.find_repeats] 收一串陣列或一串路徑，`first` 和 `second` 是
在清單裡的編號，從 0 算起。`kudio.find_repeats(sorted(Path("takes").glob("*.wav")))` 就是查
整個資料夾，在 shell 裡是 [`kudio repeats takes`](../cli.md#repeats)。

樣本變了的複製找不到：重新取樣過的、調過音量的、存成 MP3 的。只有一個聲道重複的也找不到，因為
會先把各聲道平均。在同一段裡隔不到 `min_seconds` 就再出現的不列，靜音、嗡聲和測試音都是這樣，
另一個檔裡有一樣的測試音也不列；很短的緩衝區一直重寫也會跟著被略過，除非 `min_seconds` 設得比它短。

從 WAV 轉成的 FLAC 樣本相同，找得到。同一段浮點數存了兩次，一次存 WAV、一次存 FLAC，就不一定：
soundfile 存成 16 位元時，兩種格式的取整方式不一樣，有一半的樣本會差一階，所以找不到。
`save_wave` 兩種都用同一個方式取整。

WAV、AIFF 和 FLAC 一次讀一小段，用掉的記憶體跟著 `min_seconds` 走：48 kHz 的長檔，預設的 0.5 s
是 116 MB，10 s 是 239 MB，30 s 是 661 MB，最長的 43.69 s 是 940 MB。MP3 和 Ogg 會整支解碼。

## 兩個聲道，還是同一份 {#two-channels-or-one-twice}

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

只有一支麥克風的錄音機常常照樣存成立體聲，單聲道的檔匯出成立體聲，看起來也像兩支麥克風。
[`same_channels`][kudio.core.channels.same_channels] 先把兩個聲道對齊，把第一個調到剩最少的音量，再從第二個
減掉。剩下的比第二個低 40 dB 以上，就是同一份。其中一個調小聲以後兩個各自存成 16 位元，音量又小的時候，捨入
會讓剩下的多一點，所以 16 位元的檔，剩下的只要不超過一階，低 20 dB 就算。`inverted` 是第二個上下顛倒，直流
偏移不算。它是 5.5 新加的，下一個次版本還可能改。

對齊只找前後各 512 個樣本，48 kHz 是 11 ms，16 kHz 是 32 ms；頭尾各 512 個樣本不比。穩定的單音每過一個週期
又一樣，這時給的是對得上的裡面最短的那個；差半個週期的，是 0 個樣本、上下顛倒。

有一邊另外處理過的複本找不到：加過效果、存過 MP3、重新取樣過的，差的不是整數個樣本的，中間延遲或音量變過的
也是。有些錄音機會另外錄一個小聲的聲道當備份，和第一個聲道只差在削峰的地方，所以挑一段 `audio_report`
數不到削峰的來比。兩支麥克風都收到同一個嗡聲或低頻隆隆聲，又比其他聲音大 40 dB 時，會被當成同一份；16 位元的
檔，聲道在 -50 dBFS 以下、其他聲音又不到一階時，大 20 dB 就會。不是同一份的，`residual_db` 說差多少：混音裡
放在正中間的人聲，兩個聲道就只差在它旁邊的聲音。在 -1 dB 以上就是沒有關係，`delay` 不用看。

不到 4096 個樣本，或兩個聲道都在 -70 dBFS RMS 以下時，判斷不出來，這和「不一樣」是兩回事：這時 `reason` 是
`'too short'` 或 `'too quiet'`。只有一個聲道沒聲音，就是不一樣，`reason` 是空的。

長檔分段讀，不用 margin：`kudio.SameChannels.from_blocks(kudio.file_blocks("long.wav"))` 和整支一起讀的
結果相同。超過兩個聲道時，用 `channels=(0, 2)` 說要比哪兩個。錄音機每幾分鐘換一個檔的，一個檔問一次。

## 聽起來有多大聲 {#how-loud-it-sounds}

[`loudness`][kudio.core.loudness.loudness] 依 ITU-R BS.1770-4[^bs1770] 給出有門檻的整合響度，
單位 LUFS：K 加權、每 100 ms 取 400 ms 區塊的均方值、-70 LUFS 絕對門檻和低 10 LU 的相對
門檻，最後平均。門檻把停頓排除在外：錄音後面接十秒房間底噪，RMS 從 -29.2 降到
-30.9 dBFS，響度仍是 -29.2 LUFS。多聲道以聲道在後的方式傳入，最多五個，所以立體聲檔案要用
`mono=False` 載入。

### 正規化與對齊響度 {#normalising-and-matching}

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

[`normalize_lufs`][kudio.core.loudness.normalize_lufs] 只套一個增益，預設到 -23 LUFS
（EBU R 128[^ebu]），而且不做限幅：超過滿刻度的樣本會照樣超過 1.0，並發出 `UserWarning`。
[`match_loudness`][kudio.core.loudness.match_loudness] 把一段片段調到另一段的響度，做
A/B 比較前要先這樣做。

## 響度隨時間的變化 {#loudness-over-time}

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

![錄音在 8 到 13 秒降低 12 dB 時的瞬時響度和短期響度](../images/inspection-loudness-light.webp#only-light)
![錄音在 8 到 13 秒降低 12 dB 時的瞬時響度和短期響度](../images/inspection-loudness-dark.webp#only-dark)

[`loudness_over_time`][kudio.core.loudness.loudness_over_time] 每 100 ms 量一個 3 s 的視窗，
或用 [`MOMENTARY`][kudio.core.loudness.MOMENTARY] 量 400 ms；`times` 是視窗中心，靜音是
`-inf`。[`loudness_range`][kudio.core.loudness.loudness_range] 是 EBU Tech 3342 定義的值，
從 3 s 的曲線算出來。

## 真峰值 {#true-peak}

```python
tone = np.sin(2 * np.pi * (sr / 4) * np.arange(sr) / sr + np.pi / 4)  # samples at ±0.707
tricky = kudio.fade(tone, sr, 0.01, 0.01)
peak = 20 * np.log10(np.max(np.abs(tricky)))
print(f"samples {peak:.2f} dBFS, true peak {kudio.true_peak(tricky, sr):+.2f} dBTP")
```

```text
samples -3.01 dBFS, true peak +0.02 dBTP
```

[`true_peak`][kudio.core.loudness.true_peak] 過取樣到至少 192 kHz（BS.1770-4 附錄 2），
最多 48 倍，也就是 4 kHz 需要的倍數；`oversample=` 可以自己定倍數，1 到 48。
EBU R 128 容許最多 -1 dBTP，而 `normalize_lufs` 只對樣本發警告，所以正規化之後要再量真峰值。

## 殘響有多重：SRMR {#how-reverberant-srmr}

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

[`srmr`][kudio.core.srmr.srmr] 是語音對殘響的調變能量比[^srmr]，語音越乾越高，支援 8 和
16 kHz。它沒有固定範圍，所以同一段錄音只跟它自己在別處的版本比；`norm=True` 是同時有雜訊
和殘響時用的變體。它最多用 4 個執行緒（[`KUDIO_THREADS`](../getting-started.md#kudio_threads)）。一次算
很多長度不同的長檔時，scipy 1.10.1 會留著算過的長度，記憶體會一直增加；1.18.1 不會。

## 背景有多大聲 {#how-loud-the-background-is}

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

[`background_noise`][kudio.core.background.background_noise] 把 [`vad`][kudio.core.vad.vad] 沒選到的
地方當成停頓。`floor_dbfs` 是停頓裡雜訊的平均功率；`low_dbfs`、`mid_dbfs`、`high_dbfs` 是其中 300 Hz
以下、300 Hz 到 4 kHz、4 kHz 以上各有多少。`snr_db` 是有人講話時的功率減掉雜訊，再除以雜訊。這是
5.5 新加的，下一個次版本還可能改。

10 秒以上的檔，SNR 在 5 到 20 dB 之間可以當數字看。我用 VoiceBank-DEMAND 訓練集 28 個講者裡的
26 個試過，加上它附的十種雜訊和白雜訊，音量都是已知的；句子之間再插入停頓，最多佔整段的 70%，句子裡
原有的停頓另外算。平均讀高 0.6 dB，給得出數字的裡面 99.5% 差在 5 dB 以內。有 17% 給不出，大多是插了 70%
停頓的。門檻是用同一批講者定的。另外 4 個講者，接成約 10 秒和 40 秒，86% 給得出數字，其中 98.8% 差在
5 dB 以內。這些檔都沒有殘響。

只有一句話的檔常常太短。這 4 個講者有雜訊的單句 1180 支，多半 2 到 4 秒，57% 給得出數字，其中 94% 差在
5 dB 以內，其他的全部讀得偏高。最差的一支 2.3 秒，真的是 8 dB，讀成 27。所以短檔的 SNR 很高，不代表它乾淨，
可能其實很吵。

5 dB 以下只能說「很吵」。真的是 0 dB 時會讀高 5 dB，所以讀到 5 出頭也可能是 0。真的是 5 dB 時平均讀高 2 dB，
整段有一半以上沒有人講話的，平均高 2.5 dB。如果停頓只有句子裡原有的那些，底噪這時也可能偏高，6 支裡有 1 支
高 3 到 4 dB。SNR 在 20 以上只能說「乾淨」，真的是 30 dB 時平均讀低 2 dB，二十支裡有一支低 8 dB 以上。回音大的
房間，字尾會落在停頓裡，我推測會讀得偏低；很少停頓的人也一樣。數字在
[驗證方式](../validation.md#background-noise-background_noise)。

看不出來的是 nan，`floor_reason` 和 `snr_reason` 說明原因。算比例時，前後和中間的數位靜音都不算：

| 原因 | 意思 |
|---|---|
| `'too short'` | 底噪要 1 秒以上，SNR 要 2 秒以上 |
| `'digital silence'` | 聲音之間的零，比含雜訊的停頓還多，噪音閘會留下這種檔 |
| `'no pauses'` | 停頓不到整段的 15% |
| `'no clear speech'` | 只有 SNR 會有：沒有人講話、講話不到整段的四分之一（字和字之間的停頓算停頓），或被雜訊蓋住了 |

會弄錯的：

- 沒有清楚的說話時，底噪裡可能有沒認出來的說話。
- 背景裡有別人講話，會當成語音。嘶聲上面每秒響 2 到 8 次的嗶聲或音符也會。
- 沒有人講話、只有雜訊的檔，偶爾也會給 SNR。定門檻用的那幾種雜訊，180 段有 15 段；另外的雜訊，沒有錄到人聲的
  404 段有 8 段，都是廚房；錄到人聲的 268 段有 14 段，其中 12 段是會議室。這 22 段讀到的是 1 到 8 dB。
- 雜訊是會議室的，會讀得太乾淨：69 支裡有 13 支高 5 dB 以上，最多高 10 dB。
- 只有一個短短的字，SNR 常常給不出來。合成的字 0.8 秒、整支 2.9 秒，40 組裡放在檔頭的有 24 組給得出，
  放在檔尾的 23 組；同一個字也可能放檔頭給得出，放檔尾給不出。
- 從來沒停過的聲音會當成背景，風扇是，音樂也是。
- 忽大忽小的雜訊，沒有人講話時底噪讀得偏低：車內、廚房、會議室、辦公室、公車和地下鐵平均低 4 到 8 dB，
  因為 `vad` 把比較大聲的那一部分當成語音了。最多低 11 dB，只有一段 10 秒的辦公室低了 24 dB。
- 停頓裡敲一下不算進底噪：比停頓的中位數大 12 dB 以上、又不超過 1 秒的都不算。一樣大聲但更久的是雜訊，
  照算，中間安靜不到 0.2 秒的不算斷開。下雨、炒菜這種忽大忽小的聲音，如果只有一部分時間在響，又只比
  其他停頓大 10 dB 左右，最大聲的那幾下還是會被拿掉，底噪低 1 到 2 dB。

長檔分塊讀，一次一個聲道，結果和整支一起算相同：

```python
kudio.save_wave("talk.wav", talk + fan, sr)
blocks = kudio.file_blocks("talk.wav", seconds=7)
print(f"{kudio.BackgroundNoise.from_blocks(blocks, channel=0).snr_db:.1f} dB")
```

```text
12.1 dB
```

## 錄到一半變了 {#when-the-recording-changes}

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

[`find_changes`][kudio.core.changes.find_changes] 拿某一刻前兩分鐘的安靜部分，和後兩分鐘的比，差 5 dB
以上就列出來。靠近頭尾的地方一邊有 20 秒就比：安靜的那一邊要有 9 秒以上，大聲的那一邊要有 17 秒以上，
才列得出來。每一處都有背景和說話聲在前後各是多少 dB：轉動增益時兩個一起動，雜訊開始時只有背景動。
背景是那一邊所有停頓的平均，找變化只看最安靜的那幾段，所以停頓裡有呼吸聲或遠處的人聲時，前後兩個背景
可能差不到 5 dB。那一邊的零比有雜訊的停頓還長時，背景是 nan。`find_changes` 是 5.5 新加的，下一個次版本
還可能改。

`found` 是空的、`reason` 也是空的，意思是沒有找到。短於 40 秒的看不出來，`reason` 是 `'too short'`；
不是零的部分不到 40 秒，是 `'digital silence'`。

列出來的不一定是壞掉，開窗也是變化。這些不會列：

- 換人講話，或講的人走遠了，只要停頓裡有雜訊，而且沒有變；
- 100 秒左右以內又變回去，或接著又變一次的；
- 慢慢變的，前兩分鐘和後兩分鐘差不到 5 dB。變得比較快、又一直在變的，大約一分鐘列一次；
- 錄到一半斷掉，後面全是零的。零在這裡不算，當作不存在，要用 `find_gaps`
  [來找](#gaps-seams-and-repeats)；
- 增益減半或加倍，在我拿來定門檻的那兩場會議裡大約有一半找不到，因為背景本來就忽大忽小，而 6 dB 只比
  5 dB 多一點。

有兩種情形背景沒變也會列。停頓全是零的檔，像噪音閘或通話軟體留下來的，能看的只有說話聲，換成一個大聲或小聲
5 dB 的人就算變化。幾乎不停頓地講很久，講完的那一刻也會列。一個人講話、雜訊很穩的錄音，我試過的每一處
時間都差在 1 秒內；會議裡六處有一處差得更多。數字在[驗證方式](../validation.md#changes-find_changes)。

長檔用 `kudio.Changes.from_blocks`，用法和 `BackgroundNoise.from_blocks` 一樣。

## 雜訊有多大：WADA-SNR {#how-noisy-wada-snr}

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

[`wada_snr`][kudio.core.wada.wada_snr] 從樣本分布有多尖讀出 SNR。[^wada] 20 dB 以上時語音
本身的影響比雜訊大，所以讀到很高的值就當作「乾淨」。停頓會讓它讀低：白雜訊、0 到 10 dB、8 個講者，
停頓佔一半時平均低 2.4 到 3.0 dB，佔七成時低 4.3 到 4.6。

## DNSMOS：聽的人會怎麼說 {#dnsmos-what-a-listener-would-say}

[`dnsmos`][kudio.core.dnsmos.dnsmos] 照 DNS-Challenge 的 `dnsmos_local.py` 執行 Microsoft 的
DNSMOS P.835 模型[^dnsmos]，傳回 1 到 5 分的 SIG、BAK 和 OVRL；`personalized=True` 執行
個人化模型[^dns2023]，會再扣第二個說話者的分數；[`dnsmos_p808`][kudio.core.dnsmos.dnsmos_p808]
執行 P.808 模型[^p808]，只有一個總分。要裝 `kudio[dnsmos]`，再 clone
[DNS-Challenge](https://github.com/microsoft/DNS-Challenge) 取得權重：

```python
score = kudio.dnsmos(take, sr, model_dir="DNS-Challenge/DNSMOS")
print(score.summary())
```

音訊以 16 kHz、每 1 s 一個 9.01 s 的視窗評分，較短的片段會重複到填滿一個視窗；`session=`
讓整個資料夾共用一個已開啟的模型。`dnsmos_p808` 依照腳本釘住的 librosa 0.8.1，
`librosa="0.9"` 則用較新的頻譜圖（[指標驗證](../validation.md#dnsmos)）。

## 從命令列 {#from-the-command-line}

`kudio report take.wav` 每個聲道各量一次，列出空白，找到問題時結束碼是 1；`kudio repeats takes` 在
資料夾裡有一段出現兩次時是 1，`kudio loudness take.wav --target -23` 在沒達到目標時是 1；
`kudio score` 給出整個測試集的平均 SRMR、WADA-SNR 或 DNSMOS
（[命令列](../cli.md#inspecting-a-recording)）。

## 邊界與錯誤 {#limits-and-errors}

| 函式 | 拒絕 | 照做 |
|---|---|---|
| [`audio_report`][kudio.core.report.audio_report] | 兩個聲道、空的片段、不是正數的取樣率、大到一幀的功率 float64 放不下的樣本（[`FeatureError`][kudio.exceptions.FeatureError]） | 含 NaN 或 inf 的片段照樣量，發出警告，唯一的發現就是個數；短於 0.4 s 時 `lufs` 是 nan |
| [`tonal_lines`][kudio.core.lines.tonal_lines] | 兩個聲道、NaN 或 inf、大到一幀的功率 float64 放不下的樣本（`FeatureError`） | |
| [`find_gaps`][kudio.core.inspection.find_gaps] | 兩個聲道、NaN 或 inf；`min_seconds` 不到 16 個樣本，300 Hz 以下用預設值就會這樣（`FeatureError`） | |
| [`find_flat_tops`][kudio.core.inspection.find_flat_tops] | 兩個聲道、NaN 或 inf（`FeatureError`） | 靜音、空的片段、太小聲的，`reason` 是 `'too quiet'`；樣本的值隔得很開的是 `'few levels'`；值從頭到尾不變的是沒有 |
| [`background_noise`][kudio.core.background.background_noise] | 兩個聲道、NaN 或 inf、低於 1000 Hz 的取樣率、大到一幀的功率 float64 放不下的樣本；不是同一個檔、沒有照順序的塊（`FeatureError`） | 看不出來的是 nan，旁邊有原因 |
| [`find_changes`][kudio.core.changes.find_changes] | 和 `background_noise` 相同 | 短於 40 秒的 `reason` 是 `'too short'`，不是零的部分不到 40 秒的是 `'digital silence'` |
| [`seam_ratio`][kudio.core.inspection.seam_ratio] | 兩個聲道、NaN 或 inf（`FeatureError`） | 任一段短於 512 個樣本，或兩段都是靜音時得到 nan |
| [`find_repeats`][kudio.core.repeats.find_repeats] | 陣列沒給 `sr=`、路徑卻給了、一份清單裡兩種都有、陣列裡有 NaN 或 inf；`min_seconds` 不到 128 個樣本或超過 2,097,152 個（48 kHz 是 43.69 s）（`FeatureError`）；不存在、讀不了或含 NaN 或 inf 的檔案（`AudioIOError`） | 比 `min_seconds` 短的片段略過；取樣率不同的檔案不互相比 |
| [`same_channels`][kudio.core.channels.same_channels] | 兩個長度不同、其中一個自己就有好幾個聲道、NaN 或 inf、大到一幀的功率 float64 放不下的樣本（`FeatureError`） | 不到 4096 個樣本，或兩個都接近無聲時，`reason` 會說明，音量那兩欄是 nan |
| [`loudness`][kudio.core.loudness.loudness] | 短於一個 400 ms 區塊的片段，訊息會指向 `block_size=`；超過五個聲道；大到一個區塊的平方和 float64 放不下的樣本（`FeatureError`） | NaN 或 inf 得到 nan 並發出警告；靜音是 `-inf` |
| [`loudness_over_time`][kudio.core.loudness.loudness_over_time]、[`loudness_range`][kudio.core.loudness.loudness_range] | 短於 3 s 視窗的片段；大到一個區塊的平方和 float64 放不下的樣本（`FeatureError`）；`loudness_over_time` 可以給短一點的視窗量短片段 | |
| [`normalize_lufs`][kudio.core.loudness.normalize_lufs] | 大到一個區塊的平方和 float64 放不下的樣本；float32 的片段，會被推過 3.4e38、float32 放不下的目標響度（`FeatureError`） | 被推過滿刻度的樣本照樣超過 1.0 傳回，並發出警告 |
| [`match_loudness`][kudio.core.loudness.match_loudness] | 任一段大到一個區塊的平方和 float64 放不下；float32 的片段，會被調過 3.4e38、float32 放不下的參考（`FeatureError`） | |
| [`true_peak`][kudio.core.loudness.true_peak] | | NaN 或 inf 得到 nan 並發出警告 |
| [`srmr`][kudio.core.srmr.srmr]、[`wada_snr`][kudio.core.wada.wada_snr] | 兩個聲道；`srmr` 還拒絕 8 和 16 kHz 以外的取樣率（`ValueError`） | 片段太短量不了時得到 nan 並發出警告：`srmr` 是切掉靜音後不到一個 256 ms 視窗，`wada_snr` 是短於 1 s 或停頓是數位靜音 |
| [`dnsmos`][kudio.core.dnsmos.dnsmos]、[`dnsmos_p808`][kudio.core.dnsmos.dnsmos_p808] | 找不到權重，訊息寫明去哪裡取得（`FeatureError`）；沒裝 `kudio[dnsmos]` 時丟出寫明套件組的 [`DependencyError`][kudio.exceptions.DependencyError] | |

## 延伸閱讀 {#further-reading}

- [品質評估](metrics.md)：有乾淨的參考訊號之後，拿它來評分。
- [降噪](enhancement.md)：報告找到雜訊之後怎麼處理。
- [指標驗證](../validation.md)：SRMR、WADA-SNR、DNSMOS 和響度量測各自和什麼比對過。
- API 參考的[檢查](../reference/inspection.md)：每個參數。

[^srmr]: T. H. Falk, C. Zheng and W.-Y. Chan, "A non-intrusive quality and intelligibility measure of reverberant and dereverberated speech", IEEE Trans. Audio, Speech, Lang. Process. 18(7), pp. 1766-1774, 2010, doi:10.1109/TASL.2010.2052247. The normalised variant: J. F. Santos, M. Senoussaoui and T. H. Falk, "An improved non-intrusive intelligibility metric for noisy and reverberant speech", Proc. IWAENC 2014, pp. 55-59, doi:10.1109/IWAENC.2014.6953337.
[^bs1770]: Recommendation ITU-R BS.1770-4 (10/2015), "Algorithms to measure audio programme loudness and true-peak audio level". Annex 1 is the loudness measurement and Annex 2 the true-peak meter.
[^ebu]: EBU R 128 (2023), "Loudness normalisation and permitted maximum level of audio signals"; EBU Tech 3341 (November 2023), "Loudness metering: 'EBU Mode' metering to supplement EBU R 128 loudness normalization"; EBU Tech 3342 (November 2023), "Loudness range: a measure to supplement EBU R 128 loudness normalization".
[^dnsmos]: C. K. A. Reddy, V. Gopal and R. Cutler, "DNSMOS P.835: A non-intrusive perceptual objective speech quality metric to evaluate noise suppressors", Proc. ICASSP 2022, pp. 886-890, doi:10.1109/ICASSP43922.2022.9746108. It was trained on ratings collected to ITU-T Recommendation P.835 (11/2003), "Subjective test methodology for evaluating speech communication systems that include noise suppression algorithm".
[^wada]: C. Kim and R. M. Stern, "Robust signal-to-noise ratio estimation based on waveform amplitude distribution analysis", Proc. Interspeech 2008, pp. 2598-2601, doi:10.21437/Interspeech.2008-644.
[^p808]: C. K. A. Reddy, V. Gopal and R. Cutler, "DNSMOS: A non-intrusive perceptual objective speech quality metric to evaluate noise suppressors", Proc. ICASSP 2021, pp. 6493-6497, doi:10.1109/ICASSP39728.2021.9414878. It was trained on ratings collected with the crowdsourcing method of ITU-T Recommendation P.808 (06/2018), "Subjective evaluation of speech quality with a crowdsourcing approach".
[^dns2023]: H. Dubey, A. Aazami, V. Gopal, B. Naderi, S. Braun, R. Cutler, A. Ju, M. Zohourian, M. Tang, M. Golestaneh and R. Aichner, "ICASSP 2023 Deep Noise Suppression Challenge", IEEE Open Journal of Signal Processing 5, pp. 725-737, 2024, doi:10.1109/OJSP.2024.3378602; first posted as arXiv:2303.11510, 2023.
