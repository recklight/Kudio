# 房間與通道 {#rooms-and-channels}

雜訊是相加的，$y + n$。房間是摺積的，$y \ast h$：它不加任何東西，而是把每個聲音抹到之後的
幾百毫秒上。錄音經過的鏈路，kudio 稱為通道，兩者都不是：編解碼器做量化、轉換器丟掉位元、
網路掉封包。它們發生的順序固定：

```text
talker -> room -> + noise -> link -> file
```

這一頁製作並量測房間和鏈路，處理的都是單聲道音訊。範例共用三秒模擬語音的訊號：

```python
import numpy as np
import kudio

sr = 16000
t = np.arange(3 * sr) / sr
# a 140 Hz voice with a 4 Hz syllable rhythm, silent between the phrases
voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 12))
y = 0.1 * voice * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))
y[(t < 0.5) | ((t > 1.4) & (t < 1.9)) | (t > 2.6)] = 0.0
y += 0.003 * np.random.default_rng(0).standard_normal(t.size)   # a faint floor
y = y.astype(np.float32)
```

降噪器拿掉的是雜訊頻譜，而房間沒有加上任何頻譜，所以
[`spectral_enhance`][kudio.enhance.spectral.spectral_enhance] 對殘響沒有作用，掉掉的封包也
沒有東西能補回來。這裡的函式是在掌控之下製造這些劣化，並量測它們。

## 什麼時候用 {#when-to-use-it}

| 要做的事 | 用 |
|---|---|
| 建出房間的脈衝響應 | [`rir`][kudio.core.room.rir] |
| 把片段放進房間 | [`apply_rir`][kudio.core.room.apply_rir] |
| 量響應的殘響有多重 | [`rt60`][kudio.core.room.rt60]、[`schroeder_curve`][kudio.core.room.schroeder_curve] |
| 把片段送進電話線路 | [`telephone`][kudio.effects.channel.telephone] |
| 壓擴，或拿掉位元 | [`mu_law`][kudio.effects.channel.mu_law]、[`a_law`][kudio.effects.channel.a_law]、[`bit_depth`][kudio.effects.channel.bit_depth] |
| 遺失封包 | [`dropouts`][kudio.effects.channel.dropouts] |
| 照鏈路的順序跑完整條鏈路 | [`apply_channel`][kudio.effects.channel.apply_channel] |

混入雜訊在[建立含雜訊資料集](synthesis.md)，那一頁對整個語料庫跑完整條鏈；所有頁面列在
[依工作挑頁面](index.md#pick-a-page-by-the-job)。

## 房間 {#rooms}

### 製作房間 {#making-one}

```python
ir = kudio.rir(sr, rt60=0.6, drr_db=6.0, seed=0)
print(len(ir) / sr)
print(kudio.rt60(ir, sr))
```

```text
0.9
T30 0.60 s (EDT 0.55 s)  ·  C50 +11.7 dB  ·  DRR +6.0 dB  ·  fit 1.000
```

[`rir`][kudio.core.room.rir] 用指數衰減的雜訊建出脈衝響應，這是擴散殘響尾巴的標準模型。
`rt60` 是包絡下降 60 dB 所需的時間；`drr_db` 是直達聲比殘響能量高多少：+10 dB 以上是近距離
麥克風，0 左右是一兩公尺遠。長度預設是 1.5 × `rt60`，同樣的 `seed` 建出同樣的房間。
這個房間沒有早期
反射，不能拿來代替實測的響應；[`reverb`][kudio.effects.augment.reverb] 又更粗略。

### 把片段放進房間 {#putting-a-clip-in-it}

[`apply_rir`][kudio.core.room.apply_rir] 做摺積，把結果裁回輸入的長度（`trim=True`），並把
峰值放回輸入的位置（`normalise=True`）。它不收取樣率，所以實測的響應要用片段的取樣率載入；
除非想把聲音傳播時間當成延遲保留，否則從直達聲切起：

```python
wet = kudio.apply_rir(y, ir)
measured = ir[np.argmax(np.abs(ir)):]          # a recorded response, from its peak
print(len(wet) == len(y), np.max(np.abs(wet)) == np.max(np.abs(y)))
```

```text
True True
```

### 量測房間 {#measuring-one}

```python
noise = np.random.default_rng(1).standard_normal(len(y)).astype(np.float32)
noisy = kudio.add_noise_snr(y, noise, snr_db=5, seed=0)
print(kudio.rt60(noisy, sr))
room = kudio.rt60(kudio.rir(sr, rt60=1.0, seed=0)[:int(0.05 * sr)], sr)  # 50 ms of 1 s
print(f"T30 {room.t30:.2f} s, fit {room.fit:.3f}, reliable: {room.reliable()}")
```

```text
T30 2.62 s (EDT 18.47 s)  ·  C50 -23.9 dB  ·  DRR -20.3 dB  ·  fit 0.924  — but EDT and T30 disagree, so this may not be an impulse response
T30 0.19 s, fit 0.802, reliable: False
```

[`rt60`][kudio.core.room.rt60] 傳回 [`Reverberation`][kudio.core.room.Reverberation]。T20、T30
和 EDT 來自反向積分的衰減曲線[^schroeder]（[`schroeder_curve`][kudio.core.room.schroeder_curve]）：
從 −5 降到 −25 dB、−5 降到 −35 dB、0 降到 −10 dB 的時間，換算到 60 dB，也就是 ISO 3382-1
的評估範圍。[^iso3382] C50 和 C80 是從起點（ISO 3382-1 的 t = 0）算起，前 50 和 80 ms 的
能量對其餘部分的比；DRR 是最大樣本前後 2.5 ms 內的能量對其餘部分的比；`fit` 是 T30 擬合直線
的 R²。起點也是量測開始的地方，是第一個在峰值 20 dB 以內的樣本，所以聲音傳播時間不算在內。

反向積分會讓任何訊號都在衰減，所以先看 [`reliable()`][kudio.core.room.Reverberation.reliable]
再看數字：它要求 `fit` 至少 0.9、EDT 和 T30 相差不到 [`MAX_EDT_RATIO`][kudio.core.room.MAX_EDT_RATIO]
（2）倍，而且 T30 的擬合線到最後一個樣本時要落了 [`MIN_TAIL_DB`][kudio.core.room.MIN_TAIL_DB]
（45 dB）。響應還在響的時候被截掉，T30 會偏短，曲線卻一樣直；
[`tail_db`][kudio.core.room.Reverberation] 是 T30 的擬合線延到最後一個樣本時落了多少
dB，不到 45 dB 而且擬合是直的，`rt60` 會警告。我做的 48 個房間截在 T60 的 0.3 到 0.6 倍時，T30 少了
36% 到 1.3%，每一個都抓到了；完整的響應最少也落了 89 dB。只有 `tail_db` 低，不代表被截掉：48 個
完整的房間疊在低 40 到 60 dB 的底噪上，也只落了 18 到 23 dB，擬合度 0.76 到 0.89，`rt60` 沒有
警告，`reliable()` 都是 False。它不會把底噪扣掉：比雜訊高不到 45 dB 的響應根本沒有可引用的
T30；DRR 大約 +10 dB 以上時沒有 EDT，`reliable()` 只看擬合。`rt60` 量的是整個頻帶，除非用
`band=(low, high)` 指定一個，例如 1 kHz 八度音程是 `(707, 1414)`。單一房間在 1 kHz 以下可能和整個頻帶差很多：我用
`rir` 做的 64 個房間裡，125 Hz 八度的 C50 有一個低了 12 dB，DRR 在每個房間六個八度、
共 384 次量測裡，有 37 次差超過 2 dB；2 kHz 以上都在 1.6 dB 以內。平均起來差多少，寫在
[`rt60`][kudio.core.room.rt60] 的 docstring。

![合成房間的 Schroeder 衰減曲線和它的 T30 擬合，以及同一個房間疊在底噪上](../images/degradation-schroeder-light.webp#only-light)
![合成房間的 Schroeder 衰減曲線和它的 T30 擬合，以及同一個房間疊在底噪上](../images/degradation-schroeder-dark.webp#only-dark)

## 通道 {#channels}

### 電話線 {#a-phone-line}

```python
phone = kudio.telephone(y, sr)
print(len(phone) == len(y))
for problem in kudio.audio_report(phone, sr).problems():
    print(problem)
```

```text
True
content stops at 3758 Hz, although a 16000 Hz file holds up to 8000 Hz — it was very likely upsampled from a lower rate, or passed through a codec or a filter that cuts there, and the band above is empty
```

[`telephone`][kudio.effects.channel.telephone] 在原取樣率下限制頻帶到 300–3400 Hz
（[`TELEPHONE_BAND`][kudio.effects.channel.TELEPHONE_BAND]），重新取樣到 8 kHz，經過 G.711[^g711]
mu-law 壓伸，再以原來的取樣率和長度回來。

11025 Hz 以上，[`audio_report`][kudio.core.report.audio_report] 會把結果判成頻寬受限，邊緣在
3.55 到 3.85 kHz：從 8 kHz 轉回來的那一步讓 4 kHz 以上是空的。8 kHz 下不必轉回來，壓伸的
雜訊把 3.4 kHz 到 Nyquist 整段填滿，語音裡它比通帶低不到 30 dB，邊緣測試要 40 dB，所以語音
不會被判成受限，`band_edge_hz` 是 nan。寬頻噪音接近 40 dB，偶爾會被判成受限（白雜訊經 A-law，
40 段裡有 3 段）。`codec='none'` 時，8 kHz 的檔也會判成受限，邊緣約 3.45 kHz。

### 壓伸與位元深度 {#companding-and-bit-depth}

```python
full = y / np.max(np.abs(y))
for level in (0, -12, -24):
    x = (full * 10 ** (level / 20)).astype(np.float32)
    print(f"{level:3} dBFS   mu-law {kudio.snr(x, kudio.mu_law(x)):.1f}   "
          f"A-law {kudio.snr(x, kudio.a_law(x)):.1f}   "
          f"8-bit linear {kudio.snr(x, kudio.bit_depth(x, 8)):.1f}")
```

```text
  0 dBFS   mu-law 37.9   A-law 38.1   8-bit linear 40.2
-12 dBFS   mu-law 37.7   A-law 38.0   8-bit linear 28.2
-24 dBFS   mu-law 36.6   A-law 36.6   8-bit linear 18.5
```

[`mu_law`][kudio.effects.channel.mu_law] 和 [`a_law`][kudio.effects.channel.a_law] 在連續的壓伸
曲線上量化成 8 位元碼字，所以量化雜訊會跟著訊號一起變小；[`bit_depth`][kudio.effects.channel.bit_depth]
則是線性地用掉這些位元。它們用的是曲線本身，不是 G.711 的分段表，夠資料擴增用，但不是位元
精確的解碼器。`bit_depth(dither=True)` 加上兩階寬的 TPDF 抖動；請同時傳 `seed`。

`bit_depth` 的格點是 `k / (2**(bits - 1) - 1)`，正負對稱，到得了 ±1.0；同樣位數的 PCM 檔則是
每階 `1 / 2**(bits - 1)`，所以結果存成同樣位數的檔，會再量化一次。-0.9 dBFS 的 997 Hz 純音
經 `bit_depth(y, 8)` 量到 48.8 dB，存成 `PCM_U8` 後是 46.2 dB，存成 `PCM_16` 或 `FLOAT` 仍是
48.8 dB：存檔要比位數寬一級，16 位元就用 `PCM_24`。

### 封包遺失 {#packet-loss}

```python
lossy, gaps = kudio.dropouts(y, sr, loss=0.05, seed=0, return_spans=True)
print(len(gaps), [f"{a:.2f}-{b:.2f} s" for a, b in gaps[:3]])
```

```text
8 ['0.04-0.06 s', '0.12-0.14 s', '0.22-0.24 s']
```

[`dropouts`][kudio.effects.channel.dropouts] 把片段切成 `packet_ms`（20 ms，
[`PACKET_MS`][kudio.effects.channel.PACKET_MS]，G.711 走 RTP[^rtp] 時的封包）長的封包，掉掉
`round(loss * packets)` 個：三秒是 150 個封包，所以掉 8 個。預設的 `conceal='silence'` 讓洞
空著；`conceal='hold'` 重複每個洞前面的封包。在波形指標上 `hold` 會不會比較好，取決於基頻週期
和封包長度怎麼對上，所以 SNR 或 SI-SDR 沒辦法替你在兩者之間做選擇。

`burst=` 設定平均連續遺失的封包數，長度呈幾何分布，和 Gilbert 模型一樣，[^gilbert] 每段之間至少
隔一個封包。預設的 `burst=None`
讓封包各自獨立遺失，這樣平均每段已經有 [`independent_burst`][kudio.effects.channel.independent_burst]
個封包（5% 遺失率時是 1.05）；`burst=1` 則是每段剛好一個。

![30 秒、5% 的封包遺失，分別是獨立遺失和平均 6 個一段](../images/degradation-loss-light.webp#only-light)
![30 秒、5% 的封包遺失，分別是獨立遺失和平均 6 個一段](../images/degradation-loss-dark.webp#only-dark)

### 一次套用整條鏈路 {#the-whole-link-at-once}

```python
right = kudio.apply_channel(y, sr, {"preset": "telephone", "loss": 0.1}, seed=0)
wrong = kudio.telephone(kudio.dropouts(y, sr, loss=0.1, seed=0), sr)
print(np.count_nonzero(right == 0.0), np.count_nonzero(wrong == 0.0))
print(kudio.channel_tag({"preset": "voip", "loss": 0.1}))
```

```text
4800 0
mu_law+loss10%x4-hold
```

[`apply_channel`][kudio.effects.channel.apply_channel] 照鏈路本身的順序執行：頻帶與取樣率、
編解碼器、轉換器，最後才是網路，所以掉掉的封包維持完全靜音；先掉封包的話，濾波器會把前後的
語音抹進每個洞裡。規格可以是 [`CHANNEL_PRESETS`][kudio.effects.channel.CHANNEL_PRESETS] 的預設
（`telephone`、`telephone_a`、`mu_law`、`a_law`、`voip`、`none`）、由
[`CHANNEL_DEFAULTS`][kudio.effects.channel.CHANNEL_DEFAULTS] 的鍵組成的 dict，或預設加上覆寫。
[`channel_spec`][kudio.effects.channel.channel_spec] 會在任何音訊通過之前先檢查規格。
[`Synthesizer`][kudio.core.synth.Synthesizer] 以 `channel=` 收同樣的規格。

## 從命令列 {#from-the-command-line}

```bash
kudio room ir.wav                                        # exit 1 if not reliable()
kudio room --make room.wav --rt60 0.6 --drr 6 --seed 0
kudio room speech.wav --apply wet.wav --rt60 0.6 --seed 0
kudio channel in.wav out.wav --telephone
kudio channel in.wav out.wav --loss 0.05 --burst 6 --conceal hold --seed 0
```

## 邊界與錯誤 {#limits-and-errors}

| 函式 | 拒絕 | 照做 |
|---|---|---|
| 這裡收音訊的函式，[`dropouts`][kudio.effects.channel.dropouts] 除外 | `(frames, channels)` 陣列、NaN 或 inf（[`FeatureError`][kudio.exceptions.FeatureError]） | |
| [`apply_rir`][kudio.core.room.apply_rir]、[`telephone`][kudio.effects.channel.telephone]、[`apply_channel`][kudio.effects.channel.apply_channel]、[`dropouts`][kudio.effects.channel.dropouts] | 超過 3.4e38、float32（它們計算或傳回的型別）放不下的樣本（`FeatureError`） | |
| [`rir`][kudio.core.room.rir] | 不大於 0 的 `rt60`；`drr_db` 低於殘響尾巴本身在 2.5 ms 視窗內的能量；超過 33,554,432 個樣本的脈衝響應，48 kHz 是 11 分鐘（`FeatureError`） | 尾巴有樣本和直達聲一樣大、讓 `rt60` 在它周圍量 DRR 的房間，會發出警告，寫明 `rt60` 會量到多少 |
| [`apply_rir`][kudio.core.room.apply_rir] | 全是零的脈衝響應（`FeatureError`） | |
| [`rt60`][kudio.core.room.rt60] | 全是零的響應；大到平方和 float64 放不下的響應；不在 0 到 Nyquist 之間的 `band`（`FeatureError`） | 太短而量不出時間的響應，T20、T30、EDT 和擬合度都是 nan；還在響就被截掉的響應（`tail_db` 不到 45 dB、擬合是直的）會警告，`reliable()` 傳回 False；整段沉進底噪的響應 `tail_db` 一樣低，擬合度不到 0.9，`reliable()` 傳回 False，但不警告；先看 [`reliable()`][kudio.core.room.Reverberation.reliable] 再看數字 |
| [`schroeder_curve`][kudio.core.room.schroeder_curve] | 大到平方和 float64 放不下的響應（`FeatureError`） | |
| [`bit_depth`][kudio.effects.channel.bit_depth] | 不在 2 到 64 的 `bits`（`FeatureError`） | |
| [`dropouts`][kudio.effects.channel.dropouts] | `(frames, channels)` 陣列、0 到 1 以外的 `loss`、不認得的 `conceal`；在這個遺失率下排不進片段的 `burst`，遺失率超過一半時可能發生（`FeatureError`） | |
| [`apply_channel`][kudio.effects.channel.apply_channel]、[`channel_spec`][kudio.effects.channel.channel_spec] | 不認得的預設或設定、0 到 1 以外的遺失率、不在 2 到 64 的位元數、小於 1 的 `burst`、不是單一有限數值的東西，都在任何音訊通過之前（`FeatureError`） | |

## 延伸閱讀 {#further-reading}

- [建立含雜訊資料集](synthesis.md)：對整個語料庫加房間、雜訊和鏈路。
- [檢查錄音](inspection.md#how-reverberant-srmr)：沒有響應可量時，錄音的殘響有多重。
- API 參考的[房間與通道](../reference/degradation.md)：每個參數。

[^schroeder]: M. R. Schroeder, "New method of measuring reverberation time", J. Acoust. Soc. Am. 37(3), pp. 409-412, 1965, doi:10.1121/1.1909343.
[^iso3382]: ISO 3382-1:2009, "Acoustics — Measurement of room acoustic parameters — Part 1: Performance spaces".
[^g711]: ITU-T Recommendation G.711 (11/1988), "Pulse code modulation (PCM) of voice frequencies".
[^rtp]: H. Schulzrinne and S. Casner, "RTP profile for audio and video conferences with minimal control", RFC 3551, July 2003, Sec. 4.2, doi:10.17487/RFC3551.
[^gilbert]: E. N. Gilbert, "Capacity of a burst-noise channel", Bell Syst. Tech. J. 39(5), pp. 1253-1265, 1960, doi:10.1002/j.1538-7305.1960.tb03959.x.
