# 指標的驗證方式 {#how-the-metrics-are-checked}

下表的每個指標，都拿去和算出文獻數字的那份實作比對過；沒有這種實作的，就用第二種
方式把定義重新算一遍來比對。`tonal_lines`、`find_gaps`、`find_flat_tops`、`seam_ratio`、
`find_repeats`、`same_channels`、`background_noise`、`find_changes` 和 `audio_report` 的頻寬上限、
削波計數、樣本格點兩者都沒有，就用答案已知的訊號檢查。表下各節說明定義出自哪裡，最後幾節說明
怎麼執行 `tools/validation/` 裡的腳本。沒有註明「相對」的差異都是絕對差異。

測試裡存著參考實作在測試自己的配對上算出的數字，所以不用安裝參考實作，`pytest` 也會
拿這些數字檢查 kudio；SRMRToolbox 的比值、PESQ 的一致性測試和 pySIIB 的範例圖只留給
腳本，因為它們的錄音沒有收進版本庫。

| 指標 | 比對對象 | 最大差異 |
|---|---|---|
| `llr`、`cepstral_distance`、`wss`、`fw_segmental_snr` | pysepm_evo 0.1.1 | 相對 1.1e-11 |
| `itakura_saito` | 重寫的 comp_is.m；兩個 LPC 頻譜的 Itakura-Saito 散度 | 相對 4.1e-11 |
| `composite` | 以 pysepm_evo 0.1.1 的各部分和 pesq 0.0.4 代入的迴歸式 | 相對 3.3e-11 |
| `lsd` | URGENT 2025 和 `ssr_eval` 的定義，在 librosa 的 STFT 上重寫 | 相對 1.1e-10 |
| `mcd` | 在 pysptk 1.0.1 和 fastdtw 0.3.4 上的 URGENT 2025 MCD | 7.1e-15 dB |
| `srmr` | SRMRToolbox 為它的測試錄音存的四個比值 | 相對 4.5e-13 |
| `wada_snr` | 用另一種方式算出的模型 | 讀取 SNR 的那條曲線上 2.3e-11 |
| `loudness` | 48 kHz 下照 BS.1770-4 的表算出的結果；pyloudnorm 0.2.0 | 和表差 0；pyloudnorm 差在它的濾波器，依頻譜和取樣率，從低 0.043 LU 到高 0.021 LU |
| `pesq` | ITU-T P.862 Annex A 的一致性測試 2(b) | 5.0e-4，也就是表格的捨入 |
| `dnsmos`、`dnsmos_p808` | DNS-Challenge 的 `dnsmos_local.py`，在它釘的套件版本下執行；torchmetrics 1.9.0 | 6.8e-7；和 torchmetrics 相比為 0 |
| `ncm` | pysepm_evo 0.1.1；ANSI S3.5-1997 表格的兩份副本 | 16 kHz 為 2.2e-6，8 kHz 為 8.3e-9；表格數值完全相同 |
| `csii` | pysepm_evo 0.1.1；ANSI S3.5-1997 表格的兩份副本 | 照 CSII.m 給 pysepm 加上 float64 的 eps 時 4.4e-16，不加時 7.4e-15；表格數值完全相同 |
| `siib`、`siib_gauss` | 用第二種方式重算的兩個指標；commit 226c2f3 的 pySIIB；pySIIB 範例圖上的點 | 16 kHz 時，SIIB^Gauss 和兩者的相對差都在 1e-12 以下，SIIB 相對 1.4e-5，也就是打破平手的雜訊；其他取樣率是 pySIIB 的重新取樣，差幾 bit/s；15 個點全在圖的讀數範圍內，SIIB 要用 pySIIB 的濾波器轉到 16 kHz |
| `wer`、`cer` | 列舉所有對齊；完整的編輯距離表 | 0 |
| `eer`、`min_dcf`、`det_curve` | 以有理數精確計算的掃描；scikit-learn；VoxSRC 和 NIST 的評分程式 | EER：對掃描 0，對 NIST 的程式 1.1e-16，對 VoxSRC 的 1.9e-12，也就是它 `brentq` 的容許誤差；min DCF：對掃描和 scikit-learn 2.2e-16，對 VoxSRC 的 1.0e-15；DET 曲線的點 1.1e-16 |
| `cllr`、`min_cllr`、`act_dcf`、`c_primary` | 40 位數精度；PYLLR 的規則；scikit-learn 的 isotonic regression；有理數精確計算 | 3.3e-16 bit；成本 2.8e-14 |
| F0 指標 | mir_eval 0.8.2；逐音框計數 | 計數為 0；比率為 1.1e-16；FPE 為 6.9e-18；RMSE 為 4.5e-13 音分 |
| `der`、`jer`、`detection_error_rate` | pyannote.metrics 4.2.0；dscore 的 JER；1 ms 音框計數 | DER 對 pyannote.metrics 8.9e-16，對 1 ms 計數 5.3e-15；JER 6.7e-16；偵測錯誤率 4.4e-16 |
| `pit_si_sdr`、`si_sdr_improvement`、`bss_eval`、`sdr_improvement` | torchmetrics 1.9.0；所有排列；mir_eval 0.8.2 | SI-SDR 為 8.9e-11 dB；BSS Eval 為 0 |
| `bootstrap_ci`、`paired_ci`、`rate_ci`、`paired_rate_ci`、`permutation_test`、`holm` | scipy 的 `bootstrap` 和 `permutation_test`（1.13.1 和 1.18.1），同一批重抽樣和符號組合；有理數精確值；重寫的定義 | 從 scipy 的重抽樣讀出的百分位數兩端和精確 p 值為 0，對 scipy 1.18.1 自己讀出的兩端為寬度的 1.0e-15；BCa 為寬度的 2.4e-14，但有些重抽樣每個項目剛好各一次時，kudio 把它們當成和估計值相等，5 個項目時差到寬度的 7.7e-2 |
| `audio_report` 的 `band_limited`、`source_rates`、`mirrored` | 沒有可比對的實作；來歷已知的 720 個升取樣檔案、10 個編解碼器截頻和 470 段錄音 | 0 和 -20 dB 時 480 個標出 468 個，沒標出的 12 個是取樣率比不是整數倍的線性內插；沒有指名錯的；470 段錄音沒有一段被標出 |
| `tonal_lines` | 沒有可比對的實作；720 個正弦波、90 段雜訊、40 組梳狀 | 正弦波上 0.162 Hz、0.52 dB；雜訊裡沒有線；40 組梳狀都分對 |
| `audio_report` 的 `clipped_samples`、`full_scale_samples` | 沒有可比對的實作；1000 個平滑波峰、409 個削掉的正弦波、一段過載的人聲 | 沒有平滑波峰被算到；推到 1.01 倍以上的正弦波，平台全部完整算到 |
| `audio_report` 的 `sample_step`、`grid_bits` | 沒有可比對的實作；7 種已知格點和 4 段沒有格點的 | 0 |
| `find_gaps` | 沒有可比對的實作；放進雜訊的 200 段空白、90 分鐘沒有空白的雜訊；同樣的檔案整個讀和分塊讀 | 200 段都找到，沒有多報；90 分鐘裡一段都沒有，但雜訊不到半階時，其中六分鐘最多有 2290 段 `unsure`；分塊和整個讀相差 0 |
| `find_flat_tops` | 沒有可比對的實作；VoiceBank-DEMAND 訓練集的 10,802 支乾淨檔，16 和 48 kHz 各一次：原檔、調到峰值 -30 和 -39.5 dBFS、在 -36 和 -30 dBFS 存檔再拉到 -3；其中 520 和 208 支削平，調小 6 到 30 dB，加 dither。門檻就是看這些檔定的，削平也是用程式做的，真的錄音可能比較差 | 原檔沒有一支誤報；調小或拉大的最多 0.02%，只有 48 kHz 峰值 -39.5 dBFS 是 0.34%；削到峰值的 0.7，16 kHz 找到 95.8%，48 kHz 99.5%；削到 0.9 常常湊不到兩處，是 25% 和 79 到 88% |
| `seam_ratio` | 沒有可比對的實作；三種雜訊各切 6000 刀，少 0、1、137 個樣本；語音也一樣，乾淨的和有雜訊的都有，沒少時算過全部 6500 萬個位置 | 沒少時，雜訊最大 1.36，語音的 6500 萬個位置有 224 個超過 2；少 137 個時，200 Hz 以下有 99.7% 的接縫超過 2，1 kHz 以下 75.0%，語音 30.7%，白雜訊沒有 |
| `find_repeats` | 沒有可比對的實作；從一段複製到另一段的 1800 段，長度剛好是 `min_seconds`；2 小時沒有重複的雜訊 | 1800 段都在正確的位置找到，沒有多報；2 小時裡一段都沒有 |
| `same_channels` | 沒有可比對的實作；[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) 兩場會議各六支麥克風兩兩比，30 秒一段，共 911 段；VoiceBank-DEMAND 訓練集的 156 支，各配一份上下顛倒、晚 3 個樣本、最多小 20 dB、自己存成 16 位元的複本。門檻就是看這些錄音定的，換別的錄音可能比較差 | 沒有兩支麥克風被當成同一份，最像的兩支剩 -8.9 dB；第一個聲道在 -35 到 -60 dBFS RMS 時，複本都找得到，只有小到 -80 dBFS 又加 dither 的一支都找不到 |
| `background_noise` | 沒有可比對的實作；VoiceBank-DEMAND 訓練集 26 個講者，加 0 到 20 dB 的雜訊，16 kHz 4160 段、48 kHz 720 段；只有雜訊的 180 段。門檻是用這些檔定的。另外 4 個講者 5 到 20 dB 的 2160 段和單句 1180 支，以及只有雜訊的 672 段 | 5 到 20 dB、16 kHz，83% 給得出數字，平均高 0.6 dB，99.5% 差在 5 dB 以內；另外 4 個講者是 86% 和 98.8%，單句是 57% 和 93.7%，差更多的都偏高；只有雜訊的，180 段有 15 段、672 段有 22 段也給了數字 |
| `find_changes` | 沒有可比對的實作；放進 5.3 小時錄音的 1344 處變化，錄音是 [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) 的兩場會議，和 VoiceBank-DEMAND 訓練集的 26 個人各自講話。門檻就是用這兩場會議定的，換別的錄音可能比較差 | 一個人講話的 624 處全部找到，都差在 1 秒內；會議的 720 處找到 570 處，其中 91 處差超過 1 秒；沒動過的錄音，會議 3.15 小時報 1 處，另外 2.18 小時沒有；沒拿來定門檻的兩場會議 6.08 小時報 4 處 |

## Hu 與 Loizou 的指標和綜合指標 {#hu-and-loizous-measures-and-the-composite}

定義出處
:   Hu 和 Loizou 2008：[^hl08] LLR 式 4、IS 式 5、CEP 式 6-7（式 7 是 Kitawaki 等人的 LPC 倒頻譜距離，即他們的式 1[^kit88]）、
    fwSegSNR 式 8-9、WSS 式 10（依 Klatt[^klatt82]）；綜合指標的迴歸式在 Hu 和 Loizou
    2006[^hl06] 第 4.1 節。視窗、eps、音框數和捨入照 Loizou 的 MATLAB 檔案
    （comp_llr.m、comp_is.m、comp_cep.m、comp_wss.m、comp_fwseg.m、composite.m）。[^l13]

## 對數頻譜距離 {#log-spectral-distance}

定義出處
:   URGENT 2025 評分腳本裡的 `lsd_metric`[^urgent]
    （`evaluation_metrics/calculate_intrusive_se_metrics.py`，最後一次修改是 2024-11-19
    的 commit 93e16aa），以及 NVSR 的 `ssr_eval` 裡的 `AudioMetrics.lsd`[^nvsr]
    （`ssr_eval/metrics.py`，最後一次修改是 2022-03-28 的 commit 907395c），兩者都在
    2026-11-13 讀取。

## 梅爾倒頻譜失真 {#mel-cepstral-distortion}

定義出處
:   URGENT 2025 評分腳本的 `mcd_utils.py` 和 `mcd_metric`[^urgent]（commit c726558
    和 93e16aa），移植自 ESPnet 的 MCD：SPTK 的 `mcep`，也就是 Fukada 等人的梅爾
    倒頻譜分析，[^ftki92] 以及 FastDTW。[^sc07]

## SRMR {#srmr}

定義出處
:   Falk、Zheng 和 Chan，[^srmr] 正規化版本則是 Santos、Senoussaoui 和 Falk，[^srmrnorm]
    照作者的 SRMRToolbox 在 `SRMR.m` 裡的算法（github.com/MuSAELab/SRMRToolbox，head
    為 2023-05-23 的 690bdd1）。

## WADA-SNR {#wada-snr}

定義出處
:   Kim 和 Stern，[^wada] 式 1、6、8 和 17，語音為形狀參數 0.4 的 gamma 分布，雜訊為
    高斯分布。

## 響度 {#loudness}

定義出處
:   ITU-R BS.1770-4，[^bs1770] 附錄 1。48 kHz 時它的表 1 和表 2 直接給出 K 加權兩個
    濾波器的係數，所以不必設計任何東西就能把量測算一遍：那兩個 biquad、每 100 ms 一個
    400 ms 的區塊、-70 LKFS 的閘門，以及閘門後平均值往下 10 LU 的那道。在語音、雜訊、
    -20 dBFS 的 1 kHz 純音和一組立體聲上，`loudness` 和它逐位元相同。

pyloudnorm 0.2.0 讀出來的不一樣，差在它的濾波器，差多少要看頻譜和取樣率。8 到 48 kHz 七種
取樣率的 175 段片段（雜訊、chirp、60 Hz 到 3 kHz 的純音、脈衝列、諧波音和一組立體聲），
它從低 0.043 LU 到高 0.021 LU 都有。48 kHz 時，除了低頻的純音以外都低 0.041 到 0.043 LU，
100 Hz 的純音低 0.038，60 Hz 低 0.030。8 kHz 時兩個方向都有：3 kHz 的純音低 0.038 LU，雜訊
和脈衝列低 0.005 到 0.009，chirp 反而高，最多 0.005 LU，1 kHz 的純音高 0.021。把它的濾波器
放進上面的算法，區塊也照它的方式切，8 到 96 kHz 每個取樣率都和 pyloudnorm 相差不到 2.7e-15。
區塊怎麼切只在 11.025 kHz 有影響：那裡 100 ms 是 1102.5 個樣本，pyloudnorm 第 j 個區塊從
1102.5 j 往下取整的那個樣本開始，kudio 每 1102 個樣本一個，光這一點就讓讀數差到 0.0015 LU。
反過來用表上的濾波器配 pyloudnorm 切區塊的方式，48 kHz 時和表相差不到 3.6e-15。pyloudnorm
用截止頻率和 Q 設計它的高通濾波器，頻帶頂端是 0 dB；表 2 的高通在那裡高出 0.043 dB，正好是
48 kHz 寬頻片段差距的大小。低取樣率時差距為什麼這樣變，我還沒查清楚。這一節的片段和每個
數字，都由 `tools/validation/loudness.py` 產生和算出。

## DNSMOS {#dnsmos}

定義出處
:   DNS-Challenge 發布的三個模型：`DNSMOS/sig_bak_ovr.onnx`（P.835）[^dnsmos835]、
    `pDNSMOS/sig_bak_ovr.onnx`（個人化）和 `DNSMOS/model_v8.onnx`（P.808）[^dnsmos808]，
    取 commit 785ab12 的版本，照 `DNSMOS/dnsmos_local.py`（commit 6412bc5，2023-01-10）
    的方式執行，套件用它的 `requirements.txt` 釘的版本：numpy 1.22.4、librosa 0.8.1 和
    onnxruntime 1.13.1。

## PESQ {#pesq}

定義出處
:   ITU-T P.862，加上 P.862.1 對應到 MOS-LQO 的關係和 P.862.2 的寬頻延伸[^p862]。
    P.862 的 Annex A 在 2005 年由 Amendment 2 修訂，其中的 C 程式碼（2.0 版）是建議書的
    一部分，和文字敘述有衝突時以程式碼為準（A.1.1）。

## NCM 和 CSII {#ncm-and-csii}

定義出處
:   兩者都出自 Ma、Hu 和 Loizou，[^mhl09] CSII 另出自 Kates 和 Arehart，[^ka05] 照
    NCM.m 和 CSII.m 的算法（F. Chen 和 P. C. Loizou，2011 和 2012 年，收在 Loizou
    那本書附的程式碼裡[^l13]）。頻帶表取自 ANSI S3.5-1997，[^ansi] 並和 CRAN 套件
    SII 1.3.0[^siir] 及標準工作小組的 C 程式[^siic] 比對過。

## SIIB {#siib}

定義出處
:   Van Kuyk、Kleijn 和 Hendriks：SIIB 出自他們的短文，[^vkh18a] 式 2 和 8 到 12；
    SIIB^Gauss 出自他們對侵入式指標的評估，[^vkh18b] 第 IV-C 節。SIIB 每個通道的資訊量
    用 Kraskov、Stögbauer 和 Grassberger 的第二個估計器計算，[^ksg04] 也就是他們的
    式 9。論文沒講清楚或程式做法不同的地方，kudio 照 SIIB.m、SIIB_Gauss.m 和 MILCA 的
    MIxnyn；[API 參考][kudio.core.siib]列出每一處。

## WER 和 CER {#wer-and-cer}

定義出處
:   兩個詞序列或字元序列之間的 Levenshtein 距離，每個編輯的代價都是 1；WER 照
    Jurafsky 和 Martin 在這個距離上的定義。[^jm] 語料合併的方式和 Kaldi 的
    `compute-wer`、jiwer 相同。

## EER、最小 DCF 和 DET 曲線 {#eer-minimum-dcf-and-the-det-curve}

定義出處
:   DET 曲線的操作點；[^det] EER 以相鄰操作點之間的直線來讀，和 VoxSRC 2020-2023 的
    評分程式、NIST SRE 2016 評分腳本（4.1 版，WeSpeaker 收錄的版本）相同，或以凸包
    來讀，也就是 BOSARIS 的 ROCCH-EER[^bosaris]（第 2.6.2 節）；偵測成本和它的正規化
    照 NIST 評測計畫的定義，minDCF 是所有門檻中最低的正規化成本。[^nist]

## 校準：C_llr、最小 C_llr、實際 DCF 和 C_Primary {#calibration-c_llr-min-c_llr-the-actual-dcf-and-c_primary}

定義出處
:   C_llr 和用 pool-adjacent-violators 擬合算出的最小 C_llr 照 Brümmer 和
    du Preez；[^bd06] 門檻 log(beta) 上的實際成本 actDCF，以及它在 p_target 0.01 和 0.005
    上的平均 C_Primary，照 NIST SRE 2016 評測計畫的 3.1 節。[^nist]

## 語者分段標記：DER、JER 和偵測錯誤率 {#diarization-der-jer-and-the-detection-error-rate}

定義出處
:   DER 照 NIST RT-09 評測計畫 6.1 節的定義，[^rt09] 以及 md-eval.pl（第 22 版，dscore
    附的版本）的評分方式：在所有評估的時間上配對語者，之後才在每個參考邊界兩側去掉
    給定秒數的 collar，並視需要去掉重疊語音。JER 照 DIHARD 的評分程式 dscore 的
    算法；[^dihard] 偵測錯誤率照 pyannote.metrics 的 `DetectionErrorRate`。

## F0 誤差 {#f0-errors}

定義出處
:   GPE、VDE 和 FFE 照 Chu 和 Alwan[^ca09] 的式 1-5，FPE 照 Drugman 和 Alwan[^da11]
    的定義，四種情況出自 Rabiner 等人，[^r76] RMSE 則是以音分計的
    `1200 log2(est / ref)`。

## 分離：SI-SDRi、PIT 和 BSS Eval {#separation-si-sdri-pit-and-bss-eval}

定義出處
:   SI-SDR 照 `si_sdr` 的算法，兩個訊號先去掉平均值，和 Conv-TasNet 的 SI-SNR 相同
    （Luo 和 Mesgarani，式 15[^convtasnet]）；配對取所有音源平均 SI-SDR 最高的那一組，
    也就是語句層級 PIT 的準則；[^upit] SDR、SIR 和 SAR 照 BSS Eval；[^bss] 進步量是
    估計的分數減去混合訊號對同一個音源的分數。

## 信賴區間與符號翻轉檢定 {#confidence-intervals-and-the-sign-flip-test}

定義出處
:   百分位數區間和 BCa 區間，照 Efron 1987[^e87] 和 Efron 與 Tibshirani 1993[^et93]
    第 14 章，加速度由被重抽樣的單位做 jackknife 估計；整組有放回重抽樣的 cluster
    bootstrap，即 Field 與 Welsh 研究的作法；[^fw07] 錯誤率以總和之比重抽樣，和 Bisani
    與 Ney 處理 WER 的方式相同；[^bn04] 符號翻轉檢定，隨機抽取組合時 p 值用 Phipson 與
    Smyth 的 (b + 1)/(B + 1)；[^ps10] 以及 Holm 的逐步調整。[^h79]

## `audio_report` 的升取樣與頻寬上限 {#upsampling-and-band-limits-in-audio_report}

定義出處
:   kudio 自己的規則；沒有公開的檢定能判斷檔案是否被升取樣過。邊緣是這樣的頻率：
    Welch 頻譜（8192 個樣本的 Hann 窗分段、重疊一半，再以邊緣頻率的 2% 做中位數平滑）
    在邊緣的 0.70–0.88 倍處，比 1.05–1.25 倍處高出至少 20 dB，而且比從 1.05 倍到奈奎斯特
    頻率 0.97 倍的全部頻帶的中位數高出至少 40 dB。內容停在和邊緣下方頻帶相差不到 10 dB
    的最後一個頻率；內容停在某個常見取樣率奈奎斯特頻率的 0.95–1.06 倍，就指名那個取樣率。
    線性內插另外檢查：整數倍時，它在原取樣率的奈奎斯特頻率 fc 上方的鏡像，比它所鏡射的頻帶低
    `40 log10 |sin(pi (fc - x) / sr) / sin(pi (fc + x) / sr)|` dB，量到的差和這條曲線的
    中位數絕對偏差要在 0.3 dB 以內，中位數離曲線不超過 1 dB。

## 窄頻線：`tonal_lines` {#narrowband-lines-tonal_lines}

定義出處
:   kudio 自己的規則。線是 Welch 頻譜（Hann 窗分段、重疊一半，段長取不超過
    `sr / resolution_hz` 的最大 2 的次方，預設 5 Hz）上的局部峰，比周圍 101 格的中位數
    高出 `min_prominence_db`（20 dB）；頻率和位準由通過峰值三格（dB）的拋物線讀出。
    梳狀是落在同一個頻率一段不間斷整數倍上的三條以上的線，連續三個倍數沒有線就算中斷；
    每解釋一條線得一分，從 1 到最高成員之間每缺一個倍數扣半分。

## `audio_report` 的削波 {#clipping-in-audio_report}

定義出處
:   kudio 自己的規則。滿刻度 0.999 以上的樣本連成一段，一段的平台是離段內最高值 1e-4
    以內的樣本。平台長度至少 `clip_run`（預設 3）個樣本，而且佔它那一段的比例，至少是
    同樣高度的平滑波峰在頂端 1e-4 內所佔比例的兩倍，才算削波：頂端在 m 的平滑波峰是
    `sqrt(1e-4 / (m - 0.999))`，滿刻度時 0.32，所以那裡的門檻是 0.63。頂端離 0.999
    不到 1e-4 的段不判斷。`full_scale_samples` 計算每個在 0.999 以上的樣本。

## `audio_report` 的樣本格點 {#the-sample-grid-of-audio_report}

定義出處
:   kudio 自己的規則。每個有限值樣本以 24 位元的解析度讀取。全部都是整數，而且扣掉
    滿刻度的兩個值之後還有 16 個以上不同的值時，格距就是相鄰值之差的最大公因數；
    `sample_step` 是格距佔滿刻度的比例，`grid_bits` 是 `log2(2 / sample_step)`。少於
    15.95 位元算一項發現。

## 空白：`find_gaps` {#gaps-find_gaps}

定義出處
:   kudio 自己的規則。空白是連續 `min_seconds` 以上、值都一樣的樣本。判斷時和這段錄音的一階比，
    一階是相鄰兩個不相等的樣本之間最小的差：取空白前 0.1 s 和後 0.1 s 各自的標準差，較小的
    一邊有一階以上就放進 `spans`，不到就放進 `unsure`。被檔案頭尾截短的一邊，或自己也停在
    同一個值的一邊，不看；兩邊都不能看時放進 `spans`。

`tools/validation/recording_checks.py` 把 200 段 50.5 到 500 ms 的空白放進 30 階的雜訊，48 kHz、
16 位元，有白雜訊、1 kHz 以下和 200 Hz 以下三種。200 段都在 `spans` 裡，沒有多報。沒放空白的
雜訊各六分鐘，這五種音量下 `spans` 都是空的。很小聲的低頻雜訊確實會在同一個值上停 50 ms 以上，
這些都在 `unsure`：

| 雜訊的標準差（階） | 0.2 | 0.3 | 0.5 | 1 | 30 |
|---|---|---|---|---|---|
| 白雜訊 | 0 | 0 | 0 | 0 | 0 |
| 1 kHz 以下 | 1125 | 0 | 0 | 0 | 0 |
| 200 Hz 以下 | 2290 | 602 | 0 | 0 | 0 |

一階的白雜訊裡，100 段 100 ms 的空白全部在 `spans`；半階的，100 段全部在 `unsure`。最後拿 300 個
檔案、共 2498 段空白，整個讀一次，再分成 0.3 到 4 s 的塊讀一次：`Gaps.join` 給的起點、終點、
值、旁邊的起伏和一階的大小全部相同。

## 平頂：`find_flat_tops` {#flat-tops-find_flat_tops}

定義出處
:   kudio 自己的規則。平頂是連續三個以上的樣本，每個和前一個差在 16 位元的 2.5 階以內、全部在 5 階以內，
    最高的那個離整段最高的樣本 2.5 階以內，兩側各兩個樣本內都要掉 40 階以上。底部照同樣的方式和最低的
    樣本比。要有兩處才算。錄音自己的階比 16 位元大時，像 8 位元，n 個樣本的兩側要掉自己的
    (4/3 (n + 3) / (n - 1))² 階：正常的波峰在一階上停 n 個樣本，最多只會掉 ((n + 3) / (n - 1))² 階。

VoiceBank-DEMAND 訓練集的 10,802 支乾淨檔，找到的都當誤報算，不過我沒有逐支查過它們錄的時候有沒有削峰。
各有這麼多支：

| 乾淨檔 | 16 kHz | 48 kHz |
|---|---|---|
| 原檔 | 0 | 0 |
| 調到峰值 -30 dBFS，存 16 位元 | 1 | 1 |
| 調到峰值 -39.5 dBFS，存 16 位元 | 1 | 37 |
| 在峰值 -36 dBFS 存 16 位元，再拉到 -3 | 0 | 2 |
| 在峰值 -30 dBFS 存 16 位元，再拉到 -3 | 0 | 0 |

用程式削平，調小 6、20 或 30 dB，加三角 dither 存成 16 位元的，找到這麼多：

| 削到峰值的 | 16 kHz，520 支 | 48 kHz，208 支 |
|---|---|---|
| 0.9 | 25% | 79 到 88% |
| 0.7 | 95.8% | 99.5% |
| 0.5 | 99.6% | 100% |

這是拿所有削過的檔去算的，連續三個樣本被削平的地方不到兩處的也算在內，那種檔本來就沒有東西可以找：削到
0.9 時，520 支裡有 391 支是這樣，208 支裡有 26 支。其他的，16 kHz 找到 98 到 99%。

門檻就是看這兩張表的檔定的。沒拿來定門檻的錄音我也試過：VoiceBank-DEMAND 另外 4 個講者的 1,594 句，和
[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) 的另外兩場會議，原檔沒有一支被報；48 kHz 調小
30 dB 的 1,648 份裡有 3 份。同樣這些句子，16 kHz、乾淨和有雜訊的各削一次，調小 6 和 20 dB，有無 dither 都試：
只算真的有兩處以上被削平的，削到 0.7 找到 99.9%，削到 0.9 找到 97.8% 以上。48 kHz 和調小 30 dB 的找到率，我只有
上面那張表的檔，也就是拿來定門檻的那些：削到 0.9、調小 30 dB，182 支找到 165 支，91%。程式削得比錄音機
乾淨，真的錄音可能比較差。這些數字沒有附腳本。

## 兩個聲道：`same_channels` {#two-channels-same_channels}

定義出處
:   kudio 自己的規則。兩個聲道先對齊（最多 512 個樣本），把第一個調到剩最少的音量再相減，剩下的比第二個
    低 40 dB 以上，就是同一份錄音。兩個聲道的每個樣本都在 16 位元的階上時，剩下的不超過一階的話，低
    20 dB 就算。

[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) 的 ES2004a 和 IS1009a 兩場會議，各有四支
頭戴麥克風和這裡用的兩支桌上麥克風。兩兩比，30 秒一段，兩邊都有聲音的共 911 段，沒有一段被當成同一份。
最像的是桌上那兩支，剩 -8.9 dB。

複本是 VoiceBank-DEMAND 訓練集的 156 支，16 kHz 104 支、48 kHz 52 支：上下顛倒、晚 3 個樣本，和第一個
聲道一樣大聲，或小 6、20 dB，兩個各自存成 16 位元，有無 dither 都試，第一個聲道在 -35、-40、-50 或
-60 dBFS RMS。除了小到 -80 dBFS 又加 dither 的一支都找不到，其他全部找到：那時捨入的雜訊只比聲道低 16 dB。

這裡的門檻也是看這些錄音定的，數字也沒有附腳本。

## 接縫：`seam_ratio` {#seams-seam_ratio}

定義出處
:   kudio 自己的規則。把前一段最後 512 個樣本和後一段最前面 512 個接起來，用跨在接縫上的兩個
    二階差分裡較大的一個，除以其他 1020 個裡最大的。

腳本在 16 kHz 的一分鐘雜訊上切 6000 刀，切口各少 0、1、137 個樣本。加上 `--speech DIR`，錄音也照樣切。
我用的是 VoiceBank-DEMAND 的測試集[^vbd]，兩位說話者的 824 句，乾淨的和有雜訊的各一份，腳本會從
48 kHz 降到 16 kHz。少 1 個和少 137 個時每個檔切 20 個位置；沒少時把能切的位置全部算過，乾淨的和
有雜訊的各 3200 萬個。比值超過 2 的接縫有：

| 訊號 | 沒少 | 少 1 個 | 少 137 個 | 沒少時最大的比值 |
|---|---|---|---|---|
| 白雜訊 | 0 | 0 | 0 | 1.36 |
| 1 kHz 以下的雜訊 | 0 | 8.65% | 74.97% | 1.12 |
| 200 Hz 以下的雜訊 | 0 | 73.32% | 99.73% | 1.02 |
| 語音 | 0.0004% | 0.25% | 31.58% | 3.27 |
| 有雜訊的語音 | 0.0003% | 0.21% | 29.80% | 3.06 |

最小的兩個是 142 和 82 個位置，一百萬個裡約 4 個和 3 個。所以超過 2 多半是掉了樣本，或兩段本來就
不相連；沒超過 2 什麼都不能說，語音掉的東西大多看不出來。

## 重複：`find_repeats` {#repeats-find_repeats}

定義出處
:   kudio 自己的規則。重複是和前面某個地方逐個樣本相同、長度在 `min_seconds` 以上的一段，同一段
    錄音或另一段都算，而且裡面相鄰樣本要有 64 次以上的變化。在同一段裡隔不到 `min_seconds` 就
    再出現的不算。位置用 Karp 和 Rabin 的滾動雜湊[^kr87]查，每個位置往後 64 個樣本算一個，用
    winnowing[^sch03] 挑出要留的，查到再逐個樣本比對，所以碰巧相同的雜湊不會被當成重複。

腳本在 48 kHz、2 s 的片段之間複製長度剛好是 `min_seconds` 的一段：500、300、100 和 21.3 ms 各
300 段，另外 600 段是 500 ms、其中 20、50 或 90% 是靜音。1800 段都在放進去的位置找到，沒有多報。
比 500 ms 少一個樣本的 100 段都沒有報。緩衝區連寫 2、17 或 30 次，報成一段。靜音、50、441 和
1000 Hz 的純音，以及 0.1、0.12、0.2 和 0.5 階的雜訊各 30 分鐘，都沒有報；這麼小聲的雜訊大多數
樣本是 0，很長一段碰巧相同是常事。

## 背景雜訊：`background_noise` {#background-noise-background_noise}

定義出處
:   kudio 自己的規則。[`vad`][kudio.core.vad.vad] 沒有圈進去的格子是停頓，底噪是停頓的平均功率；比停頓的
    中位數大 12 dB 以上、又不超過 1 秒的不算，中間安靜不到 0.2 秒的接成一段。SNR 是其他格子的平均功率減掉
    底噪，再除以底噪。說話佔整段四分之一以上，而且有語音的音節，也有母音和子音的變化，才給數字。

講者是 VoiceBank-DEMAND 訓練集[^vbd] 28 個裡的 26 個。每個人取幾句接起來，20 秒以上，句子之間插入佔整段
0、30、50 或 70% 的停頓，再加上它附的十種雜訊之一或白雜訊。說話聲的音量從乾淨的檔算，只看和大聲的部分差
25 dB 以內的。16 kHz，0 到 20 dB 用兩組句子，30 dB 用一組：

| SNR（dB） | 0 | 5 | 10 | 15 | 20 | 30 |
|---|---|---|---|---|---|---|
| 給得出數字的 | 30% | 67% | 87% | 88% | 89% | 98% |
| 平均差 | +4.7 | +1.7 | +0.7 | +0.3 | -0.3 | -2.2 |
| 九成落在 | +2.5 到 +6.3 | -0.6 到 +4.4 | -1.1 到 +3.4 | -1.1 到 +2.7 | -1.9 到 +2.1 | -8.2 到 +1.3 |

| 插入的停頓，5 到 20 dB | 沒有 | 30% | 50% | 70% |
|---|---|---|---|---|
| 給得出數字的 | 96% | 94% | 90% | 49% |
| 平均差 | +0.1 | +0.9 | +0.7 | +0.5 |

48 kHz 每三個講者取一個，5 到 20 dB 有 80% 給得出數字，458 個全部差在 5 dB 以內。底噪平均低 1 dB，16 kHz 有
6% 差 5 dB 以上。只有雜訊、每段 15 秒的 180 段，有 15 段給了 SNR，其中 8 段是會議室的雜訊。門檻是用這一批
講者定的。

語料裡還有 4 個講者沒拿來定門檻：訓練集剩下的兩個，和測試集的兩個。句子接成約 10 秒和 40 秒，一份照原樣接，
兩份在句子之間插入停頓，讓沒有人講話的時間佔整段的一半或 70%；雜訊用白雜訊和語料附的那些，其中五種也是
定門檻時沒用過的。單句是語料自己配好雜訊的檔，原樣拿來用，都是 16 kHz。5 到 20 dB：

| | 支數 | 給得出數字的 | 差 5 dB 以內 | 平均差 | 最差 |
|---|---|---|---|---|---|
| 16 kHz，10 秒和 40 秒 | 2160 | 86.3% | 98.8% | +0.7 | +10.1 |
| 48 kHz，10 秒，測試集那兩人 | 720 | 86.9% | 99.4% | +0.9 | +5.2 |
| 單句 | 1180 | 56.5% | 93.7% | +1.4 | +19.0 |

差 5 dB 以上的，三組都全部偏高。16 kHz 有 22 支，其中 13 支是會議室的雜訊，那種雜訊 69 支裡有 56 支差在
5 dB 以內。單句不到 2 秒的 282 支都給不出數字，2 到 4 秒的 800 支有 74% 給得出。最差的那支 2.3 秒，真的是
8.2 dB，讀成 27.2。語料標示的 SNR 比我算的平均低 0.6 dB，照標示比，給得出數字的 674 支有 90.1% 差在 5 dB 以內。

真的是 5 dB 時，SNR 平均高 2.0 dB，一半以上時間沒有人講話的高 2.5 dB。只有句子裡原有停頓的 180 支，有 31 支的
底噪高 3 dB 以上，最多高 3.9 dB。

只有雜訊的 672 段，每段 10 或 40 秒：沒有錄到人聲的 404 段有 8 段給了 SNR，都是廚房；錄到人聲的 268 段有 14 段，
其中 12 段是會議室。讀到的是 1 到 8 dB。底噪平均讀低的量，車內 4.4 dB、會議室 5.3、公車 5.6、地下鐵 6.0、
廚房 6.9、辦公室 7.9，辦公室有一段 10 秒的低了 24 dB；其他雜訊平均都在 3 dB 以內。這些段落是一小片一小片雜訊接起來的，
每片先調成一樣大，零星的聲音會比原本大聲。

這些檔都沒有殘響，數字也沒有附腳本。

## 變化：`find_changes` {#changes-find_changes}

定義出處
:   kudio 自己的規則。每秒取一段 10 秒，看最安靜的一成有多大聲。前兩分鐘和後兩分鐘的中位數差 5 dB 以上，
    而且安靜那邊的第 80 百分位比大聲那邊的第 20 百分位低 2.5 dB 以上，就是一處變化。

我把變化放進 16 kHz 的錄音，一次一處，時刻隨機抽，離頭尾 40 秒以上：增益調 -6、+6 或 -12 dB，或開始有
白雜訊、之後一直都在，音量比最安靜的一成高 6、10 或 15 dB。會議是
[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) 的 ES2004a 和 IS1009a，每場有四支頭戴
麥克風和桌上兩支麥克風的錄音。講者是 VoiceBank-DEMAND 訓練集[^vbd]的 26 個人，把乾淨的句子接起來，中間隔
0.2 到 2 秒，底下是比說話聲小 30 dB 的白雜訊。報出來的時間離放進去的地方 20 秒以內就算找到，會議每格
120 處，單人每格 104 處：

| | -6 dB | +6 dB | -12 dB | 雜訊 6 dB | 雜訊 10 dB | 雜訊 15 dB |
|---|---|---|---|---|---|---|
| 會議 | 62 | 56 | 114 | 101 | 118 | 119 |
| 一個人講話 | 104 | 104 | 104 | 104 | 104 | 104 |

一個人講話的，時間全部差在 1 秒內；會議的 570 處有 91 處超過 1 秒。什麼都沒放的時候，會議 3.15 小時報了
1 處，單人 2.18 小時沒有報。門檻就是用這兩場會議定的，換成別的會議要打點折扣。

沒拿來定門檻的有 TS3003a 和 EN2002a 兩場，一樣各有四支頭戴麥克風和桌上兩支。什麼都沒放，6.08 小時報了
4 處，每小時 0.66 處：EN2002a 的六支裡有四支各一處，在開頭 45 到 64 秒。其中兩處是真的有個低頻的
聲音停了。`tools/validation/` 裡沒有 `find_changes` 的腳本。

## SNR、SI-SDR、STOI 和 SDR {#snr-si-sdr-stoi-and-sdr}

`snr`、`si_sdr`、`segmental_snr` 和 `sdi` 各是幾行 numpy，定義在
[品質評估](guide/metrics.md#what-each-metric-sees)。`stoi` 和 `estoi` 是 pystoi，`sdr`
是照 mir_eval 做的 BSS Eval。kudio 把兩者裁到共同的長度再傳下去，所以它們的數字就是這些
套件的數字，只有兩處不同，都寫在 [kudio 和 pystoi](#kudio-and-pystoi)：ESTOI 的最後幾位，
pystoi 自己每次呼叫都會變；語音太少的配對，pystoi 給 1e-5，kudio 給 nan。

## kudio 和 librosa {#kudio-and-librosa}

重新取樣、短時傅立葉轉換與反轉換、梅爾濾波器、梅爾頻譜與 MFCC、靜音切割、pYIN 和時間
伸縮，都照著 librosa[^librosa] 的做法，由 kudio 自己在 numpy、scipy 和 soxr 上計算。
這些慣例，從音框怎麼補邊到梅爾濾波器怎麼縮放，都是 librosa 的，這要謝謝它的作者們；
librosa 以 ISC 授權釋出。演算法則引用它們最初發表的地方：反轉換是 Griffin 和 Lim 的
最小平方估計[^gl84]，梅爾刻度是 Slaney 的[^s98]，倒頻譜是 Davis 和 Mermelstein 的[^dm80]，
音高追蹤是建立在 YIN[^yin] 上的 pYIN[^pyin]，時間伸縮是相位聲碼器[^fg66][^ld99]。

`tools/validation/against_librosa.py` 用 `tests/test_against_librosa.py` 的案例、同樣的
種子，比對 kudio 和 librosa。差異 0 指逐位元相同：形狀、型別和每個位元都一樣，NaN 也在
同樣的位置。

| 對照 | 案例數 | 最大差異 |
|---|---|---|
| `librosa.resample` 和 `librosa.load(sr=...)`：13 組取樣率、8 種重新取樣器、1、2、6 聲道、12 種樣本型別、5 種記憶體排列、6 種檔案 | 1626 | 0 |
| `librosa.stft`：16 種音框與位移、8 種窗、float16、float32 和 float64，從一個樣本到 5001 個 | 1062 | 0 |
| `librosa.istft`：15 種音框與位移、3 種窗、1 到 40 個音框、complex64 和 complex128 | 1644 | 0 |
| 建在這兩者上的頻譜圖函式 | 128 | 0 |
| `librosa.filters.mel`：7 種取樣率、6 種音框、1 到 256 個頻帶、4 種最低和 5 種最高頻率 | 5880 | 0 |
| `librosa.mel_frequencies` | 30 | 0 |
| `librosa.feature.mfcc` 和 `librosa.feature.melspectrogram`：8 種片段、2 種精度、3 種取樣率 | 720 和 192 | 0 |
| `librosa.effects.trim` 和 `librosa.effects.split`：25 個片段、2 種精度、6 種門檻、7 種音框 | 各 2100 | 0 |
| `librosa.pyin` 的完整搜尋：528 種困難訊號，另外 1243 個涵蓋各種位移、音框、範圍、取樣率和長度 | 1771 | 0 |
| `librosa.effects.time_stretch`：8、16、44.1 kHz 的兩秒人聲、6 種倍率，結尾不算 | 18 | 對 0.11 是峰值的 0.47 %，對 1.0 是百萬分之 4.3 |

kudio 用整數算重新取樣後的長度。從 11025 Hz 這一族的取樣率轉到 12、24、48、96 或
192 kHz 時，librosa 用浮點數算的 `ceil(n * target_sr / orig_sr)` 會多出一個樣本，值是零；
上表比樣本時把它拿掉。

kudio 的 pYIN 每一個轉移都搜尋，和 librosa 0.11 一樣；librosa 1.0 除非傳入 `None`，會略過
低於 `transition_min_prob=1e-4` 的轉移，上表比的是它的完整搜尋。下表是 1.0 的預設有聲
判斷不同的音框數，依位移列出，材料是一分鐘有停頓的人聲（16 kHz、65-400 Hz）加白雜訊：

| 位移（ms） | 5 | 10 | 15 | 20 | 25 | 30 | 40 | 45 | 50 | 60 | 70 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 雜訊底低 60 dB | 0/12001 | 0/6001 | 0/4001 | 0/3001 | 0/2401 | 0/2001 | 1/1501 | 5/1334 | 267/1201 | 63/1001 | 21/858 |
| 雜訊底低 40 dB | 0/12001 | 0/6001 | 0/4001 | 0/3001 | 0/2401 | 0/2001 | 1/1501 | 5/1334 | 267/1201 | 63/1001 | 20/858 |

scipy 低於 1.12 時，`voiced_prob` 除了最後幾位以外和 librosa 相同，音高和有聲判斷仍然逐位元
相同。那些版本裡，kudio 拿來算 100 個門檻權重的 `scipy.special.betainc`，和 librosa 用的
`scipy.stats.beta` 是兩段不同的程式碼：scipy 1.10.1 下有 17 個權重不同，最多差 1e-15。在
numpy 1.24.4、scipy 1.10.1 上，比過的 1769 條音軌裡有 361 條的 `voiced_prob` 不同，
最多差 7.8e-16；腳本在那裡把它另列一列，用測試的 2e-15 當容許值，表上其他各列和上面相同。

時間伸縮本來就不打算和 librosa 一樣。kudio 的相位以 float64 累加，過了最後一個音框
之後保持振幅、相位繼續轉，所以在結尾，人聲和 librosa 0.11 最多差峰值的 0.8 %，和 1.0
差 1.1 %。48 kHz、float32 的純音拉長之後，每秒用頻率不固定的最佳正弦波去量，每一格寫的
是結尾時離原本的音差幾音分，以及結尾和最差的那一秒的 SINAD：

| 純音，拉長為 1.25 倍 | librosa 0.11.0 | librosa 1.0.1 | kudio |
|---|---|---|---|
| 187.3 Hz, 10 s | -0.032 音分; 98.1 / 58.5 dB | 0.000 音分; 99.0 / 93.8 dB | 0.000 音分; 99.1 / 93.8 dB |
| 3001.7 Hz, 10 s | +0.033 音分; 70.3 / 29.1 dB | 0.000 音分; 121.4 / 113.5 dB | 0.000 音分; 140.5 / 139.3 dB |
| 187.3 Hz, 300 s | +1.314 音分; 75.1 / 20.1 dB | 0.000 音分; 93.1 / 91.6 dB | 0.000 音分; 93.1 / 91.6 dB |
| 3001.7 Hz, 300 s | -1.514 音分; 64.4 / 3.9 dB | 0.000 音分; 97.7 / 97.6 dB | 0.000 音分; 117.7 / 117.7 dB |
| 20640 Hz, 300 s | +0.868 音分; 43.0 / -4.3 dB | 0.000 音分; 68.3 / 68.1 dB | 0.000 音分; 130.6 / 129.4 dB |

## kudio 和 PyWavelets {#kudio-and-pywavelets}

`wavelet_low_pass_filter` 用 kudio 自己的離散小波轉換（periodization 模式）拆開和組回片段，
106 個離散小波的濾波器是從 PyWavelets[^pywt] 照抄來的。PyWavelets 以 MIT 授權釋出，它的
授權聲明放在 `kudio/enhance/_wavelet_filters.py` 的開頭，這要謝謝它的作者們。每一個加總的
順序都和 PyWavelets 的 C 程式相同；coiflet 的 float32 濾波器是 PyWavelets 用它自己的表
以 float32 算出來的，不是 float64 的濾波器四捨五入，kudio 也用這些值，所以結果和 PyWavelets
逐位元相同。`tests/test_against_pywavelets.py` 拿 kudio 和它比；CI 上做比對的工作設了
`KUDIO_REQUIRE_PYWAVELETS=1`，PyWavelets 匯入不了就停下來，不讓測試跳過。

| 和 PyWavelets 比的 | 案例 | 差異 |
|---|---|---|
| 每個離散小波的四個濾波器，float64 和 float32 | 106 | 0 |
| `dwt` 和 `idwt` 各一層：1 到 20 個樣本的每一種長度，以及 31、101、1001，float32 和 float64 | 各 4876 | 0 |
| `wavedec`、`threshold(mode='soft')`、`waverec` 對 `wavelet_low_pass_filter`：1 到 4097 個樣本的 14 種長度、兩種門檻輪流、float32 和 float64 | 2862 | 0 |
| 同上，樣本是 float16、big-endian 的 float32 和 float64、int16、uint8 | 40 | 0 |
| `pywt.Wavelet`，以及用同樣的濾波器、取別的名字做出來的 | 20 | 0 |

## kudio 和 mir_eval {#kudio-and-mir_eval}

`score` 裡的 `sdr`、[`bss_eval`][kudio.core.separation.bss_eval] 和
[`sdr_improvement`][kudio.core.separation.sdr_improvement] 跑的 BSS Eval[^bss]，
一步一步照著 mir_eval[^mireval] 0.8.2 的 `bss_eval_sources`，只是它重複算的投影這裡只算
一次，所以數字和 mir_eval 逐位元相同，也不需要裝 mir_eval。mir_eval 以 MIT 授權釋出，它的授權聲明放在
`kudio/core/_bss.py` 的開頭，這要謝謝它的作者們。參考訊號讓正規方程式奇異時，例如兩個只有
兩個樣本、一個是另一個兩倍的參考訊號，mir_eval 0.8.2 會轉用最小平方解；但在 numpy 2.5 上，它用來攔這個錯誤的名稱
已經不在了，會變成 `AttributeError`，所以比對前先把那個名稱補回去。
`tests/test_against_mir_eval.py` 拿 kudio 和它比，CI 上做比對的工作設了
`KUDIO_REQUIRE_MIR_EVAL=1`。

| 和 mir_eval 0.8.2（numpy 2.5.5）比的 | 案例 | 差異 |
|---|---|---|
| `bss_eval_sources`，一個來源：1 到 3000 個樣本，float32 和 float64 | 12 | 0 |
| 兩個來源，有和沒有排列搜尋，5 到 1500 個樣本 | 12 | 0 |
| 三個來源，600 個樣本 | 4 | 0 |
| 讓正規方程式奇異的兩個參考訊號，用最小平方解 | 1 | 0 |
| 帶混音的 `bss_eval`、`score(['sdr'])`、`sdr_improvement` | 4 | 0 |

## kudio 和 pystoi {#kudio-and-pystoi}

`score` 裡的 `stoi` 和 `estoi`，一步一步照著 pystoi[^pystoi] 0.4.1 做：它重新取樣到
10 kHz 的方法、去掉靜音音框、三分之一八度頻帶，以及 30 個音框的片段。pystoi 以 MIT 授權
釋出，它的授權聲明放在 `kudio/core/_stoi.py` 的開頭，這要謝謝它的作者。有一步沒照做：
pystoi 的 ESTOI 在兩次正規化之前，各從 numpy 的全域亂數加一次機器精度大小的雜訊，這會
動到設了種子的腳本裡其他的亂數，也讓 ESTOI 的最後幾位數每次呼叫都不同。
`tests/test_against_pystoi.py` 拿 kudio 和雜訊換成零的 pystoi 比，也和未修改的 pystoi 比；
CI 上做比對的工作設了 `KUDIO_REQUIRE_PYSTOI=1`。

| 和 pystoi 0.4.1 比的 | 案例 | 差異 |
|---|---|---|
| STOI 和 ESTOI，雜訊換成零：8 到 48 kHz、0.5 到 4 秒、float32 和 float64 | 72 | 0 |
| 同上，邊界情形：剛好剩 30 個音框、停頓在峰值下 42 dB | 4 | 0 |
| STOI，未修改的 pystoi | 1 | 0 |
| ESTOI，未修改的 pystoi，每對呼叫 20 次：8 到 48 kHz、2 到 4 秒、停頓有底噪 | 24 | 8.3e-17 |
| 同上，停頓是數位靜音，float32 和 float64 | 24 | 1.6e-13 |
| `score(['stoi', 'estoi'])` | 2 | 0 |

ESTOI 的差全是 pystoi 的雜訊造成的：同樣的 20 次呼叫，pystoi 自己的 ESTOI 在停頓有底噪時
最多差 1.4e-16，停頓是數位靜音時差到 2.8e-13；kudio 不加這個雜訊，每次都是同一個值。

去掉靜音音框後剩不到 30 個音框，也就是語音不到大約 0.4 秒時，pystoi 發警告並傳回 1e-5；
`score` 發警告並給 nan，因為真正的分數也可能是 1e-5 或更低，1e-5 說不出配對太短。
`tools/validation/stoi.py` 在 8、16、22.05 和 48 kHz、一半是靜音的 0.5 秒配對上檢查這一點，
STOI 和 ESTOI 都查，也做出上表那兩列呼叫 20 次的配對；它先設定 numpy 全域亂數的種子，所以
每次跑都得到這些數字。

## kudio 和 kudio-fast {#kudio-and-kudio-fast}

這一節講的是增強。kudio-fast 也有 `wer` 和 `cer` 的編輯距離，那從頭到尾都是整數，兩個套件的測試都
要求次數和 kudio 的相等。`min_cllr` 的區塊合併也是整數，測試要求區塊相等，算出來的值逐位元相同。`f0` 的
搜尋是 float64 的加法和比大小，順序照 numpy，測試要求音高、有聲無聲的判斷和機率都逐位元相同。`siib`
的近鄰計數也是整數，測試要求用它們算出的分數，開 1 到 4 個執行緒都和 Python 算的逐位元相同。一個通道裡某個點的第 k 和第 k+1 近的其他點
一樣遠時，計數要看 cKDTree 留下哪一個，那是它建的樹決定的；kudio-fast 會把這種通道標出來，由 kudio 用
Python 算。siib 加了抖動，這種情況很少：我試過的語音、正弦波和重複的片段都沒有遇到。

裝了 [kudio-fast](https://pypi.org/project/kudio-fast/)，雜訊追蹤器、decision-directed 規則、
`specsub`、`multiband`、`StreamEnhancer` 和 `trad_enhance` 的迴圈就改用編譯版跑
（[降噪](guide/enhancement.md#compiled-loops)）。這一節的數字都來自同一台機器：Intel Core i5-13600K、
Windows 11（x64，沒有 AVX-512），配三組套件：Python 3.13.9 加 numpy 2.5.5、scipy 1.18.1；Python 3.9.13
加 numpy 2.0.2、scipy 1.13.1；Python 3.9.13 加 numpy 1.24.4、scipy 1.10.1。只在其中幾組成立的數字會寫明
是哪幾組。Linux、macOS 和有 AVX-512 的處理器都還沒有量過。每一個迴圈都照 kudio 的順序和精度做
kudio 的運算：numpy 用 float32 的地方就用 float32，頻帶加總照 numpy 的 pairwise 加法，numpy 每次只加一個 8192
個元素的 buffer 時也照做（2.0 和 1.24 是這樣，頻帶比這寬才看得出來），E1 照 scipy 的算法，Euler
常數跟著裝的 scipy 走（1.15 以後用最接近的那個 double，之前的版本用低一位的那個）。有兩部分算法
不同。`mmse_stsa` 的 I0 和 I1 用冪級數和漸近級數算，不走 AMOS。在測試用的網格上每 20 點取一點，和算到
60 位的值比，這裡的在 9 ulp 以內；scipy 的在 5 以內，但 I1 在 1 以下最多差 27 ulp。在測試用的頻譜圖上，
增益和 kudio 的最多差 14 ulp：float32 在三版 scipy 都是 13，float64 在 scipy 1.18.1 和 1.13.1 是 12、
在 1.10.1 是 14。在迴圈裡改呼叫 scipy 的 `ive`，就要付它在這裡的代價。MMSE-STSA 串流用 Python 跑時每幀
呼叫它兩次，I0、I1 各一次，各 257 個 bin，單獨計時這兩次呼叫每幀 42.9 µs（三次的中位數；Python
3.13.9、numpy 2.5.5、scipy 1.18.1）。kudio-fast 的速度表在同一台機器、同一組套件上量，這條串流一整幀用
kudio-fast 是 14.2 µs，用 Python 是 95.1 µs（1250 幀共 17.7 和 118.9 ms）。光這兩次呼叫就是 14.2 的 3
倍，從 Rust 呼叫只會更多，所以改用 scipy 的 `ive`，串流最多只比 Python 快 2.2 倍，速度表上是 6.7 倍；
這個上限是從這幾個數字算出來的，不是量的。串流和 `trad_enhance` 的 FFT 用 realfft，不是 numpy 的。
kudio-fast 的 exp、log10 和 power 用 C 函式庫的；沒有 AVX-512 的處理器上 numpy 也是，有 AVX-512 時
numpy 用自己的版本，這時 `logmmse`、`omlsa` 和 `multiband` 的增益也可能差最後一位。scipy 的 E1
也是：Windows 上的 scipy 1.18.1 用 C 函式庫，scipy 1.13.1 和 1.10.1 的 Windows wheel 算 exp(-x)
用的 exp，在 x 大於 1 時約每七個 x 有一個差一個 ulp，所以 E1 最多差 2 ulp；在測試用的頻譜圖上，
`logmmse` 的增益最多差 4 ulp、`omlsa` 差 8。下表在 numpy 2.0.2、scipy 1.13.1 重跑時，這兩個每個案例的
float32 輸出仍然逐位元相同。kudio-fast 的 `tools/compare_with_kudio.py` 把每個呼叫在同一份輸入上兩種
方式各跑一次：8 到 192 kHz 的七種取樣率，類語音片段、白雜訊、數位靜音、1e-30 的雜訊、削峰的雜訊和
單一個 click，float32 或 float64，八種音框配置，1 到 3000 個樣本的區塊，
以及 0 到 4097 個樣本的 16 種長度。seed 5 在 Python 3.13.9、numpy 2.5.5、scipy 1.18.1 的結果：

| 和 `KUDIO_FAST=off` 比 | 案例 | 差異 |
|---|---|---|
| `spectral_enhance` 的 `specsub`、`multiband`、`wiener`、`logmmse`、`omlsa` 和 `spectral_gate`，各配四種雜訊估計器 | 各 488 | 0 |
| `spectral_enhance` 的 `mmse_stsa` | 488 | 13 個不同，都是 click：最多峰值的 2.4e-16 |
| `StreamEnhancer`，每種規則配三種追蹤器 | 各 370 | 66 或 67 個不同：某個樣本差一個 float32 ulp，最多峰值的 9.9e-11；或是低於峰值 1e-15 的捨入雜訊，最多移動峰值的 3.3e-16 |
| `trad_enhance` | 58 | 7 個不同，都是 click：最多峰值的 1.4e-16 |
| 短於一個音框、`spectral_enhance` 和 `trad_enhance` 會拒絕的片段 | 64 | 0：型別和訊息都相同 |

kudio-fast 的 `tests/test_with_kudio.py` 另外測了 22 種拒絕，從 NaN 樣本到不存在的雜訊估計器，結果也
一樣；不逐位元相同的路徑，它要求每個輸出樣本和 kudio 的差在一個 float32 ulp 以內，是捨入雜訊的樣本
則在片段峰值的 2e-15 以內。`tests/test_fast.py` 在每種安裝下都會檢查交接：用 kudio 自己的程式寫一個
代替 kudio-fast 的 Python 模組，看哪些呼叫交出去、帶哪些設定、numpy 純量的設定會留在 Python，以及
`auto`、`off`、`require` 各自怎麼處理這些呼叫。裝了 kudio-fast 的話，也拿真正的 kudio-fast 對上面的
界限，並檢查串流做到一半複製或 pickle 後逐位元相同；`KUDIO_REQUIRE_FAST=1` 時，只要 kudio 用不了
kudio-fast，不論是 `kudio.fast_info()` 給的哪一種原因，就停下來。

## 執行這些腳本 {#running-the-scripts}

在 checkout 的最上層執行：

```bash
python tools/validation/quality.py
```

每個腳本都匯入它所在 checkout 裡的 kudio，印出每項比對的最大差異和容許誤差。每個差異
都在容許誤差內時以 0 結束，有一項超出時以 1 結束，沒有東西可比時以 2 結束：命令列上給的
檔案或資料夾不存在、`dnsmos.py` 的參考直譯器執行失敗，或者每項比對都要用到的套件沒裝，
例如沒有 librosa 的 `against_librosa.py`、沒有 pysptk 的 `melcepstrum.py`、沒有 onnxruntime
的 `dnsmos.py`，以及沒有 SRMRpy 也沒給 `--toolbox-test` 資料夾的 `srmr.py`；這時會用一行
說明是哪一種，命令列本身有誤時，前面還有 argparse 印的用法。只有某幾列要用的套件沒裝時，那幾列會略過並列出，其餘照比。沒預料到的錯誤，
例如 ZIP 不是它要的那一個，也以 2 結束，用一行寫出腳本、例外和訊息；加上 `-v`，或在環境變數
設 `KUDIO_TRACEBACK=1`，會在那一行上面印出 traceback。按 Ctrl+C 停下時以 130 結束。
pysepm 和 pySIIB 是 GPL-3.0，只在 kudio 旁邊執行，kudio 裡沒有它們的任何程式碼。

| 腳本 | 檢查 | kudio 以外需要的東西 | 時間 |
|---|---|---|---|
| `quality.py` | LLR、IS、CEP、WSS、fwSegSNR、composite | pysepm_evo、pesq；60 位數的 LLR 要 mpmath | 17 s；沒有它們時 4 s |
| `lsd.py` | `lsd` | librosa | 5 s |
| `melcepstrum.py` | `mcd` | pysptk、fastdtw | 2 分鐘 |
| `srmr.py [--toolbox-test DIR]` | `srmr` | SRMRpy；DIR 是 SRMRToolbox checkout 裡的 `test` 資料夾 | 有 DIR 時 53 s，沒有時 49 s；沒有 SRMRpy 時 1 s |
| `wada.py [--table FILE]` | `wada_snr` | 不需要；FILE 是 snreval 的 `Alpha0.400000.txt` | 14 s |
| `loudness.py` | `loudness` | 不需要；有裝 pyloudnorm 時也和它比 | 15 s |
| `stoi.py` | `stoi`、`estoi` 和保留雜訊的 pystoi 比 | pystoi | 16 s |
| `pesq_conformance.py --annex-a ZIP [--corrigendum-2 ZIP]` | `pesq` | pesq；ZIP 是 ITU 發佈的 P.862 Amendment 2 軟體檔和 Corrigendum 2 檔，照原樣使用 | 5 s |
| `dnsmos.py --reference-python PY [--models DIR]` | `dnsmos`、`dnsmos_p808` | onnxruntime；PY 是裝了 `dnsmos_local.py` 所釘套件的直譯器；DIR 是 DNS-Challenge checkout 裡的 `DNSMOS` 資料夾；有裝的話，torchmetrics 和 0.9 以後的 librosa | 2 分鐘；沒有 DIR 時 5 s |
| `intelligibility.py [--loizou-examples DIR]` | `ncm`、`csii` | pysepm_evo；DIR 放 NCM.m 的範例配對 | 約 4 分鐘 |
| `sii_tables.py --cran TARBALL --sii-c ZIP` | `ncm`、`csii` 裡 ANSI S3.5-1997 的數值 | xlrd；TARBALL 是 CRAN 套件 SII 1.3.0，ZIP 是 sii.to 的 C 程式開發套件，照原樣使用 | 1 s |
| `siib.py [--all]` | `siib`、`siib_gauss` 和第二種方式、和 pySIIB 比對，以及更陡的重新取樣濾波器讓它們變動多少；不含 pySIIB 的圖，那需要它的範例錄音 | 不需要；有裝 pySIIB 就會用，`pip install git+https://github.com/kamo-naoyuki/pySIIB.git`，會編譯 C 程式碼 | 2 分鐘；`--all` 時 11 分鐘 |
| `wer.py` | `wer`、`cer` | 不需要；裝了 nltk 會用 | 32 s，其中 23 s 花在一對 100,000 詞的配對上 |
| `verification.py` | `eer`、`min_dcf`、`det_curve` | scikit-learn | 9 s |
| `calibration.py` | `cllr`、`min_cllr`、`act_dcf`、`c_primary` | scikit-learn；40 位數的 C_llr 要 mpmath | 1 s |
| `diarization.py` | `der`、`jer`、`detection_error_rate` | pyannote.metrics；scipy | 4 s |
| `f0eval.py` | F0 指標 | mir_eval | 2 s |
| `separation.py` | `pit_si_sdr`、`si_sdr_improvement`、`bss_eval` | torchmetrics、mir_eval | 70 s；較新的 numpy 上 3 分鐘 |
| `stats.py [--repetitions N]` | `bootstrap_ci`、`paired_ci`、`rate_ci`、`paired_rate_ci`、`permutation_test`、`holm` | scipy | 85 s；`--repetitions 500` 時 30 s |
| `band_limit.py` | `audio_report` 的頻寬上限 | 不需要 | 2 分鐘 |
| `report_checks.py` | `tonal_lines`，以及 `audio_report` 的削波計數和樣本格點 | 不需要 | 2 分鐘 |
| `recording_checks.py [--speech DIR]` | `find_gaps`、`seam_ratio`、`find_repeats` | 不需要；DIR 是放錄音的資料夾，這裡的數字用的是 VoiceBank-DEMAND 的測試集 | 2 分鐘 |
| `enhancement_gains.py` | 降噪那一頁[幫不上忙的情況](guide/enhancement.md#where-it-does-not-help)的表和底下的數字 | 不需要 | 5 s |
| `against_librosa.py [--all] [--long]` | 重新取樣、短時傅立葉轉換與反轉換、梅爾頻帶與 MFCC、靜音切割、`f0`、`time_stretch` | librosa | librosa 0.11 約 1 分鐘、1.0 約 1.5 分鐘；加 `--all --long` 是 6 和 4.5 分鐘 |

這一頁的數字來自七個環境：

- Python 3.9.13、numpy 2.0.2、scipy 1.13.1、librosa 0.11.0、soxr 1.1.0 和 scikit-learn 1.6.1：
  `lsd.py`、`wada.py`、`wer.py`、`verification.py`、`stats.py`、`siib.py`、`band_limit.py` 和
  `report_checks.py`，以及 `quality.py` 和 `srmr.py` 中不需要參考套件的那些列。
- Python 3.10.22、numpy 2.2.6、scipy 1.15.2、librosa 0.11.0、pysepm_evo 0.1.1
  （搭配 numba 0.67.0）、pesq 0.0.4、SRMRpy 1.0（搭配 Gammatone 1.0.3）、
  commit 226c2f3 的 pySIIB 和 scikit-learn 1.7.2：除了 `wer.py`、`f0eval.py`、`separation.py`、
  `diarization.py`、`dnsmos.py` 和 `stats.py` 以外的每個腳本；`melcepstrum.py` 另用從原始碼
  編譯的 pysptk 1.0.1 和 fastdtw 0.3.4。
- Python 3.13.9、numpy 2.3.5、scipy 1.16.3、librosa 1.0.0、mir_eval 0.8.2、
  scikit-learn 1.7.2、mpmath 1.3.0、onnxruntime 1.32.0，以及 torch 2.14.1 上的
  torchmetrics 1.9.0：`lsd.py`、`f0eval.py`、`separation.py`、`calibration.py`、
  `dnsmos.py`，以及 `quality.py` 中 60 位數的那幾列。
- Python 3.13.9、numpy 2.5.4、scipy 1.18.1 和 pyannote.metrics 4.2.0：`diarization.py`，
  以及再跑一次的 `stats.py` 和 `siib.py` 的預設執行。
- Python 3.9.13，加上 DNS-Challenge 的 `requirements.txt` 釘的 numpy 1.22.4、librosa 0.8.1
  和 onnxruntime 1.13.1，以及 scipy 1.9.3：`dnsmos.py` 的參考那一半。
- Python 3.9.13、numpy 1.24.4、scipy 1.10.1、pyloudnorm 0.2.0 和 pystoi 0.4.1：
  `loudness.py`，它在 Python 3.13.9、numpy 2.5.4、scipy 1.18.1 上印出的結果相同；以及
  `stoi.py`，它在 Python 3.13.9、numpy 2.5.5 上只有停頓有底噪時 pystoi 自己各次呼叫的差不同，
  那裡是 1.1e-16。
- Python 3.13.9、numpy 2.5.5 和 scipy 1.18.1：`recording_checks.py`，它在 Python 3.9.13、
  numpy 1.24.4、scipy 1.10.1 上數出來的都相同。

`against_librosa.py` 用的是 Python 3.9.13 上的 librosa 0.11.0 和 Python 3.13.9 上的
librosa 1.0.1；scipy 低於 1.12 的那一段，用的是 numpy 1.24.4、scipy 1.10.1 上的 librosa 0.11.0。時間是在一台桌上型電腦的 CPU 上量的。

## 輸入規則和不載入選用套件的匯入 {#the-input-rule-and-the-import-without-optional-packages}

`tests/test_metric_policy.py` 把[輸入規則](guide/metrics.md#input-a-metric-cannot-score)
寫成兩份案例清單。每個格式不對的案例，例如指標沒有定義的取樣率、兩個聲道、NaN 樣本，
或不是布林值的標籤，都必須引發 `ValueError`，訊息以 `<function>(): ` 開頭。每個格式
正確、卻沒有東西可評的案例，例如空的一對、比一個音框還短的片段、靜音的參考訊號，或
只有一種試驗的清單，都必須得到 nan 和剛好一則 `UserWarning`，格式為
`<function>(): ...; scored nan`，而且警告所屬的檔案就是測試檔本身：警告指向呼叫者的
那一行。另一個測試呼叫 `score`，檢查它的警告指向呼叫 `score` 的那一行。`pesq` 用一個替代 `pesq` 套件的模組來檢查規則，因為 CI 不編譯
這個套件。`tests/test_evaluator.py` 在 40 個隨機配對上，照公式重算 `snr`、`si_sdr`、
`segmental_snr` 和 `sdi`，要求數字到最後一個位元都相同，所以這條規則在有東西可評的
配對上不改變任何結果。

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
