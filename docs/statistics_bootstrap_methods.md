# Sharpe 推論方法：選擇依據與證據分界

這份導覽給要決定「用區間、PSR、DSR，還是只做描述統計」的讀者。它只回答方法為何這樣選、證據到哪裡為止；欄位、錯誤碼與產品回覆由[單一 run/scope 統計分析契約](statistics_analysis.md)維護，函式簽名與輸入限制由[sharpe.py](../src/tradingdev/domain/statistics/sharpe.py)與[comparison.py](../src/tradingdev/domain/statistics/comparison.py)與[performance.py](../src/tradingdev/domain/statistics/performance.py)維護。本文不重抄數值結果表，也不把校準數字當成產品保證。

## 方法選擇

| 研究問題 | 入口 | 已處理的事 | 仍不能推論的事 |
| --- | --- | --- | --- |
| 年化 Sharpe 的不確定性有多大？ | `sharpe_interval_outcome` | 用 stationary bootstrap 保留區塊內的先後順序，區塊長度同時看報酬與平方報酬的相依；上下界是重抽樣分配的 percentile，以線性插值取得。 | 不保證名目覆蓋率；體制切換或極強持續性下，重抽樣可能低估變異。平方根年化不消除序列相依或複利影響。 |
| 真實 Sharpe 高於某門檻的機率？ | `probabilistic_sharpe_ratio` | 以 iid 漸近變異數納入偏度與厚尾，門檻可由呼叫端指定，預設為每期 0。 | 變異數沒有序列相關項；相關報酬會讓機率失真。此函式不估計有效樣本數。 |
| 最好的一組是否只是多次挑選的結果？ | `deflated_sharpe_ratio` | 以搜尋的試驗數與試驗 Sharpe 離散度提高門檻，再算 PSR。 | 假設試驗彼此獨立；真實網格高度相關，修正方向未知。它不是選樣偏差已被消除的證明。 |
| 多條序列各自的區間是什麼？ | `interval_table` / `interval_table_outcome` | 對齊共同 index 後，對每條序列分別報告 percentile 區間，並共用同一組抽樣索引與區塊長度；`outcome` 保留 unavailable 原因。 | 只描述個別序列的不確定性，不檢驗兩序列差額。 |
| 兩條序列的差額是否可分辨？ | `difference_interval` / `difference_interval_outcome` | 先對齊共同 index 標籤（保存時間序列時即 UTC 時間戳），再由差值統計量的 jackknife influence values 估計區塊長度；leave-one-out 未定義時退回原始差值序列，並用同一組抽樣索引重抽兩側。 | p 值由同一組 percentile 分位數反推，不是獨立的顯著性檢定；不處理多重比較。 |
| 只是描述這段期間嗎？ | `summarize_performance` | 期間損益描述 std 用 `ddof=0`，Sharpe 的樣本 std 用 `ddof=1`。 | 兩者用途不同，不可互換；描述標準差不是區間推論。 |

是否能把配對 bootstrap 套到兩個已保存候選，是方法問題而不是排名問題：呼叫端必須
自行確認兩側逐點序列、共同 index 標籤（保存時間序列時即 UTC 時間戳），以及一致的
頻率與成本口徑。目前的 domain 函式只檢查傳入序列與共同標籤，沒有工具會自動拒絕
不符合這些條件的已保存候選。排名只回答給定定義下的先後，不是顯著性檢定。操作入口
與失敗路徑見[整合開發者導覽](statistics_leaderboard_integration.md)。

Domain 層的設定邊界要分開看：`sharpe_ratio`、`sharpe_interval_outcome` 與
`deflated_sharpe_ratio` 要求正且有限的 `periods_per_year`，但它們不接收頻率或
無風險利率；`probabilistic_sharpe_ratio` 的 `benchmark_sr` 是每期值且預設為 0。
需要非零無風險基準時，呼叫端必須先傳入超額報酬。`difference_interval` 系列由對齊
後的序列與 statistic 決定，不接收年化或利率設定。產品層 `StatisticsService` 只做
日頻推論，從 run 的凍結設定產生日超額報酬；本文不宣稱有每月產品推論。本文不提供
「365」或固定零利率的隱藏預設，也不沿用已移除的 `sharpe_confidence_interval`。

## 文獻結果

- **Stationary bootstrap**（Politis 與 Romano, 1994）：以幾何分布決定區塊長度，區塊內保留相鄰觀測的順序，適合帶有局部相依但近似平穩的序列。它不是任意非平穩過程的萬用解法。
- **自動區塊選長**（Politis 與 White, 2004；Patton、Politis 與 White, 2009 修正）：由 `arch.bootstrap.optimal_block_length` 計算 stationary 區塊長度。文獻提供估計程序，不代表每個有限樣本都能準確估出依賴結構。
- **PSR**（Bailey 與 Lopez de Prado, 2012）與 **DSR**（Bailey 與 Lopez de Prado, 2014）：前者把偏度與峰度帶入 Sharpe 的標準誤；後者把「從 N 次試驗挑最好」的門檻一併帶入。文獻公式成立的前提是明確的，不能只引用結論而省略前提。

## 專案設計

以下是本專案在文獻之上的選擇，不是文獻本身給出的唯一做法：

- `sharpe_interval_outcome` 在未提供 `block_size` 時，取報酬與平方報酬兩條自動估計中較大者，無條件進位且至少為 1。Sharpe 同時依賴平均值與變異數，只看報酬可能切斷波動度持續區段。
- `difference_interval_outcome` 不以兩條原始序列各自的區塊長度為準，而是以差額的 jackknife influence values 估計；若某個 leave-one-out 統計量未定義，即退回原始差額序列估計。當兩策略共享大幅市場雜訊時，差額本身的相依才決定區塊長度。非平滑統計量（中位數、分位數、最大回撤）或昂貴統計量應明確傳入 `block_size`。
- 樣本下限是 20 期（任何頻率）；指定 `block_size` 也不放寬下限。區塊過短會漏掉相依，過長會使重抽樣起點不足。下限只保證能抽樣，不保證推論可靠。
- 兩側的 p 值與 percentile 區間由同一組分位數推導，避免「區間說有差異、p 值說沒有」的兩種判定來源；這仍是有限重抽樣下的估計，不是覆蓋率或多重比較的承諾。
- 年化、門檻與成本口徑由呼叫端攜帶。策略報酬是否已含成本、是否為樣本外，不會由函式名稱或 scalar 指標推定。

## 實測範圍

離線入口 `tooling.sharpe_calibration`（原始碼見 [`tooling/sharpe_calibration.py`](../tooling/sharpe_calibration.py)）是固定、預先登錄的矩陣：程序族、參數、seeds、重抽樣數、區塊長度與樣本長度都寫在模組內，不因結果調整。它對 iid、AR(1)、波動度持續、厚尾與體制切換等命名過程報告區間與 PSR；DSR 另以固定 Gaussian trials 比較獨立與 0.7 相關試驗，拒絕率標為 `descriptive_only`，不是上述過程矩陣的覆蓋率結果。執行方式與 `--profile full`／`--profile smoke` 的期限見[開發指南的常用命令表](development.md#環境與常用命令)；輸出只寫到 checkout 外的絕對路徑。

**校準結果以 `tooling.sharpe_calibration` 產生的 JSON 為來源**；本文不另存一份數值表，避免兩份資料過期不一致。要引用數字時，請重新執行並引用該次 JSON。報告欄位與判讀規則則由[校準測試](../tests/domain/statistics/test_statistics_sharpe_calibration.py)驗證；測試檔本身不存放結果。

## 未驗證假設

- 自動區塊選長在體制切換、高階矩相依或樣本僅略高於下限時是否足夠，未被普遍證明；校準只覆蓋它的固定 process families。
- PSR 與 DSR 的 iid 漸近變異數沒有序列相關項；DSR 同時假設試驗獨立。相關網格 trials 的修正偏小或偏大，目前沒有方向性結論。
- 不同頻率、不同年化基礎或不同成本口徑的 Sharpe 不可直接互相比較；本文件不提供換算規則。
- 沒有任何 bootstrap 變體在本文中被描述為「完全處理依賴」或具備跨程序族的覆蓋率承諾。產品是否接入這些推論，另見整合導覽。
