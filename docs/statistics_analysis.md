# 單一 run/scope 統計分析契約

[`StatisticsService.analyze`](../src/tradingdev/app/statistics_service.py) 用已核驗的原始觀察值分析單一保存結果。
MCP `analyze_run_statistics` 與 CLI `tradingdev-statistics` 共用這項服務。分析無須重跑策略或下載行情；
原始報告、引擎指標、排名及最佳化目標均保持原樣。
MCP 用戶端可從工具清單的 `analyze_run_statistics.outputSchema` 查詢結果欄位與限制；
開發者可查[回覆契約](../src/tradingdev/app/contracts/statistics.py)。

## 輸入與來源綁定

- [`TradeHistoryService.load_run` 與 `select_scope`](../src/tradingdev/app/trade_history_service.py)
  先依[績效產物契約](performance_artifacts.md#performance-scopes-and-provenance)驗證整份觀察檔，再選取分析範圍。
  任一範圍含相對日期時，統計分析無法載入該 run。省略 `scope` 時使用 run 的預設範圍，空字串按具名範圍查詢。
  彙總的 `test_summary` 缺少原始觀察值，會回報 `fold_summary_unsupported` 並列出可重試的範圍。
- 若所選範圍內混用帶時區與無時區的固定時間，研究期間仍可按 UTC 核驗。
  Sharpe 推論先檢查計算設定與 K 棒間隔。若在這些步驟已判定不可用，會回報該步的原因，
  例如缺少年化係數的 `missing_annualization` 或 K 棒有缺口的 `observation_gap_unsupported`。
  描述摘要或 Sharpe 推論只有在該項計算進入 [`equity_series` 的時間解析器 `to_utc_index`](../src/tradingdev/domain/statistics/periods.py)，
  且解析器拒絕混用格式時，才會因時間格式回報 `invalid_equity`。
- `source_hash` 綁定 run、績效定義與選擇紀錄、所有保存的績效範圍（含彙總）與觀察值（含非選中的 trial），
  以及所選範圍的參數與執行設定。摘要、推論與分析檔共用此指紋。讀取時會核對檔案雜湊與
  run、manifest、scope 的關聯；從備份還原時，請先完成檔案與資料庫的還原再查詢。
- 分析沿用該次觀察值的本金、績效模式與凍結設定。缺少頻率或無風險利率時，相依結果不可用；
  若其他日報酬條件齊全，只缺年化設定，描述摘要仍可用，Sharpe 類結果回報 `missing_annualization`。
- signal 模式需要正且有限的本金。具備本金與年化設定時，`return_std_ddof` 須為整數 1，
  否則 `sharpe_ratio`、`return_information_ratio` 與相依推論回報 `unsupported_return_std_ddof`。
  volume 的累積損益沒有本金基準，報酬型統計回報 `not_applicable`。

## 計算語意

- 整段淨損益從原始本金起算（volume 為 0）；「首筆觀察後變化」是另一個欄位，
  兩者不可互換。初始成本或第一筆觀察前的虧損不得被丟棄。
- `closed_trades` 僅統計已平倉交易；`marked_trades` 包含留在期末的未平倉部位，
  並使用已保存的市值。分析不補造出場成交、手續費或滑價。
- 日／月損益以 UTC 分桶。第一個有觀測值的期間，以收盤權益減原始本金（volume 模式減 0）；
  後續期間減上一個有觀測值的收盤權益，缺期不填零。損益標準差使用 `ddof=0`。
  K 棒頻率粗於日頻或無法辨識時，日／月損益平均與標準差會附原因回傳 `null`。
- 通用的 `period_pnl` 與 `period_returns` 都從首筆觀測權益起算。保存結果的 Sharpe 從原始本金起算，
  採用日超額報酬、`ddof=1` 與執行時固定的年化及無風險利率。推論的序列入口是
  [`daily_excess_returns`](../src/tradingdev/domain/statistics/performance.py)。
- 損益兩平分析可獨立於報酬推論使用。成本取自已保存的成交費，未平倉交易只計進場金額。
  周轉率與成本拖累使用原始本金及觀察起訖的實際經過時間（每年 365.25 天），volume 模式
  缺少本金時不提供這兩項比率。交易損益、名目金額與成本的計算見
  [`summarize_breakeven`](../src/tradingdev/domain/statistics/breakeven.py)。

## 推論與不可用語意

每個推論各自回報方法、有效觀察數、頻率、執行設定、來源與演算法版本。bootstrap
另記錄抽樣設定。確切參數以回覆的 `config` 與 `result` 為準。區間、PSR 和 DSR 的公式、
樣本下限與不可用條件分別見 [sharpe.py](../src/tradingdev/domain/statistics/sharpe.py) 中的
`sharpe_interval_outcome`、`probabilistic_sharpe_ratio` 與
`deflated_sharpe_ratio_with_effective_trials`；有效獨立試驗數的估計與邊界見
[trials.py](../src/tradingdev/domain/statistics/trials.py)。

| 推論 | 解讀限制 |
| --- | --- |
| Sharpe 區間 | 使用 stationary bootstrap。區間描述重抽樣結果，不能保證名目覆蓋率。平方根年化無法消除序列相依或複利影響。 |
| PSR | 以每期 Sharpe 為零作為門檻。機率估計採獨立同分布假設，序列相關會影響判讀。 |
| DSR | 僅適用於選定訓練範圍的單一完整固定網格與 Sharpe 最大化目標。以 trial 報酬估計有效獨立試驗數，原始、可用與有效計數分開回報；缺 Sharpe、常數、未對齊、缺期與不完整母體保留原因並拒絕。test 範圍、其他 train 範圍、非 Sharpe 目標與無法核驗的 manifest 亦拒絕。平均相關只描述線性相依，區塊相關可能偏保守；iid 報酬假設不變。詳見[有效獨立試驗數與 DSR 母體](#有效獨立試驗數與-dsr-母體)。 |

每日推論要求能形成日觀察值的固定 K 棒頻率，且相鄰時間戳必須相差一根 K 棒。
交易日曆上的休市也會形成缺口；不填補缺期，也不把缺口前後壓縮為相鄰樣本。
這項核對適用於選定範圍及 DSR 使用的每個 trial。頻率判定見
[`daily_observation_unavailable_reason` 與 `bar_duration_ns`](../src/tradingdev/domain/performance/sampling.py)。

## 有效獨立試驗數與 DSR 母體

DSR 的 `N` 是獨立試驗數，不是嘗試次數。服務對已核驗的單一完整固定網格，使用每個
trial 的對齊日超額報酬序列估計平均相關，再依 Bailey 與 López de Prado (2014)
附錄 A.3 的式 (8)、(9) 取得 implied independent trials：

- 平均相關 `rho` 是相關矩陣非對角線元素的等權平均：
  `rho = (sum_ij rho_ij - M) / (M(M-1))`。
- 有效獨立試驗數 `N = rho + (1 - rho) M`。`rho = 1`（完全相同）給 `N = 1`，
  `rho = 0` 給 `N = M`。這是兩個端點之間的插值，不是報酬共同因子數。
  `rho < 0` 時公式會超過 `M`；實作把結果限制在 `[1, M]`，因此
  `effective_trials` 永遠落在 `[1, M]`，不會超過原始嘗試數。

母體固定自執行 manifest 的網格與已核驗的選定訓練範圍：參數軸、選擇目標、方向、
選定範圍與計畫／嘗試／完成數進入 `population.grid_digest`；`source_hash` 與
manifest hash 另存於同一母體紀錄。排名頁、`top_k` 與事後挑選不參與。回覆同時保留：

- `raw_attempted`：實際嘗試的網格位置數。
- `available_trials`：有有限**保存** Sharpe 的 trial 數。保存值為 `null` 的 trial
  即使權益可重算出 Sharpe，也不計入，並以 `saved_sharpe_missing` 排除。
- `comparable_trials`：報酬序列可對齊並進入相關估計的 trial 數。
- `effective_trials`：上式得到的實數 `N`，用於 DSR 門檻。
- `excluded_trials`：每個不可比較 trial 的原因與計數；不默默刪除、補零，也不把
  未知當成 0 或 1。

非 Sharpe 目標、minimize 或超過 1000 trials 時，服務在評估任何 trial 前就拒絕；
此時 `available_trials` 與 `comparable_trials` 為 `null`，`excluded_trials` 為
`{"not_evaluated": M}`。這兩個 `null` 表示「未評估」，不是測量到的 0：同一個保存
run 仍可能有有限 Sharpe 與對齊報酬。

相關估計要求所有 trial 與選定範圍使用同一凍結基礎：模式、本金、成本（由執行
manifest 的 execution context 固定）、頻率、年化、無風險利率、`return_std_ddof`
與觀察格點。保存 Sharpe 為 `null`、重算 Sharpe 不可用、常數序列、缺日期、未對齊、
無觀察值與不可比較的 trial 保留原因並使 DSR 不可用；母體不完整時不估計。第一版
邊界：至少 20 個共同日觀察、最多 1000 個 trial，且 trial 數不得多於共同觀察數；
超過時回報 `search_population_too_large` 或 `search_exceeds_observations`。單一
trial 可用，`average_correlation` 為 `null`、`effective_trials` 為 1，DSR 等於 PSR。

選擇本身以保存的目標值核驗；重算的 trial Sharpe 只用於分散與門檻。兩者不一致
代表保存證據本身不一致，服務不會自動修復或改選。若選定範圍本身的報酬序列不可用
（例如缺期或 volume 模式），回覆以該範圍的原因拒絕，尚未組裝母體計數。

拒絕語意：

- 只有選定訓練範圍可計算 DSR；`test` 與其他 `train` 範圍回報
  `not_selected_training_scope`。
- 選擇目標不是 `sharpe_ratio` 時回報 `objective_not_sharpe`；目標是 Sharpe 但方向
  不是最大化時回報 `selection_not_max_sharpe`，不把其他選擇程序當成 Sharpe 最大化。
- 沒有可核驗的執行 manifest 或完整網格時回報 `search_population_unverifiable`
  或 `search_evidence_incomplete`。
- 未記錄的跨 run 手動搜尋、部分搜尋與研究者全部嘗試不在母體涵蓋範圍；
  `coverage` 固定為 `single_complete_grid_only`。反覆查看保留區間並據以選策略
  是另一個尚未記錄的選擇程序。

固定矩陣（種子 20261205、`M = 40`、`T = 500` 日、300 次重抽樣）量測的校準如下。
DSR 是機率，不是均勻分布的 p 值；表中的判準是零真實 Sharpe 下 DSR 的中位數與
0.95 門檻的超越率：

| 設計 | 平均有效 N | DSR 中位數 | 未修正 PSR 中位數 | P(DSR ≥ 0.95) |
| --- | --- | --- | --- | --- |
| 獨立 trial | 39.97 | 0.479 | 0.984 | 0.003 |
| 完全重複 trial | 1.00 | 0.495 | 0.495 | 0.043 |
| 4 群 × 10、群內相關 0.9 | 31.87（解析 31.90） | 0.417 | 0.929 | 0.000 |

獨立設計的 DSR 中位數接近 0.5，未修正 PSR 接近 1，顯示修正移除最大值的膨脹；
完全重複設計退化為 PSR，0.95 超越率接近名目 5%。群組設計的平均相關插值把 4 個
群組視為約 32 個獨立 trial，因此偏保守而非偏寬鬆；這是已量測的限制，不是通過
保證。上述數字只涵蓋這些固定設計；不同樣本量、候選數與相關結構須另行量測。

查詢失敗時，回覆保留請求的 `run_id`、`scope`，並以 `unavailable.next_step` 指出復原方式。找不到 run 時，先核對工作區。MCP 使用者可呼叫 `list_runs` 查找已保存的 run ID；CLI 使用者可向工作區管理者取得 ID，再以 `--run-id` 重試。選到彙總或未知 scope 時，可從 `available_scopes` 改選有觀察值的範圍。若所選 scope 的參數無法與已核驗的執行 manifest 合併，整項查詢回報 `parameters_unavailable`，即使同一 run 另有範圍，清單也可能為空。未宣告 manifest 的舊 run 使用保存的 scope 參數。若已宣告的研究證據未通過核驗，整項查詢回報 `research_evidence_invalid`。出版中斷或證據損壞時，請工作區管理者核對原始紀錄，或改選已核驗的 run。

觀察檔失驗時，請保留 JSON 回覆的 `error`。若其中附有 artifact ID 與 SHA-256，MCP 使用者可依[績效產物契約](performance_artifacts.md#performance-scopes-and-provenance)讀取該版本。只使用 CLI 且有工作區讀取權限時，可在該次查詢的工作區找到 `runs/<run_id>/observations.json`，核對檔案內容的 SHA-256 與錯誤中的值相符後，再檢視同一份內容。無法讀取或雜湊不符時，請工作區管理者協助核對。

個別指標為 `null` 時，從所在結果或交易群組的
`unavailable[指標名]` 取得原因碼，再查同一回覆的 `metric_guidance[原因碼]`。
例如零交易時，損益兩平勝率是 `null`（`no_trades`），交易成本仍可為零。
成交金額或其衍生比率溢位時，只有損益兩平區塊回報 `non_finite_result`。DSR 的年化門檻溢位時，
僅 `hurdle_annualised` 為 `null`，以每期門檻算出的機率仍可用。

## 衍生 artifact

`save_artifact=true` 會另存 UTF-8 Markdown，記錄演算法版本、固定設定、結果、限制、不可用原因與來源指紋。
內容相同時重用原檔，內容改變會產生新 ID；已登錄的路徑或完整 SHA-256 不符時，保存失敗。
分析檔獨立保留，保留期限由工作區使用者決定。檔案位置見[已完成 run 的檔案清單](run_artifacts.md#completed-run-files)。

首次保存若已寫檔但登錄失敗，回覆 `statistics_artifact_failed`。檔案留在原處，完成登錄後才能由
artifact 工具查到。排除錯誤後以相同 run、scope 與設定再次保存，服務會核對完整 SHA-256 後重用檔案。

MCP 回傳的 `path` 是 server 本機路徑。讀取內容時，以回傳的 `artifact_id` 和 SHA-256 呼叫
`get_artifact(include_content=true, expected_sha256=...)`，依[文字分頁契約](run_artifacts.md#reading-artifact-text)
取回後續頁面。HTTP 下載目前未提供統計分析檔。

## 驗證入口

需求與驗收測試入口見 [FR-RES-009](requirements/results.md#fr-res-009-單一-runscope-統計分析)。
自然語言情境以保存結果核對模型交付的統計值、不可用原因與全部工具嘗試，執行方式見
[開發指南](development.md#選擇性-llm-測試)。
