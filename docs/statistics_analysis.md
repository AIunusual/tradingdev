# 單一 run/scope 統計分析契約

本契約描述已保存結果的**獨立統計分析**。它讀取一次完整性已核驗的
`PerformanceBundle` / `ObservationsBundle` snapshot，不使用分頁展示回傳重建統計輸入，
不重新執行策略、不下載行情、不改寫原始績效指標或舊報告，也不把新推論登錄為引擎指標、
排名或最佳化目標。

共用入口是 [`StatisticsService`](../src/tradingdev/app/statistics_service.py)。
MCP 的 `analyze_run_statistics` 與 CLI `tradingdev-statistics` 都只轉送
`run_id`、`scope` 與 `save_artifact`，不會各自計算。回傳契約見
[`app/contracts/statistics.py`](../src/tradingdev/app/contracts/statistics.py)。

MCP 用戶端可從工具清單中讀取 `analyze_run_statistics.outputSchema`，取得回覆結構、
結果欄位說明與推論限制。

## 輸入與來源綁定

- 來源必須由 [`TradeHistoryService`](../src/tradingdev/app/trade_history_service.py)
  的 `load_run` / `select_scope` 取得；aggregated `test_summary` 沒有原始 observations，
  回報 `fold_summary_unsupported` 並列出可選 scope。省略 `scope` 時，
  服務使用該 run 儲存的 `performance.default_scope`，與 CLI／MCP 的可選參數一致。
- `source_hash` 是同一 validated snapshot 的 run 身分、bundle 定義、**所有 scalar scope
  與其 observations**（包含 DSR 使用的全部 `trial/<index>/train`）、所選 scope 參數與
  執行設定的正規化 JSON SHA-256。所有摘要、推論、artifact 與 DSR 試驗母體都綁定此值；
  讀取途中混版、損毀或雜湊不符時回報錯誤，不猜測重建。
- 本金取自 `scope.observations.init_cash`，mode 取自 `scope.performance.mode`；
  `frequency`、`periods_per_year`、`risk_free_rate` 與 `return_std_ddof` 取自該 scope
  的 `metadata.settings`，不使用目前政策預設。缺少 frequency 或 risk-free rate 時，
  需要這些值的摘要與推論回報 unavailable；缺少 annualization 時，描述摘要仍可計算，
  但 Sharpe 類結果回報 `missing_annualization`。`return_std_ddof` 可為 `null`：
  歷史設定缺值時不補現行預設，描述摘要仍回傳，但 `sharpe_ratio`、
  `return_information_ratio` 與其相依推論都回報 `unsupported_return_std_ddof`，
  不以 ddof=1 的既有算法冒充歷史口徑。
- signal 模式要求 observations 有正且有限的 `init_cash`；volume 模式的累積 P&L
  沒有本金基準，所有報酬型結果回報 `not_applicable`。trial scope 必須以相同 mode、
  本金、frequency、annualization 與 risk-free rate 才可進入 DSR 母體。

## 計算語意

- 整段淨損益從原始本金起算（volume 為 0）；「首筆觀察後變化」是另一個欄位，
  兩者不可互換。初始成本或第一筆觀察前的虧損不得被丟棄。
- `closed_trades` 僅統計已平倉交易；`marked_trades` 包含留在期末的未平倉部位，
  並使用已保存的市值。分析不補造出場成交、手續費或滑價。
- 摘要的日／月損益平均與標準差需要日頻或更細的 K 棒。保存的頻率粗於日頻或無法辨識時，
  這些指標會附原因回傳 `null`。可計算時，依 `domain/statistics/periods.py` 的 observed-period 規則在 UTC 分桶，
  缺日期不填零，period P&L 使用 `ddof=0`，Sharpe 使用 `ddof=1` 與執行時固定的
  annualization / risk-free rate。通用 `period_returns` 以首筆權益為基準，
  不能當作引擎的完整日報酬；服務改用
  [`daily_excess_returns`](../src/tradingdev/domain/statistics/performance.py)，
  首日 opening equity 是原始本金。
- 損益兩平分析可獨立於報酬推論使用。成本取自已保存的成交費，未平倉交易只計進場金額。
  周轉率與成本拖累使用原始本金及觀察起訖的實際經過時間（每年 365.25 天），volume 模式
  缺少本金時不提供這兩項比率。交易損益、名目金額與成本的計算見
  [`summarize_breakeven`](../src/tradingdev/domain/statistics/breakeven.py)。

## 推論與不可用語意

每個推論各自回報方法、有效觀察數、頻率、執行設定、來源與演算法版本。bootstrap
另記錄抽樣設定。確切參數以回覆的 `config` 與 `result` 為準；公式、樣本下限與
不可用條件見 [Sharpe 推論函式](../src/tradingdev/domain/statistics/sharpe.py)。

| 推論 | 解讀限制 |
| --- | --- |
| Sharpe 區間 | 使用 stationary bootstrap。區間描述重抽樣結果，不能保證名目覆蓋率。平方根年化無法消除序列相依或複利影響。 |
| PSR | 以每期 Sharpe 為零作為門檻。機率估計採獨立同分布假設，序列相關會影響判讀。 |
| DSR | 僅適用於選定的訓練範圍。須由同一快照的原始嘗試數及同口徑 trial Sharpe 重建搜尋母體。測試範圍不沿用訓練門檻，相關試驗可能讓選擇修正過高或過低。 |

每日推論要求能形成日觀察值的固定 K 棒頻率，且相鄰時間戳必須相差一根 K 棒。
交易日曆上的休市也會形成缺口；不填補缺期，也不把缺口前後壓縮為相鄰樣本。
這項核對適用於選定範圍及 DSR 使用的每個 trial。頻率判定見
[`daily_observation_unavailable_reason` 與 `bar_duration_ns`](../src/tradingdev/domain/performance/sampling.py)。

整項分析不可用時，`unavailable` 含 `reason`、`next_step` 和 `source`。分析可用時，
個別無法計算的指標保留 `null`，從該結果或交易群組的 `unavailable[指標名]` 取得原因碼，
再查同一回覆的 `metric_guidance[原因碼]`，取得下一步與已核驗的 run/scope 來源。
例如沒有交易時，損益兩平勝率的原因為 `no_trades`；交易成本仍可為零。
若成交金額或其衍生比率溢位，損益兩平分析回報 `non_finite_result`，其他可用分析仍可查詢及保存。
結果不得為 NaN、inf 或以零假裝成功；ContractModel 在 MCP 邊界再次拒絕非有限值。
回傳不包含原始 equity、trades 或分頁 observable。

## 衍生 artifact

`save_artifact=true` 時，同一分析額外出版一份 UTF-8 Markdown：內容包含演算法版本、
固定設定、限制、完整結果、unavailable 原因與 `source_hash`。檔名與 artifact ID 以
內容 SHA-256 的前 16 位定址；相同分析重複呼叫重用同一檔，內容不同則產生新 ID，
已註冊身分不符時失敗。檔案置於該 run 的 `statistics_analysis/` 下，只新增 artifact
metadata，不修改 `performance.json`、`observations.json` 或既有報告。
服務不自動刪除舊分析；保留期限由使用者依工作區政策處理。

回傳的 `path` 可能只是 MCP server 本機路徑，不能當作下載網址。MCP 用戶端應使用
回傳的 `artifact_id` 呼叫 `get_artifact(include_content=true,
expected_sha256=<回傳 sha256>)` 讀取 UTF-8 內容；依
[artifact 文字分頁契約](run_artifacts.md#reading-artifact-text) 跟隨
`content_page.next_offset`，並讓 `content_sha256` 與每次讀取的 expected hash 對齊。
目前 HTTP artifact download 不服務 `statistics_analysis` 類型。

## 驗證入口

需求與驗收測試入口見 [FR-RES-009](requirements/results.md#fr-res-009-單一-runscope-統計分析)。
自然語言情境以保存結果核對模型交付的統計值、不可用原因與全部工具嘗試，執行方式見
[開發指南](development.md#選擇性-llm-測試)。
