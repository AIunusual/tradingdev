# 排名結果接到統計分析：整合開發者導覽

讀者是要把已保存候選接到排名與統計分析的整合開發者。本文只描述最新主線可查的接線與其適用限制；正式欄位與錯誤碼由實作與契約維護，檔案格式留在[績效產物契約](performance_artifacts.md)，方法選擇與證據分界見[Sharpe 推論方法](statistics_bootstrap_methods.md)，單一保存 run/scope 的產品語意見[統計分析契約](statistics_analysis.md)。

## 已實作於最新主線

- 共用排序核心是 [`domain/ranking.py`](../src/tradingdev/domain/ranking.py) 的 `rank_candidates`：統計整合端只消費排名結果，不重建排序規則。`signal:` 與 `run:` 是候選 id 的來源前綴，不是兩種不同的排序規則；完整規則見[保存結果排名](run_artifacts.md#ranking-saved-run-scopes)。
- [`RankingService.rank_candidates`](../src/tradingdev/app/ranking_service.py) 依指標前綴選來源：`signal.<metric>` 用篩選條件讀取已記錄的訊號評估；`run.<metric>` 讀取已保存回測 scope。兩種來源不能同表，彼此的參數會被明確拒絕而不是被忽略。
- 回測排名可直接指定 run/scope；Python 服務以 `representatives` 傳入代表 ref（每筆為 `{representative_id, version}`），MCP 的 `rank_candidates` 工具也接受代表物件的串列，呼叫契約見[mcp/tools/ml.py](../src/tradingdev/mcp/tools/ml.py)。代表解析與重複選擇由[保存結果排名](run_artifacts.md#ranking-saved-run-scopes)維護；代表納入評比不代表已證明樣本外表現。
- [`RunService.compare_runs`](../src/tradingdev/app/run_service.py) 以 `(run_id, scope)` 為比較鍵，可比較同一 run 的不同 scope；它讀取保存值，不重跑，並回報每個指標的相容性與環境差異。
- 固定候選的 ML 報告由 [`load_ml_report`](../src/tradingdev/app/report_ml.py) 呼叫 `RankingService.rank_signal_entries`，取得所選候選的完整排名，再交給 [`ml_report_block`](../src/tradingdev/domain/ml/report.py) 組裝；報告與排名共用同一次讀取，不另行推算。
- 逐點評估序列有獨立的保存與分頁／匯出入口（`get_evaluation_series_page`、`export_evaluation_series`）；scalar 排名列只攜帶序列的參考，不是序列本身。需要讀取或解讀列語意時，契約見[已保存逐點評估序列](ml_research.md#saved-pointwise-evaluation-series)。
- [`StatisticsService`](../src/tradingdev/app/statistics_service.py) 提供單一已保存 run/scope 的摘要與推論；MCP `analyze_run_statistics` 與 [`statistics` CLI](../src/tradingdev/adapters/cli/statistics.py) 都呼叫它，不讀取 caches，也不重建歷史結果。
- 參數平臺分析已接入：[`PlateauService`](../src/tradingdev/app/plateau_service.py) 從完整保存集合建立固定分析與 artifact；MCP `analyze_parameter_plateau` 建立分析，`get_parameter_plateau` 分頁續讀，來源、網格與交付見[參數平臺契約](parameter_plateau.md)。它不重新搜尋或回測。

## 候選身分與數值來源

| 項目 | 已保存的事實 | 不能替代的事 |
| --- | --- | --- |
| 訊號候選 | `signal:<entry_id>`、評估 dataset 身分與保存的 scalar 值；指標定義取自目前 signal catalog，不是歷史快照。 | 逐點訊號／IC 序列、holdout 資格。 |
| 回測候選 | `run:<run_id>#<scope>`、策略版本、參數、交易條件與保存的績效值。 | 另一 scope 的觀測、未保存的原始序列。 |
| fingerprint 與 `training_dataset_id` | 來源或訓練資料的紀錄身分；不足時明確為未知。 | 證明評估資料未被使用、證明跨 horizon 使用同一來源行情。 |
| 逐點序列 | 由原評估保存的序列 artifact；`signal_evaluation` 帶 dataset、`training_status` 與 `holdout_relationship`，`fold_validation` 的列才帶 fold 與 train/eval 範圍。 | 由 scalar 值或名稱重算、補齊缺失歷史。 |

`market_comparison` 只能回報已驗證、不符或未知及原因；不同的 dataset id 可能重疊，相同的名稱也不證明資料來源一致。缺證據時要說不能分析，不能靠推定的來源補齊。

## 比較兩個已保存候選的資料流與適用條件

下表列出呼叫端必須核對的保存證據、對齊入口實際檢查的項目，以及不足時的回報；它是適用範圍，不是操作順序：

| 證據／條件 | 呼叫端核對的事實／入口實際檢查 |
| --- | --- |
| 來源 | 候選 id 的前綴、指標前綴、數值是保存的 scalar 還是逐點序列；序列必須來自原評估。 |
| 時間交集 | `align_returns` 只取共同 index 標籤並回報 `overlap` 與 `sufficient`；交集不足時由 `difference_interval_outcome` 回報不可用，不補零、不對齊到近似時間。 |
| 頻率 | K 棒頻率、日觀察是否完整、年化期數與無風險設定由呼叫端在推論入口提供；`align_returns` 不檢查這些設定，不同定義不可放在同一欄。 |
| 成本 | 由呼叫端核對：`simulated_returns` 明確排除成本，回測指標含當時的手續費與滑價；研究用價格基準不收成本，產品基準收進場與期末出場成本。`align_returns` 不檢查成本。 |
| 缺失證據 | 缺值保留 `null` 與原因；沒有序列時不重新 predict、不從 fingerprint 推定 holdout。 |
| 統計問題 | 排名只回答給定定義下的先後，不是顯著性檢定；何時能用配對 bootstrap 見[方法導覽](statistics_bootstrap_methods.md#方法選擇)。 |

下列例子只用公開 Python 入口與合成資料，示範共用排序核心如何保存缺值原因：

```python
from tradingdev.domain.ranking import Candidate, MetricDefinition, rank_candidates

metric = "run.sharpe_ratio"
definition = MetricDefinition(metric, "maximize", "ratio")
conditions = "1d|365|fees-and-slippage-included"
candidates = [
    Candidate("run:demo#train", {metric: 1.20}, conditions, None),
    Candidate("run:demo#test", {metric: None}, conditions, None),
]
result = rank_candidates(candidates, definition)
assert result.ranked_total == 1
assert result.skipped[0].reason
```

缺少逐點序列時，先讓對齊入口報告交集是否足夠，再決定能否分析：

```python
import pandas as pd
from tradingdev.domain.statistics.comparison import align_returns

idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
aligned = align_returns(
    {
        "a": pd.Series([0.01, -0.02, 0.03], index=idx),
        "b": pd.Series([0.00, -0.01, 0.02], index=idx[:2]),
    }
)
assert aligned.overlap == 2
assert not aligned.sufficient
```

`aligned.sufficient` 為假時，後續推論回報 `insufficient_observations` 或 `None`，並保留原因；不要把兩筆 scalar 指標湊成一條序列，也不要以最後一次重新訓練的模型預測替代原評估的 fold 預測。

## 適用範圍

下列 domain 能力尚未接入主線 MCP／CLI，本文不提供呼叫範例；狀態以[套件導覽](../src/tradingdev/domain/statistics/__init__.py)為準：

- `comparison` 的對齊與區間函式：需要兩側逐點序列與共同時間戳，沒有保存序列的配對比較入口。
- `benchmark.compare_to_benchmark`：研究用價格基準，不是產品已保存的買入持有結果。

不要把舊文件的工具名稱當成現行入口。

## 失敗路徑與讀者歸屬

- `signal.` 指標搭配 run/scope 參數，或 `run.` 指標搭配訊號篩選，服務會拒絕；不要靠忽略參數讓它「看起來可以」。
- 代表解析、重複選擇、scope 資格、skip reason 與最佳化試驗證據的正式定義見[保存結果排名](run_artifacts.md#ranking-saved-run-scopes)；整合端只要求原樣保留回傳理由，不補零、不以 fold 摘要冒充整段回測。
- volume 模式的 not-applicable 由產品分析層回報，不屬於排名核心的 skip reason。
- 時區混用、重複時間戳或非有限報酬會在對齊時拋出 `ValueError`；交集不足則回報不可用。
- 需要欄位定義時查實作與其契約；需要使用者操作限制時查 README；需要方法與覆蓋率邊界時查方法導覽。本文不承擔這些文件的責任。
