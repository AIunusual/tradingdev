"""依研究問題查找的統計套件導覽。

本套件只做純計算：輸入由呼叫端提供，不讀取 run、artifact、workspace cache
或 pickle，也不查引擎自己回報的 metrics。匯入本套件不代表 MCP 工具、CLI
或已保存結果服務已接入；產品邊界以連結的契約為準。

先問問題，再找函式：

* 「UTC 日／月邊界上發生了什麼？」→ ``periods`` 的 ``equity_series``、
  ``period_closing_equity``、``period_pnl``、``period_returns``。首期基準是
  首筆觀測權益，不是原始本金；缺期不補零。
* 「如何從原始權益／交易獨立驗算摘要？」→ ``performance`` 的
  ``summarize_performance`` 與 ``daily_excess_returns``。它不讀取引擎回報的
  metrics；本金、頻率、年化與無風險利率由呼叫端明示，期間描述 std 與
  Sharpe 的樣本 std 用途不同。
* 「目前勝率要多少才損益兩平，成本與周轉多大？」→ ``breakeven`` 的
  ``summarize_breakeven``。
* 「年化 Sharpe 有多不確定？」→ ``sharpe`` 的 ``sharpe_ratio``、
  ``sharpe_interval_outcome``、``probabilistic_sharpe_ratio``、
  ``deflated_sharpe_ratio``。方法選擇與證據分界見
  ``docs/statistics_bootstrap_methods.md``；區間不是名目覆蓋率保證。
* 「最佳參數是否落在平臺上？」→ ``plateau`` 的 ``trials_from_metrics``、
  ``plateau_summary``、``plateau_grid``。domain 仍只做純計算；保存到 MCP 的
  ``analyze_parameter_plateau``／``get_parameter_plateau`` 與來源契約見
  ``docs/parameter_plateau.md``。
* 「兩條報酬序列在共同時間上是否有差異？」→ ``comparison`` 的
  ``align_returns`` 與 ``difference_interval``／``difference_interval_outcome``。
  scalar 訊號指標不能代替逐點序列。
* 「個別序列的不確定性？」→ ``comparison.interval_table`` 只報告各序列的
  個別區間，不檢驗配對差額。
* 「策略相對價格基準如何共動？」→ ``benchmark`` 的 ``buy_and_hold_returns``、
  ``compare_to_benchmark``。研究用基準不收成本；產品 ``domain/benchmark.py``
  收進場及期末出場成本，兩者不是同一種測量。

詳細契約留在各模組 docstring；已保存 run/scope 的產品語意見
``docs/statistics_analysis.md``，排名結果與統計分析的邊界見
``docs/statistics_leaderboard_integration.md``。正式欄位定義由實作維護。
"""
