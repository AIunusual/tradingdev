# 成果需求

本冊對應 UC-01 至 UC-05 的保存與交付；整體範圍見 [SRS](../requirements.md)。

## FR-RES-001 歷史探索與執行設定

- **需求**：以穩定身分查詢保存的策略、工作、run 與 artifact，提供摘要、篩選、分頁及明細入口；查詢依當次保存的設定與來源。
- **驗收**：目前 YAML 或預設值變更不改寫歷史解讀；缺少或損壞證據回報原因，不猜測或重跑策略補造。查詢歷史交易或權益明細時，須先驗證整份觀察檔，再選取範圍。任一範圍含相對日期時，即使查詢其他範圍也須拒絕。若已登錄的觀察檔通過完整性核對、但觀察內容未通過產物驗證且原文可讀，失敗回覆須提供查看該版本原文的方式。分頁說明續讀方式及總量，不承諾跨寫入的一致快照；ML 身分與 run 不混用。
- **契約**：[探索分頁](../run_artifacts.md#discovery-pages)、[歷史觀察值](../run_artifacts.md#historical-observation-queries)、[觀察檔的固定日期與驗證範圍](../performance_artifacts.md#performance-scopes-and-provenance)、[保存設定與來源](../run_artifacts.md#research-settings-and-provenance)、[提交研究說明](../run_artifacts.md#research-evidence-records)、[執行身分與固定設定](../run_artifacts.md#execution-manifest)。
- **驗證**：[MCP 歷史契約](../../tests/mcp/test_history_contracts.py)、[真實 MCP 分頁](../../tests/integration/test_list_pagination.py) 核對呼叫端與保存資料；[保存分折查詢](../../tests/app/test_saved_walk_forward.py) 驗證未選取範圍含相對日期時查詢會失敗，並核對原文查看條件與版本。

## FR-RES-002 績效與基準解讀

- **需求**：回測 run 的績效提供保存的定義、單位、適用性及不可用原因；依模式區分報酬、金額損益、交易統計與分折結果。可提供基準的結果依資產類別的正式政策計算及保存基準。
- **驗收**：缺值不當作零，未平倉不冒充已平倉；粗於日頻資料不假造年化與日／月統計。回測與 walk-forward 的個別執行 scope 可保存基準，`test_summary` 因無單一路徑而沒有基準，最佳化目前不保存基準。不支援或資料覆蓋不足的基準明示原因，不借用其他市場基準；基準取得失敗不使已完成的回測失敗。回測 run 保存的歷史指標定義不被目前 catalog 替換。
- **契約**：[績效解讀與基準](../performance_artifacts.md)。
- **驗證**：[歷史績效查詢](../../tests/app/test_run_metrics.py)、[績效數值](../../tests/domain/backtest/test_performance_metrics.py)、[基準 service](../../tests/app/test_benchmark_service.py) 核對定義、缺值與對齊。

## FR-RES-003 紀錄查詢與可離線報告

- **需求**：以已保存證據產生可離線閱讀的 HTML，提供設定、績效、交易及適用的委託／帳戶明細；計算結果、模型解讀與診斷限制分開標示。
- **驗收**：生成報告不重跑或下載行情；明細保存原值，回測表格可切換完整精度檢視，匯出保留完整紀錄，不受畫面篩選限制。固定比較保留失敗候選；無相應證據的章節明示缺少。報告生成前須驗證引用的 ML series artifact；若引用 artifact 缺失、損毀或與引用 scope 不符，報告生成失敗且不出版，即使 leaderboard 證據仍可用。ML 附加章節不宣稱其模型曾用於旁邊的回測；隱藏章節不移除內嵌資料。同一 run 已出版多份報告時，依回測與 manifest 的保存章節等條件找回既有 HTML；多份相符須列出差異並等候使用者選擇，不重新產生報告。即使使用者只提到單一 run，也不能從請求推斷已保存報告的範圍；查找時一律同時查未帶 run_id 的成果清單，並以 `metadata.run_ids` 比對，不能漏掉以 `run_id=None` 登錄的多 run 報告。使用者明確限定範圍時，保存的完整 scope 須與請求集合完全相等，不得以包含比對接受多了其他 run 的報告；一般報告的完整 scope 是 manifest 的 `run_ids`，只有 A 的報告在完整 `run_ids` 相符時仍可接受；固定比較報告的 `run_ids` 只含成功候選，完整 scope 是 `fixed_comparison.candidates` 內所有候選的 `run_id`（含失敗、取消與未執行候選），須核對完整候選範圍。範圍未知時才用包含比對，並把完整 scope 列入比對條件。交付以登錄身分與 SHA-256 核對實際檔案；來源稍後不可讀但 HTML 完整時仍可交付，HTML 更動則明確失敗。
- **契約**：[報告組裝與呈現](../reports.md#composable-offline-reports)、[找回已出版版本](../reports.md#finding-a-previously-published-report-version)。
- **驗證**：[報告 service](../../tests/app/test_report_service.py)、[精度與匯出](../../tests/adapters/test_report_precision.py)、[ML 報告 HTML](../../tests/adapters/test_ml_report_html.py) 核對內容；[版本查找與交付](../../tests/mcp/test_report_version_lookup.py) 核對既有成果查找、身分雜湊與不重新出版；[ML 報告 service](../../tests/app/test_ml_report_service.py) 是報告保護與引用 series scope 不符時拒絕出版的檢查入口，列為入口不代表測試已通過；瀏覽器互動另需人工操作，離線測試不代表所有瀏覽器相容。

## FR-RES-004 研究解讀與最終交付

- **需求**：要求完成研究並解讀績效時，助手須提供結果、證據限制及報告連結，除非使用者明確拒絕報告或只要摘要；建議不自動授權下一次實驗。
- **驗收**：最終回覆識別所選結果及明細查看方式，確認交付檔案存在可讀。只回報工作啟動或中途貼連結不算完成；報告暫時中斷時可沿用已通過驗證的結果重試；來源驗證失敗時須回報原因。HTTP 可提供綁定已保存確認單、報告、研究封存或參數平臺 JSON 的短效連結；檔案變動或連結失效須明示，重新取得不重跑研究。無 HTTP 交付時由客戶端適當交付，遠端主機路徑不冒充下載網址；平臺固定集合語意見 [FR-RES-010](#fr-res-010-保存集合的參數平臺分析)，下載限制由下列產物交付契約維護。
- **契約**：[研究解讀與診斷](../reports.md#research-interpretation-and-diagnostic-providers)、[報告交付](../reports.md#composable-offline-reports)、[產物下載與交付限制](../run_artifacts.md#reading-artifact-delivery)。
- **驗證**：[交付證據檢查](../../tests/e2e/test_report_delivery.py) 為離線驗證器測試；[真實模型成果交付](../../tests/e2e/test_llm_research_delivery.py) 及 [HTTP 模型交付](../../tests/e2e/test_llm_http_delivery.py) 驗證受測流程，須另啟模型測試。

## FR-RES-005 研究筆記與封存

- **需求**：可保存研究摘要、更新目前筆記，並將指定版本與報告匯出為可獨立閱讀的封存；筆記不替代原始研究證據或執行授權。
- **驗收**：更新需核對預期版本，衝突不覆寫；匯出核對附件身分、內容與容量，缺少或變更時拒絕。後續筆記更新不改變舊封存；HTTP 下載期限及 stdio 本機路徑差異明示。封存不等同整個工作區、全部行情或重現環境。
- **契約**：[研究筆記與封存](../reports.md#research-notebooks-and-archives)、[封存下載與交付限制](../run_artifacts.md#reading-artifact-delivery)。
- **驗證**：[筆記 service](../../tests/app/test_research_notes.py)、[MCP 筆記](../../tests/mcp/test_mcp_research_notes.py) 檢查版本、附件完整性、匯出及交付入口。

## FR-RES-006 可見對話保存與閱讀

- **需求**：客戶端整合可保存實際觀察的使用者輸入、模型可見回覆與工具紀錄，依原順序匯出可閱讀文字；與研究摘要及執行授權分開。
- **驗收**：紀錄綁定對話與回合身分；並行更新須核對版本，已完成歷史不可改寫。部分輸出與缺漏明示，不用模型摘要補造逐字紀錄；匯出固定所選版本，後續對話不改變舊檔案。私有推理與其他客戶端未觀察的訊息不屬於保存範圍。
- **契約**：[對話紀錄](../reports.md#recorded-conversations)。
- **驗證**：[對話保存與匯出](../../tests/app/test_conversations.py) 檢查文字順序、部分狀態、衝突、容量與固定成果；[Codex 接入](../../tests/adapters/test_codex_recording.py) 以替代協定端檢查事件、續接與實際子程序清理。人工驗收另用真實 Codex CLI／TradingDev MCP 執行多輪對話、關閉後續接，核對原文、工具內容及匯出 HTML 的閱讀與展開操作。

## FR-RES-007 最佳化排名的搜尋證據

- **需求**：最佳化排名候選可追溯到同一執行 manifest、選中訓練 scope 與測試 scope 所屬的原始訓練搜尋。
- **驗收**：排名分頁維持原搜尋的計畫、實際嘗試、完成及 objective 可用數。透過固定引用續讀實際 trial 參數、訓練指標、設定及缺值原因，引用不符時拒絕。未發布完整結果的工作沒有排名候選，無法驗證的歷史搜尋回傳不可用原因。原始嘗試數不代表有效獨立樣本數，訓練搜尋與測試績效分開解讀。
- **契約**：[保存結果排名](../run_artifacts.md#ranking-saved-run-scopes)、[搜尋證據](../performance_artifacts.md#optimization-selection-evidence)。
- **驗證**：[排序與證據續讀](../../tests/app/test_selection_evidence.py) 核對搜尋規模、分頁及歷史證據，[最佳化 MCP 流程](../../tests/integration/test_mcp_optimization.py) 核對 worker 發布及部分結果的排名行為。

## FR-RES-008 保存與比較策略代表

- **需求**：研究者可透過 MCP 為每個研究群組中的策略選定一筆保存結果作為代表，記下選擇理由，並指定代表版本進行排名。
- **驗收**：重啟後仍可讀取目前與歷史選擇。修訂須核對預期版本，衝突時保留原選擇。新增較新或較高分的實驗不會改選。排名只比較指定版本，保留實際 run、scope、有效參數與比較條件，拒絕重複選擇及不合資格的 scope。來源遺失或損壞時，保留可讀的歷史選擇並說明略過排名的原因。選為代表不構成樣本外或策略有效性的證據。
- **契約**：[保存與排名策略代表](../run_artifacts.md#ranking-saved-run-scopes)。
- **驗證**：[代表保存](../../tests/app/test_representatives.py)核對版本與衝突，[代表排名](../../tests/app/test_representative_ranking.py)核對選取、來源不可用及比較行為。[MCP 重啟情境](../../tests/integration/test_representative_workflow.py)與[真實模型選取情境](../../tests/e2e/test_llm_representatives.py)檢查保存後的查詢、明確修訂及排名。

## FR-RES-009 單一 run/scope 統計分析

- **需求**：使用者可從已保存且完整性已核驗的單一 run/scope 取得描述摘要、可用的推論及其限制；MCP 與 CLI 都可取得這份分析，並可交付衍生且不可變的可讀分析檔。
- **驗收**：分析預設或指定 scope 的原始觀察值與凍結設定，保留原始報告與指標，無須重跑或下載行情。缺期保留為缺期，volume 不計算報酬型 Sharpe，DSR 須有選定訓練範圍的完整試驗母體。若 run 與所選範圍通過核驗，但重建母體時無法讀取其他訓練 trial，僅 DSR 不可用，並指出該 trial 與原因。查詢本身若失敗，須識別所請求的 run 與範圍並提供復原步驟。成功分析識別已核驗的來源，可計算的數值須有限，個別指標不可用時保留缺值、原因與下一步。同一來源與設定在相同演算法及執行環境（含套件版本）可重現。衍生檔記錄版本、設定、結果、限制與來源。
- **契約**：[統計分析契約](../statistics_analysis.md)。
- **驗證**：[統計分析 service](../../tests/app/test_statistics_analysis.py)、[MCP 歷史契約](../../tests/mcp/test_history_contracts.py)、[CLI 入口](../../tests/adapters/test_statistics_cli.py) 核對共用入口、不可用語意與衍生檔。

## FR-RES-010 保存集合的參數平臺分析

- **需求**：對明確選定的保存最佳化或訊號候選集合，依指標方向、數值搜尋軸與鄰域設定提供平臺摘要及有容量限制的網格明細／artifact，不啟動新實驗或改寫排名。
- **驗收**：保留中間缺值及整層 undefined 格點，區分無有效指標、選定集合沒有紀錄與不完整搜尋；來源條件不相容或歷史證據不足時說明原因。同一或不同 horizon 的訊號候選均須有同版原始行情與一致評估列的保存證據；重複座標不靜默聚合。最小化保留原始值與單位，算法 score 分開呈現；摘要、分頁與 artifact 綁定同一固定集合，平臺穩定不冒充樣本外或獲利證明。
- **契約**：[保存的參數平臺分析](../parameter_plateau.md)。
- **驗證**：[保存集合與缺值回歸](../../tests/app/test_parameter_plateau.py)、[MCP 合約](../../tests/mcp/test_plateau_tools.py)、[自然需求驗收](../../tests/e2e/test_llm_plateau.py)；自然需求須另啟模型測試，入口不代表已通過。

## FR-RES-011 保存序列的配對比較

- **需求**：研究者可用工作區 Python 比較兩個已發布的 signal 回測範圍，取得共同有效觀察的平均報酬差（A 減 B）與區間，並保留原始結果。
- **驗收**：兩側可選同一或不同 run／scope。核驗兩側來源及配對契約所列的設定相容性後，按 UTC 精確配對，揭露對齊後的配對與排除數。預設區間供描述比較；條件推論另須滿足格點與逐側暖機規則。合格且樣本足量的四小時配對可描述，推論回報 `cadence_gap_unsupported`。只有兩側都是已核驗的核准研究測試範圍才可標記樣本外。選擇器格式或統計選項錯誤應在讀取前拒絕；找不到範圍、資料不足或設定不相容時，提供原因及下一步。
- **契約**：[來源資格、模式與回覆解讀](../paired_comparison.md)。
- **驗證**：[保存回測與失敗回覆](../../tests/app/test_paired_runs.py)、[核准研究的測試與訓練範圍，以及從未宣告核准研究證據的 run](../../tests/app/test_saved_walk_forward.py)、[UTC 格點與排除](../../tests/domain/statistics/test_statistics_alignment.py)、[範圍末日界線](../../tests/domain/test_research_walk_forward.py)。另以同一對合格的四小時範圍呼叫兩種模式，核對上述驗收條件。

## NFR-DATA-001 保存完整性與可追溯性

- **需求**：歷史結果固定各自保存的設定與來源身分；回測 run 另保存當時指標定義。讀取及發佈須核對相關證據，區分完整結果、部分狀態與不可用資料，並區分指標定義的取得時點。
- **驗收**：ML 排行榜紀錄不保存指標定義快照；從相同評估紀錄新產生報告時，採用報告產生時的 signal catalog，不宣稱還原評估當時的定義。既有報告保留其已保存的定義，不隨 catalog 更新改變。缺少或變更來源時不靜默取用其他版本；失敗不把缺值當零或補造交易。Hash 只在預期值可信時檢查一致性，不宣稱抵抗同時控制檔案與資料庫的寫入者；檔案與資料庫不宣稱跨資源交易。
- **契約**：[執行產物](../run_artifacts.md#artifact-references)、[績效保存](../performance_artifacts.md#performance-scopes-and-provenance)、[ML 評估與定義來源](../ml_research.md#recorded-signal-evaluations)、[報告快照](../reports.md#composable-offline-reports)。
- **驗證**：[manifest 儲存](../../tests/app/test_execution_manifest_storage.py)、[績效產物儲存](../../tests/app/test_performance_artifact_storage.py) 核對綁定、損壞及發佈失敗；[ML 報告投影](../../tests/domain/ml/test_ml_report.py)、[ML 報告 service](../../tests/app/test_ml_report_service.py) 核對定義投影與已保存報告的獨立性。

## NFR-UX-001 報告可閱讀與操作

- **需求**：MCP 確認文件與研究成果提供可閱讀的白話說明；報告可離線開啟，研究者能從總覽到明細、檢視完整精度並匯出資料。
- **驗收**：在交付環境開啟實際報告 HTML，操作明細、篩選、排序及匯出，核對所選結果與原數值。MCP 確認文件須可離線閱讀，不能把未執行檢查呈現為已通過；確認文件的驗收不包含互動表格。未實測的瀏覽器與遠端客戶端交付能力須明示。
- **契約**：[報告呈現](../reports.md#composable-offline-reports)、[確認文件](../execution_plans.md#execution-plans-and-confirmation-documents)。
- **驗證**：人工驗收：在目標瀏覽器離線閱讀保存的 MCP 確認 HTML，核對檢查狀態；另以單次及比較報告操作明細、篩選、排序及匯出，核對下載內容。記錄當次瀏覽器與結果，本需求引用不表示已完成操作驗收。
