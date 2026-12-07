"""Readable client interpretation alongside independently computed diagnostics."""

from typing import Any

from tradingdev.adapters.presentation.html import details_html, escape, pairs_html


def render_interpretation(payload: dict[str, Any]) -> str:
    analysis = payload.get("analysis")
    body = "<section id='research-analysis'><h2>策略觀察與後續研究</h2>"
    if analysis is None:
        body += "<p>尚未提供 LLM 研究解讀；以下診斷提示不能取代策略分析。</p>"
    else:
        body += (
            "<p class='muted'>以下由 LLM 整理；"
            "觀察依據、原因假說與未執行的實驗分開呈現。</p>"
        )
        for key, title in (
            ("summary", "研究結論"),
            ("observations", "觀察與依據"),
            ("hypotheses_and_limits", "可能原因與限制"),
            ("next_steps", "下一步研究建議"),
        ):
            body += (
                f"<h3>{title}</h3><p style='white-space:pre-wrap'>"
                f"{escape(analysis[key])}</p>"
            )
        body += (
            "<p>解讀對象："
            + escape(
                "、".join(
                    f"{r['run_id']} / {r['scope']}" for r in analysis["references"]
                )
                or "無回測範圍引用：ML 研究或沒有成功回測"
            )
            + "</p>"
        )
    body += "<section id='saved-drawdown-evidence'><h2>保存資料的回撤區段證據</h2>"
    for run in payload["runs"]:
        for scope in run["scopes"]:
            for result in scope["diagnostics"]:
                for finding in result.get("findings", []):
                    for item in finding.get("evidence", []):
                        segment = item.get("segment")
                        if segment is None:
                            continue
                        attribution = segment["attribution"]
                        body += (
                            f"<h3>{escape(run['identity']['run_id'])} / "
                            f"{escape(scope['scope_id'])} / "
                            f"{escape(segment['segment_id'])}</h3>"
                        )
                        body += pairs_html(
                            {
                                "狀態": segment["status"],
                                "peak bar": segment["peak"]["bar_index"],
                                "trough bar": segment["trough"]["bar_index"],
                                "recovery bar": segment["recovery"]["bar_index"]
                                if segment.get("recovery")
                                else "unavailable",
                                "回撤金額": segment["amount"],
                                "回撤比例": segment["fraction"]
                                if segment.get("fraction") is not None
                                else segment.get("fraction_unavailable_reason"),
                                "會計口徑": segment["period"]["basis"],
                                "可核對貢獻": attribution.get("attributed_pnl"),
                                "殘差": attribution.get("residual_pnl"),
                                "殘差原因": attribution.get("residual_reason"),
                                "缺失證據": attribution.get("missing_evidence_reason")
                                or "none",
                                "成本口徑": attribution["cost_basis"],
                                "缺口": segment.get("gap_reason") or "none",
                            }
                        )
                        body += (
                            "<p class='muted'>這是已保存資料的會計／路徑描述，"
                            "不是虧損原因或改善有效的證明；建議未經確認不授權新實驗。</p>"
                        )
    body += "</section>"
    body += "<details><summary>診斷來源、指標依據與適用限制</summary>"
    for run in payload["runs"]:
        for scope in run["scopes"]:
            body += details_html(
                f"{run['identity']['run_id']} / {scope['scope_id']}",
                scope["diagnostics"],
            )
    return body + "</details></section>"
