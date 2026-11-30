"""Typed drawdown-segment diagnostics over already saved observations.

This provider is additive and replaceable. It does not modify, wrap or reinterpret
the threshold rules in ``MaverickDiagnostics``; both providers can coexist behind
``DiagnosticService``. Every monetary attribution is a bounded accounting view of
saved bars and trades, never a cause, a proof of improvement, or an authorization
to run a new experiment.
"""

from __future__ import annotations

from tradingdev.domain.diagnostics import (
    DiagnosticContext,
    DiagnosticFinding,
    DiagnosticResult,
    MetricEvidence,
)
from tradingdev.domain.performance.drawdown_segments import (
    MAX_RELATED_TRADES,
    MAX_REPORTED_SEGMENTS,
    MIN_SEGMENT_OBSERVATIONS,
    SELECTION_RULE,
    drawdown_segments,
)

MAX_SEGMENTS = MAX_REPORTED_SEGMENTS
SOURCE = "internal:domain/performance/drawdown_segments.py"
VERSION = "drawdown-contribution-1"


class DrawdownContributionDiagnostics:
    """Explain where saved drawdowns occurred and what can be attributed."""

    def diagnose(self, context: DiagnosticContext) -> DiagnosticResult:
        observations = context.observations
        mode = context.performance.mode
        if observations is None:
            return self._unavailable(context, "observations_unavailable", mode)
        usable = [
            value
            for value in observations.equity_curve
            if isinstance(value, int | float)
            and not isinstance(value, bool)
            and value == value
            and abs(value) != float("inf")
        ]
        if len(usable) < MIN_SEGMENT_OBSERVATIONS:
            return self._unavailable(context, "insufficient_equity_observations", mode)

        segments = drawdown_segments(observations, mode=mode)
        findings: list[DiagnosticFinding] = []
        for segment in segments:
            status = "未恢復" if segment.status == "unrecovered" else "已恢復"
            suggestion = (
                "Read the referenced saved trades/equity first; any comparison "
                "variant needs separate explicit confirmation before execution."
            )
            fraction_text = (
                f"，比例 {segment.fraction:.6g}"
                if segment.fraction is not None
                else "；比例不適用"
            )
            findings.append(
                DiagnosticFinding(
                    code=f"drawdown_segment_{segment.selection_rank}",
                    observation=(
                        f"主要回撤區段 {segment.segment_id}：{status}，"
                        f"peak bar {segment.peak.bar_index} → "
                        f"trough bar {segment.trough.bar_index}，"
                        f"金額 {segment.amount:g}{fraction_text}"
                        "；可核對貢獻與殘差見結構化證據。"
                    ),
                    evidence=[
                        MetricEvidence(
                            metric="drawdown",
                            value=segment.fraction
                            if segment.fraction is not None
                            else segment.amount,
                            unit="fraction" if segment.fraction is not None else "pnl",
                            segment=segment,
                        )
                    ],
                    suggested_check=suggestion,
                )
            )
        if not segments:
            fraction_unstable = mode == "volume" or max(usable) <= 0
            zero_unit = "pnl" if fraction_unstable else "fraction"
            fraction_note = "；比例不適用" if fraction_unstable else ""
            findings.append(
                DiagnosticFinding(
                    code="no_drawdown",
                    observation=(
                        "保存的權益序列沒有低於前高的區段；"
                        f"有限零值（{zero_unit}口徑）不是資料不可用{fraction_note}。"
                    ),
                    evidence=[
                        MetricEvidence(metric="drawdown", value=0.0, unit=zero_unit)
                    ],
                    suggested_check=(
                        "Zero measured drawdown in this saved window only; "
                        "do not infer robustness outside it."
                    ),
                )
            )
        return DiagnosticResult(
            provider="drawdown_contribution",
            version=VERSION,
            source=SOURCE,
            status="evaluated",
            findings=findings,
            evaluated_rules=["drawdown_segments"],
            unavailable_rules={},
            limitations=[
                "Peak-to-trough accounting over saved bars only; no OHLCV, "
                "market regime or causal attribution.",
                SELECTION_RULE,
                f"At most {MAX_SEGMENTS} segments and "
                f"{MAX_RELATED_TRADES} related trade references per segment.",
                "Attribution sums net P&L of fully contained closed trades; "
                "fees are already embedded and are not subtracted again. "
                "Open and boundary-spanning trades stay related-only.",
                "Residual is explicit and unallocated; contribution is not "
                "proof that a proposed change would improve results.",
                "Suggestions are untested and do not authorize a backtest or "
                "execution; use the existing confirmation flow.",
            ],
            run_id=context.run_id,
            scope=context.scope,
            algorithm_version=VERSION,
            data_identity=context.data_identity,
        )

    @staticmethod
    def _unavailable(
        context: DiagnosticContext, reason: str, mode: str
    ) -> DiagnosticResult:
        return DiagnosticResult(
            provider="drawdown_contribution",
            version=VERSION,
            source=SOURCE,
            status="unavailable",
            findings=[],
            evaluated_rules=[],
            unavailable_rules={"drawdown_segments": reason},
            limitations=[
                "No segment is reported when saved equity observations are absent "
                "or too short; nothing is reconstructed or simulated.",
                "Volume mode uses cumulative P&L basis and cannot report an "
                "account-equity drawdown fraction.",
                f"Mode: {mode}.",
            ],
            run_id=context.run_id,
            scope=context.scope,
            algorithm_version=VERSION,
            data_identity=context.data_identity,
        )
