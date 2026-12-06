"""Deterministic peak-to-trough segments with verifiable PnL contribution.

The calculation reads only already saved ``ScopeObservations``. It never downloads
market data, reruns a strategy, or allocates an unobserved equity change to a
trade. A contribution is the sum of net P&L of closed trades whose entry and exit
bars both lie inside the peak-to-trough interval; trade ``net_pnl`` already
includes recorded fees and is never charged again. Everything else stays in an
explicit residual with a reason. Results are accounting/path descriptions, not
causal attribution or evidence that an improvement would work.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from tradingdev.domain.diagnostics import (
    AttributionEvidence,
    DrawdownSegmentEvidence,
    ObservationPeriod,
    ObservationReference,
    TradeReference,
)

if TYPE_CHECKING:
    from tradingdev.domain.performance.artifacts import ScopeObservations

MIN_SEGMENT_OBSERVATIONS = 2
MAX_REPORTED_SEGMENTS = 3
MAX_RELATED_TRADES = 8
COST_BASIS = (
    "net_pnl_includes_recorded_fees; "
    "closed_trade_net_pnl_already_includes_recorded_fees; "
    "no_fee_subtraction_or_replay"
)
SELECTION_RULE = (
    "running_peak_to_next_recovery_or_end; "
    "rank_by_drawdown_amount_desc_then_earliest_peak; "
    "limit=3"
)


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _reference(
    observations: ScopeObservations,
    index: int,
    role: Literal["peak", "trough", "recovery", "interval_start", "interval_end"],
    value: float,
) -> ObservationReference:
    stamp = observations.timestamps
    return ObservationReference(
        bar_index=index,
        timestamp=stamp[index] if stamp is not None else None,
        equity=value,
        role=role,
    )


def _usable_points(observations: ScopeObservations) -> list[tuple[int, float]]:
    points: list[tuple[int, float]] = []
    for index, raw in enumerate(observations.equity_curve):
        value = _finite(raw)
        if value is not None:
            points.append((index, value))
    return points


def _episodes(
    points: list[tuple[int, float]],
) -> list[tuple[int, int, int | None, float, float]]:
    """Return (peak_bar, trough_bar, recovery_bar, peak, trough) tuples."""
    if len(points) < MIN_SEGMENT_OBSERVATIONS:
        return []
    episodes: list[tuple[int, int, int | None, float, float]] = []
    peak_bar, peak_value = points[0]
    cursor = 1
    while cursor < len(points):
        bar, value = points[cursor]
        if value >= peak_value:
            peak_bar, peak_value = bar, value
            cursor += 1
            continue
        trough_bar, trough_value = bar, value
        probe = cursor + 1
        while probe < len(points) and points[probe][1] < peak_value:
            probe_bar, probe_value = points[probe]
            if probe_value < trough_value:
                trough_bar, trough_value = probe_bar, probe_value
            probe += 1
        recovered = probe < len(points)
        recovery_bar = points[probe][0] if recovered else None
        episodes.append((peak_bar, trough_bar, recovery_bar, peak_value, trough_value))
        if not recovered:
            break
        peak_bar, peak_value = points[probe]
        cursor = probe + 1
    return episodes


def _attribution(
    observations: ScopeObservations,
    *,
    mode: str,
    peak_bar: int,
    trough_bar: int,
    equity_change: float,
) -> AttributionEvidence:
    attributed = 0.0
    related: list[TradeReference] = []
    missing_net_pnl = 0
    for trade_id, record in enumerate(observations.trades):
        if not isinstance(record, dict):
            missing_net_pnl += 1
            continue
        entry = record.get("entry_idx")
        exit_index = record.get("exit_idx")
        if (
            isinstance(entry, bool)
            or not isinstance(entry, int)
            or isinstance(exit_index, bool)
            or not isinstance(exit_index, int)
        ):
            missing_net_pnl += 1
            continue
        status_raw = record.get("status")
        status: Literal["closed", "open", "unknown"] = (
            "closed"
            if status_raw == "closed"
            else "open"
            if status_raw == "open"
            else "unknown"
        )
        net = _finite(record.get("net_pnl"))
        endpoints_inside = (
            peak_bar <= entry <= trough_bar and peak_bar <= exit_index <= trough_bar
        )
        fully_inside = endpoints_inside and status == "closed"
        if fully_inside and net is None:
            missing_net_pnl += 1
        if fully_inside and net is not None:
            attributed += net
        overlaps = entry <= trough_bar and exit_index >= peak_bar
        if overlaps:
            if not endpoints_inside:
                reason = "crosses_segment_boundary"
            elif status == "open":
                reason = "open_position_marked_not_realized"
            elif status == "unknown":
                reason = "unknown_trade_status"
            elif net is None:
                reason = "net_pnl_unavailable"
            else:
                reason = None
            related.append(
                TradeReference(
                    trade_id=trade_id,
                    status=status,
                    entry_bar_index=entry,
                    exit_bar_index=exit_index,
                    net_pnl=net,
                    included_in_contribution=fully_inside and net is not None,
                    reason=reason,
                )
            )
    residual = equity_change - attributed
    reconciled = math.isclose(residual, 0.0, rel_tol=1e-9, abs_tol=1e-9)
    residual_reason = None
    if not reconciled:
        parts = [
            "unattributed_equity_change_may_include_open_mark_to_market",
            "trades_spanning_other_periods",
            "other_account_equity_changes",
        ]
        if not related or all(not trade.included_in_contribution for trade in related):
            parts.append("no_closed_trades_fully_within_segment")
        residual_reason = "; ".join(parts)
    missing_evidence_reason = (
        f"{missing_net_pnl}_trade_net_pnl_unavailable" if missing_net_pnl else None
    )

    interval_change = cash_change = position_change = None
    account_reason = None
    states = observations.account_history
    if states is None:
        account_reason = (
            "unsupported_volume_accounting"
            if mode == "volume"
            else "account_history_unavailable"
        )
    elif peak_bar < len(states) and trough_bar < len(states):
        start, end = states[peak_bar], states[trough_bar]
        interval_change = end.equity - start.equity
        cash_change = end.cash - start.cash
        position_change = end.asset_value - start.asset_value
    else:
        account_reason = "account_history_out_of_range"
    return AttributionEvidence(
        status="partial" if not reconciled or missing_net_pnl else "reconciled",
        attributed_pnl=attributed,
        residual_pnl=residual,
        residual_reason=residual_reason,
        cost_basis=COST_BASIS,
        missing_evidence_reason=missing_evidence_reason,
        account_interval_change=interval_change,
        account_cash_change=cash_change,
        account_position_value_change=position_change,
        account_reason=account_reason,
        related_trades=tuple(related[:MAX_RELATED_TRADES]),
    )


def drawdown_segments(
    observations: ScopeObservations | None,
    *,
    mode: str,
    limit: int = MAX_REPORTED_SEGMENTS,
) -> list[DrawdownSegmentEvidence]:
    """Select a bounded set of major segments using a fixed, documented rule."""
    if observations is None or limit < 1:
        return []
    points = _usable_points(observations)
    if len(points) < MIN_SEGMENT_OBSERVATIONS:
        return []
    basis: Literal["account_equity", "cumulative_pnl"] = (
        "cumulative_pnl" if mode == "volume" else "account_equity"
    )
    candidates = _episodes(points)
    candidates.sort(key=lambda row: (row[3] - row[4], -row[0]), reverse=True)
    values_by_bar = dict(points)
    segments: list[DrawdownSegmentEvidence] = []
    for rank, (peak_bar, trough_bar, recovery_bar, peak, trough) in enumerate(
        candidates[:limit], start=1
    ):
        amount = peak - trough
        fraction: float | None = None
        fraction_reason = None
        if mode == "volume" or peak <= 0:
            fraction_reason = (
                "cumulative_pnl_basis_has_no_stable_denominator"
                if mode == "volume"
                else "non_positive_peak_equity"
            )
        else:
            fraction = amount / peak
        episode_end = (
            recovery_bar
            if recovery_bar is not None
            else len(observations.equity_curve) - 1
        )
        skipped = sum(
            1
            for bar in range(peak_bar, episode_end + 1)
            if _finite(observations.equity_curve[bar]) is None
        )
        gap_bridged = skipped > 0
        gap_reason = (
            f"{skipped}_non_finite_equity_observations_bridged" if gap_bridged else None
        )
        timestamp = observations.timestamps
        period = ObservationPeriod(
            start_bar_index=peak_bar,
            end_bar_index=trough_bar,
            start_timestamp=timestamp[peak_bar] if timestamp is not None else None,
            end_timestamp=timestamp[trough_bar] if timestamp is not None else None,
            basis=basis,
        )
        segments.append(
            DrawdownSegmentEvidence(
                segment_id=f"segment-{rank}",
                selection_rank=rank,
                status="recovered" if recovery_bar is not None else "unrecovered",
                amount=amount,
                fraction=fraction,
                fraction_unavailable_reason=fraction_reason,
                peak=_reference(observations, peak_bar, "peak", peak),
                trough=_reference(observations, trough_bar, "trough", trough),
                recovery=_reference(
                    observations, recovery_bar, "recovery", values_by_bar[recovery_bar]
                )
                if recovery_bar is not None
                else None,
                period=period,
                recovery_bars=recovery_bar - trough_bar
                if recovery_bar is not None
                else None,
                attribution=_attribution(
                    observations,
                    mode=mode,
                    peak_bar=peak_bar,
                    trough_bar=trough_bar,
                    equity_change=trough - peak,
                ),
                selection_rule=SELECTION_RULE,
                gap_bridged=gap_bridged,
                gap_reason=gap_reason,
            )
        )
    return segments
