"""Bounded evidence of real fills captured during one completed backtest scope.

The artifact answers one question only: on the bars this execution actually
observed, which signal did the strategy emit, what target and position did the
engine apply, and which fills or rejections did it record? It is a bounded
excerpt, never a reconstruction: nothing here is re-simulated, re-priced from a
mutable cache, or inferred from a later strategy version.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from tradingdev.domain.backtest.execution_records import ExecutionRecord
    from tradingdev.domain.backtest.pipeline_result import PipelineResult
    from tradingdev.domain.backtest.result import BacktestResult
    from tradingdev.domain.performance.artifacts import (
        ObservationsBundle,
        ScopeObservations,
    )

from tradingdev.domain.performance.artifacts import executed_scopes

CASE_SCHEMA_VERSION: Literal[1] = 1
CASE_ALGORITHM_VERSION = "saved-trade-case-v1"
CASE_SELECTION_RULE = "fixed-kind-then-time-v1"
# One case per observed event kind, then the earliest remaining evidence.
MAX_CASES = 8
WINDOW_BEFORE = 6
WINDOW_AFTER = 6
MAX_CASE_BARS = WINDOW_BEFORE + WINDOW_AFTER + 1

type CaseKind = Literal[
    "long_entry",
    "short_entry",
    "reversal",
    "terminal_liquidation",
    "open_position",
    "rejected_order",
]
type CaseFillReason = Literal["order", "terminal_liquidation"]
type CaseUnavailableReason = Literal[
    "unsupported_volume_accounting",
    "missing_market_bars",
    "missing_timestamps",
    "missing_execution_records",
    "missing_account_history",
    "case_evidence_failed",
    "missing_model_evidence",
]
type CaseDirection = Literal["long", "short"]

# Fixed verification order; selection never ranks by profit or loss.
CASE_KIND_ORDER: tuple[CaseKind, ...] = (
    "long_entry",
    "short_entry",
    "reversal",
    "terminal_liquidation",
    "open_position",
    "rejected_order",
)


class CaseModel(BaseModel):
    """Reject extra fields, coercion, NaN and mutation of saved evidence."""

    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )


class CaseFill(CaseModel):
    """One filled order attempt, priced and costed exactly as it was recorded."""

    execution_id: int = Field(ge=0)
    order_id: int = Field(ge=0)
    side: Literal["buy", "sell"]
    price: float = Field(gt=0)
    fees: float = Field(ge=0)
    slippage_cost: float = Field(ge=0)
    reason: CaseFillReason


class CaseRejection(CaseModel):
    """A rejected attempt is not a fill and must never be drawn as one."""

    execution_id: int = Field(ge=0)
    status: Literal["rejected"]
    reason: str


class CaseBar(CaseModel):
    """One original bar with the signal, target and position that applied to it."""

    bar_index: int = Field(ge=0)
    timestamp: str
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    signal: Literal[-1, 0, 1]
    target_position: Literal[-1, 0, 1]
    position_after: float
    fills: tuple[CaseFill, ...] = ()
    rejections: tuple[CaseRejection, ...] = ()

    @model_validator(mode="after")
    def coherent_bar(self) -> Self:
        """Reject impossible candles and an attempt both filled and rejected."""
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("Case bar high is below another recorded price")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("Case bar low is above another recorded price")
        filled = {fill.execution_id for fill in self.fills}
        rejected = {item.execution_id for item in self.rejections}
        if filled & rejected:
            raise ValueError("One execution cannot be both filled and rejected")
        return self


class TradeCase(CaseModel):
    """A fixed window around one observed event, with its trade reference."""

    case_id: str
    kind: CaseKind
    trade_id: int | None = Field(default=None, ge=0)
    direction: CaseDirection | None = None
    anchor_bar_index: int = Field(ge=0)
    entry_bar_index: int | None = Field(default=None, ge=0)
    exit_bar_index: int | None = Field(default=None, ge=0)
    entry_in_window: bool
    exit_in_window: bool
    window_start_index: int = Field(ge=0)
    bars: tuple[CaseBar, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def coherent_window(self) -> Self:
        """Bars must be the contiguous original sequence around the anchor."""
        start = self.bars[0].bar_index
        if start != self.window_start_index:
            raise ValueError("Case window start differs from its first bar")
        for offset, bar in enumerate(self.bars):
            if bar.bar_index != start + offset:
                raise ValueError("Case bars must be a contiguous original sequence")
        end = self.bars[-1].bar_index
        if not start <= self.anchor_bar_index <= end:
            raise ValueError("Case anchor lies outside its saved window")
        if (self.trade_id is None) != (self.kind == "rejected_order"):
            raise ValueError("Only rejected-order cases omit a trade reference")
        if self.trade_id is not None and self.direction is None:
            raise ValueError("A trade case requires its recorded direction")
        if self.kind == "rejected_order" and self.direction is not None:
            raise ValueError("A rejected-order case has no trade direction")
        inside = self.exit_bar_index is not None and start <= self.exit_bar_index <= end
        if self.exit_in_window != inside:
            raise ValueError("Case exit flag must match the saved exit bar")
        entry_inside = (
            self.entry_bar_index is not None and start <= self.entry_bar_index <= end
        )
        if self.entry_in_window != entry_inside:
            raise ValueError("Case entry flag must match the saved entry bar")
        return self


class TradeCaseIdentity(CaseModel):
    """Strategy, parameters and data identity copied from the executed run."""

    strategy_id: str
    revision_id: str | None = None
    source_hash: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    dataset_id: str | None = None
    symbol: str | None = None
    timeframe: str | None = None
    rolling_trace_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class CaseSelection(CaseModel):
    """Reproducible bounded selection: what existed and what was kept."""

    rule: str
    algorithm_version: str
    max_cases: int = Field(ge=1)
    max_case_bars: int = Field(ge=1)
    window_before: int = Field(ge=0)
    window_after: int = Field(ge=0)
    available_kinds: tuple[CaseKind, ...]
    selected_kinds: tuple[CaseKind, ...]
    candidate_counts: dict[str, int]
    truncated: bool

    @model_validator(mode="after")
    def coherent_selection(self) -> Self:
        if self.window_before + self.window_after + 1 != self.max_case_bars:
            raise ValueError("Case window limits disagree with the bar cap")
        if set(self.candidate_counts) != set(self.available_kinds):
            raise ValueError("Candidate counts must cover exactly the available kinds")
        if any(count < 1 for count in self.candidate_counts.values()):
            raise ValueError("An available kind requires at least one candidate")
        if len(set(self.selected_kinds)) != len(self.selected_kinds):
            raise ValueError("Selected kinds must be unique")
        if not set(self.selected_kinds) <= set(self.available_kinds):
            raise ValueError("Selected kinds must come from available evidence")
        return self


class TradeCaseBundle(CaseModel):
    """All bounded cases for one saved run/scope, or one explicit refusal."""

    schema_version: Literal[1] = CASE_SCHEMA_VERSION
    algorithm_version: str = CASE_ALGORITHM_VERSION
    run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    manifest_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    scope: str
    split: Literal["full", "train", "test"] | None
    fold_index: int | None = Field(default=None, ge=0)
    mode: Literal["signal", "volume"]
    calendar_timezone: Literal["UTC"] = "UTC"
    identity: TradeCaseIdentity
    selection: CaseSelection | None = None
    cases: tuple[TradeCase, ...] = ()
    status: Literal["available", "unavailable"]
    reason: str | None = None
    detail: str | None = None
    empty_reason: Literal["no_trades"] | None = None

    @model_validator(mode="after")
    def coherent_availability(self) -> Self:
        """An unavailable scope never carries cases or a selection."""
        if self.status == "unavailable":
            if self.cases or self.selection is not None or not self.reason:
                raise ValueError(
                    "Unavailable case evidence requires an explicit reason"
                )
            if self.empty_reason is not None:
                raise ValueError(
                    "Unavailable case evidence cannot be empty-but-available"
                )
            return self
        if self.reason is not None or self.detail is not None:
            raise ValueError("Available case evidence cannot carry a refusal reason")
        if self.selection is None:
            raise ValueError("Available case evidence requires its selection record")
        kinds = tuple(dict.fromkeys(case.kind for case in self.cases))
        if tuple(self.selection.selected_kinds) != kinds:
            raise ValueError("Selected kinds must match the saved cases in order")
        if not self.cases:
            if self.empty_reason != "no_trades":
                raise ValueError("Empty available evidence requires a no-trades reason")
        elif self.empty_reason is not None:
            raise ValueError("Saved cases cannot claim an empty result")
        ids = [case.case_id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Case IDs must be unique within a scope")
        return self


class TradeCaseArtifacts(CaseModel):
    """One run's case evidence for every scope that was actually executed."""

    schema_version: Literal[1] = CASE_SCHEMA_VERSION
    run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    manifest_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    scopes: dict[str, TradeCaseBundle]

    @model_validator(mode="after")
    def matching_identity(self) -> Self:
        for key, bundle in self.scopes.items():
            if (
                bundle.run_id != self.run_id
                or bundle.scope != key
                or bundle.manifest_hash != self.manifest_hash
            ):
                raise ValueError("Case bundle identity differs from its artifact")
        return self


@dataclass(frozen=True)
class _Candidate:
    """One observed event before the bounded selection is applied."""

    kind: CaseKind
    anchor: int
    case_id: str
    trade_id: int | None
    direction: CaseDirection | None
    entry_index: int | None
    exit_index: int | None


def _empty_selection() -> CaseSelection:
    return CaseSelection(
        rule=CASE_SELECTION_RULE,
        algorithm_version=CASE_ALGORITHM_VERSION,
        max_cases=MAX_CASES,
        max_case_bars=MAX_CASE_BARS,
        window_before=WINDOW_BEFORE,
        window_after=WINDOW_AFTER,
        available_kinds=(),
        selected_kinds=(),
        candidate_counts={},
        truncated=False,
    )


def _empty_bundle(**common: Any) -> TradeCaseBundle:
    return TradeCaseBundle(
        **common,
        status="available",
        selection=_empty_selection(),
        empty_reason="no_trades",
    )


def _unavailable(
    *,
    reason: CaseUnavailableReason,
    detail: str | None = None,
    **common: Any,
) -> TradeCaseBundle:
    return TradeCaseBundle(**common, status="unavailable", reason=reason, detail=detail)


def _iso_timestamps(values: npt.NDArray[Any]) -> list[str]:
    """Match the observation artifact's UTC spelling exactly."""
    if values.dtype.kind in {"i", "u", "f", "b"}:
        raise ValueError("Numeric observation indices are not timestamps")
    converted = pd.to_datetime(values, utc=True, errors="raise")
    if converted.hasnans:
        raise ValueError("Missing observation timestamp")
    return [timestamp.isoformat() for timestamp in converted]


def _direction(value: Any) -> CaseDirection | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return "long" if value == 1 else "short" if value == -1 else None


def _signal(value: Any) -> Literal[-1, 0, 1]:
    """Reject a captured signal outside the documented vocabulary."""
    if isinstance(value, bool):
        raise ValueError("Captured signal is not an integer direction")
    if value == 1:
        return 1
    if value == -1:
        return -1
    if value == 0:
        return 0
    raise ValueError("Captured signal is outside -1/0/1")


def _captured_signals(values: Any) -> npt.NDArray[np.int64]:
    """Read captured directions without letting a cast invent a valid one.

    A legacy or hand-built result can hold floats or booleans. Casting first
    would turn ``0.5`` into ``1`` and ``True`` into ``1``, so the recorded values
    are checked before conversion and an invalid one fails the scope instead.
    """
    array = np.asarray(values)
    if array.dtype.kind not in {"i", "u"}:
        for value in array:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError("Captured signal is not an integer direction")
            number = float(value)
            if not math.isfinite(number) or number not in (-1.0, 0.0, 1.0):
                raise ValueError("Captured signal is outside -1/0/1")
    return array.astype(np.int64)


def _bar_index(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _trade_candidates(
    trades: Sequence[dict[str, Any]],
    terminal_bar: int | None,
    last_bar: int,
    liquidation_trade_id: int | None,
) -> list[_Candidate]:
    """Classify each saved trade by the events it actually contains.

    An entry is anchored on its fill bar. A position still held at the end and a
    final-close liquidation are separate events anchored on the last observed
    bar, so the window shows the position or the closing fill rather than a
    distant entry. No event is invented: a kind appears only when it occurred.
    """
    # The appended final-close fill is one execution, so exactly one trade was
    # closed by it. Every other exit on that bar came from an ordinary order,
    # including the exit side of a reversal.
    closed_at = {
        index
        for trade_id, trade in enumerate(trades)
        if trade_id != liquidation_trade_id
        and trade.get("status") == "closed"
        and (index := _bar_index(trade.get("exit_idx"))) is not None
    }
    candidates: list[_Candidate] = []
    for trade_id, trade in enumerate(trades):
        entry = _bar_index(trade.get("entry_idx"))
        exit_ = _bar_index(trade.get("exit_idx"))
        direction = _direction(trade.get("direction"))
        if entry is None or direction is None:
            continue
        status = trade.get("status")
        closed = status == "closed"
        # The flip is a reversal when another position closed on that bar; the
        # new position may still be open at the end of the data.
        if entry in closed_at:
            entry_kind: CaseKind = "reversal"
        elif direction == "long":
            entry_kind = "long_entry"
        else:
            entry_kind = "short_entry"
        candidates.append(
            _Candidate(
                kind=entry_kind,
                anchor=entry,
                case_id=f"{entry_kind}-trade-{trade_id}",
                trade_id=trade_id,
                direction=direction,
                entry_index=entry,
                exit_index=exit_ if closed else None,
            )
        )
        if status == "open":
            candidates.append(
                _Candidate(
                    kind="open_position",
                    anchor=last_bar,
                    case_id=f"open_position-trade-{trade_id}",
                    trade_id=trade_id,
                    direction=direction,
                    entry_index=entry,
                    exit_index=None,
                )
            )
        elif closed and trade_id == liquidation_trade_id:
            candidates.append(
                _Candidate(
                    kind="terminal_liquidation",
                    anchor=last_bar,
                    case_id=f"terminal_liquidation-trade-{trade_id}",
                    trade_id=trade_id,
                    direction=direction,
                    entry_index=entry,
                    exit_index=exit_,
                )
            )
    return candidates


def _liquidated_trade(
    trades: Sequence[dict[str, Any]], terminal_bar: int | None
) -> int | None:
    """Identify the one trade the appended final-close fill actually closed.

    The engine liquidates the position that is still open after every ordinary
    execution, which is the most recently opened trade. Returning ``None`` when
    nothing was appended keeps a normal stop or reversal exit on the last bar
    from being relabelled as a liquidation.
    """
    if terminal_bar is None or not trades:
        return None
    last_id = len(trades) - 1
    last = trades[last_id]
    if last.get("status") != "closed":
        return None
    return last_id if _bar_index(last.get("exit_idx")) == terminal_bar else None


def _rejection_candidates(
    executions: Sequence[ExecutionRecord],
) -> list[_Candidate]:
    return [
        _Candidate(
            kind="rejected_order",
            anchor=record.bar_index,
            case_id=f"rejected_order-{record.execution_id}",
            trade_id=None,
            direction=None,
            entry_index=None,
            exit_index=None,
        )
        for record in executions
        if record.status == "rejected"
    ]


def _priority(kind: CaseKind) -> int:
    return CASE_KIND_ORDER.index(kind)


def _select(candidates: Sequence[_Candidate]) -> list[_Candidate]:
    """One earliest case per kind, then the earliest remaining evidence."""
    remaining = sorted(
        candidates, key=lambda item: (item.anchor, _priority(item.kind), item.case_id)
    )
    selected: list[_Candidate] = []
    for kind in CASE_KIND_ORDER:
        first = next((item for item in remaining if item.kind == kind), None)
        if first is not None:
            selected.append(first)
    chosen = {item.case_id for item in selected}
    for item in remaining:
        if len(selected) >= MAX_CASES:
            break
        if item.case_id in chosen:
            continue
        selected.append(item)
        chosen.add(item.case_id)
    return sorted(
        selected[:MAX_CASES],
        key=lambda item: (item.anchor, _priority(item.kind), item.case_id),
    )


def _grouped_fills(
    executions: Sequence[ExecutionRecord], terminal_execution_id: int | None
) -> dict[int, tuple[list[CaseFill], list[CaseRejection]]]:
    """Copy recorded fills; slippage cost is derived from saved prices and size."""
    grouped: dict[int, tuple[list[CaseFill], list[CaseRejection]]] = {}
    for record in executions:
        fills, rejections = grouped.setdefault(record.bar_index, ([], []))
        if record.status == "filled":
            if (
                record.order_id is None
                or record.side is None
                or record.filled_size is None
                or record.filled_price is None
                or record.fees is None
            ):
                raise ValueError("Filled execution lacks its recorded fill values")
            fills.append(
                CaseFill(
                    execution_id=record.execution_id,
                    order_id=record.order_id,
                    side=record.side,
                    price=record.filled_price,
                    fees=record.fees,
                    slippage_cost=abs(record.filled_price - record.requested_price)
                    * record.filled_size,
                    reason="terminal_liquidation"
                    if record.execution_id == terminal_execution_id
                    else "order",
                )
            )
        elif record.status == "rejected":
            rejections.append(
                CaseRejection(
                    execution_id=record.execution_id,
                    status="rejected",
                    reason=record.status_info or "rejected",
                )
            )
    return grouped


def _rolling_trace_digest(trace: Any) -> str | None:
    """Bind the declared rolling provenance to the cases built from its signals.

    A trace that cannot be written canonically is not evidence, so ``None`` here
    makes the scope unavailable instead of raising while a run is published.
    """
    if trace is None:
        return None
    try:
        payload = json.dumps(trace, sort_keys=True, ensure_ascii=False, default=str)
    except TypeError, ValueError:
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_MODEL_KEYS = ("model", "model_id", "revision", "revision_id")


def _usable_rolling_trace(trace: Any) -> bool:
    """A declared rolling schedule must record coherent provenance for a model.

    Two questions, in order: is every recorded roll structurally valid, and does
    any valid record name a model the signals could come from? An available
    initial model answers the second question, because the engine keeps scoring
    with it when a retrain is starved, but it never excuses a malformed roll.
    """
    if not isinstance(trace, dict):
        return False
    rolls = trace.get("rolls", trace.get("entries", trace.get("folds")))
    if rolls is None:
        rolls = ()
    if not isinstance(rolls, (list, tuple)):
        return False
    if not all(_valid_roll_entry(entry) for entry in rolls):
        return False
    if trace.get("initial_model_available") is True:
        return True
    return any(
        _names_a_model(entry) or _records_a_trained_roll(entry) for entry in rolls
    )


def _valid_roll_entry(entry: Any) -> bool:
    """Reject a roll whose flags or windows cannot describe a real retrain."""
    if not isinstance(entry, dict):
        return False
    trained = entry.get("trained")
    if trained is not None and not isinstance(trained, bool):
        return False
    retrain_bar = entry.get("retrain_bar")
    if retrain_bar is not None and (
        isinstance(retrain_bar, bool)
        or not isinstance(retrain_bar, int)
        or retrain_bar < 0
    ):
        return False
    for start_key, end_key in (
        ("train_start", "train_end"),
        ("test_start", "test_end"),
    ):
        start, end = entry.get(start_key), entry.get(end_key)
        if start is None and end is None:
            continue
        if not _window_ordered(start, end):
            return False
    return True


def _window_ordered(start: Any, end: Any) -> bool:
    """Order two window bounds, refusing anything that is not clearly comparable.

    A recorded window is a number or a timestamp (``datetime``, or an ISO-8601
    string as written by the rolling producer). An impossible date, a number
    beside a timestamp, or a naive beside an aware timestamp is not a window:
    the record is rejected instead of falling back to a string comparison or
    raising while a completed backtest is being published.
    """
    left = _window_bound(start)
    right = _window_bound(end)
    if left is None or right is None:
        return False
    if isinstance(left, datetime) and isinstance(right, datetime):
        try:
            return left <= right
        except TypeError:
            # A naive bound beside an aware one has no defined order.
            return False
    if isinstance(left, datetime) or isinstance(right, datetime):
        return False
    return left <= right


def _window_bound(value: Any) -> float | datetime | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _names_a_model(entry: dict[str, Any]) -> bool:
    """Accept a real identifier only; ``bool`` is an ``int`` but names nothing."""
    return any(
        isinstance(entry.get(key), str) and entry.get(key, "").strip()
        for key in _MODEL_KEYS
    )


def _records_a_trained_roll(entry: dict[str, Any]) -> bool:
    """A trained roll must say when it retrained and on which window."""
    if entry.get("trained") is not True:
        return False
    if entry.get("retrain_bar") is None:
        return False
    return all(entry.get(key) not in (None, "") for key in ("train_start", "train_end"))


def build_trade_cases(
    *,
    run_id: str,
    scope: str,
    result: BacktestResult,
    identity: TradeCaseIdentity,
    manifest_hash: str | None,
    split: Literal["full", "train", "test"] | None,
    fold_index: int | None,
) -> TradeCaseBundle:
    """Copy bounded evidence from one executed scope; never re-simulate it."""
    trace = result.metric_metadata.get("rolling_trace")
    trace_digest = _rolling_trace_digest(trace)
    identity = identity.model_copy(update={"rolling_trace_sha256": trace_digest})
    common: dict[str, Any] = {
        "run_id": run_id,
        "scope": scope,
        "split": split,
        "fold_index": fold_index,
        "mode": "signal" if result.mode == "signal" else "volume",
        "manifest_hash": manifest_hash,
        "identity": identity,
    }
    if result.mode != "signal":
        return _unavailable(
            **common,
            reason="unsupported_volume_accounting",
            detail="Volume-mode runs record no execution ledger to copy",
        )
    if trace is not None and (trace_digest is None or not _usable_rolling_trace(trace)):
        return _unavailable(
            **common,
            reason="missing_model_evidence",
            detail="The rolling provenance recorded no usable model or revision entry",
        )
    if result.market_bars is None:
        return _unavailable(
            **common, reason="missing_market_bars", detail="OHLC bars were not captured"
        )
    if result.timestamps is None:
        return _unavailable(**common, reason="missing_timestamps")
    if result.execution_records is None:
        return _unavailable(**common, reason="missing_execution_records")
    if result.account_history is None:
        return _unavailable(**common, reason="missing_account_history")
    if result.bar_signals is None or result.bar_targets is None:
        return _unavailable(
            **common, reason="missing_market_bars", detail="Signals were not captured"
        )
    bars = np.asarray(result.market_bars, dtype=np.float64)
    signals = _captured_signals(result.bar_signals)
    targets = _captured_signals(result.bar_targets)
    timestamps = _iso_timestamps(result.timestamps)
    count = len(bars)
    if not (
        bars.shape == (count, 4)
        and len(signals) == count
        and len(targets) == count
        and len(timestamps) == count
        and len(result.account_history) == count
    ):
        raise ValueError("Captured case observations have different lengths")
    if count == 0:
        return _empty_bundle(**common)
    grouped = _grouped_fills(
        result.execution_records, result.terminal_liquidation_execution_id
    )
    candidates = [
        *_trade_candidates(
            result.trades,
            result.terminal_liquidation_bar,
            count - 1,
            _liquidated_trade(result.trades, result.terminal_liquidation_bar),
        ),
        *_rejection_candidates(result.execution_records),
    ]
    if not candidates:
        return _empty_bundle(**common)
    counts: dict[str, int] = {}
    for item in candidates:
        counts[item.kind] = counts.get(item.kind, 0) + 1
    available = tuple(kind for kind in CASE_KIND_ORDER if kind in counts)
    selected = _select(candidates)
    cases: list[TradeCase] = []
    for item in selected:
        start = max(0, item.anchor - WINDOW_BEFORE)
        end = min(count - 1, item.anchor + WINDOW_AFTER)
        window: list[CaseBar] = []
        for index in range(start, end + 1):
            fills, rejections = grouped.get(index, ([], []))
            window.append(
                CaseBar(
                    bar_index=index,
                    timestamp=timestamps[index],
                    open=float(bars[index][0]),
                    high=float(bars[index][1]),
                    low=float(bars[index][2]),
                    close=float(bars[index][3]),
                    signal=_signal(signals[index]),
                    target_position=_signal(targets[index]),
                    position_after=float(result.account_history[index].position),
                    fills=tuple(fills),
                    rejections=tuple(rejections),
                )
            )
        cases.append(
            TradeCase(
                case_id=item.case_id,
                kind=item.kind,
                trade_id=item.trade_id,
                direction=item.direction,
                anchor_bar_index=item.anchor,
                entry_bar_index=item.entry_index,
                exit_bar_index=item.exit_index,
                entry_in_window=item.entry_index is not None
                and start <= item.entry_index <= end,
                exit_in_window=item.exit_index is not None
                and start <= item.exit_index <= end,
                window_start_index=start,
                bars=tuple(window),
            )
        )
    return TradeCaseBundle(
        **common,
        status="available",
        selection=CaseSelection(
            rule=CASE_SELECTION_RULE,
            algorithm_version=CASE_ALGORITHM_VERSION,
            max_cases=MAX_CASES,
            max_case_bars=MAX_CASE_BARS,
            window_before=WINDOW_BEFORE,
            window_after=WINDOW_AFTER,
            available_kinds=available,
            selected_kinds=tuple(dict.fromkeys(case.kind for case in cases)),
            candidate_counts=counts,
            truncated=len(candidates) > len(cases),
        ),
        cases=tuple(cases),
    )


def build_trade_case_artifacts(
    run_id: str, manifest_hash: str | None, scopes: dict[str, TradeCaseBundle]
) -> TradeCaseArtifacts:
    """Freeze every executed scope's bounded evidence under one run identity."""
    return TradeCaseArtifacts(run_id=run_id, manifest_hash=manifest_hash, scopes=scopes)


def cases_from_pipeline(
    run_id: str,
    pipeline: PipelineResult,
    *,
    strategy_id: str,
    revision_id: str | None,
    source_hash: str | None,
    dataset_id: str | None,
    symbol: str | None,
    timeframe: str | None,
    scope_parameters: dict[str, dict[str, Any]],
) -> TradeCaseArtifacts:
    """Copy bounded cases for every executed scope, sharing the scope identities."""
    manifest_hash = (
        pipeline.execution_manifest.manifest_hash
        if pipeline.execution_manifest is not None
        else None
    )
    scopes: dict[str, TradeCaseBundle] = {}
    for scope in executed_scopes(pipeline):
        identity = TradeCaseIdentity(
            strategy_id=strategy_id,
            revision_id=revision_id,
            source_hash=source_hash,
            parameters=scope_parameters.get(scope.scope_id, {}),
            dataset_id=dataset_id,
            symbol=symbol,
            timeframe=timeframe,
        )
        try:
            bundle = build_trade_cases(
                run_id=run_id,
                scope=scope.scope_id,
                result=scope.result,
                identity=identity,
                manifest_hash=manifest_hash,
                split=scope.split,
                fold_index=scope.fold_index,
            )
        except ValueError as exc:
            # Case evidence is supplementary: a scope that cannot be captured
            # must not abort publishing the backtest that already succeeded.
            bundle = _unavailable(
                run_id=run_id,
                scope=scope.scope_id,
                split=scope.split,
                fold_index=scope.fold_index,
                mode="signal" if scope.result.mode == "signal" else "volume",
                manifest_hash=manifest_hash,
                identity=identity,
                reason="case_evidence_failed",
                detail=str(exc),
            )
        scopes[scope.scope_id] = bundle
    return build_trade_case_artifacts(run_id, manifest_hash, scopes)


def _same(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-8)


def _verify_bar(
    bar: CaseBar,
    observations: ScopeObservations,
    executions: dict[int, ExecutionRecord],
) -> None:
    """Bind a saved bar to the observation artifact it claims to excerpt."""
    if observations.timestamps is None:
        raise ValueError("Case evidence requires recorded observation timestamps")
    if bar.bar_index >= len(observations.timestamps):
        raise ValueError("Case bar lies outside the saved observation sequence")
    if bar.timestamp != observations.timestamps[bar.bar_index]:
        raise ValueError("Case bar timestamp differs from its observation")
    history = observations.account_history
    if history is None:
        raise ValueError("Case evidence requires recorded account history")
    state = history[bar.bar_index]
    if not _same(bar.close, state.mark_price):
        raise ValueError("Case bar close differs from the saved account mark")
    if not _same(bar.position_after, state.position):
        raise ValueError("Case bar position differs from the saved account state")
    for fill in bar.fills:
        record = executions.get(fill.execution_id)
        if record is None or record.status != "filled":
            raise ValueError("Case fill has no recorded filled execution")
        if (
            record.bar_index != bar.bar_index
            or record.order_id != fill.order_id
            or record.side != fill.side
            or record.filled_price is None
            or not _same(record.filled_price, fill.price)
            or record.fees is None
            or not _same(record.fees, fill.fees)
        ):
            raise ValueError("Case fill differs from its recorded execution")
        if not _same(record.market.close, bar.close):
            raise ValueError("Case fill bar close differs from the recorded market")
        for name in ("open", "high", "low"):
            recorded = getattr(record.market, name)
            if recorded is not None and not _same(recorded, getattr(bar, name)):
                raise ValueError("Case fill bar OHLC differs from the recorded market")
    for rejection in bar.rejections:
        record = executions.get(rejection.execution_id)
        if record is None or record.status != "rejected":
            raise ValueError("Case rejection has no recorded rejected execution")
        if record.bar_index != bar.bar_index:
            raise ValueError("Case rejection differs from its recorded execution")


def _verify_case(
    case: TradeCase,
    observations: ScopeObservations,
    executions: dict[int, ExecutionRecord],
) -> None:
    for bar in case.bars:
        _verify_bar(bar, observations, executions)
    if case.trade_id is None:
        return
    if case.trade_id >= len(observations.trades):
        raise ValueError("Case references a trade outside the saved sequence")
    trade = observations.trades[case.trade_id]
    if _bar_index(trade.get("entry_idx")) != case.entry_bar_index:
        raise ValueError("Case trade reference differs from the saved trade")
    if _direction(trade.get("direction")) != case.direction:
        raise ValueError("Case trade reference differs from the saved trade")
    # A closed trade must keep its exit; only a position still open at the end
    # may omit it. Dropping the exit from a closed trade would let a report show
    # "期末未出場" for a trade that the execution closed.
    expected_exit = (
        _bar_index(trade.get("exit_idx")) if trade.get("status") == "closed" else None
    )
    if case.exit_bar_index != expected_exit:
        raise ValueError("Case trade reference differs from the saved trade")


def verify_trade_cases(
    artifacts: TradeCaseArtifacts, observations: ObservationsBundle
) -> None:
    """Reject tampered bars, foreign scopes and references outside the saved run."""
    if artifacts.run_id != observations.run_id:
        raise ValueError("Case artifact belongs to a different run")
    if artifacts.manifest_hash != observations.manifest_hash:
        raise ValueError("Case artifact execution identity differs from its run")
    for scope_id, bundle in artifacts.scopes.items():
        saved = observations.scopes.get(scope_id)
        if saved is None:
            raise ValueError("Case artifact references an unknown observation scope")
        if bundle.status == "unavailable":
            continue
        records = saved.execution_records
        if records is None:
            raise ValueError("Case evidence requires a recorded execution ledger")
        executions = {record.execution_id: record for record in records}
        for case in bundle.cases:
            _verify_case(case, saved, executions)


__all__ = [
    "CASE_ALGORITHM_VERSION",
    "CASE_KIND_ORDER",
    "CASE_SCHEMA_VERSION",
    "CASE_SELECTION_RULE",
    "MAX_CASES",
    "MAX_CASE_BARS",
    "WINDOW_AFTER",
    "WINDOW_BEFORE",
    "CaseBar",
    "CaseFill",
    "CaseRejection",
    "CaseSelection",
    "TradeCase",
    "TradeCaseArtifacts",
    "TradeCaseBundle",
    "TradeCaseIdentity",
    "build_trade_case_artifacts",
    "build_trade_cases",
    "cases_from_pipeline",
    "verify_trade_cases",
]
