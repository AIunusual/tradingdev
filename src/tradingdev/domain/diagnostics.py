"""Provider-neutral research observations; suggestions are untested hypotheses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from tradingdev.domain.performance.artifacts import (
        PerformanceScope,
        ScopeObservations,
    )


class DiagnosticModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ObservationReference(DiagnosticModel):
    """One saved bar observation, resolvable by index and timestamp."""

    bar_index: int = Field(ge=0)
    timestamp: str | None
    equity: float
    role: Literal["peak", "trough", "recovery", "interval_start", "interval_end"]


class TradeReference(DiagnosticModel):
    """A saved trade record; trade_id indexes ScopeObservations.trades."""

    trade_id: int = Field(ge=0)
    status: Literal["closed", "open", "unknown"]
    entry_bar_index: int = Field(ge=0)
    exit_bar_index: int = Field(ge=0)
    net_pnl: float | None
    included_in_contribution: bool
    reason: str | None = None


class ObservationPeriod(DiagnosticModel):
    """Closed interval over saved bar indices, with its accounting basis."""

    start_bar_index: int = Field(ge=0)
    end_bar_index: int = Field(ge=0)
    start_timestamp: str | None
    end_timestamp: str | None
    basis: Literal["account_equity", "cumulative_pnl"]


class AttributionEvidence(DiagnosticModel):
    """Verifiable contribution, explicit residual and missing-evidence reasons."""

    status: Literal["reconciled", "partial", "unavailable"]
    attributed_pnl: float | None
    residual_pnl: float | None
    residual_reason: str | None
    cost_basis: str
    missing_evidence_reason: str | None = None
    account_interval_change: float | None = None
    account_cash_change: float | None = None
    account_position_value_change: float | None = None
    account_reason: str | None = None
    related_trades: tuple[TradeReference, ...] = ()


class DrawdownSegmentEvidence(DiagnosticModel):
    """Peak-to-trough interval with bounded, checkable contribution evidence."""

    segment_id: str
    selection_rank: int = Field(ge=0)
    status: Literal["recovered", "unrecovered", "zero_drawdown"]
    amount: float = Field(ge=0)
    fraction: float | None = None
    fraction_unavailable_reason: str | None = None
    peak: ObservationReference
    trough: ObservationReference
    recovery: ObservationReference | None
    period: ObservationPeriod
    recovery_bars: int | None = None
    attribution: AttributionEvidence
    selection_rule: str
    gap_bridged: bool = False
    gap_reason: str | None = None


class DiagnosticDataIdentity(DiagnosticModel):
    """Identity of the saved data and calculation settings behind a diagnosis."""

    manifest_hash: str | None
    dataset_id: str | None
    source_hash: str | None
    config_hash: str | None
    strategy_id: str | None
    mode: Literal["signal", "volume"]
    init_cash: float | None
    fees: float | None
    slippage: float | None
    timeframe: str | None


class MetricEvidence(DiagnosticModel):
    metric: str
    value: float
    unit: str
    segment: DrawdownSegmentEvidence | None = None


class DiagnosticFinding(DiagnosticModel):
    code: str
    observation: str
    evidence: list[MetricEvidence]
    suggested_check: str


class DiagnosticResult(DiagnosticModel):
    provider: str
    version: str
    source: str
    status: Literal["evaluated", "unavailable"]
    findings: list[DiagnosticFinding]
    evaluated_rules: list[str]
    unavailable_rules: dict[str, str]
    limitations: list[str]
    run_id: str | None = None
    scope: str | None = None
    algorithm_version: str | None = None
    data_identity: DiagnosticDataIdentity | None = None


@dataclass(frozen=True)
class DiagnosticContext:
    """Retain full native data for future providers, not just imported metrics."""

    performance: PerformanceScope
    observations: ScopeObservations | None
    run_id: str | None = None
    scope: str | None = None
    data_identity: DiagnosticDataIdentity | None = None


class DiagnosticProvider(Protocol):
    def diagnose(self, context: DiagnosticContext) -> DiagnosticResult:
        """Describe saved evidence without executing or modifying a strategy."""
        ...
