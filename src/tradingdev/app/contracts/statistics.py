"""Typed read contracts for single-run statistical analysis."""

from typing import Literal

from pydantic import ConfigDict, Field, JsonValue

from tradingdev.app.contracts.common import ContractModel, ErrorResponse
from tradingdev.domain.optimization.selection import SearchPopulation


class StatisticsUnavailable(ContractModel):
    """One explicit absence: never a NaN, infinity, or invented zero."""

    reason: str
    next_step: str
    source: str
    detail: str | None = None


class StatisticsSettings(ContractModel):
    """The frozen settings actually used for the analysis."""

    capital_basis: Literal["account_equity", "cumulative_pnl"]
    init_cash: float | None
    mode: Literal["signal", "volume"]
    frequency: str
    periods_per_year: float | None
    risk_free_rate: float | None
    period_pnl_ddof: int
    return_std_ddof: int | None
    missing_periods: Literal["not_filled"]
    calendar_timezone: Literal["UTC"]
    gap_policy: Literal["exact_declared_bar_cadence"]
    terminal_close_policy: Literal["saved_as_executed"]
    settings_complete: bool


class StatisticsSource(ContractModel):
    """Identity of the one validated snapshot behind every returned value."""

    run_id: str
    scope: str
    kind: Literal["backtest", "fold_summary"]
    split: Literal["full", "train", "test"] | None
    mode: Literal["signal", "volume"]
    manifest_hash: str | None
    dataset_id: str | None
    source_hash: str
    selected_train_scope: str | None
    definition_ids: list[str]


class StatisticsOutcome[T](ContractModel):
    """A result or one reason it cannot be produced."""

    status: Literal["available", "unavailable"]
    result: T | None = None
    unavailable: StatisticsUnavailable | None = None


class TradeSummaryRecord(ContractModel):
    """Closed and marked-open trade groups stay separate."""

    total_trades: int
    winning_trades: int
    losing_trades: int
    net_pnl: float
    win_rate: float | None
    profit_factor: float | None
    unavailable: dict[str, str]


class PerformanceSummaryRecord(ContractModel):
    """Independent descriptive summary on the run's original capital basis."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    start: str
    end: str
    n_bars: int
    n_days: int
    n_months: int
    init_cash: float | None
    frequency: str
    periods_per_year: float | None
    risk_free_rate: float
    total_pnl: float
    observed_equity_change: float
    total_return: float | None
    max_drawdown: float | None
    max_drawdown_amount: float
    daily_pnl_mean: float | None
    daily_pnl_std: float | None
    monthly_pnl_mean: float | None
    monthly_pnl_std: float | None
    sharpe_ratio: float | None
    return_information_ratio: float | None
    closed_trades: TradeSummaryRecord
    marked_trades: TradeSummaryRecord
    unavailable: dict[str, str]


class BreakevenSummaryRecord(ContractModel):
    """Break-even payoff and turnover from saved trade records only."""

    total_trades: int
    winning_trades: int
    losing_trades: int
    avg_win: float | None
    avg_loss: float | None
    payoff_ratio: float | None
    breakeven_win_rate: float | None
    win_rate: float | None
    win_rate_edge: float | None
    years: float
    traded_notional: float
    annual_traded_notional: float
    annual_turnover: float | None
    total_cost: float
    annual_cost: float
    cost_per_turnover: float | None
    annual_cost_drag: float | None
    unavailable: dict[str, str]


class InferenceConfig(ContractModel):
    """Fixed inference contract reported with every available or absent result."""

    algorithm_version: str
    seed: int
    reps: int
    block_size: int | Literal["auto"] | None
    effective_observations: int
    frequency: Literal["daily"]
    periods_per_year: float | None
    risk_free_rate: float | None
    source_hash: str
    scope: str
    source: str


class SharpeIntervalRecord(ContractModel):
    """Annualised Sharpe interval and the resampling it used."""

    sharpe: float
    lower: float
    upper: float
    confidence: float
    block_size: int
    reps: int
    valid_reps: int


class PSRRecord(ContractModel):
    """IID probabilistic Sharpe against a zero per-period hurdle."""

    psr: float
    benchmark_sr: float


class DSRRecord(ContractModel):
    """Selection-corrected PSR over one verified complete training grid.

    The recorded attempts and the implied independent trials are different
    quantities. ``raw_attempted`` is the saved search size, ``available_trials``
    counts finite trial Sharpes, ``comparable_trials`` counts aligned return
    series, and ``effective_trials`` is the paper's average-correlation
    interpolation used in the hurdle. ``average_correlation`` is ``None`` for a
    single trial, where no pair exists.
    """

    dsr: float
    psr_vs_zero: float
    hurdle_annualised: float | None
    raw_attempted: int
    available_trials: int
    comparable_trials: int
    effective_trials: float
    average_correlation: float | None
    trial_sharpe_std_annualised: float | None
    method: Literal["average_correlation"]
    method_version: str
    assumptions: list[str]
    search_population: Literal["single_complete_grid"]
    selected_train_scope: str
    objective: str
    coverage: Literal["single_complete_grid_only"]
    unavailable: dict[str, str]


class DSROutcome(ContractModel):
    """The DSR result or its refusal, with the verified population beside it.

    ``population`` is present whenever the DSR reaches the verified search: it
    carries the raw, available and comparable counts and the exclusion reasons,
    even when the DSR itself is refused for an objective, size or trial reason.
    When the selected scope's own returns cannot be formed (for example a
    calendar gap), the outcome names that scope instead and no population is
    assembled. A caller never infers the search size from a ranking page or
    ``top_k``.
    """

    status: Literal["available", "unavailable"]
    method: Literal["deflated_sharpe"]
    result: DSRRecord | None = None
    unavailable: StatisticsUnavailable | None = None
    config: InferenceConfig
    population: SearchPopulation | None = None


class InferenceOutcome[T](ContractModel):
    """One inference with its own method, fixed settings and absent reason."""

    status: Literal["available", "unavailable"]
    method: Literal[
        "stationary_bootstrap_percentile", "normal_iid_psr", "deflated_sharpe"
    ]
    result: T | None = None
    unavailable: StatisticsUnavailable | None = None
    config: InferenceConfig


class InferenceSection(ContractModel):
    """Each inference is independently available or unavailable."""

    interval: InferenceOutcome[dict[str, JsonValue]] = Field(
        description=(
            "interval result keys: sharpe, lower, upper, confidence, block_size, "
            "reps and valid_reps. config carries the fixed seed, reps, block size "
            "and effective observations for the stationary bootstrap."
        )
    )
    psr: InferenceOutcome[dict[str, JsonValue]] = Field(
        description=(
            "psr result keys: psr and benchmark_sr. The benchmark is zero per "
            "period and the normal iid variance assumption is used; config "
            "carries the periodic Sharpe inputs."
        )
    )
    dsr: DSROutcome = Field(
        description=(
            "dsr result keys: dsr, psr_vs_zero, hurdle_annualised, "
            "raw_attempted, available_trials, comparable_trials, "
            "effective_trials, average_correlation, "
            "trial_sharpe_std_annualised, method, method_version, assumptions, "
            "search_population, selected_train_scope, objective, coverage and "
            "unavailable. effective_trials is the paper's average-correlation "
            "implied count, not raw_attempted. assumptions states the input and "
            "interpolation limits of that count. population carries the verified "
            "single-grid counts and exclusion reasons even when dsr is "
            "unavailable; its available_trials and comparable_trials are null "
            "when the refusal happened before any trial was evaluated, and that "
            "null is not a measured zero. A null annualised hurdle or trial "
            "dispersion has a "
            "reason in unavailable and guidance in metric_guidance. DSR is "
            "computed only for the selected training scope of a verified "
            "Sharpe-maximizing grid; test returns and other objectives are "
            "refused, and correlated trials can still make the correction "
            "conservative."
        )
    )
    limitations: list[str]


class StatisticsArtifact(ContractModel):
    """Derived immutable artifact identity, separate from the source bundle."""

    artifact_id: str
    artifact_type: Literal["statistics_analysis"]
    sha256: str
    path: str


class StatisticsAnalysisResponse(ContractModel):
    """Bounded analysis of one saved run/scope; no raw observations are returned."""

    success: Literal[True]
    schema_version: Literal[3]
    algorithm_version: str
    source: StatisticsSource
    settings: StatisticsSettings
    metric_guidance: dict[str, StatisticsUnavailable] = Field(
        description=(
            "For a null statistic, look up its result.unavailable reason code here "
            "for the next step and saved source. Includes nested trade groups, "
            "break-even metrics and trial dispersion. Frozen settings are inputs."
        )
    )
    # Descriptions are part of the advertised outputSchema so MCP clients can
    # interpret the bounded JSON objects without reading repository files.
    summary: StatisticsOutcome[dict[str, JsonValue]] = Field(
        description=(
            "Result keys: total_pnl is net P&L from original capital; "
            "observed_equity_change is last minus first observation and is not "
            "total_pnl. closed_trades are executed closed records; marked_trades "
            "include open positions at saved marks without invented exit costs. "
            "unavailable maps metric names to reason codes; null means unavailable."
        )
    )
    breakeven: StatisticsOutcome[dict[str, JsonValue]] = Field(
        description=(
            "Costs are the saved trade fee sum. Traded notional uses size_quote, "
            "entry_price, exit_price and status; open trades contribute entry "
            "notional only. annual_turnover and annual_cost_drag use capital when "
            "present; years is elapsed UTC time divided by 365.25 days, not "
            "periods_per_year. No slippage is estimated."
        )
    )
    inference: InferenceSection
    limitations: list[str]
    artifact: StatisticsArtifact | None = None


class StatisticsQueryError(ErrorResponse):
    """Expected failure with enough identity to choose another saved scope."""

    run_id: str | None = None
    scope: str | None = None
    available_scopes: list[str] = Field(default_factory=list)
    unavailable: StatisticsUnavailable | None = None
