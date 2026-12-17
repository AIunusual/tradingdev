"""Typed read contracts for single-run statistical analysis."""

from typing import Literal

from pydantic import ConfigDict, Field

from tradingdev.app.contracts.common import ContractModel, ErrorResponse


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
    net_pnl: float = Field(
        description="Sum of this group's already-net P&L; costs are not re-applied."
    )
    win_rate: float | None = Field(
        description="winning_trades / total_trades; null when the group is empty."
    )
    profit_factor: float | None = Field(
        description=(
            "Gross profit / gross loss. Null without trades, without losses "
            "(unbounded) or without a finite value; see unavailable."
        )
    )
    unavailable: dict[str, str] = Field(
        description="Metric name to reason code for each null field in this group."
    )


class PerformanceSummaryRecord(ContractModel):
    """Independent descriptive summary on the run's original capital basis.

    Values are recomputed from the saved observations with the run's frozen
    settings; they are not the engine's saved metrics. A null computed metric
    always has a reason code in ``unavailable`` and guidance in
    ``metric_guidance``. ``init_cash`` and ``periods_per_year`` are frozen
    inputs rather than computed metrics, so they may be null without a code.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    start: str
    end: str
    n_bars: int
    n_days: int = Field(
        description="UTC days with an observation; missing days are not filled."
    )
    n_months: int = Field(
        description="UTC months with an observation; missing months are not filled."
    )
    init_cash: float | None = Field(
        description=(
            "Original capital from the saved settings; null for volume mode, "
            "whose P&L baseline is 0."
        )
    )
    frequency: str
    periods_per_year: float | None = Field(
        description="Annualisation from the saved settings; null when absent."
    )
    risk_free_rate: float = Field(
        description=(
            "Annual risk-free rate from the saved settings, used only by "
            "sharpe_ratio as the per-day rate (1+r)^(1/periods_per_year)-1."
        )
    )
    total_pnl: float = Field(
        description=(
            "Net P&L from the original capital, including any loss before the "
            "first observation; costs are already included. Not the same as "
            "observed_equity_change."
        )
    )
    observed_equity_change: float = Field(
        description=(
            "Last minus first saved equity; excludes the move from original "
            "capital to the first observation and is not total_pnl."
        )
    )
    total_return: float | None = Field(
        description="total_pnl / init_cash; null for volume mode or no capital."
    )
    max_drawdown: float | None = Field(
        description=(
            "Largest peak-to-trough decline as a nonnegative fraction of the "
            "running peak, including the capital baseline."
        )
    )
    max_drawdown_amount: float
    daily_pnl_mean: float | None = Field(
        description=(
            "Mean UTC-day P&L over observed days with ddof=0; null when the "
            "declared frequency is coarser than daily or unrecognised."
        )
    )
    daily_pnl_std: float | None = Field(
        description="Standard deviation of the same UTC-day P&L with ddof=0."
    )
    monthly_pnl_mean: float | None = Field(
        description="Mean UTC-month P&L over observed months with ddof=0."
    )
    monthly_pnl_std: float | None = Field(
        description="Standard deviation of the same UTC-month P&L with ddof=0."
    )
    sharpe_ratio: float | None = Field(
        description=(
            "Annualised ratio of the mean daily excess return to its sample "
            "standard deviation (ddof=1), scaled by sqrt(periods_per_year). The "
            "daily excess return subtracts this run's risk_free_rate; compare "
            "with return_information_ratio, which does not."
        )
    )
    return_information_ratio: float | None = Field(
        description=(
            "Annualised ratio of the mean daily return to its sample standard "
            "deviation (ddof=1), scaled by sqrt(periods_per_year). It uses the "
            "same daily returns without subtracting the risk-free rate, so it "
            "differs from sharpe_ratio whenever risk_free_rate is not 0."
        )
    )
    closed_trades: TradeSummaryRecord = Field(
        description="Executed closed records only; open positions are excluded."
    )
    marked_trades: TradeSummaryRecord = Field(
        description=(
            "Every saved record, including open positions at their saved mark "
            "without invented exit costs."
        )
    )
    unavailable: dict[str, str] = Field(
        description=(
            "Reason code for each null computed metric; look the code up in "
            "metric_guidance for the next step and source. init_cash and "
            "periods_per_year are frozen inputs and may be null without a code."
        )
    )


class BreakevenSummaryRecord(ContractModel):
    """Break-even payoff and turnover from saved trade records only."""

    total_trades: int
    winning_trades: int
    losing_trades: int
    avg_win: float | None = Field(
        description="Mean P&L of winning records; null when there is no winner."
    )
    avg_loss: float | None = Field(
        description=(
            "Mean absolute P&L of losing records: losses are negated before "
            "averaging, so this is a positive magnitude. Null when there is no "
            "loser."
        )
    )
    payoff_ratio: float | None = Field(
        description=(
            "avg_win / avg_loss, both positive magnitudes; null when either "
            "side is absent."
        )
    )
    breakeven_win_rate: float | None = Field(
        description=(
            "Win rate whose expected payoff is zero, 1 / (1 + payoff_ratio); "
            "null when payoff_ratio is unavailable."
        )
    )
    win_rate: float | None
    win_rate_edge: float | None = Field(
        description="win_rate - breakeven_win_rate; null when either is absent."
    )
    years: float = Field(
        description=(
            "Elapsed UTC time between the first and last observation divided by "
            "365.25 days, not periods_per_year."
        )
    )
    traded_notional: float = Field(
        description=(
            "Sum of size_quote at entry and exit prices; open trades contribute "
            "entry notional only."
        )
    )
    annual_traded_notional: float
    annual_turnover: float | None = Field(
        description=(
            "annual_traded_notional / init_cash; null for volume mode, which has "
            "no capital basis."
        )
    )
    total_cost: float
    annual_cost: float
    cost_per_turnover: float | None = Field(
        description="total_cost / traded_notional; null when notional is not positive."
    )
    annual_cost_drag: float | None = Field(
        description="annual_cost / init_cash; null without a capital basis."
    )
    unavailable: dict[str, str] = Field(
        description="Metric name to reason code for each null field in this block."
    )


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

    sharpe: float = Field(
        description=(
            "Annualised point estimate of the same daily excess-return Sharpe "
            "reported by summary.sharpe_ratio."
        )
    )
    lower: float = Field(description="Lower percentile bound, annualised.")
    upper: float = Field(description="Upper percentile bound, annualised.")
    confidence: float
    block_size: int
    reps: int
    valid_reps: int = Field(
        description="Resamples that produced a finite Sharpe and entered the bounds."
    )


class PSRRecord(ContractModel):
    """IID probabilistic Sharpe against a zero per-period hurdle."""

    psr: float = Field(
        description=(
            "Probability that the true per-period Sharpe exceeds benchmark_sr, "
            "using the normal iid variance assumption."
        )
    )
    benchmark_sr: float = Field(
        description="Per-period benchmark Sharpe; always 0 in this analysis."
    )


class DSRRecord(ContractModel):
    """Selection-corrected PSR over a verified training search population."""

    dsr: float = Field(
        description=(
            "Deflated Sharpe probability for the selected training scope after "
            "correcting for the verified search size."
        )
    )
    psr_vs_zero: float = Field(
        description="Undeflated PSR against a zero per-period benchmark."
    )
    hurdle_annualised: float | None = Field(
        description=(
            "Annualised selection hurdle. Null when it overflows; the probability "
            "still uses the finite per-period hurdle."
        )
    )
    n_trials: int
    trial_sharpe_std_annualised: float | None
    trial_scope_count: int
    search_population: Literal["selected_training_scope"] = Field(
        description=(
            "The population is the selected training scope only, never a ranking "
            "page, top_k or test returns."
        )
    )
    unavailable: dict[str, str] = Field(
        description="Metric name to reason code for each null field in this block."
    )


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

    interval: InferenceOutcome[SharpeIntervalRecord] = Field(
        description=(
            "Stationary-bootstrap percentile interval for the daily excess-return "
            "Sharpe; config carries the fixed seed, reps, block size and effective "
            "observations."
        )
    )
    psr: InferenceOutcome[PSRRecord] = Field(
        description=(
            "Probabilistic Sharpe against a zero per-period benchmark under the "
            "normal iid assumption; config carries the periodic Sharpe inputs."
        )
    )
    dsr: InferenceOutcome[DSRRecord] = Field(
        description=(
            "Deflated Sharpe for the selected training scope of one verified "
            "optimization record, using the recorded attempt count as the trial "
            "count. A null hurdle or trial dispersion has a reason in unavailable "
            "and guidance in metric_guidance. Test returns and training scopes "
            "other than the selected one are refused, and correlated trials can "
            "still bias the correction."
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
    schema_version: Literal[2]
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
    # interpret the bounded result objects without reading repository files.
    summary: StatisticsOutcome[PerformanceSummaryRecord] = Field(
        description=(
            "Descriptive summary recomputed from the saved observations on the "
            "original capital basis. A null computed metric keeps its reason in "
            "the block's unavailable map; the frozen inputs init_cash and "
            "periods_per_year may be null without one. These are not the "
            "engine's saved metrics."
        )
    )
    breakeven: StatisticsOutcome[BreakevenSummaryRecord] = Field(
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
