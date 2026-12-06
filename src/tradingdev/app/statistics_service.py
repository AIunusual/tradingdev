"""Statistical analysis of one validated saved run/scope.

This service reads immutable performance artifacts through
:class:`TradeHistoryService`; it never executes a strategy, downloads market
data, changes stored metrics, or rebuilds statistics from paged display output.
All figures are derived from the same verified snapshot, with the run's frozen
capital, mode, calendar and inference settings.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from collections import Counter
from contextlib import suppress
from dataclasses import asdict, dataclass
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import pandas as pd
from pydantic import ValidationError

from tradingdev.adapters.storage.filesystem import (
    WorkspacePaths,
    sha256_file,
)
from tradingdev.adapters.storage.sqlite import SQLiteStore, get_sqlite_store
from tradingdev.app.contracts.statistics import BreakevenSummaryRecord
from tradingdev.app.trade_history_service import HistoryReadError, TradeHistoryService
from tradingdev.domain.execution import ManifestError
from tradingdev.domain.optimization.selection import SearchPopulation
from tradingdev.domain.performance.sampling import (
    bar_duration_ns,
    daily_observation_unavailable_reason,
)
from tradingdev.domain.research_evidence_values import digest
from tradingdev.domain.research_scope import verify_optimization_selection
from tradingdev.domain.statistics.breakeven import summarize_breakeven
from tradingdev.domain.statistics.performance import (
    daily_excess_returns,
    summarize_performance,
)
from tradingdev.domain.statistics.sharpe import (
    MIN_BOOTSTRAP_OBSERVATIONS,
    IntervalUnavailable,
    deflated_sharpe_ratio_with_effective_trials,
    probabilistic_sharpe_ratio,
    sharpe_interval_outcome,
)
from tradingdev.domain.statistics.trials import (
    MAX_TRIAL_COUNT,
    EffectiveTrialsUnavailable,
    estimate_effective_trials,
)

if TYPE_CHECKING:
    from pydantic import JsonValue

    from tradingdev.app.trade_history_service import (
        LoadedHistoryRun,
        LoadedHistoryScope,
    )
    from tradingdev.domain.execution import ExecutionManifest
    from tradingdev.domain.performance.artifacts import (
        OptimizationSelection,
        PerformanceBundle,
    )
    from tradingdev.domain.statistics.breakeven import BreakevenSummary

ALGORITHM_VERSION = "statistics-analysis-v2"
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20261125
BOOTSTRAP_CONFIDENCE = 0.95
ARTIFACT_TYPE = "statistics_analysis"

_LIMITATIONS = (
    "Square-root annualisation does not remove serial dependence or compounding "
    "effects from Sharpe ratios.",
    "PSR uses the iid asymptotic variance; serial correlation can invalidate it.",
    "DSR uses the average-correlation implied trial count of one verified "
    "complete grid. Manual searches across runs, unrecorded trials and partial "
    "searches are not covered, and the iid-return assumption is unchanged.",
    "The implied trial count measures linear dependence between trial returns, "
    "not the number of common factors; block-correlated searches can be "
    "over-corrected and therefore conservative.",
    "DSR is limited to a Sharpe-maximizing selected training scope. Test "
    "returns, other training scopes and non-Sharpe selection objectives are "
    "refused rather than relabelled.",
    "Repeatedly inspecting a holdout interval and selecting strategies from it "
    "is a separate selection procedure that this analysis does not record.",
    "Bootstrap intervals are descriptive resamples, not nominal-coverage "
    "guarantees; block-size sensitivity is not measured here.",
    "Missing calendar periods are never filled; inference is refused when "
    "timestamps do not follow the declared fixed bar cadence.",
    "Historical open positions keep their saved mark; no exit fill or cost is "
    "invented for them.",
)

_RETRY_OBSERVATION_SCOPE = (
    "Retry analyze_run_statistics for this run with a scope from "
    "available_scopes (CLI: --scope). If none are listed, choose a run "
    "with saved observations."
)
_NEXT = {
    "run_not_found": (
        "Check the selected workspace (CLI: --workspace). Use list_runs if "
        "available, or ask the workspace operator for a saved run ID, then "
        "retry with that ID (CLI: --run-id)."
    ),
    "fold_summary_unsupported": _RETRY_OBSERVATION_SCOPE,
    "unknown_history_scope": _RETRY_OBSERVATION_SCOPE,
    "performance_artifact_busy": (
        "If this run is still publishing, wait and retry. If its publisher stopped, "
        "choose a published run or ask the workspace operator to verify and recover "
        "the interrupted publication."
    ),
    "performance_artifact_unavailable": (
        "Choose a published run with both performance and observation artifacts, "
        "or restore the missing original artifact and its registration from backup."
    ),
    "performance_artifact_invalid": (
        "Check the performance or observation artifact named in the error. "
        "Restore its matching original file and registration from backup, "
        "or choose another verified run."
    ),
    "execution_manifest_invalid": (
        "Check the original execution manifest against the run's recorded "
        "manifest hash and any artifact registration, or choose another verified run."
    ),
    "research_evidence_invalid": (
        "Check the saved research evidence against its parent job, run manifest "
        "and scopes. Restore matching originals from backup, or choose another "
        "verified run."
    ),
    "parameters_unavailable": (
        "Choose a saved scope whose parameters can be verified against the "
        "execution manifest, or select another verified run."
    ),
    "statistics_artifact_failed": (
        "Check the publication error and the file or registry it identifies. "
        "After resolving the error, retry the same run and scope with artifact "
        "saving enabled. Omit saving to read the analysis alone."
    ),
    "settings_unavailable": (
        "Use a run with a complete frozen settings record; do not apply current "
        "policy defaults to historical results."
    ),
    "missing_annualization": (
        "Use a saved run with periods_per_year recorded by its execution config."
    ),
    "missing_risk_free_rate": (
        "Use a saved run with its risk-free rate recorded by the metric producer."
    ),
    "missing_frequency": (
        "Use a saved run with its declared bar frequency in frozen settings."
    ),
    "timestamps_unavailable": (
        "Use a saved scope with recorded UTC timestamps for calendar analysis."
    ),
    "observation_gap_unsupported": (
        "Use a complete fixed-cadence saved run, or define a gap-aware inference "
        "method before interpreting this series."
    ),
    "bar_cadence_unknown": (
        "Use a run with a fixed, parseable bar frequency such as 1h or 1d."
    ),
    "not_applicable": (
        "Use a signal-mode account-equity scope for return-based statistics; "
        "volume-mode cumulative P&L has no capital-relative return."
    ),
    "insufficient_observations": (
        "Save a longer run; the bootstrap requires at least "
        f"{MIN_BOOTSTRAP_OBSERVATIONS} observed periods."
    ),
    "undefined_statistic": (
        "Inspect the saved equity series; a zero-dispersion return sample has "
        "no Sharpe ratio."
    ),
    "no_valid_resample": (
        "Inspect the saved returns and try an explicit block size; no bootstrap "
        "draw produced a defined statistic."
    ),
    "not_selected_training_scope": (
        "Analyze the selected training scope; a test scope never inherits the "
        "training search hurdle."
    ),
    "search_evidence_incomplete": (
        "Use a published optimization with complete same-basis trial Sharpes and "
        "a verified raw attempt count."
    ),
    "search_population_unverifiable": (
        "Use a run whose execution manifest and complete optimization grid can be "
        "verified against its saved scopes; a legacy bundle without that manifest "
        "cannot fix the search population."
    ),
    "search_population_incomplete": (
        "Use a run whose saved trial scopes match every recorded grid attempt; "
        "the search population must be complete before its independence can be "
        "estimated."
    ),
    "objective_not_sharpe": (
        "Analyze a grid whose recorded objective is Sharpe maximization. A "
        "selection by another metric or direction does not make the expected "
        "maximum Sharpe the right hurdle."
    ),
    "selection_not_max_sharpe": (
        "Use a grid that selects the highest Sharpe. Minimizing Sharpe is a "
        "different selection procedure and does not match the expected-maximum "
        "hurdle."
    ),
    "search_population_too_large": (
        f"Use a search with at most {MAX_TRIAL_COUNT} recorded attempts, or "
        "analyze a smaller complete grid."
    ),
    "search_exceeds_observations": (
        "Use a longer training period or a smaller grid; more trials than common "
        "daily observations makes the average correlation overfit."
    ),
    "undefined_trial_sharpe": (
        "Inspect the trial's saved equity series; a zero-dispersion or "
        "single-observation trial has no Sharpe ratio to place in the search."
    ),
    "saved_sharpe_missing": (
        "The saved trial has no finite sharpe_ratio, so it did not enter the "
        "selection. Re-publish the optimization or inspect the saved trial "
        "metrics; the DSR population must match the selection."
    ),
    "unaligned_trial_returns": (
        "Use trials saved on the same observation grid as the selected training "
        "scope; correlations require aligned return series."
    ),
    "constant_trial_returns": (
        "Inspect the trial's saved returns; a constant series has no defined "
        "correlation with the other trials."
    ),
    "undefined_correlation": (
        "Inspect the saved trial returns; the correlation matrix has a "
        "non-finite entry, so independence cannot be estimated."
    ),
    "trial_basis_differs": (
        "Inspect the frozen mode, capital, frequency, annualization, risk-free "
        "rate and return_std_ddof of the training trials; all must agree."
    ),
    "unsupported_return_std_ddof": (
        "Use the recorded ddof=1 return basis or define a matching inference method."
    ),
    "inference_error": (
        "Inspect the saved observations and settings; the statistical function "
        "rejected the derived inputs."
    ),
    "insufficient_time_range": (
        "Use a scope with at least two distinct observation timestamps."
    ),
    "no_trades": (
        "This group has no trades. Inspect a scope with trades; a break-even "
        "win rate needs both winning and losing trades."
    ),
    "no_decisive_trades": (
        "All trades broke even. Inspect a scope with profitable or losing trades; "
        "the break-even threshold needs both."
    ),
    "no_winning_trades": (
        "Inspect a scope containing profitable trades; the payoff ratio and "
        "break-even threshold need both wins and losses."
    ),
    "no_losing_trades": (
        "Inspect a scope containing losing trades; the payoff ratio and "
        "break-even threshold need both wins and losses."
    ),
    "zero_traded_notional": (
        "Inspect recorded trade sizes; cost per turnover needs positive traded "
        "notional."
    ),
    "no_capital_basis": (
        "Use a signal-mode scope with recorded initial capital for "
        "capital-relative turnover or cost drag."
    ),
    "nonpositive_capital": (
        "Inspect the saved equity path for a nonpositive capital base before "
        "interpreting relative returns."
    ),
    "insufficient_data": (
        "Use a scope with at least two observed daily periods to estimate a "
        "return ratio."
    ),
    "unknown_bar_frequency": (
        "Inspect the frozen bar frequency; use a scope with a recognized fixed "
        "duration."
    ),
    "unsupported_daily_sampling": (
        "Use a scope with recorded bars no coarser than one day to derive daily "
        "observations."
    ),
    "zero_denominator": (
        "Inspect the ratio's denominator: gross losses for profit factor or daily "
        "return dispersion for a return ratio."
    ),
    "unbounded": (
        "Inspect gross losses for profit factor or daily return dispersion for a "
        "return ratio; the ratio has no finite value."
    ),
    "insufficient_trials": (
        "Inspect a search with at least two same-basis training trials to "
        "estimate their Sharpe dispersion."
    ),
    "annualised_hurdle_overflow": (
        "Inspect the annualised training trial Sharpe dispersion and trial count. "
        "The DSR probability uses the finite per-period hurdle."
    ),
    "non_finite_result": (
        "Inspect the saved trade sizes, prices and fees; the derived break-even "
        "figures exceed the finite numeric range."
    ),
    "invalid_equity": ("Use a saved scope with finite, aligned equity observations."),
}


@dataclass(frozen=True)
class _Settings:
    init_cash: float | None
    mode: str
    frequency: str
    periods_per_year: float | None
    risk_free_rate: float | None
    period_pnl_ddof: int
    return_std_ddof: int | None
    complete: bool
    missing_fields: tuple[str, ...]

    @property
    def capital_basis(self) -> str:
        return "account_equity" if self.mode == "signal" else "cumulative_pnl"

    def contract(self) -> dict[str, Any]:
        return {
            "capital_basis": self.capital_basis,
            "init_cash": self.init_cash,
            "mode": self.mode,
            "frequency": self.frequency,
            "periods_per_year": self.periods_per_year,
            "risk_free_rate": self.risk_free_rate,
            "period_pnl_ddof": self.period_pnl_ddof,
            "return_std_ddof": self.return_std_ddof,
            "missing_periods": "not_filled",
            "calendar_timezone": "UTC",
            "gap_policy": "exact_declared_bar_cadence",
            "terminal_close_policy": "saved_as_executed",
            "settings_complete": self.complete,
        }


class StatisticsService:
    """One bounded analysis entry point shared by MCP, CLI and artifacts."""

    def __init__(
        self,
        *,
        workspace: WorkspacePaths | None = None,
        store: SQLiteStore | None = None,
        history: TradeHistoryService | None = None,
    ) -> None:
        self._workspace = workspace or WorkspacePaths()
        self._store = store or get_sqlite_store(self._workspace)
        self._history = history or TradeHistoryService(
            workspace=self._workspace, store=self._store
        )

    def analyze(
        self, run_id: str, scope: str | None = None, *, save_artifact: bool = False
    ) -> dict[str, Any]:
        """Analyze one saved run/scope from a single integrity-checked snapshot."""
        try:
            loaded = self._history.load_run(run_id)
            selected = self._history.select_scope(
                loaded,
                loaded.performance.default_scope if scope is None else scope,
            )
        except HistoryReadError as exc:
            if exc.code == "scope_has_no_observations":
                exc = HistoryReadError(
                    "fold_summary_unsupported",
                    "Fold summaries are descriptive aggregates without observations",
                    exc.available_scopes,
                )
            return _query_error(exc, run_id, scope)
        if selected.performance.kind != "backtest":
            return _query_error(
                HistoryReadError(
                    "fold_summary_unsupported",
                    "Fold summaries are descriptive aggregates without observations",
                    list(loaded.observations.scopes),
                ),
                run_id,
                scope,
            )
        source_hash = _source_hash(loaded, selected)
        source_label = f"{run_id}:{selected.scope_id}@{source_hash[:12]}"
        settings = _read_settings(selected)
        source = {
            "run_id": run_id,
            "scope": selected.scope_id,
            "kind": selected.performance.kind,
            "split": selected.performance.split,
            "mode": selected.performance.mode,
            "manifest_hash": loaded.performance.manifest_hash,
            "dataset_id": selected.run.get("dataset_id"),
            "source_hash": source_hash,
            "selected_train_scope": loaded.performance.selected_train_scope,
            "definition_ids": sorted(loaded.performance.definitions),
        }

        summary = self._summary(selected, settings, source_label)
        breakeven = self._breakeven(selected, settings, source_label)
        inference = self._inference(
            loaded, selected, settings, source_hash, source_label
        )
        payload: dict[str, Any] = {
            "success": True,
            "schema_version": 3,
            "algorithm_version": ALGORITHM_VERSION,
            "source": source,
            "settings": settings.contract(),
            "metric_guidance": _metric_guidance(
                summary, breakeven, inference, source_label
            ),
            "summary": summary,
            "breakeven": breakeven,
            "inference": inference,
            "limitations": list(_LIMITATIONS),
            "artifact": None,
        }
        if save_artifact:
            try:
                payload["artifact"] = self._publish_artifact(payload)
            except (OSError, ValueError, sqlite3.Error) as exc:
                return _query_error(
                    HistoryReadError(
                        "statistics_artifact_failed",
                        f"Could not publish the derived artifact: {exc}",
                    ),
                    run_id,
                    scope,
                )
        return payload

    @staticmethod
    def _summary(
        scope: LoadedHistoryScope, settings: _Settings, source: str
    ) -> dict[str, Any]:
        problem = _summary_problem(scope, settings, source)
        if problem is not None:
            return _outcome("unavailable", unavailable=problem)
        observations = scope.observations
        assert settings.risk_free_rate is not None
        assert settings.frequency is not None
        assert observations.timestamps is not None
        try:
            result = summarize_performance(
                _equity_values(scope),
                observations.timestamps,
                observations.trades,
                init_cash=settings.init_cash,
                frequency=settings.frequency,
                periods_per_year=settings.periods_per_year,
                risk_free_rate=settings.risk_free_rate,
            )
        except ValueError as exc:
            return _outcome(
                "unavailable",
                unavailable=_unavailable("invalid_equity", source, str(exc)),
            )
        record: dict[str, Any] = {
            "start": result.start.isoformat(),
            "end": result.end.isoformat(),
            "n_bars": result.n_bars,
            "n_days": result.n_days,
            "n_months": result.n_months,
            "init_cash": result.init_cash,
            "frequency": result.frequency,
            "periods_per_year": result.periods_per_year,
            "risk_free_rate": result.risk_free_rate,
            "total_pnl": result.total_pnl,
            "observed_equity_change": result.observed_equity_change,
            "total_return": result.total_return,
            "max_drawdown": result.max_drawdown,
            "max_drawdown_amount": result.max_drawdown_amount,
            "daily_pnl_mean": result.daily_pnl_mean,
            "daily_pnl_std": result.daily_pnl_std,
            "monthly_pnl_mean": result.monthly_pnl_mean,
            "monthly_pnl_std": result.monthly_pnl_std,
            "sharpe_ratio": result.sharpe_ratio,
            "return_information_ratio": result.return_information_ratio,
            "closed_trades": _trade_record(result.closed_trades),
            "marked_trades": _trade_record(result.marked_trades),
            "unavailable": dict(result.unavailable),
        }
        if (
            settings.mode == "signal"
            and settings.periods_per_year is not None
            and settings.return_std_ddof != 1
        ):
            for name in ("sharpe_ratio", "return_information_ratio"):
                record["unavailable"][name] = "unsupported_return_std_ddof"
                record[name] = None
        return _outcome("available", result=record)

    @staticmethod
    def _breakeven(
        scope: LoadedHistoryScope, settings: _Settings, source: str
    ) -> dict[str, Any]:
        observations = scope.observations
        if observations.timestamps is None or len(observations.timestamps) < 2:
            return _outcome(
                "unavailable",
                unavailable=_unavailable("insufficient_time_range", source),
            )
        try:
            result = summarize_breakeven(
                observations.trades,
                start=observations.timestamps[0],
                end=observations.timestamps[-1],
                capital=settings.init_cash,
            )
        except ValueError as exc:
            return _outcome(
                "unavailable",
                unavailable=_unavailable("invalid_equity", source, str(exc)),
            )
        try:
            record = BreakevenSummaryRecord.model_validate(
                asdict(result) | {"unavailable": _breakeven_reasons(result)}
            )
        except ValidationError as exc:
            if any(error["type"] != "finite_number" for error in exc.errors()):
                raise
            return _outcome(
                "unavailable", unavailable=_unavailable("non_finite_result", source)
            )
        return _outcome("available", result=record.model_dump(mode="json"))

    def _inference(
        self,
        loaded: LoadedHistoryRun,
        scope: LoadedHistoryScope,
        settings: _Settings,
        source_hash: str,
        source: str,
    ) -> dict[str, Any]:
        returns, returns_problem = _daily_returns(scope, settings, source)
        config = {
            "algorithm_version": ALGORITHM_VERSION,
            "seed": BOOTSTRAP_SEED,
            "reps": BOOTSTRAP_REPS,
            "block_size": "auto",
            "effective_observations": len(returns),
            "frequency": "daily",
            "periods_per_year": settings.periods_per_year,
            "risk_free_rate": settings.risk_free_rate,
            "source_hash": source_hash,
            "scope": scope.scope_id,
            "source": source,
        }
        interval: dict[str, Any]
        psr: dict[str, Any]
        dsr: dict[str, Any]
        if returns_problem is not None:
            interval = _outcome(
                "unavailable",
                unavailable=returns_problem,
                method="stationary_bootstrap_percentile",
                config=config,
            )
            psr = _outcome(
                "unavailable",
                unavailable=returns_problem,
                method="normal_iid_psr",
                config=config,
            )
            dsr = {
                "status": "unavailable",
                "method": "deflated_sharpe",
                "result": None,
                "unavailable": returns_problem,
                "config": config,
                "population": None,
            }
            return {
                "interval": interval,
                "psr": psr,
                "dsr": dsr,
                "limitations": list(_LIMITATIONS),
            }

        assert settings.periods_per_year is not None
        try:
            outcome = sharpe_interval_outcome(
                returns,
                periods_per_year=settings.periods_per_year,
                confidence=BOOTSTRAP_CONFIDENCE,
                reps=BOOTSTRAP_REPS,
                seed=BOOTSTRAP_SEED,
            )
        except ValueError as exc:
            interval = _outcome(
                "unavailable",
                unavailable=_unavailable("inference_error", source, str(exc)),
                method="stationary_bootstrap_percentile",
                config=config,
            )
        else:
            if isinstance(outcome, IntervalUnavailable):
                reason = str(outcome.reason)
                interval = _outcome(
                    "unavailable",
                    unavailable=_unavailable(reason, source, outcome.message),
                    method="stationary_bootstrap_percentile",
                    config=config,
                )
            else:
                interval = _outcome(
                    "available",
                    result={
                        "sharpe": outcome.sharpe,
                        "lower": outcome.lower,
                        "upper": outcome.upper,
                        "confidence": outcome.confidence,
                        "block_size": outcome.block_size,
                        "reps": outcome.reps,
                        "valid_reps": outcome.valid_reps,
                    },
                    method="stationary_bootstrap_percentile",
                    config=config,
                )

        psr_problem: dict[str, Any] | None
        try:
            probability = probabilistic_sharpe_ratio(returns, benchmark_sr=0.0)
        except ValueError as exc:
            psr_problem = _unavailable("inference_error", source, str(exc))
        else:
            psr_problem = (
                None
                if probability is not None
                else _unavailable("undefined_statistic", source)
            )
        psr = (
            _outcome(
                "available",
                result={"psr": probability, "benchmark_sr": 0.0},
                method="normal_iid_psr",
                config=config,
            )
            if psr_problem is None
            else _outcome(
                "unavailable",
                unavailable=psr_problem,
                method="normal_iid_psr",
                config=config,
            )
        )

        dsr_problem, dsr_result, population = self._dsr(
            loaded, scope, settings, returns, source_hash, source
        )
        dsr = {
            "status": "unavailable" if dsr_problem is not None else "available",
            "method": "deflated_sharpe",
            "result": dsr_result,
            "unavailable": dsr_problem,
            "config": config,
            "population": (
                population.model_dump(mode="json") if population is not None else None
            ),
        }
        return {
            "interval": interval,
            "psr": psr,
            "dsr": dsr,
            "limitations": list(_LIMITATIONS),
        }

    def _dsr(
        self,
        loaded: LoadedHistoryRun,
        scope: LoadedHistoryScope,
        settings: _Settings,
        returns: pd.Series[float],
        source_hash: str,
        source: str,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, SearchPopulation | None]:
        """Deflate the selected training Sharpe over its verified search.

        The population is fixed by the verified optimization manifest and the
        complete grid, not by a ranking page or ``top_k``. Every recorded trial
        must supply a finite Sharpe on the same aligned observation grid before
        independence is estimated; a missing or uncomparable trial keeps its
        count and reason in the population and refuses the DSR rather than
        treating the unknown as zero or one.
        """
        bundle = loaded.performance
        selected = bundle.selected_train_scope
        if selected is None or scope.scope_id != selected:
            return _unavailable("not_selected_training_scope", source), None, None
        manifest = loaded.manifest
        if manifest is None or manifest.optimization is None:
            return (
                _unavailable(
                    "search_population_unverifiable",
                    source,
                    "no verified optimization manifest",
                ),
                None,
                None,
            )
        try:
            selection = verify_optimization_selection(manifest, bundle)
        except (ManifestError, ValueError) as exc:
            return (
                _unavailable("search_evidence_incomplete", source, str(exc)),
                None,
                None,
            )
        if selection is None:
            return (
                _unavailable(
                    "search_evidence_incomplete", source, "no selection record"
                ),
                None,
                None,
            )
        trial_ids = sorted(
            (
                key
                for key, value in bundle.scopes.items()
                if key.startswith("trial/")
                and key.endswith("/train")
                and value.kind == "backtest"
            ),
            key=_trial_position,
        )
        refusal: tuple[str, str] | None = None
        if selection.objective != "sharpe_ratio":
            refusal = ("objective_not_sharpe", selection.objective)
        elif selection.direction != "maximize":
            refusal = (
                "selection_not_max_sharpe",
                f"{selection.objective} ({selection.direction})",
            )
        elif selection.raw_attempted > MAX_TRIAL_COUNT:
            refusal = (
                "search_population_too_large",
                f"{selection.raw_attempted} attempts exceed {MAX_TRIAL_COUNT}",
            )
        if refusal is not None:
            population = _search_population(
                manifest,
                selection,
                bundle,
                source_hash,
                trial_ids,
                available=None,
                comparable=None,
                excluded={"not_evaluated": len(trial_ids)},
            )
            return _unavailable(refusal[0], source, refusal[1]), None, population
        assert settings.periods_per_year is not None
        assert settings.risk_free_rate is not None
        trial_sharpes: list[float] = []
        trial_returns: list[pd.Series[float]] = []
        excluded: Counter[str] = Counter()
        first_problem: tuple[str, str] | None = None
        available = 0
        for trial_id in trial_ids:
            try:
                trial = self._history.select_scope(loaded, trial_id)
            except HistoryReadError as exc:
                excluded["unreadable_trial"] += 1
                first_problem = first_problem or (
                    "search_evidence_incomplete",
                    f"{trial_id}: {exc.code}: {exc}",
                )
                continue
            saved = trial.performance.values.get(selection.objective)
            if saved is None or isinstance(saved, bool):
                # A null saved objective never entered the selection. Its
                # equity may still yield a finite Sharpe, but including that
                # recomputation would make the DSR population disagree with
                # the selection it is supposed to deflate.
                excluded["saved_sharpe_missing"] += 1
                first_problem = first_problem or ("saved_sharpe_missing", trial_id)
                continue
            available += 1
            if _read_settings(trial) != settings:
                excluded["settings_differ"] += 1
                first_problem = first_problem or ("trial_basis_differs", trial_id)
                continue
            observations = trial.observations
            if observations.timestamps is None or not observations.timestamps:
                excluded["timestamps_unavailable"] += 1
                first_problem = first_problem or (
                    "timestamps_unavailable",
                    f"{trial_id} has no timestamps",
                )
                continue
            trial_gap = _gap_reason(observations.timestamps, settings.frequency)
            if trial_gap is not None:
                excluded[trial_gap] += 1
                first_problem = first_problem or (trial_gap, trial_id)
                continue
            try:
                summary = summarize_performance(
                    _equity_values(trial),
                    observations.timestamps,
                    observations.trades,
                    init_cash=settings.init_cash,
                    frequency=settings.frequency,
                    periods_per_year=settings.periods_per_year,
                    risk_free_rate=settings.risk_free_rate,
                )
            except ValueError as exc:
                excluded["invalid_equity"] += 1
                first_problem = first_problem or (
                    "invalid_equity",
                    f"{trial_id}: {exc}",
                )
                continue
            if summary.sharpe_ratio is None or not math.isfinite(summary.sharpe_ratio):
                excluded["undefined_trial_sharpe"] += 1
                first_problem = first_problem or ("undefined_trial_sharpe", trial_id)
                continue
            trial_returns_series, problem = _daily_returns(trial, settings, trial_id)
            if problem is not None:
                reason = str(problem["reason"])
                excluded[reason] += 1
                first_problem = first_problem or (
                    reason,
                    f"{trial_id}: {problem.get('detail')}",
                )
                continue
            if not trial_returns_series.index.equals(returns.index):
                excluded["unaligned_trial_returns"] += 1
                first_problem = first_problem or ("unaligned_trial_returns", trial_id)
                continue
            trial_sharpes.append(summary.sharpe_ratio)
            trial_returns.append(trial_returns_series)
        population = _search_population(
            manifest,
            selection,
            bundle,
            source_hash,
            trial_ids,
            available=available,
            comparable=len(trial_returns),
            excluded={key: excluded[key] for key in sorted(excluded)},
        )
        if first_problem is not None:
            return (
                _unavailable(first_problem[0], source, first_problem[1]),
                None,
                population,
            )
        try:
            estimate = estimate_effective_trials(
                trial_returns, raw_attempted=selection.raw_attempted
            )
        except ValueError as exc:
            return _unavailable("inference_error", source, str(exc)), None, population
        if isinstance(estimate, EffectiveTrialsUnavailable):
            return (
                _unavailable(
                    _estimate_reason(estimate.reason), source, estimate.detail
                ),
                None,
                population,
            )
        try:
            result = deflated_sharpe_ratio_with_effective_trials(
                returns,
                trial_sharpes,
                periods_per_year=settings.periods_per_year,
                raw_attempted=selection.raw_attempted,
                effective_trials=estimate.effective_trials,
            )
        except ValueError as exc:
            return _unavailable("inference_error", source, str(exc)), None, population
        if result is None:
            return _unavailable("undefined_statistic", source), None, population
        hurdle = _finite_or_none(result.hurdle_annualised)
        unavailable = {}
        if hurdle is None:
            unavailable["hurdle_annualised"] = "annualised_hurdle_overflow"
        if result.trial_sharpe_std_annualised is None:
            unavailable["trial_sharpe_std_annualised"] = "insufficient_trials"
        if estimate.average_correlation is None:
            unavailable["average_correlation"] = "insufficient_trials"
        return (
            None,
            {
                "dsr": result.dsr,
                "psr_vs_zero": result.psr_vs_zero,
                "hurdle_annualised": hurdle,
                "raw_attempted": result.raw_attempted,
                "available_trials": available,
                "comparable_trials": estimate.comparable_trials,
                "effective_trials": result.effective_trials,
                "average_correlation": estimate.average_correlation,
                "trial_sharpe_std_annualised": result.trial_sharpe_std_annualised,
                "method": estimate.method,
                "method_version": estimate.method_version,
                "assumptions": list(estimate.assumptions),
                "search_population": "single_complete_grid",
                "selected_train_scope": selection.selected_train_scope,
                "objective": selection.objective,
                "coverage": "single_complete_grid_only",
                "unavailable": unavailable,
            },
            population,
        )

    def _publish_artifact(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Publish a content-addressed, immutable Markdown analysis artifact."""
        content = _render_artifact(payload).encode("utf-8")
        digest = hashlib.sha256(content).hexdigest()
        run_id = str(payload["source"]["run_id"])
        artifact_id = f"{run_id}:{ARTIFACT_TYPE}:{digest[:16]}"
        path = self._workspace.runs / run_id / ARTIFACT_TYPE / f"{digest[:16]}.md"
        if path.is_symlink() or not path.resolve().is_relative_to(self._workspace.root):
            raise ValueError("Analysis artifact path leaves the workspace")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                # A concurrent publisher's file is verified below.
                with suppress(FileExistsError):
                    os.link(stream.name, path)
        if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            raise ValueError("Existing analysis artifact differs")
        existing = self._store.get_artifact(artifact_id)
        if existing is not None and (
            existing["path"] != str(path) or existing["sha256"] != digest
        ):
            raise ValueError("Registered analysis artifact identity differs")
        self._store.create_artifact(
            artifact_id=artifact_id,
            run_id=run_id,
            artifact_type=ARTIFACT_TYPE,
            path=path,
            sha256=digest,
            metadata={
                "algorithm_version": ALGORITHM_VERSION,
                "source_hash": payload["source"]["source_hash"],
                "scope": payload["source"]["scope"],
            },
        )
        return {
            "artifact_id": artifact_id,
            "artifact_type": ARTIFACT_TYPE,
            "sha256": digest,
            "path": str(path),
        }


def _read_settings(scope: LoadedHistoryScope) -> _Settings:
    """Read the producer's frozen settings; never substitute policy defaults."""
    metadata = scope.performance.metadata
    raw = metadata.get("settings")
    settings: dict[str, JsonValue] = raw if isinstance(raw, dict) else {}
    missing = [key for key in ("frequency", "risk_free_rate") if key not in settings]
    periods_raw = settings.get("periods_per_year")
    periods = _finite_or_none(periods_raw)
    if "periods_per_year" not in settings or (
        periods_raw is not None and (periods is None or periods <= 0)
    ):
        periods = None
        missing.append("periods_per_year")
    risk_free = _finite_or_none(settings.get("risk_free_rate"))
    if risk_free is None and "risk_free_rate" not in missing:
        missing.append("risk_free_rate")
    frequency = settings.get("frequency")
    if not isinstance(frequency, str) or not frequency:
        frequency = ""
    ddof = settings.get("return_std_ddof")
    return _Settings(
        init_cash=scope.observations.init_cash,
        mode=scope.performance.mode,
        frequency=frequency,
        periods_per_year=periods,
        risk_free_rate=risk_free,
        period_pnl_ddof=0,
        return_std_ddof=ddof if type(ddof) is int else None,
        complete=not missing,
        missing_fields=tuple(missing),
    )


def _summary_problem(
    scope: LoadedHistoryScope, settings: _Settings, source: str
) -> dict[str, Any] | None:
    observations = scope.observations
    if {"risk_free_rate", "frequency"} & set(settings.missing_fields):
        fields = ", ".join(settings.missing_fields)
        reason = (
            "missing_risk_free_rate"
            if "risk_free_rate" in settings.missing_fields
            else "missing_frequency"
        )
        return _unavailable(reason, source, f"missing frozen settings: {fields}")
    if observations.timestamps is None or not observations.timestamps:
        return _unavailable("timestamps_unavailable", source)
    if settings.mode == "signal" and (
        settings.init_cash is None
        or settings.init_cash <= 0
        or not math.isfinite(settings.init_cash)
    ):
        return _unavailable(
            "settings_unavailable", source, "signal mode needs init_cash"
        )
    return None


def _daily_returns(
    scope: LoadedHistoryScope, settings: _Settings, source: str
) -> tuple[pd.Series[float], dict[str, Any] | None]:
    problem = _summary_problem(scope, settings, source)
    if problem is not None:
        return pd.Series(dtype="float64"), problem
    assert settings.frequency is not None
    assert settings.risk_free_rate is not None
    if settings.mode != "signal" or settings.init_cash is None:
        return pd.Series(dtype="float64"), _unavailable("not_applicable", source)
    if settings.periods_per_year is None:
        return pd.Series(dtype="float64"), _unavailable("missing_annualization", source)
    if settings.return_std_ddof != 1:
        return pd.Series(dtype="float64"), _unavailable(
            "unsupported_return_std_ddof", source
        )
    observations = scope.observations
    assert observations.timestamps is not None
    gap = _gap_reason(observations.timestamps, settings.frequency)
    if gap is not None:
        return pd.Series(dtype="float64"), _unavailable(gap, source)
    try:
        returns = daily_excess_returns(
            _equity_values(scope),
            observations.timestamps,
            init_cash=settings.init_cash,
            periods_per_year=settings.periods_per_year,
            risk_free_rate=settings.risk_free_rate,
        )
    except ValueError as exc:
        return pd.Series(dtype="float64"), _unavailable(
            "invalid_equity", source, str(exc)
        )
    if returns.empty:
        return returns, _unavailable("insufficient_observations", source)
    return returns, None


def _gap_reason(timestamps: list[str], frequency: str) -> str | None:
    """Refuse missing bars and cadences that cannot supply daily observations."""
    unsupported = daily_observation_unavailable_reason(frequency)
    if unsupported is not None:
        return unsupported
    duration = bar_duration_ns(frequency)
    if duration is None:
        return "bar_cadence_unknown"
    try:
        parsed = pd.to_datetime(timestamps, utc=True, format="ISO8601")
    except TypeError, ValueError:
        return "timestamps_unavailable"
    if len(parsed) < 2:
        return None
    # pandas 3 preserves the input resolution; compare on a fixed ns basis.
    parsed = parsed.as_unit("ns")
    deltas = parsed[1:].astype("int64") - parsed[:-1].astype("int64")
    return None if bool((deltas == duration).all()) else "observation_gap_unsupported"


def _trial_position(scope_id: str) -> int:
    """Grid position for a ``trial/<index>/train`` scope id."""
    return int(scope_id.split("/")[1])


def _estimate_reason(reason: str) -> str:
    """Map a pure-estimator refusal to the analysis reason vocabulary."""
    return {
        "incomplete_population": "search_population_incomplete",
        "insufficient_observations": "insufficient_observations",
        "search_population_too_large": "search_population_too_large",
        "search_exceeds_observations": "search_exceeds_observations",
        "unaligned_series": "unaligned_trial_returns",
        "constant_returns": "constant_trial_returns",
        "undefined_correlation": "undefined_correlation",
    }.get(reason, "search_population_incomplete")


def _search_population(
    manifest: ExecutionManifest,
    selection: OptimizationSelection,
    bundle: PerformanceBundle,
    source_hash: str,
    trial_ids: list[str],
    *,
    available: int | None,
    comparable: int | None,
    excluded: dict[str, int],
) -> SearchPopulation:
    """Bind the verified grid, selected scope and trial coverage into one record."""
    search = manifest.optimization
    assert search is not None
    grid = digest(
        {
            "param_ranges": search.param_ranges,
            "objective": search.optimization_metric,
            "direction": search.direction,
            "selected_train_scope": selection.selected_train_scope,
            "planned": selection.planned,
            "raw_attempted": selection.raw_attempted,
            "completed": selection.completed,
        }
    )
    return SearchPopulation(
        run_id=bundle.run_id,
        manifest_hash=manifest.manifest_hash,
        source_hash=source_hash,
        selected_train_scope=selection.selected_train_scope,
        objective=selection.objective,
        direction=selection.direction,
        planned=selection.planned,
        raw_attempted=selection.raw_attempted,
        completed=selection.completed,
        objective_available=selection.objective_available,
        objective_unavailable=selection.objective_unavailable,
        trial_scopes=len(trial_ids),
        available_trials=available,
        comparable_trials=comparable,
        excluded_trials=excluded,
        parameter_axes={
            name: len(levels) for name, levels in search.param_ranges.items()
        },
        grid_digest=grid,
    )


def _source_hash(loaded: LoadedHistoryRun, scope: LoadedHistoryScope) -> str:
    """Hash the whole validated snapshot, including DSR trial evidence."""
    payload = {
        "run": {
            key: loaded.run.get(key)
            for key in (
                "run_id",
                "job_id",
                "strategy_id",
                "revision_id",
                "manifest_hash",
                "dataset_id",
                "source_hash",
                "config_hash",
                "created_at",
            )
        },
        "bundle": {
            "default_scope": loaded.performance.default_scope,
            "selected_train_scope": loaded.performance.selected_train_scope,
            "optimization_selection": (
                loaded.performance.optimization_selection.model_dump(mode="json")
                if loaded.performance.optimization_selection is not None
                else None
            ),
            "definitions": {
                key: value.model_dump(mode="json")
                for key, value in loaded.performance.definitions.items()
            },
        },
        "selected_scope": scope.scope_id,
        "scopes": {
            key: value.model_dump(mode="json")
            for key, value in loaded.performance.scopes.items()
        },
        "observations": {
            key: value.model_dump(mode="json")
            for key, value in loaded.observations.scopes.items()
        },
        "parameters": scope.parameters,
        "execution_config": scope.execution_config,
    }
    digest = hashlib.sha256()
    digest.update(_canonical(payload))
    return digest.hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _render_artifact(payload: dict[str, Any]) -> str:
    """Human-readable derived artifact with settings, limits, results and source."""
    body = dict(payload)
    body["artifact"] = None
    encoded = json.dumps(body, ensure_ascii=False, allow_nan=False, indent=2)
    return (
        "# TradingDev statistical analysis\n\n"
        f"Algorithm: `{payload['algorithm_version']}`. "
        "This is a derived, immutable analysis of one validated saved run/scope. "
        "It does not rerun a strategy, download data, or change the source "
        "performance bundle or any older report.\n\n"
        f"Source: `{payload['source']['source_hash']}` "
        f"({payload['source']['run_id']}#{payload['source']['scope']}).\n\n"
        "## Fixed settings and limits\n\n"
        + "\n".join(f"- {line}" for line in payload["limitations"])
        + "\n\n## Result\n\n```json\n"
        + encoded
        + "\n```\n"
    )


def _breakeven_reasons(result: BreakevenSummary) -> dict[str, str]:
    reasons = {}
    if result.avg_win is None:
        reasons["avg_win"] = "no_winning_trades" if result.total_trades else "no_trades"
    if result.avg_loss is None:
        reasons["avg_loss"] = "no_losing_trades" if result.total_trades else "no_trades"
    if result.win_rate is None:
        reasons["win_rate"] = (
            "no_decisive_trades" if result.total_trades else "no_trades"
        )
    if result.payoff_ratio is None:
        # With no decisive trades both sides are absent. Otherwise exactly one
        # missing side explains all three payoff-dependent figures.
        sample = (
            reasons.get("win_rate") or reasons.get("avg_win") or reasons["avg_loss"]
        )
        reasons.update(
            dict.fromkeys(
                ("payoff_ratio", "breakeven_win_rate", "win_rate_edge"), sample
            )
        )
    if result.cost_per_turnover is None:
        reasons["cost_per_turnover"] = (
            "zero_traded_notional" if result.total_trades else "no_trades"
        )
    if result.annual_turnover is None:
        reasons.update(
            annual_turnover="no_capital_basis", annual_cost_drag="no_capital_basis"
        )
    return reasons


def _metric_guidance(
    summary: dict[str, Any],
    breakeven: dict[str, Any],
    inference: dict[str, Any],
    source: str,
) -> dict[str, Any]:
    performance = summary["result"] or {}
    records = (
        performance,
        performance.get("closed_trades", {}),
        performance.get("marked_trades", {}),
        breakeven["result"] or {},
        inference["dsr"]["result"] or {},
    )
    reasons = {
        code for record in records for code in record.get("unavailable", {}).values()
    }
    return {code: _unavailable(code, source) for code in sorted(reasons)}


def _trade_record(summary: Any) -> dict[str, Any]:
    return {
        "total_trades": summary.total_trades,
        "winning_trades": summary.winning_trades,
        "losing_trades": summary.losing_trades,
        "net_pnl": summary.net_pnl,
        "win_rate": summary.win_rate,
        "profit_factor": summary.profit_factor,
        "unavailable": dict(summary.unavailable),
    }


def _equity_values(scope: LoadedHistoryScope) -> list[float]:
    values: list[float] = []
    for position, value in enumerate(scope.observations.equity_curve):
        if value is None or not math.isfinite(value):
            raise ValueError(f"equity observation {position} is not finite")
        values.append(value)
    return values


def _finite_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _unavailable(reason: str, source: str, detail: str | None = None) -> dict[str, Any]:
    return {
        "reason": reason,
        "next_step": _NEXT.get(reason, "Inspect the saved run/scope and settings."),
        "source": source,
        "detail": detail,
    }


def _outcome(
    status: str,
    *,
    result: dict[str, Any] | None = None,
    unavailable: dict[str, Any] | None = None,
    method: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"status": status, "result": result}
    if method is not None:
        payload["method"] = method
    if config is not None:
        payload["config"] = config
    if unavailable is not None:
        payload["unavailable"] = unavailable
    return payload


def _query_error(
    exc: HistoryReadError, run_id: str, scope: str | None
) -> dict[str, Any]:
    lookup_scope = "default" if scope is None else scope
    return {
        "success": False,
        "code": exc.code,
        "error": str(exc),
        "run_id": run_id,
        "scope": scope,
        "available_scopes": list(exc.available_scopes),
        "unavailable": _unavailable(exc.code, f"{run_id}:{lookup_scope}"),
    }
