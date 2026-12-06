"""Shared statistical analysis of validated saved run/scope observations."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from tests.strategy_fixtures import GENERATED_PROGRAM

from tradingdev.adapters.cli.statistics import main as statistics_cli
from tradingdev.adapters.storage.execution_manifests import ExecutionManifestStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.performance import PerformanceStore
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app import statistics_service
from tradingdev.app.contracts.statistics import (
    BreakevenSummaryRecord,
    DSRRecord,
    PerformanceSummaryRecord,
    SharpeIntervalRecord,
    StatisticsAnalysisResponse,
    StatisticsQueryError,
)
from tradingdev.app.ranking_service import RankingService
from tradingdev.app.selection_evidence import PublishedSelectionEvidence
from tradingdev.app.statistics_service import ALGORITHM_VERSION, StatisticsService
from tradingdev.app.trade_history_service import HistoryReadError, TradeHistoryService
from tradingdev.domain.execution import ExecutionManifest, OptimizationSpec
from tradingdev.domain.performance.artifacts import (
    FoldStats,
    OptimizationSelection,
    PerformanceScope,
    ScopeObservations,
    build_artifacts,
)
from tradingdev.domain.research_scope import optimization_backtest
from tradingdev.domain.statistics.sharpe import (
    deflated_sharpe_ratio_with_effective_trials,
)
from tradingdev.domain.statistics.trials import MAX_TRIAL_COUNT
from tradingdev.domain.strategies.execution import StrategyExecution

FIRST = pd.Timestamp("2024-01-01", tz="UTC")


def _timestamps(count: int, *, skip_day: int | None = None) -> list[str]:
    days = [index for index in range(count) if index != skip_day]
    return [(FIRST + pd.Timedelta(days=index)).isoformat() for index in days]


def _equity(
    count: int, *, mode: str = "signal", slope: float = 1.0
) -> list[float | None]:
    if mode == "volume":
        return [float(index) * slope for index in range(count)]
    return [1000.0 + float(index) * slope for index in range(count)]


def _trade(*, status: str, pnl: float, fee: float = 0.2) -> dict[str, Any]:
    return {
        "entry_idx": 0,
        "exit_idx": 1,
        "entry_price": 100.0,
        "exit_price": 110.0,
        "direction": 1,
        "status": status,
        "size": 2.0,
        "size_quote": 200.0,
        "fee": fee,
        "net_pnl": pnl,
    }


def _settings(
    *,
    periods_per_year: float | None = 365.0,
    risk_free_rate: float = 0.0,
    frequency: str = "1d",
    capital: float | None = 1000.0,
) -> dict[str, Any]:
    values: dict[str, Any] = {
        "initial_cash": capital,
        "frequency": frequency,
        "risk_free_rate": risk_free_rate,
        "return_std_ddof": 1,
        "period_pnl_ddof": 0,
        "missing_dates": "not_filled",
        "trade_scope": "closed",
        "calendar_timezone": "UTC",
    }
    if periods_per_year is not None:
        values["periods_per_year"] = periods_per_year
    return values


def _publish(
    workspace: WorkspacePaths,
    store: SQLiteStore,
    *,
    run_id: str = "run",
    equity: list[float | None] | None = None,
    timestamps: list[str] | None = None,
    trades: list[dict[str, Any]] | None = None,
    mode: str = "signal",
    settings: dict[str, Any] | None = None,
    optimization: bool = False,
    trial_count: int = 3,
    trial_parameters: dict[str, dict[str, int]] | None = None,
    trial_settings: dict[str, dict[str, Any]] | None = None,
    trial_values: dict[str, dict[str, Any]] | None = None,
    trial_equity: dict[str, list[float | None]] | None = None,
    objective: str = "sharpe_ratio",
    direction: str | None = None,
    selection_record: bool = True,
    with_manifest: bool = True,
    summary: bool = False,
    trial_skip_days: dict[str, int] | None = None,
    trial_start_days: dict[str, int] | None = None,
    trial_missing_timestamps: set[str] | None = None,
) -> None:
    equity = _equity(30) if equity is None else equity
    timestamps = _timestamps(len(equity)) if timestamps is None else timestamps
    equity = equity[: len(timestamps)]
    trades = [] if trades is None else trades
    config: dict[str, Any] = {
        "strategy": {"id": "fixture", "parameters": {"fast": 12}},
        "backtest": {
            "symbol": "BTC/USDT",
            "timeframe": "1d",
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
            "mode": mode,
            "init_cash": None if mode == "volume" else 1000.0,
            "periods_per_year": 365.0,
            "risk_free_rate": 0.0,
        },
    }
    if summary:
        config["validation"] = {"mode": "automatic"}
    search_spec: dict[str, Any] = {
        "param_ranges": {"fast": list(range(10, 10 + trial_count))},
        "optimization_metric": objective,
        "train_start": "2024-01-01",
        "train_end": "2024-02-01",
        "test_start": "2024-02-02",
        "test_end": "2024-03-01",
    }
    if direction is not None:
        search_spec["direction"] = direction
    search = OptimizationSpec.model_validate(search_spec) if optimization else None
    strategy = StrategyExecution(
        kind="generated", program=GENERATED_PROGRAM, constructor_kwargs={"fast": 12}
    )
    if search is not None and search.direction == "minimize":
        # The creation API refuses a non-catalog direction, but a saved
        # manifest can still carry one. Build that historical shape directly so
        # the analysis refuses it instead of mislabelling the selection.
        base = ExecutionManifest.create(
            kind="optimization",
            config=config,
            strategy_execution=strategy,
            optimization=search.model_copy(update={"direction": "maximize"}),
        )
        payload = {
            "schema_version": 5,
            "kind": base.kind,
            "config": base.config_copy(),
            "strategy_execution": base.strategy_execution.model_dump(mode="python"),
            "optimization": search.model_dump(mode="python"),
        }
        manifest = ExecutionManifest(
            schema_version=5,
            kind=base.kind,
            config=base.config_copy(),
            strategy_execution=base.strategy_execution,
            optimization=search,
            manifest_hash=ExecutionManifest._digest(payload),
        )
    else:
        manifest = ExecutionManifest.create(
            kind="optimization"
            if optimization
            else "walk_forward"
            if summary
            else "backtest",
            config=config,
            strategy_execution=strategy,
            optimization=search,
        )
    store.create_run(
        run_id=run_id,
        job_id=run_id,
        strategy_id="fixture",
        artifact_dir=workspace.runs / run_id,
        metrics={"total_pnl": 30.0},
        manifest_hash=manifest.manifest_hash if with_manifest else None,
        dataset_id="snapshot-fingerprint",
    )
    if with_manifest:
        ExecutionManifestStore(workspace).publish(run_id, manifest)
    frozen = _settings(capital=None if mode == "volume" else 1000.0)
    if settings is not None:
        frozen = settings
    observations = ScopeObservations(
        init_cash=None if mode == "volume" else 1000.0,
        equity_curve=equity,
        returns=None,
        timestamps=timestamps,
        trades=trades,
    )
    selected_index = 0 if trial_count == 1 else 1
    selected_train = f"trial/{selected_index}/train"
    names = (
        [*(f"trial/{index}/train" for index in range(trial_count)), "test"]
        if optimization
        else ["full"]
    )
    contexts: dict[str, dict[str, Any]] = {}
    if optimization:
        for split in ("train", "test"):
            resolved = optimization_backtest(manifest, split)
            contexts[split] = {
                **resolved.model_dump(mode="json"),
                "random_seed": manifest.config.get("random_seed"),
            }
    scopes: dict[str, PerformanceScope] = {}
    raw: dict[str, ScopeObservations] = {}
    objective_values: dict[str, Any] = {}
    for name in names:
        slope = 2.0 if name == "trial/1/train" else 1.0
        scalars = _equity(len(equity), mode=mode, slope=slope)
        skip_day = (trial_skip_days or {}).get(name)
        scope_timestamps = (
            _timestamps(len(equity) + 1, skip_day=skip_day)
            if skip_day is not None
            else timestamps
        )
        shift = (trial_start_days or {}).get(name)
        if shift:
            scope_timestamps = [
                (pd.Timestamp(value) + pd.Timedelta(days=shift)).isoformat()
                for value in scope_timestamps
            ]
        scope_equity = (trial_equity or {}).get(name)
        if scope_equity is None:
            scope_equity = equity if name == names[0] else scalars
        value = ScopeObservations(
            init_cash=observations.init_cash,
            equity_curve=scope_equity,
            returns=None,
            timestamps=None
            if name in (trial_missing_timestamps or set())
            else scope_timestamps,
            trades=trades,
        )
        raw[name] = value
        trial_index = int(name.split("/")[1]) if name.startswith("trial/") else None
        fast = 12
        if optimization:
            fast = 10 + (selected_index if trial_index is None else trial_index)
        is_selected = trial_index is None or trial_index == selected_index
        if direction == "minimize":
            best = 1.0 if is_selected else 2.0
        else:
            best = 2.0 if is_selected else 1.0
        values: dict[str, Any] = {"total_pnl": 30.0, "sharpe_ratio": best}
        values[objective] = best
        if trial_values and name in trial_values:
            values = dict(trial_values[name])
        objective_values[name] = values.get(objective)
        scopes[name] = PerformanceScope.model_validate(
            {
                "mode": mode,
                "values": values,
                "parameters": (trial_parameters or {}).get(name, {"fast": fast}),
                "split": "train" if name.startswith("trial") else "test",
                "trial_index": trial_index,
                "metadata": {
                    "execution_context": contexts["test" if name == "test" else "train"]
                    if optimization
                    else config["backtest"],
                    "settings": (trial_settings or {}).get(name, frozen),
                },
            }
        )
    if summary:
        scopes["test_summary"] = PerformanceScope.model_validate(
            {
                "kind": "fold_summary",
                "mode": mode,
                "values": {
                    "total_pnl": FoldStats(
                        mean=30.0, std=0.0, min=30.0, max=30.0, valid_count=1
                    )
                },
                "metadata": {},
            }
        )
    available = sum(
        1
        for name in names
        if name.startswith("trial/") and objective_values.get(name) is not None
    )
    selection = (
        OptimizationSelection(
            selected_train_scope=selected_train,
            objective=objective,
            direction=search.direction if search is not None else "maximize",
            planned=trial_count,
            raw_attempted=trial_count,
            completed=trial_count,
            objective_available=available,
            objective_unavailable=trial_count - available,
        )
        if optimization and selection_record
        else None
    )
    default = "test_summary" if summary else "test" if optimization else "full"
    artifacts = build_artifacts(
        run_id,
        manifest.manifest_hash if with_manifest else None,
        default,
        scopes,
        raw,
        selected_train_scope=selected_train if optimization else None,
        optimization_selection=selection,
    )
    PerformanceStore(workspace, store).publish(artifacts)


def _summary(response: StatisticsAnalysisResponse) -> PerformanceSummaryRecord:
    assert response.summary.result is not None
    return PerformanceSummaryRecord.model_validate(response.summary.result)


def _breakeven(response: StatisticsAnalysisResponse) -> BreakevenSummaryRecord:
    assert response.breakeven.result is not None
    return BreakevenSummaryRecord.model_validate(response.breakeven.result)


def _interval(response: StatisticsAnalysisResponse) -> SharpeIntervalRecord:
    assert response.inference.interval.result is not None
    return SharpeIntervalRecord.model_validate(response.inference.interval.result)


def _dsr(response: StatisticsAnalysisResponse) -> DSRRecord | None:
    if response.inference.dsr.result is None:
        return None
    return DSRRecord.model_validate(response.inference.dsr.result)


@pytest.fixture
def storage(tmp_path: Path) -> tuple[WorkspacePaths, SQLiteStore, StatisticsService]:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    return workspace, store, StatisticsService(workspace=workspace, store=store)


@pytest.mark.parametrize(
    ("pnls", "sample_reason"),
    [
        ([], "no_trades"),
        ([0.0], "no_decisive_trades"),
        ([2.0], "no_losing_trades"),
        ([-2.0], "no_winning_trades"),
    ],
)
def test_null_statistics_explain_the_observations_needed(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    capsys: pytest.CaptureFixture[str],
    pnls: list[float],
    sample_reason: str,
) -> None:
    workspace, store, _ = storage
    _publish(
        workspace,
        store,
        mode="volume",
        equity=_equity(6, mode="volume"),
        trades=[_trade(status="closed", pnl=pnl) for pnl in pnls],
    )
    statistics_cli(
        ["--workspace", str(workspace.root), "--run-id", "run", "--save-artifact"]
    )
    response = StatisticsAnalysisResponse.model_validate_json(capsys.readouterr().out)
    summary = _summary(response)
    breakeven = _breakeven(response)
    assert response.artifact is not None
    artifact = Path(response.artifact.path).read_text(encoding="utf-8")
    all_codes: set[str] = set()
    for record in (summary, summary.closed_trades, summary.marked_trades, breakeven):
        all_codes.update(record.unavailable.values())
        absent = {name for name, value in record.model_dump().items() if value is None}
        assert record.unavailable.keys() == absent - {"init_cash", "periods_per_year"}
        for name, code in record.unavailable.items():
            problem = response.metric_guidance[code]
            assert (
                problem.reason == code
                and problem.next_step
                and problem.next_step in artifact
            )
            assert problem.source == f"run:full@{response.source.source_hash[:12]}"
            assert name in artifact
    assert all_codes == response.metric_guidance.keys()
    assert breakeven.unavailable["breakeven_win_rate"] == sample_reason
    assert breakeven.unavailable["annual_turnover"] == "no_capital_basis"
    assert breakeven.total_cost == pytest.approx(len(pnls) * 0.2)
    assert summary.unavailable["total_return"] == "not_applicable"


def test_cost_per_turnover_requires_positive_traded_notional(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    trades = [_trade(status="closed", pnl=pnl) for pnl in [-2.0, 4.0]]
    for trade in trades:
        trade.update(size_quote=0.0, size=0.0)
    _publish(workspace, store, trades=trades)
    response = StatisticsAnalysisResponse.model_validate(service.analyze("run"))
    breakeven = _breakeven(response)
    assert breakeven.breakeven_win_rate == pytest.approx(1 / 3)
    assert breakeven.traded_notional == 0.0 and breakeven.cost_per_turnover is None
    assert breakeven.unavailable == {"cost_per_turnover": "zero_traded_notional"}
    assert "sizes" in response.metric_guidance["zero_traded_notional"].next_step


def test_overflowing_trade_notional_preserves_other_saved_analysis(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace, store, _ = storage
    trade = _trade(status="closed", pnl=1.0, fee=1.0)
    trade.update(size_quote=1e308, entry_price=1.0, exit_price=1.0)
    _publish(workspace, store, equity=[1000.0, 1001.0], trades=[trade])
    statistics_cli(
        ["--workspace", str(workspace.root), "--run-id", "run", "--save-artifact"]
    )
    response = StatisticsAnalysisResponse.model_validate_json(capsys.readouterr().out)
    assert _summary(response).total_pnl == 1.0
    assert response.breakeven.status == "unavailable"
    assert response.breakeven.result is None
    reason = response.breakeven.unavailable
    assert reason is not None and reason.reason == "non_finite_result"
    assert reason.next_step and response.source.source_hash[:12] in reason.source
    assert response.artifact is not None
    assert reason.reason in Path(response.artifact.path).read_text(encoding="utf-8")


def test_first_equity_is_not_the_capital_basis(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(
        workspace,
        store,
        equity=[990.0, 1010.0],
        timestamps=_timestamps(2),
    )
    response = StatisticsAnalysisResponse.model_validate(service.analyze("run"))
    summary = _summary(response)
    assert summary is not None
    assert summary.total_pnl == 10.0
    assert summary.observed_equity_change == 20.0
    assert summary.total_return == pytest.approx(0.01)
    assert response.inference.interval.status == "unavailable"
    problem = response.inference.interval.unavailable
    assert problem is not None and problem.reason == "insufficient_observations"
    assert problem.detail is not None and "2 observations" in problem.detail
    assert response.inference.interval.config.effective_observations == 2
    assert response.algorithm_version == ALGORITHM_VERSION


def test_nonzero_risk_free_uses_independent_daily_return_basis(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    equity = _equity(30, slope=3.0)
    _publish(
        workspace,
        store,
        equity=equity,
        settings=_settings(risk_free_rate=0.05, periods_per_year=365.0),
    )
    response = StatisticsAnalysisResponse.model_validate(service.analyze("run"))
    summary = _summary(response)
    assert summary is not None
    index = pd.DatetimeIndex(_timestamps(30))
    closing = pd.Series(equity, index=index)
    opening = closing.shift(1).fillna(1000.0)
    returns = (closing - opening) / opening
    daily_rate = math.expm1(math.log1p(0.05) / 365.0)
    excess = returns - daily_rate
    expected = float(excess.mean() / excess.std(ddof=1) * math.sqrt(365.0))
    assert summary.sharpe_ratio == pytest.approx(expected, rel=1e-12)
    assert summary.risk_free_rate == 0.05
    assert response.inference.interval.status == "available"
    interval = _interval(response)
    assert interval.valid_reps > 0


def test_closed_and_marked_open_groups_keep_saved_mark(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    trades = [
        _trade(status="closed", pnl=7.8),
        _trade(status="open", pnl=3.8, fee=0.2),
    ]
    _publish(workspace, store, trades=trades)
    response = StatisticsAnalysisResponse.model_validate(service.analyze("run"))
    summary = _summary(response)
    assert summary is not None
    assert summary.closed_trades.total_trades == 1
    assert summary.closed_trades.net_pnl == 7.8
    assert summary.marked_trades.total_trades == 2
    assert summary.marked_trades.net_pnl == pytest.approx(11.6)
    breakeven = _breakeven(response)
    assert breakeven is not None
    # Only the closed trade contributes an exit leg; the open mark does not.
    assert breakeven.traded_notional == pytest.approx(200.0 + 420.0)
    assert breakeven.total_cost == pytest.approx(0.4)


def test_volume_cumulative_pnl_has_no_return_inference(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, mode="volume", equity=_equity(30, mode="volume"))
    response = StatisticsAnalysisResponse.model_validate(service.analyze("run"))
    summary = _summary(response)
    assert summary is not None
    assert summary.total_return is None
    assert summary.unavailable["total_return"] == "not_applicable"
    for key in ("interval", "psr", "dsr"):
        outcome = getattr(response.inference, key)
        assert outcome.status == "unavailable"
        assert outcome.unavailable is not None
        assert outcome.unavailable.reason == "not_applicable"


def test_missing_annualization_does_not_hide_descriptive_summary(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, settings=_settings(periods_per_year=None))
    response = StatisticsAnalysisResponse.model_validate(service.analyze("run"))
    summary = _summary(response)
    assert summary is not None
    assert summary.total_pnl == 29.0
    assert summary.sharpe_ratio is None
    assert summary.unavailable["sharpe_ratio"] == "missing_annualization"
    assert response.settings.settings_complete is False
    assert response.inference.interval.unavailable is not None
    assert response.inference.interval.unavailable.reason == "missing_annualization"


def test_gap_is_not_compressed_into_adjacent_bootstrap_periods(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    equity = _equity(30)
    timestamps = _timestamps(30, skip_day=7)
    _publish(workspace, store, equity=equity, timestamps=timestamps)
    response = StatisticsAnalysisResponse.model_validate(service.analyze("run"))
    assert response.summary.status == "available"
    assert response.inference.interval.unavailable is not None
    assert (
        response.inference.interval.unavailable.reason == "observation_gap_unsupported"
    )
    assert response.inference.interval.unavailable.next_step


@pytest.mark.parametrize(
    ("scope", "reason"),
    [
        (None, "fold_summary_unsupported"),
        ("test_summary", "fold_summary_unsupported"),
        ("", "unknown_history_scope"),
    ],
)
def test_refused_scope_returns_a_queryable_observation_scope(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    scope: str | None,
    reason: str,
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, summary=True)
    error = StatisticsQueryError.model_validate(service.analyze("run", scope))
    assert error.code == reason
    assert error.unavailable is not None
    assert error.unavailable.source == f"run:{'default' if scope is None else scope}"
    assert "available_scopes" in error.unavailable.next_step
    assert "analyze_run_statistics" in error.unavailable.next_step
    assert error.available_scopes == ["full"]
    recovered = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", error.available_scopes[0])
    )
    assert recovered.source.scope == "full" and recovered.summary.status == "available"


def test_missing_run_directs_the_cli_reader_to_saved_run_ids(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace, _, _ = storage
    with pytest.raises(SystemExit) as stopped:
        statistics_cli(["--workspace", str(workspace.root), "--run-id", "missing"])
    error = StatisticsQueryError.model_validate_json(capsys.readouterr().out)
    assert stopped.value.code == 1 and error.code == "run_not_found"
    assert not error.available_scopes and error.unavailable is not None
    assert "list_runs" in error.unavailable.next_step
    assert "--workspace" in error.unavailable.next_step


def test_unverified_research_directs_the_reader_to_the_original_evidence(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store)
    store.create_artifact(
        artifact_id="run:research_evidence",
        run_id="run",
        artifact_type="research_evidence",
        path=workspace.runs / "run" / "missing-research.json",
    )
    error = StatisticsQueryError.model_validate(service.analyze("run"))
    assert error.code == "research_evidence_invalid"
    assert not error.available_scopes and error.unavailable is not None
    assert "parent job" in error.unavailable.next_step
    assert "another" in error.unavailable.next_step


def test_corrupt_observation_artifact_is_not_reconstructed(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store)
    path = workspace.runs / "run" / "observations.json"
    path.write_text("{not json", encoding="utf-8")
    error = StatisticsQueryError.model_validate(service.analyze("run"))
    assert error.success is False
    assert error.code == "performance_artifact_invalid"
    assert error.unavailable is not None and error.unavailable.source.startswith("run:")
    assert "original" in error.unavailable.next_step


def test_dsr_only_for_verified_selected_training_scope(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)
    selected = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )
    assert selected.inference.dsr.status == "available"
    dsr = _dsr(selected)
    assert dsr is not None
    assert dsr.raw_attempted == 3
    assert dsr.available_trials == 3
    assert dsr.comparable_trials == 3
    assert 1.0 <= dsr.effective_trials <= 3.0
    # The fixture's trial curves are nearly identical, so the implied count
    # must collapse well below the three recorded attempts. A service that
    # passed the raw count to the hurdle would report 3.0 here.
    assert dsr.effective_trials < 2.0
    assert dsr.average_correlation is not None
    assert dsr.method == "average_correlation"
    assert dsr.method_version == "blp-2014-a3-v1"
    assert any("Pearson" in line for line in dsr.assumptions)
    assert dsr.search_population == "single_complete_grid"
    assert dsr.coverage == "single_complete_grid_only"
    population = selected.inference.dsr.population
    assert population is not None
    assert population.raw_attempted == 3
    assert population.excluded_trials == {}
    assert population.parameter_axes == {"fast": 3}
    assert len(population.grid_digest) == 64
    test = StatisticsAnalysisResponse.model_validate(service.analyze("run", "test"))
    assert test.inference.dsr.status == "unavailable"
    assert test.inference.dsr.unavailable is not None
    assert test.inference.dsr.unavailable.reason == "not_selected_training_scope"
    assert test.inference.dsr.population is None


def test_overflowing_dsr_hurdle_preserves_probabilities_and_artifact(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace, store, _ = storage
    _publish(workspace, store, optimization=True, trial_count=4)
    # Exercise the documented domain return at the saved-analysis boundary.
    edge = deflated_sharpe_ratio_with_effective_trials(
        [0.01, -0.02, 0.03, -0.01],
        [1.5e308, -1.5e308] * 2,
        periods_per_year=365,
        raw_attempted=4,
        effective_trials=4.0,
    )
    assert edge is not None and math.isinf(edge.hurdle_annualised)
    monkeypatch.setattr(
        "tradingdev.app.statistics_service.deflated_sharpe_ratio_with_effective_trials",
        lambda *args, **kwargs: edge,
    )
    scope = "trial/1/train"
    statistics_cli(
        [
            "--workspace",
            str(workspace.root),
            "--run-id",
            "run",
            "--scope",
            scope,
            "--save-artifact",
        ]
    )
    response = StatisticsAnalysisResponse.model_validate_json(capsys.readouterr().out)
    result = _dsr(response)
    assert result is not None and result.hurdle_annualised is None
    assert (result.dsr, result.psr_vs_zero) == (edge.dsr, edge.psr_vs_zero)
    assert result.trial_sharpe_std_annualised == edge.trial_sharpe_std_annualised
    assert result.unavailable == {"hurdle_annualised": "annualised_hurdle_overflow"}
    guidance = response.metric_guidance["annualised_hurdle_overflow"]
    assert guidance.reason == "annualised_hurdle_overflow"
    assert guidance.source == f"run:{scope}@{response.source.source_hash[:12]}"
    assert "trial" in guidance.next_step
    assert (
        response.inference.interval.status
        == response.inference.psr.status
        == "available"
    )
    assert response.artifact is not None
    content = Path(response.artifact.path).read_text(encoding="utf-8")
    assert guidance.source in content and guidance.next_step in content


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("return_std_ddof", True, "trial_basis_differs"),
        ("return_std_ddof", 1.0, "trial_basis_differs"),
        ("risk_free_rate", False, "search_evidence_incomplete"),
        ("periods_per_year", True, "search_evidence_incomplete"),
    ],
)
def test_dsr_uses_the_validated_settings_of_every_trial(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    field: str,
    value: float | bool,
    reason: str,
) -> None:
    workspace, store, service = storage
    basis = _settings()
    trial = "trial/0/train"
    _publish(
        workspace,
        store,
        optimization=True,
        settings=basis,
        trial_settings={trial: {**basis, field: value}},
    )
    result = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )
    assert result.inference.psr.status == "available"
    problem = result.inference.dsr.unavailable
    assert problem is not None and problem.reason == reason
    if reason == "trial_basis_differs":
        assert problem.detail == trial
    else:
        assert problem.detail is not None and "manifest" in problem.detail


def test_single_trial_identifies_why_sharpe_dispersion_is_absent(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True, trial_count=1)
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/0/train")
    )
    result = _dsr(response)
    assert result is not None and result.trial_sharpe_std_annualised is None
    code = result.unavailable["trial_sharpe_std_annualised"]
    assert code == "insufficient_trials"
    assert "two" in response.metric_guidance[code].next_step
    assert "trial/0/train" in response.metric_guidance[code].source


def test_unverifiable_unselected_trial_only_blocks_dsr(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    trial = "trial/0/train"
    _publish(
        workspace,
        store,
        optimization=True,
        trial_parameters={trial: {"unknown_parameter": 10}},
    )
    result = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )
    assert result.summary.status == result.breakeven.status == "available"
    assert (
        result.inference.interval.status == result.inference.psr.status == "available"
    )
    dsr = result.inference.dsr
    assert dsr.result is None and dsr.unavailable is not None
    assert dsr.unavailable.reason == "search_evidence_incomplete"
    assert dsr.unavailable.detail is not None
    assert "fixed grid position" in dsr.unavailable.detail
    assert "trial" in dsr.unavailable.next_step

    error = StatisticsQueryError.model_validate(service.analyze("run", trial))
    assert error.code == "parameters_unavailable"
    assert error.scope == trial and error.unavailable is not None
    assert "manifest" in error.unavailable.next_step


def test_non_selected_trial_without_timestamps_makes_dsr_unavailable(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(
        workspace,
        store,
        optimization=True,
        trial_missing_timestamps={"trial/0/train"},
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )
    assert response.summary.status == "available"
    assert response.inference.dsr.status == "unavailable"
    assert response.inference.dsr.unavailable is not None
    assert response.inference.dsr.unavailable.reason == "timestamps_unavailable"


def test_null_risk_free_rate_reports_unavailable_without_crashing(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    settings = _settings()
    settings["risk_free_rate"] = None
    _publish(workspace, store, settings=settings)
    response = StatisticsAnalysisResponse.model_validate(service.analyze("run"))
    assert response.settings.risk_free_rate is None
    assert response.summary.status == "unavailable"
    assert response.summary.unavailable is not None
    assert response.summary.unavailable.reason == "missing_risk_free_rate"
    assert response.breakeven.status == "available"


@pytest.mark.parametrize(
    ("mode", "periods", "ddof", "reason"),
    [
        ("signal", 365.0, None, "unsupported_return_std_ddof"),
        ("signal", 365.0, 0, "unsupported_return_std_ddof"),
        ("volume", 365.0, None, "not_applicable"),
        ("signal", None, None, "missing_annualization"),
    ],
)
def test_unavailable_return_ratios_report_the_applicable_basis(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    mode: str,
    periods: float | None,
    ddof: int | None,
    reason: str,
) -> None:
    workspace, store, service = storage
    settings = _settings(
        periods_per_year=periods, capital=None if mode == "volume" else 1000.0
    )
    if ddof is None:
        settings.pop("return_std_ddof")
    else:
        settings["return_std_ddof"] = ddof
    _publish(workspace, store, settings=settings, mode=mode)
    response = StatisticsAnalysisResponse.model_validate(service.analyze("run"))
    result = response.summary.result
    assert result is not None
    assert result["sharpe_ratio"] is None
    assert result["return_information_ratio"] is None
    unavailable = result["unavailable"]
    assert isinstance(unavailable, dict)
    assert unavailable["sharpe_ratio"] == reason
    assert unavailable["return_information_ratio"] == reason
    assert response.inference.psr.unavailable is not None
    assert response.inference.psr.unavailable.reason == reason


def test_weekly_cadence_does_not_produce_daily_inference(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    weekly = [(FIRST + pd.Timedelta(weeks=index)).isoformat() for index in range(30)]
    _publish(
        workspace,
        store,
        timestamps=weekly,
        settings=_settings(frequency="1W", periods_per_year=52.0),
    )
    response = StatisticsAnalysisResponse.model_validate(service.analyze("run"))
    assert response.inference.interval.status == "unavailable"
    assert response.inference.interval.unavailable is not None
    assert (
        response.inference.interval.unavailable.reason == "unsupported_daily_sampling"
    )
    assert response.inference.psr.status == "unavailable"
    assert response.inference.dsr.status == "unavailable"


def test_dsr_is_unavailable_when_a_non_selected_trial_has_a_gap(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(
        workspace,
        store,
        optimization=True,
        trial_skip_days={"trial/0/train": 7},
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )
    outcome = response.inference.dsr
    assert outcome.status == "unavailable"
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "observation_gap_unsupported"


def test_shifted_trial_grid_is_not_compressed_into_the_selected_period(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(
        workspace,
        store,
        optimization=True,
        trial_start_days={"trial/0/train": 1},
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )
    outcome = response.inference.dsr
    assert outcome.status == "unavailable"
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "unaligned_trial_returns"
    population = outcome.population
    assert population is not None
    assert population.comparable_trials == 2
    assert population.excluded_trials == {"unaligned_trial_returns": 1}


@pytest.mark.parametrize("change", ["trial_observation", "fold_metadata"])
def test_source_hash_binds_unselected_evidence(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    workspace, store, _ = storage
    optimization = change == "trial_observation"
    _publish(workspace, store, optimization=optimization, summary=not optimization)
    history = TradeHistoryService(workspace=workspace, store=store)
    snapshot = history.load_run("run")
    monkeypatch.setattr(history, "load_run", lambda run_id: snapshot)
    service = StatisticsService(workspace=workspace, store=store, history=history)
    selected = "trial/1/train" if optimization else "full"
    before = StatisticsAnalysisResponse.model_validate(service.analyze("run", selected))

    # Keep the run identity and selected observations identical across both reads.
    if optimization:
        curve = snapshot.observations.scopes["trial/2/train"].equity_curve
        assert curve[-1] is not None
        curve[-1] += 1.0
    else:
        assert "test_summary" not in snapshot.observations.scopes
        snapshot.performance.scopes["test_summary"].metadata["fold_count"] = 1

    after = StatisticsAnalysisResponse.model_validate(service.analyze("run", selected))
    assert after.summary == before.summary
    assert after.source.source_hash != before.source.source_hash


def test_derived_artifact_is_reproducible_and_source_bundle_unchanged(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store)
    source = workspace.runs / "run" / "performance.json"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    first = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", save_artifact=True)
    )
    second = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", save_artifact=True)
    )
    assert first.source.source_hash == second.source.source_hash
    assert first.artifact is not None and second.artifact is not None
    assert first.artifact.artifact_id == second.artifact.artifact_id
    assert first.artifact.sha256 == second.artifact.sha256
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    artifact = store.get_artifact(first.artifact.artifact_id)
    assert artifact is not None and artifact["sha256"] == first.artifact.sha256
    content = Path(str(artifact["path"])).read_bytes()
    assert hashlib.sha256(content).hexdigest() == first.artifact.sha256
    text = content.decode("utf-8")
    assert first.source.source_hash in text
    assert "Fixed settings and limits" in text


def test_artifact_registration_failure_leaves_a_verified_retry(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store)
    with store.connection() as connection:
        connection.execute(
            """CREATE TRIGGER reject_analysis BEFORE INSERT ON artifacts
               WHEN NEW.artifact_type = 'statistics_analysis'
               BEGIN SELECT RAISE(ABORT, 'registration unavailable'); END"""
        )
    with pytest.raises(SystemExit) as caught:
        statistics_cli(
            ["--workspace", str(workspace.root), "--run-id", "run", "--save-artifact"]
        )
    assert caught.value.code == 1
    error = StatisticsQueryError.model_validate_json(capsys.readouterr().out)
    assert error.code == "statistics_artifact_failed"
    assert "registration unavailable" in error.error
    assert error.unavailable is not None and "retry" in error.unavailable.next_step
    folder = workspace.runs / "run" / "statistics_analysis"
    (pending,) = folder.glob("*.md")
    digest = hashlib.sha256(pending.read_bytes()).hexdigest()
    artifact_id = f"run:statistics_analysis:{digest[:16]}"
    assert pending.stem == digest[:16] and store.get_artifact(artifact_id) is None
    with store.connection() as connection:
        connection.execute("DROP TRIGGER reject_analysis")
    retry = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", save_artifact=True)
    )
    assert retry.artifact is not None and retry.artifact.artifact_id == artifact_id
    assert retry.artifact.sha256 == digest and Path(retry.artifact.path) == pending
    record = store.get_artifact(artifact_id)
    assert record is not None and record["sha256"] == digest
    assert list(folder.glob("*.md")) == [pending]


@pytest.mark.parametrize("change", ["truncate", "line_endings"])
def test_tampered_published_artifact_is_rejected(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    change: str,
) -> None:
    workspace, store, service = storage
    _publish(workspace, store)
    first = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", save_artifact=True)
    )
    assert first.artifact is not None
    digest_prefix = first.artifact.artifact_id.rsplit(":", 1)[-1]
    path = workspace.runs / "run" / "statistics_analysis" / f"{digest_prefix}.md"
    assert path.exists()
    original = path.read_bytes()
    changed = (
        original[: len(original) // 2]
        if change == "truncate"
        else original.replace(b"\n", b"\r\n")
    )
    assert changed != original
    path.write_bytes(changed)
    error = StatisticsQueryError.model_validate(
        service.analyze("run", save_artifact=True)
    )
    assert error.success is False
    assert error.code == "statistics_artifact_failed"
    assert path.read_bytes() == changed


def test_population_and_dsr_do_not_depend_on_ranking_or_paging(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)
    first = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )
    _, digest = PerformanceStore(workspace, store).load_with_hash("run")
    ranking = RankingService(workspace=workspace, store=store)
    evidence = PublishedSelectionEvidence(workspace, store)
    for top_k in (1, 2, 100):
        ranked = ranking.rank_run_scopes(
            "run.sharpe_ratio", [("run", "test")], top_k=top_k
        )
        assert ranked["ranked_total"] == 1
        assert (
            ranked["ranked"][0]["selection_evidence"]["summary"]["raw_attempted"] == 3
        )
        for offset in (0, 1, 2):
            page = evidence.page("run", digest, offset=offset, limit=1)
            assert page.trials.total == 3

    second = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )
    assert second.inference.dsr == first.inference.dsr
    assert second.source.source_hash == first.source.source_hash


def test_tampered_trial_observations_fail_the_analysis(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)
    path = workspace.runs / "run" / "observations.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["scopes"]["trial/0/train"]["equity_curve"][0] = 999.0
    path.write_text(json.dumps(payload), encoding="utf-8")

    error = StatisticsQueryError.model_validate(service.analyze("run", "trial/1/train"))

    assert error.success is False
    assert error.code == "performance_artifact_invalid"


def test_single_trial_population_has_no_correlation(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True, trial_count=1)
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/0/train")
    )

    dsr = _dsr(response)
    assert dsr is not None
    assert dsr.raw_attempted == dsr.available_trials == dsr.comparable_trials == 1
    assert dsr.effective_trials == 1.0
    assert dsr.average_correlation is None
    assert dsr.unavailable["average_correlation"] == "insufficient_trials"
    assert response.metric_guidance["insufficient_trials"].reason == (
        "insufficient_trials"
    )


def test_constant_trial_equity_keeps_its_exclusion_reason(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    timestamps = _timestamps(30)
    _publish(
        workspace,
        store,
        optimization=True,
        trial_equity={"trial/0/train": [1000.0] * len(timestamps)},
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.status == "unavailable"
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "undefined_trial_sharpe"
    population = outcome.population
    assert population is not None
    assert population.available_trials == 3
    assert population.comparable_trials == 2
    assert population.excluded_trials == {"undefined_trial_sharpe": 1}
    assert population.objective_available == 3


def test_missing_saved_sharpe_is_refused_with_finite_equity(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(
        workspace,
        store,
        optimization=True,
        trial_values={"trial/0/train": {"total_pnl": 30.0, "sharpe_ratio": None}},
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.unavailable is not None
    # The equity yields a finite Sharpe, but the saved objective is null. The
    # trial never entered the selection, so it must not enter the DSR either.
    assert outcome.unavailable.reason == "saved_sharpe_missing"
    assert outcome.unavailable.detail == "trial/0/train"
    population = outcome.population
    assert population is not None
    assert population.objective_available == 2
    assert population.objective_unavailable == 1
    assert population.available_trials == 2
    assert population.comparable_trials == 2
    assert population.excluded_trials == {"saved_sharpe_missing": 1}


def test_incomplete_search_objective_is_refused(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(
        workspace,
        store,
        optimization=True,
        trial_values={"trial/0/train": {"total_pnl": 30.0}},
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.status == "unavailable"
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "search_evidence_incomplete"
    assert outcome.unavailable.detail is not None
    assert "objective" in outcome.unavailable.detail.lower()


def test_non_sharpe_objective_is_refused_with_the_population(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True, objective="total_pnl")
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.status == "unavailable"
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "objective_not_sharpe"
    population = outcome.population
    assert population is not None
    assert population.objective == "total_pnl"
    assert population.available_trials is None
    assert population.comparable_trials is None
    assert population.excluded_trials == {"not_evaluated": 3}


def test_sharpe_minimization_is_not_the_dsr_selection(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True, direction="minimize")
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.status == "unavailable"
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "selection_not_max_sharpe"
    population = outcome.population
    assert population is not None
    assert population.direction == "minimize"
    assert population.available_trials is None
    assert population.comparable_trials is None
    assert population.excluded_trials == {"not_evaluated": 3}


def test_other_training_scope_is_refused(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/0/train")
    )

    outcome = response.inference.dsr
    assert outcome.status == "unavailable"
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "not_selected_training_scope"
    assert outcome.population is None


def test_unverifiable_manifest_refuses_the_population(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True, with_manifest=False)
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.status == "unavailable"
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "search_population_unverifiable"
    assert outcome.population is None


def test_population_states_its_single_grid_coverage(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    dsr = _dsr(response)
    assert dsr is not None
    assert dsr.coverage == "single_complete_grid_only"
    assert dsr.search_population == "single_complete_grid"
    assert dsr.selected_train_scope == "trial/1/train"
    assert dsr.objective == "sharpe_ratio"
    assert any("across runs" in line for line in response.limitations)


def test_grid_digest_binds_the_recorded_axes(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, run_id="three", optimization=True, trial_count=3)
    _publish(workspace, store, run_id="four", optimization=True, trial_count=4)

    first = StatisticsAnalysisResponse.model_validate(
        service.analyze("three", "trial/1/train")
    ).inference.dsr.population
    second = StatisticsAnalysisResponse.model_validate(
        service.analyze("four", "trial/1/train")
    ).inference.dsr.population

    assert first is not None and second is not None
    assert first.parameter_axes == {"fast": 3}
    assert second.parameter_axes == {"fast": 4}
    assert first.grid_digest != second.grid_digest


def test_analysis_leaves_saved_trial_evidence_intact(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)
    paths = [
        workspace.runs / "run" / "performance.json",
        workspace.runs / "run" / "observations.json",
    ]
    before = [path.read_bytes() for path in paths]

    service.analyze("run", "trial/1/train", save_artifact=True)

    assert [path.read_bytes() for path in paths] == before


def test_search_population_over_the_trial_bound_is_refused(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    count = MAX_TRIAL_COUNT + 1
    _publish(workspace, store, optimization=True, trial_count=count)
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "search_population_too_large"
    population = outcome.population
    assert population is not None
    assert population.raw_attempted == count
    assert population.available_trials is None
    assert population.comparable_trials is None
    assert population.excluded_trials == {"not_evaluated": count}


def test_more_trials_than_observations_is_refused(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(
        workspace,
        store,
        optimization=True,
        trial_count=21,
        equity=_equity(20),
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "search_exceeds_observations"
    population = outcome.population
    assert population is not None
    assert population.comparable_trials == 21


def test_unreadable_trial_keeps_its_exclusion_reason(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)
    original = service._history.select_scope

    def wrapper(loaded: Any, scope_id: str) -> Any:
        if scope_id == "trial/0/train":
            raise HistoryReadError("parameters_unavailable", "unreadable trial")
        return original(loaded, scope_id)

    monkeypatch.setattr(service._history, "select_scope", wrapper)
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "search_evidence_incomplete"
    assert outcome.unavailable.detail is not None
    assert "unreadable trial" in outcome.unavailable.detail
    population = outcome.population
    assert population is not None
    assert population.excluded_trials == {"unreadable_trial": 1}


def test_unusable_trial_returns_keep_their_reason(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)
    original = statistics_service._daily_returns

    def wrapper(
        scope: Any, settings: Any, source: str
    ) -> tuple[pd.Series[float], dict[str, Any] | None]:
        if scope.scope_id == "trial/0/train":
            return pd.Series(dtype="float64"), statistics_service._unavailable(
                "not_applicable", source
            )
        return original(scope, settings, source)

    monkeypatch.setattr(statistics_service, "_daily_returns", wrapper)
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "not_applicable"
    population = outcome.population
    assert population is not None
    assert population.available_trials == 3
    assert population.comparable_trials == 2
    assert population.excluded_trials == {"not_applicable": 1}


def test_estimator_error_is_reported_as_inference_error(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("estimator rejected the inputs")

    monkeypatch.setattr(
        "tradingdev.app.statistics_service.estimate_effective_trials", broken
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "inference_error"
    assert outcome.unavailable.detail == "estimator rejected the inputs"


def test_undefined_dsr_result_is_reported(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)
    monkeypatch.setattr(
        "tradingdev.app.statistics_service.deflated_sharpe_ratio_with_effective_trials",
        lambda *args, **kwargs: None,
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "undefined_statistic"
    assert outcome.population is not None


def test_missing_selection_record_is_refused(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    _publish(
        workspace,
        store,
        optimization=True,
        selection_record=False,
        trial_values={"trial/0/train": {"total_pnl": 30.0}},
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "search_evidence_incomplete"
    assert outcome.unavailable.detail == "no selection record"


def test_dsr_value_error_is_reported(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, store, service = storage
    _publish(workspace, store, optimization=True)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("dsr rejected the inputs")

    monkeypatch.setattr(
        "tradingdev.app.statistics_service.deflated_sharpe_ratio_with_effective_trials",
        broken,
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "inference_error"
    assert outcome.unavailable.detail == "dsr rejected the inputs"


def test_trial_with_non_finite_equity_keeps_its_exclusion_reason(
    storage: tuple[WorkspacePaths, SQLiteStore, StatisticsService],
) -> None:
    workspace, store, service = storage
    broken: list[float | None] = [None, *[1000.0 + index for index in range(29)]]
    _publish(
        workspace,
        store,
        optimization=True,
        trial_equity={"trial/0/train": broken},
    )
    response = StatisticsAnalysisResponse.model_validate(
        service.analyze("run", "trial/1/train")
    )

    outcome = response.inference.dsr
    assert outcome.unavailable is not None
    assert outcome.unavailable.reason == "invalid_equity"
    population = outcome.population
    assert population is not None
    assert population.excluded_trials == {"invalid_equity": 1}
