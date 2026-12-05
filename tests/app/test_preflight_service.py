"""Offline readiness checks and bounded worker cleanup precede any real run."""

from __future__ import annotations

import json
import signal
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from tests.integration.execution_fixtures import research_arguments
from tests.mcp.execution_fixtures import plan_context
from tests.preflight_fixtures import make_preflight_fixture

import tradingdev.adapters.execution.preflight_worker as worker
from tradingdev.adapters.execution.preflight_worker import execute_preflight
from tradingdev.adapters.execution.process_runner import (
    BoundedWorkerError,
    ProcessRunner,
)
from tradingdev.adapters.execution.strategy_factory import StrategyFactory
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.backtest_service import BacktestService
from tradingdev.app.data_service import DataService
from tradingdev.app.preflight_service import PreflightError, PreflightService
from tradingdev.app.research_preparation import ResearchPreparationService
from tradingdev.domain.confirmation_cases import unavailable_case_evidence
from tradingdev.domain.execution import ExecutionManifest
from tradingdev.domain.preflight import (
    PreflightPayload,
    PreflightReceipt,
    PreflightRequest,
)
from tradingdev.domain.strategies.capabilities import (
    StrategyCapabilities,
    StrategyExecutionGuidance,
    StrategyExecutionModeError,
)
from tradingdev.domain.validation.walk_forward import WalkForwardValidator

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pandas as pd

    from tradingdev.domain.strategies.base import BaseStrategy


def _unexpected_execution(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("Offline preparation cannot acquire data, fit or run engines")


def _forbid_historical_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    for method in ("load", "load_sample", "load_cached", "ensure"):
        monkeypatch.setattr(DataService, method, _unexpected_execution)
    monkeypatch.setattr(
        "tradingdev.app.data_service.create_crawler", _unexpected_execution
    )
    monkeypatch.setattr(
        "tradingdev.domain.data.crawlers.registry.create_crawler", _unexpected_execution
    )
    monkeypatch.setattr(BacktestService, "create_engine", _unexpected_execution)
    monkeypatch.setattr(BacktestService, "run_manifest", _unexpected_execution)
    monkeypatch.setattr(WalkForwardValidator, "run_fold", _unexpected_execution)
    monkeypatch.setattr(WalkForwardValidator, "validate", _unexpected_execution)


@pytest.mark.parametrize("kind", ["backtest", "walk_forward", "optimization"])
def test_preflight_checks_effective_program_without_market_training_or_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    workspace, request = make_preflight_fixture(tmp_path, monkeypatch, kind=kind)
    assert not list(workspace.processed_data.iterdir())
    request.arguments["parameters"] = {"threshold": 0.001}
    research = request.arguments["research"]
    assert isinstance(research, dict)
    research.update(fees=0.002, slippage=0.003)
    request.arguments["backtest_overrides"] = {"position_size": 500.0}
    if kind == "optimization":
        request.arguments["param_ranges"] = {"threshold": [0.001, 0.02]}
    _forbid_historical_execution(monkeypatch)
    observed: list[tuple[int, float]] = []
    create = StrategyFactory.open_from_execution

    @contextmanager
    def capture(
        loader: StrategyFactory, *args: Any, **kwargs: Any
    ) -> Iterator[BaseStrategy]:
        with create(loader, *args, **kwargs) as strategy:
            generate = strategy.generate_signals
            monkeypatch.setattr(strategy, "fit", _unexpected_execution)

            def checked(frame: pd.DataFrame) -> pd.DataFrame:
                observed.append((len(frame), strategy.get_parameters()["threshold"]))
                return generate(frame)

            monkeypatch.setattr(strategy, "generate_signals", checked)
            yield strategy

    monkeypatch.setattr(StrategyFactory, "open_from_execution", capture)
    before = {
        str(path.relative_to(workspace.root)): path.read_bytes()
        for path in workspace.root.rglob("*")
        if path.is_file()
    }
    output = tmp_path / "preflight"
    output.mkdir()
    result = execute_preflight(request, source_workspace=workspace, directory=output)
    assert isinstance(result.manifest, ExecutionManifest)
    assert isinstance(result.receipt, PreflightReceipt)
    assert observed == [(80, 0.001), (240, 0.001)]
    assert result.receipt.synthetic_fixture_rows == [rows for rows, _ in observed]
    assert result.receipt.signal_check == "synthetic_contract_passed"
    assert result.receipt.manifest_hash == result.manifest.manifest_hash
    assert result.manifest.config_copy()["backtest"]["fees"] == 0.002
    assert result.manifest.config_copy()["strategy"]["parameters"]["threshold"] == 0.001
    assert set(result.receipt.not_checked) == {
        "historical_data",
        "backtest_engine",
        "training",
        "performance",
    }
    assert result.receipt.parameter_combinations_checked == (
        2 if kind == "optimization" else None
    )
    assert not list(output.rglob("performance-*.json"))
    assert not list(output.rglob("*.pkl"))
    assert list(workspace.runs.iterdir()) == []
    after = {
        str(path.relative_to(workspace.root)): path.read_bytes()
        for path in workspace.root.rglob("*")
        if path.is_file()
    }
    assert before == after


@pytest.mark.parametrize(
    ("strategy_id", "kind", "expected_signal"),
    [
        ("quantile_volume", "walk_forward", "deferred_until_training"),
        ("xgboost_direction", "walk_forward", "deferred_until_training"),
        ("safety_first_volume", "walk_forward", "deferred_until_training"),
        ("kd_crossover", "backtest", "bundled_not_executed"),
    ],
)
def test_bundled_preparation_does_not_construct_fit_or_score_untrained_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    strategy_id: str,
    kind: Any,
    expected_signal: str,
) -> None:
    workspace = WorkspacePaths(tmp_path / "source")
    _forbid_historical_execution(monkeypatch)
    monkeypatch.setattr(StrategyFactory, "open_from_execution", _unexpected_execution)
    request = PreflightRequest(
        kind=kind,
        arguments=research_arguments(
            {
                "strategy_id": strategy_id,
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-02-01",
            }
        ),
    )
    if kind == "walk_forward":
        request.arguments["validation_config"] = {
            "mode": "automatic",
            "n_splits": 2,
            "train_ratio": 0.5,
        }
    result = execute_preflight(
        request, source_workspace=workspace, directory=tmp_path / "preflight"
    )
    assert isinstance(result.receipt, PreflightReceipt)
    assert result.receipt.signal_check == expected_signal
    assert result.receipt.synthetic_fixture_rows == []
    assert "signal_contract" not in result.receipt.checked_paths
    assert "training" in result.receipt.not_checked


@pytest.mark.parametrize("failure", ["exception", "invalid_signal", "input_mutated"])
def test_preflight_rejects_invalid_generated_programs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    workspace, request = make_preflight_fixture(
        tmp_path, monkeypatch, failure="exception" if failure == "exception" else None
    )
    create = StrategyFactory.open_from_execution

    @contextmanager
    def invalid(
        loader: StrategyFactory, *args: Any, **kwargs: Any
    ) -> Iterator[BaseStrategy]:
        with create(loader, *args, **kwargs) as strategy:
            generate = strategy.generate_signals

            def signals(frame: pd.DataFrame) -> pd.DataFrame:
                result = generate(frame)
                if failure == "invalid_signal":
                    result["signal"] = 2
                elif failure == "input_mutated":
                    frame["close"] = 0.0
                return result

            monkeypatch.setattr(strategy, "generate_signals", signals)
            yield strategy

    monkeypatch.setattr(StrategyFactory, "open_from_execution", invalid)
    _forbid_historical_execution(monkeypatch)
    with pytest.raises(PreflightError, match="contract"):
        execute_preflight(
            request, source_workspace=workspace, directory=tmp_path / "preflight"
        )
    assert list(workspace.runs.iterdir()) == []


@pytest.mark.parametrize(
    "invalid", [{"label_horizon": 0}, {"label_horizon": -1}, {"embargo_bars": -1}]
)
def test_invalid_purged_configuration_is_rejected_without_splitting_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: dict[str, int]
) -> None:
    workspace, request = make_preflight_fixture(
        tmp_path,
        monkeypatch,
        kind="walk_forward",
    )
    request.arguments["validation_config"] = {
        "mode": "purged",
        "label_horizon": 5,
        "n_splits": 2,
        **invalid,
    }
    _forbid_historical_execution(monkeypatch)
    with pytest.raises(PreflightError, match="label_horizon|embargo"):
        execute_preflight(
            request, source_workspace=workspace, directory=tmp_path / "preflight"
        )


def test_preflight_requires_actual_fixture_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, request = make_preflight_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(BacktestService, "check_execution", lambda *_a, **_k: ())
    with pytest.raises(ValueError, match="both contract fixtures"):
        execute_preflight(
            request, source_workspace=workspace, directory=tmp_path / "preflight"
        )


def test_preflight_requires_manifest_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, request = make_preflight_fixture(tmp_path, monkeypatch)

    def reject_serialization(*_args: Any, **_kwargs: Any) -> str:
        raise ValueError("manifest serialization failed")

    monkeypatch.setattr(ExecutionManifest, "model_dump_json", reject_serialization)
    with pytest.raises(ValueError, match="manifest serialization"):
        execute_preflight(
            request, source_workspace=workspace, directory=tmp_path / "preflight"
        )


@pytest.mark.parametrize(
    "outcome", ["success", "exception", "timeout", "invalid_response"]
)
def test_parent_cleans_temporary_files_after_verified_worker_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    workspace, request = make_preflight_fixture(tmp_path, monkeypatch)
    directory = tmp_path / "temporary"
    directory.mkdir()
    monkeypatch.setattr(
        "tradingdev.app.preflight_service.mkdtemp", lambda **_kwargs: str(directory)
    )

    def run(
        _runner: ProcessRunner, module: str, *args: str, timeout_seconds: float
    ) -> None:
        assert timeout_seconds == 60
        assert json.loads(Path(args[0]).read_text())["source_workspace"] == str(
            workspace.root
        )
        if outcome == "timeout":
            raise BoundedWorkerError(
                "preflight_timeout", "timeout", cleanup_verified=True
            )
        if outcome == "exception":
            Path(args[1]).write_text(
                json.dumps(
                    {"success": False, "code": "sample_error", "message": "bad sample"}
                )
            )
        elif outcome == "invalid_response":
            Path(args[1]).write_text("invalid json")
        else:
            result = execute_preflight(
                request, source_workspace=workspace, directory=directory
            )
            Path(args[1]).write_text(
                json.dumps({"success": True, "result": result.model_dump(mode="json")})
            )

    monkeypatch.setattr(ProcessRunner, "run_module", run)
    if outcome == "success":
        receipt = PreflightService(workspace).prepare(request).receipt
        assert isinstance(receipt, PreflightReceipt)
        assert receipt.synthetic_fixture_rows == [80, 240]
    else:
        with pytest.raises(PreflightError):
            PreflightService(workspace).prepare(request)
    assert not directory.exists()


def test_timeout_after_receipt_checkpoint_keeps_required_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, request = make_preflight_fixture(tmp_path, monkeypatch)
    directory = tmp_path / "temporary"
    directory.mkdir()
    monkeypatch.setattr(
        "tradingdev.app.preflight_service.mkdtemp", lambda **_kwargs: str(directory)
    )
    payload = execute_preflight(
        request,
        source_workspace=workspace,
        directory=directory,
        build_cases=False,
    )
    manifest = payload.manifest
    assert isinstance(manifest, ExecutionManifest)
    checkpoint_payload = payload.model_copy(
        update={
            "cases": unavailable_case_evidence(
                manifest,
                code="case_evidence_failed",
                message="選用案例尚未在準備時限內產生。",
            )
        }
    )
    checkpoint = json.dumps(
        {"success": True, "result": checkpoint_payload.model_dump(mode="json")}
    )

    def time_out(
        _runner: ProcessRunner, module: str, *args: str, timeout_seconds: float
    ) -> None:
        Path(args[1]).write_text(checkpoint, encoding="utf-8")
        raise BoundedWorkerError(
            "preflight_timeout",
            "optional cases exceeded the deadline",
            cleanup_verified=True,
        )

    monkeypatch.setattr(ProcessRunner, "run_module", time_out)
    result = PreflightService(workspace).prepare(request)
    assert isinstance(result.receipt, PreflightReceipt)
    assert result.cases is not None
    assert result.cases.available is False
    assert result.cases.unavailable is not None
    assert result.cases.unavailable.code == "case_evidence_failed"
    assert not directory.exists()


def test_worker_publishes_receipt_before_optional_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, request = make_preflight_fixture(tmp_path, monkeypatch)
    request_path = tmp_path / "request.json"
    result_path = tmp_path / "result.json"
    request_path.write_text(
        json.dumps(
            {
                "request": request.model_dump(mode="json"),
                "source_workspace": str(workspace.root),
            }
        ),
        encoding="utf-8",
    )
    payload, prepared, preparation = worker._prepare_required(
        request,
        source_workspace=workspace,
        directory=tmp_path / "runtime",
    )
    manifest = payload.manifest
    assert isinstance(manifest, ExecutionManifest)
    monkeypatch.setattr(
        worker,
        "_prepare_required",
        lambda *_args, **_kwargs: (payload, prepared, preparation),
    )

    def check_checkpoint(*_args: Any, **_kwargs: Any) -> Any:
        checkpoint = json.loads(result_path.read_text(encoding="utf-8"))
        assert checkpoint["success"] is True
        assert (
            checkpoint["result"]["cases"]["unavailable"]["code"]
            == "case_evidence_failed"
        )
        return unavailable_case_evidence(
            manifest,
            code="case_evidence_failed",
            message="選用案例在測試中降級。",
        )

    monkeypatch.setattr(worker, "build_optional_cases", check_checkpoint)
    monkeypatch.setattr(
        sys, "argv", ["preflight_worker", str(request_path), str(result_path)]
    )
    worker.main()
    final = json.loads(result_path.read_text(encoding="utf-8"))
    assert final["result"]["cases"]["unavailable"]["code"] == "case_evidence_failed"


def test_bounded_case_budget_requires_a_positive_deadline() -> None:
    with (
        pytest.raises(ValueError, match="finite and positive"),
        worker._bounded_case_budget(0),
    ):
        pass


def test_bounded_case_budget_restores_an_existing_timer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, ...]] = []

    def fake_setitimer(*args: Any) -> tuple[float, float]:
        calls.append(args)
        return (2.0, 0.0) if len(calls) == 1 else (0.0, 0.0)

    monkeypatch.setattr(signal, "setitimer", fake_setitimer)
    with worker._bounded_case_budget(0.01):
        pass
    assert calls[-1][1:] == (2.0, 0.0)


def test_optional_case_exception_becomes_unavailable_evidence(
    tmp_path: Path,
) -> None:
    context = plan_context(tmp_path)
    prepared = context.preflight.prepared

    class BrokenPreparation(ResearchPreparationService):
        def __init__(self) -> None:
            pass

        def build_case_evidence(self, _prepared: Any) -> Any:
            raise RuntimeError("case builder crashed")

    evidence = worker.build_optional_cases(
        BrokenPreparation(),
        prepared,
        budget_seconds=1,
    )
    assert evidence.available is False
    assert evidence.unavailable is not None
    assert evidence.unavailable.code == "case_evidence_failed"
    assert "case builder crashed" in evidence.unavailable.message


def test_worker_keeps_checkpoint_when_optional_work_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = plan_context(tmp_path)
    prepared = context.preflight.prepared
    request = PreflightRequest(kind="backtest", arguments={})
    checked = context.preflight.prepare(request)
    payload = PreflightPayload(
        manifest=prepared.manifest,
        original_config_path=str(prepared.original_config_path),
        receipt=checked.receipt,
    )
    request_path = tmp_path / "request.json"
    result_path = tmp_path / "result.json"
    request_path.write_text(
        json.dumps(
            {
                "request": request.model_dump(mode="json"),
                "source_workspace": str(tmp_path),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        worker,
        "_prepare_required",
        lambda *_args, **_kwargs: (payload, prepared, object()),
    )

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        assert result_path.exists()
        raise RuntimeError("optional build escaped its fallback")

    monkeypatch.setattr(worker, "build_optional_cases", fail)
    monkeypatch.setattr(
        sys, "argv", ["preflight_worker", str(request_path), str(result_path)]
    )
    worker.main()
    final = json.loads(result_path.read_text(encoding="utf-8"))
    assert final["success"] is True
    assert final["result"]["cases"]["unavailable"]["code"] == "case_evidence_failed"


def test_worker_writes_training_guidance_before_any_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request_path = tmp_path / "request.json"
    result_path = tmp_path / "result.json"
    request_path.write_text(
        json.dumps(
            {
                "request": {"kind": "backtest", "arguments": {}},
                "source_workspace": str(tmp_path),
            }
        ),
        encoding="utf-8",
    )
    capabilities = StrategyCapabilities.from_training_requirement("required")

    def reject(*_args: Any, **_kwargs: Any) -> Any:
        raise StrategyExecutionModeError("sample_strategy", capabilities, "backtest")

    monkeypatch.setattr(worker, "_prepare_required", reject)
    monkeypatch.setattr(
        sys, "argv", ["preflight_worker", str(request_path), str(result_path)]
    )
    worker.main()
    final = json.loads(result_path.read_text(encoding="utf-8"))
    assert final["success"] is False
    assert final["code"] == "strategy_requires_training"
    assert final["execution_guidance"]["strategy_id"] == "sample_strategy"


def test_worker_response_validation_rejects_invalid_guidance_and_shape(
    tmp_path: Path,
) -> None:
    request = PreflightRequest(kind="backtest", arguments={"strategy_id": "sample"})
    capabilities = StrategyCapabilities.from_training_requirement("required")
    guidance = StrategyExecutionGuidance(
        strategy_id="other", capabilities=capabilities
    ).model_dump(mode="json")
    invalid: list[tuple[dict[str, Any], str]] = [
        ([], "must be an object"),  # type: ignore[list-item]
        (
            {
                "success": False,
                "code": StrategyExecutionModeError.code,
                "message": "needs training",
                "execution_guidance": guidance,
            },
            "must match the request",
        ),
        (
            {
                "success": False,
                "code": "other_error",
                "message": "bad",
                "execution_guidance": guidance,
            },
            "requires a strategy training rejection",
        ),
    ]
    for index, (raw, expected) in enumerate(invalid):
        path = tmp_path / f"result-{index}.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(PreflightError, match=expected):
            PreflightService._read_payload(path, request)


def test_worker_response_validation_accepts_matching_guidance(
    tmp_path: Path,
) -> None:
    request = PreflightRequest(kind="backtest", arguments={"strategy_id": "sample"})
    guidance = StrategyExecutionGuidance(
        strategy_id="sample",
        capabilities=StrategyCapabilities.from_training_requirement("required"),
    ).model_dump(mode="json")
    path = tmp_path / "result.json"
    path.write_text(
        json.dumps(
            {
                "success": False,
                "code": StrategyExecutionModeError.code,
                "message": "needs training",
                "execution_guidance": guidance,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PreflightError) as caught:
        PreflightService._read_payload(path, request)
    assert caught.value.code == StrategyExecutionModeError.code
    assert caught.value.execution_guidance is not None
    assert caught.value.execution_guidance.strategy_id == "sample"


def test_worker_response_validation_rejects_a_kind_mismatch(
    tmp_path: Path,
) -> None:
    context = plan_context(tmp_path)
    prepared = context.preflight.prepared
    request = PreflightRequest(kind="backtest", arguments={})
    checked = context.preflight.prepare(request)
    payload = PreflightPayload(
        manifest=prepared.manifest,
        original_config_path=str(prepared.original_config_path),
        receipt=checked.receipt,
    )
    path = tmp_path / "result.json"
    path.write_text(
        json.dumps({"success": True, "result": payload.model_dump(mode="json")}),
        encoding="utf-8",
    )
    with pytest.raises(PreflightError, match="execution kind must match"):
        PreflightService._read_payload(
            path, PreflightRequest(kind="comparison", arguments={})
        )


def test_parent_retains_files_when_worker_cleanup_cannot_be_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "retained"
    directory.mkdir()
    monkeypatch.setattr(
        "tradingdev.app.preflight_service.mkdtemp", lambda **_kwargs: str(directory)
    )

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise BoundedWorkerError(
            "preflight_cleanup_failed",
            "owned child is still alive",
            cleanup_verified=False,
        )

    monkeypatch.setattr(ProcessRunner, "run_module", fail)
    request = PreflightRequest(kind="backtest", arguments={})
    with pytest.raises(PreflightError, match="retained") as caught:
        PreflightService().prepare(request)
    assert caught.value.code == "preflight_cleanup_failed"
    assert directory.is_dir()
    assert (directory / "request.json").is_file()
    assert (directory / "tmp").is_dir()
