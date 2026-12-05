"""Saved synthetic-case files are canonical, complete and bounded."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from tests.app.test_execution_plan_service import _prepare
from tests.mcp.execution_fixtures import plan_context
from tests.research_evidence_fixtures import save_research_evidence

from tradingdev.adapters.storage import execution_plans
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.contracts.plans import CaseResponse, PlanResponse
from tradingdev.app.execution_plan_service import ExecutionPlanService
from tradingdev.app.preflight_service import PreflightResult, PreflightService
from tradingdev.app.prepared_execution import PreparedComparison
from tradingdev.domain.comparison import ComparisonCandidate, ComparisonManifest
from tradingdev.domain.execution import ExecutionManifest
from tradingdev.domain.preflight import (
    ComparisonCandidateReceipt,
    ComparisonPreflightReceipt,
    PreflightPayload,
    PreflightReceipt,
    PreflightRequest,
)


def test_case_directory_rejects_invalid_identities(tmp_path: Path) -> None:
    context = plan_context(tmp_path, with_cases=True)
    with pytest.raises(ValueError, match="Invalid execution plan ID"):
        context.service.plans.directory("not-a-plan")
    with (
        pytest.raises(LookupError),
        context.service.plans.lock("a" * 32),
    ):
        pass


def test_case_registration_must_be_complete(tmp_path: Path) -> None:
    context = plan_context(tmp_path, with_cases=True)
    prepared = _prepare(context)
    with context.service.jobs.store.connection() as conn:
        conn.execute(
            "DELETE FROM artifacts WHERE artifact_id=?",
            (f"{prepared.plan_id}:confirmation_cases_text",),
        )
    with pytest.raises(ValueError, match="incomplete"):
        context.service.plans.case_artifact_rows(prepared.plan_id)
    with pytest.raises(ValueError, match="incomplete"):
        context.service.plans.get_cases(prepared.plan_id)


def test_missing_primary_registration_with_companions_is_rejected(
    tmp_path: Path,
) -> None:
    context = plan_context(tmp_path, with_cases=True)
    prepared = _prepare(context)
    with context.service.jobs.store.connection() as conn:
        conn.execute(
            "DELETE FROM artifacts WHERE artifact_id=?",
            (f"{prepared.plan_id}:confirmation_cases",),
        )
    with pytest.raises(ValueError, match="incomplete"):
        context.service.plans.case_artifact_rows(prepared.plan_id)
    with pytest.raises(ValueError, match="incomplete"):
        context.service.plans.get_cases(prepared.plan_id)


def test_plan_without_cases_has_no_case_rows(tmp_path: Path) -> None:
    context = plan_context(tmp_path)
    prepared = _prepare(context)
    with context.service.jobs.store.connection() as conn:
        for suffix in ("", "_html", "_text"):
            conn.execute(
                "DELETE FROM artifacts WHERE artifact_id=?",
                (f"{prepared.plan_id}:confirmation_cases{suffix}",),
            )
    assert context.service.plans.case_artifact_rows(prepared.plan_id) is None
    assert context.service.plans.get_cases(prepared.plan_id) is None


def test_state_transition_requires_the_expected_state(tmp_path: Path) -> None:
    context = plan_context(tmp_path, with_cases=True)
    prepared = _prepare(context)
    with pytest.raises(ValueError, match="state changed"):
        context.service.plans.transition(prepared.plan_id, "submitted", "failed")


def test_case_path_must_match_its_registration(tmp_path: Path) -> None:
    context = plan_context(tmp_path, with_cases=True)
    prepared = _prepare(context)
    with context.service.jobs.store.connection() as conn:
        conn.execute(
            "UPDATE artifacts SET path=? WHERE artifact_id=?",
            ("/tmp/elsewhere.txt", f"{prepared.plan_id}:confirmation_cases_text"),
        )
    with pytest.raises(ValueError, match="differs from its registration"):
        context.service.plans.get_cases(prepared.plan_id)


def test_case_evidence_size_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = plan_context(tmp_path, with_cases=True)
    prepared = _prepare(context)
    monkeypatch.setattr(execution_plans, "MAX_CASE_EVIDENCE_BYTES", 10)
    with pytest.raises(ValueError, match="size limit"):
        context.service.plans.get_cases(prepared.plan_id)


def test_case_read_is_bounded_before_loading_file_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = plan_context(tmp_path, with_cases=True)
    prepared = _prepare(context)
    monkeypatch.setattr(execution_plans, "MAX_CASE_EVIDENCE_BYTES", 10)
    original = Path.read_bytes

    def guarded_read(path: Path) -> bytes:
        if path.name.startswith("cases."):
            pytest.fail("saved case must not be read without a bound")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    with pytest.raises(ValueError, match="size limit"):
        context.service.plans.get_cases(prepared.plan_id)


def test_saved_case_metadata_must_be_an_object(tmp_path: Path) -> None:
    context = plan_context(tmp_path, with_cases=True)
    prepared = _prepare(context)
    with context.service.jobs.store.connection() as conn:
        conn.execute(
            "UPDATE artifacts SET metadata=? WHERE artifact_id=?",
            (
                json.dumps(["not", "an", "object"]),
                f"{prepared.plan_id}:confirmation_cases",
            ),
        )
    result = context.service.get(prepared.plan_id)
    assert result.success is True
    assert result.cases is not None
    assert result.cases.reason == "case_integrity_failed"
    cases = context.service.get_cases(prepared.plan_id)
    assert cases.success is False
    assert cases.code == "execution_plan_invalid"
    assert "metadata is not an object" in cases.error


def test_plan_without_case_registration_reports_cases_not_saved(
    tmp_path: Path,
) -> None:
    context = plan_context(tmp_path)
    prepared = _prepare(context)
    with context.service.jobs.store.connection() as conn:
        conn.execute(
            "DELETE FROM artifacts WHERE artifact_id LIKE ?",
            (f"{prepared.plan_id}:confirmation_cases%",),
        )
    cases = context.service.get_cases(prepared.plan_id)
    assert isinstance(cases, CaseResponse)
    assert cases.available is False
    assert cases.reason == "cases_not_saved"


class _FixedComparisonPreflight(PreflightService):
    def __init__(
        self, prepared: PreparedComparison, receipt: ComparisonPreflightReceipt
    ) -> None:
        self.prepared = prepared
        self.receipt = receipt

    def prepare(self, request: PreflightRequest) -> PreflightResult:
        return PreflightResult(self.prepared, self.receipt)


def test_comparison_plan_reports_cases_unavailable_without_case_files(
    tmp_path: Path,
) -> None:
    context = plan_context(tmp_path)
    base = context.preflight.prepared

    def candidate_manifest(index: int) -> ExecutionManifest:
        config = base.manifest.config_copy()
        config["strategy"]["parameters"] = {"k_period": 13 + index}
        kwargs = deepcopy(base.manifest.strategy_execution.constructor_kwargs)
        config_values = kwargs["config"]
        assert isinstance(config_values, dict)
        config_values["k_period"] = 13 + index
        execution = base.manifest.strategy_execution.model_copy(
            update={"constructor_kwargs": kwargs}
        )
        return ExecutionManifest.create(
            kind="backtest",
            config=config,
            strategy_execution=execution,
        )

    candidates = [
        ComparisonCandidate(
            candidate_id=f"candidate_{index}",
            label=f"Fixed {index}",
            rationale="Offline comparison fixture",
            manifest=candidate_manifest(index),
        )
        for index in (1, 2)
    ]
    manifest = ComparisonManifest.create(candidates)
    prepared = PreparedComparison(
        manifest,
        base.original_config_path,
        {item.candidate_id: (80, 240) for item in candidates},
    )
    receipt = ComparisonPreflightReceipt(
        manifest_hash=manifest.manifest_hash,
        elapsed_seconds=0.1,
        candidates=[
            ComparisonCandidateReceipt(
                candidate_id=item.candidate_id,
                receipt=PreflightReceipt(
                    manifest_hash=item.manifest.manifest_hash,
                    elapsed_seconds=0.05,
                    checked_paths=[
                        "configuration",
                        "execution_capabilities",
                        "parameter_binding",
                        "signal_contract",
                        "manifest_serialization",
                    ],
                    synthetic_fixture_rows=[80, 240],
                    signal_check="synthetic_contract_passed",
                    training_requirement="unknown",
                    not_checked=[
                        "historical_data",
                        "backtest_engine",
                        "training",
                        "performance",
                    ],
                ),
            )
            for item in candidates
        ],
    )
    direct = PreflightService._result(
        PreflightPayload(
            manifest=manifest,
            original_config_path=str(base.original_config_path),
            receipt=receipt,
        ),
        started=0.0,
    )
    assert isinstance(direct.prepared, PreparedComparison)

    workspace = WorkspacePaths(tmp_path / "comparison-workspace")
    service = ExecutionPlanService(
        workspace, preflight=_FixedComparisonPreflight(prepared, receipt)
    )
    evidence_id = save_research_evidence(service.evidence, manifest)
    result = service.prepare(
        PreflightRequest(kind="comparison", arguments={}), evidence_id
    )
    assert isinstance(result, PlanResponse), result
    cases = service.get_cases(result.plan_id)
    assert isinstance(cases, CaseResponse)
    assert cases.available is False
    assert cases.reason == "comparison_plan"
