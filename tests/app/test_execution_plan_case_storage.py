"""Saved synthetic-case files are canonical, complete and bounded."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from tests.app.test_execution_plan_service import _prepare
from tests.mcp.execution_fixtures import plan_context

from tradingdev.adapters.storage import execution_plans

if TYPE_CHECKING:
    from pathlib import Path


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
    assert not result.success
    assert result.code == "execution_plan_invalid"
