"""Representative versions reuse ranking, original search evidence and bounds."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import pytest
from tests.representative_fixtures import publish_representative_run

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.ranking_service import RankingService
from tradingdev.app.representative_service import RepresentativeService
from tradingdev.domain.representatives import RepresentativeRef, RepresentativeSnapshot

if TYPE_CHECKING:
    from pathlib import Path


def test_manual_trial_choice_preserves_versions_and_original_search_evidence(
    tmp_path: Path,
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    publish_representative_run(workspace, store, "opt", optimization=True, bundled=True)
    representatives = RepresentativeService(workspace, store)
    identity = representatives.create("group", "opt", "trial/0/train")[
        "representative_id"
    ]
    assert representatives.revise(identity, 1, "opt", "test")["version"] == 2
    refs = [RepresentativeRef(representative_id=identity, version=v) for v in (1, 2)]
    result = RankingService(workspace=workspace, store=store).rank_run_scopes(
        "run.total_pnl",
        representatives=refs,
    )
    assert result["success"] is True
    assert [
        (r["scope"], r["value"], r["representative"]["version"])
        for r in result["ranked"]
    ] == [("test", 3.0, 2), ("trial/0/train", 1.0, 1)]
    for row in result["ranked"]:
        assert row["parameters"]["nested"] == {"default": 7}
        assert row["selection_evidence"]["summary"]["planned"] == 2
        assert (
            row["selection_evidence"]["reference"]["performance_sha256"]
            == row["representative"]["performance_sha256"]
        )
    assert result["ranked"][0]["parameters"]["window"] == 20
    assert result["ranked"][1]["parameters"]["window"] == 10
    assert result["ranked"][1]["selection_evidence"]["scope_role"] == "other_train"
    assert result["ranked"][0]["selection_evidence"]["scope_role"] == "selected_test"

    (workspace.runs / "opt" / "performance.json").unlink()
    restarted = RankingService(workspace=workspace, store=SQLiteStore(workspace))
    lost = restarted.rank_candidates("run.total_pnl", representatives=refs)
    assert lost["n_ranked"] == 0 and lost["n_skipped"] == 2
    expected = {row["scope"]: row["selection_evidence"] for row in result["ranked"]}
    for row in lost["skipped"]:
        assert row["source_available"] is False
        assert row["selection_evidence"] == expected[row["scope"]]
        saved = representatives.get(identity, row["representative"]["version"])
        assert (
            saved["representative"]["snapshot"]["selection_evidence"]
            == expected[row["scope"]]
        )


def test_older_representative_without_search_evidence_keeps_original_version(
    tmp_path: Path,
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    publish_representative_run(workspace, store, "opt", optimization=True, bundled=True)
    saved = RepresentativeService(workspace, store).create("group", "opt", "test")
    ref = RepresentativeRef.model_validate(
        {"representative_id": saved["representative_id"], "version": 1}
    )
    with store.connection() as conn:
        row = conn.execute("select document from representative_versions").fetchone()
        document = json.loads(row["document"])
        document["snapshot"].pop("selection_evidence", None)
        legacy = json.dumps(document, sort_keys=True, separators=(",", ":"))
        conn.execute(
            "update representative_versions set document=?,sha256=?",
            (legacy, hashlib.sha256(legacy.encode()).hexdigest()),
        )
    ranking = RankingService(workspace=workspace, store=store)
    live = ranking.rank_candidates("run.total_pnl", representatives=[ref])
    assert live["ranked"][0]["selection_evidence"]["scope_role"] == "selected_test"
    (workspace.runs / "opt" / "performance.json").unlink()
    lost = ranking.rank_candidates("run.total_pnl", representatives=[ref])
    (skipped,) = lost["skipped"]
    assert skipped["source_available"] is False
    assert skipped["selection_evidence"]["status"] == "unavailable"
    assert "not recorded" in skipped["selection_evidence"]["reason"]
    with store.connection() as conn:
        assert (
            conn.execute("select document from representative_versions").fetchone()[0]
            == legacy
        )


def test_snapshot_refuses_search_evidence_from_another_scope_or_bundle(
    tmp_path: Path,
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    publish_representative_run(workspace, store, "opt", optimization=True, bundled=True)
    snapshot = RepresentativeService(workspace, store).capture("opt", "test")
    for key, value in (("scope_role", "other_train"), ("performance_sha256", "0" * 64)):
        document = snapshot.model_dump(mode="json")
        evidence = document["selection_evidence"]
        if key == "scope_role":
            evidence[key] = value
        else:
            evidence["reference"][key] = value
        with pytest.raises(ValueError, match="differs from the representative"):
            RepresentativeSnapshot.model_validate_json(json.dumps(document))


def test_unknown_versions_stay_skipped_and_selection_capacity_is_explicit(
    tmp_path: Path,
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    publish_representative_run(workspace, store, "A")
    selected = RepresentativeService(workspace, store).create("group", "A", "full")
    ref = RepresentativeRef(representative_id=selected["representative_id"], version=1)
    unknown = RepresentativeRef(representative_id="f" * 32, version=1)
    ranking = RankingService(workspace=workspace, store=store)
    result = ranking.rank_candidates(
        "run.sharpe_ratio", representatives=[ref, unknown], limit=1
    )
    assert result["n_ranked"] == 1 and result["n_skipped"] == 1
    assert result["ranked"][0]["run_id"] == "A"
    assert result["skipped"][0]["representative"] == unknown.model_dump()
    assert "not found" in result["skipped"][0]["reason"]
    assert result["skipped"][0]["source_available"] is False
    for refs in ([], [ref] * 101):
        with pytest.raises(ValueError):
            ranking.rank_run_scopes("run.sharpe_ratio", representatives=refs)
