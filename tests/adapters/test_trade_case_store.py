"""Saved case artifacts: exclusive creation, byte verification and refusals."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from tests.trade_case_fixtures import publish_case_run

from tradingdev.adapters.storage.trade_cases import (
    TradeCaseArtifactError,
    TradeCaseStore,
)
from tradingdev.domain.performance.trade_cases import build_trade_case_artifacts

if TYPE_CHECKING:
    from pathlib import Path


def test_publish_then_load_returns_the_registered_bytes(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    store = TradeCaseStore(published.workspace, published.store)
    loaded = store.load(published.run_id)
    assert loaded == published.cases
    path = store.path(published.run_id)
    assert path.is_file()
    artifact = published.store.get_artifact(f"{published.run_id}:trade_cases")
    assert artifact is not None
    assert artifact["path"] == str(path)
    assert artifact["metadata"]["scope_count"] == 1


def test_unregistered_run_reports_unavailable_not_empty(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path, with_cases=False)
    store = TradeCaseStore(published.workspace, published.store)
    assert store.registered(published.run_id) is False
    with pytest.raises(TradeCaseArtifactError) as error:
        store.load(published.run_id)
    assert error.value.code == "trade_case_artifact_unavailable"


def test_existing_file_with_different_content_is_never_replaced(
    tmp_path: Path,
) -> None:
    published = publish_case_run(tmp_path)
    store = TradeCaseStore(published.workspace, published.store)
    other = published.cases.model_copy(update={"scopes": {}})
    with pytest.raises(TradeCaseArtifactError, match="different content"):
        store.publish(other)
    assert store.load(published.run_id) == published.cases


def test_tampered_bytes_are_rejected(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    store = TradeCaseStore(published.workspace, published.store)
    path = store.path(published.run_id)
    content = path.read_bytes()
    path.write_bytes(content.replace(b'"signal":1', b'"signal":0', 1))
    with pytest.raises(TradeCaseArtifactError) as error:
        store.load(published.run_id)
    assert error.value.code == "trade_case_artifact_invalid"


def test_artifact_record_for_another_run_is_rejected(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    store = TradeCaseStore(published.workspace, published.store)
    path = store.path(published.run_id)
    published.store.create_run(
        run_id="other",
        job_id="other",
        strategy_id="fixture",
        artifact_dir=published.workspace.runs / "other",
        metrics={},
    )
    published.store.create_artifact(
        artifact_id="other:trade_cases",
        run_id="other",
        artifact_type="trade_cases",
        path=path,
        sha256="0" * 64,
    )
    with pytest.raises(TradeCaseArtifactError) as error:
        store.load("other")
    assert error.value.code == "trade_case_artifact_invalid"


def test_invalid_run_id_cannot_escape_the_workspace(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    store = TradeCaseStore(published.workspace, published.store)
    with pytest.raises(TradeCaseArtifactError, match="Invalid run ID"):
        store.path("../escape")


def test_publish_requires_the_run_identity(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    store = TradeCaseStore(published.workspace, published.store)
    scope = published.cases.scopes["full"].model_copy(update={"run_id": "missing"})
    foreign = build_trade_case_artifacts("missing", None, {"full": scope})
    with pytest.raises(TradeCaseArtifactError, match="identity differs from its run"):
        store.publish(foreign)


def test_republishing_identical_bytes_is_idempotent(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    store = TradeCaseStore(published.workspace, published.store)
    first = store.path(published.run_id).read_bytes()
    store.publish(published.cases)
    assert store.path(published.run_id).read_bytes() == first


def test_a_registered_artifact_for_another_path_is_rejected(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    store = TradeCaseStore(published.workspace, published.store)
    other = published.workspace.runs / "elsewhere.json"
    other.write_bytes(store.path(published.run_id).read_bytes())
    with published.store.connection() as connection:
        connection.execute(
            "update artifacts set path = ? where artifact_id = ?",
            (str(other), f"{published.run_id}:trade_cases"),
        )
    with pytest.raises(TradeCaseArtifactError, match="does not belong"):
        store.load(published.run_id)


def test_a_symlinked_case_path_is_rejected(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    store = TradeCaseStore(published.workspace, published.store)
    path = store.path(published.run_id)
    outside = tmp_path / "outside.json"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(TradeCaseArtifactError, match="leaves workspace"):
        store.path(published.run_id)


def test_a_registered_record_with_another_identity_is_rejected(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path, with_cases=False)
    store = TradeCaseStore(published.workspace, published.store)
    other = published.workspace.runs / "elsewhere.json"
    other.write_bytes(b"{}")
    published.store.create_artifact(
        artifact_id=f"{published.run_id}:trade_cases",
        run_id=published.run_id,
        artifact_type="trade_cases",
        path=other,
        sha256="0" * 64,
    )
    with pytest.raises(TradeCaseArtifactError, match="identity differs"):
        store.publish(published.cases)
    # The failed registration must not leave a file behind.
    assert not store.path(published.run_id).exists()


def test_a_rewritten_artifact_for_another_run_is_rejected(tmp_path: Path) -> None:
    import hashlib
    import json

    published = publish_case_run(tmp_path)
    store = TradeCaseStore(published.workspace, published.store)
    path = store.path(published.run_id)
    payload = json.loads(path.read_bytes())
    payload["run_id"] = "other"
    content = json.dumps(payload, sort_keys=True).encode() + b"\n"
    path.write_bytes(content)
    with published.store.connection() as connection:
        connection.execute(
            "update artifacts set sha256 = ? where artifact_id = ?",
            (hashlib.sha256(content).hexdigest(), f"{published.run_id}:trade_cases"),
        )
    with pytest.raises(TradeCaseArtifactError) as error:
        store.load(published.run_id)
    assert error.value.code == "trade_case_artifact_invalid"
