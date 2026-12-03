"""Saved execution cases through the query and report surfaces."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING, cast

from tests.trade_case_fixtures import PublishedCaseRun, publish_case_run

from tradingdev.app.contracts.history import RunCasesResponse
from tradingdev.app.report_service import ReportService
from tradingdev.app.trade_history_service import TradeHistoryService

if TYPE_CHECKING:
    from pathlib import Path


def _service(published: PublishedCaseRun) -> TradeHistoryService:
    return TradeHistoryService(workspace=published.workspace, store=published.store)


def _report(published: PublishedCaseRun, sections: list[str]) -> dict[str, object]:
    reports = ReportService(workspace=published.workspace, store=published.store)
    return reports.generate_report([published.run_id], sections)


def _html(published: PublishedCaseRun, result: dict[str, object]) -> str:
    return (published.workspace.root / str(result["path"])).read_text(encoding="utf-8")


def test_query_lists_saved_cases_with_their_selection(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    response = RunCasesResponse.model_validate(
        _service(published).get_run_cases(published.run_id)
    )
    assert response.availability == "available"
    assert response.source == "saved_execution"
    assert response.case_count == len(response.cases) > 0
    assert response.case is None
    assert response.selection is not None
    assert response.selection.rule == "fixed-kind-then-time-v1"
    assert response.calendar_timezone == "UTC"
    assert "節選" in (response.next_step or "")


def test_query_by_trade_id_returns_the_same_bars_as_the_selection(
    tmp_path: Path,
) -> None:
    published = publish_case_run(tmp_path)
    service = _service(published)
    listing = RunCasesResponse.model_validate(service.get_run_cases(published.run_id))
    trade_id = next(
        case.trade_id for case in listing.cases if case.kind == "long_entry"
    )
    assert trade_id is not None
    detail = RunCasesResponse.model_validate(
        service.get_run_cases(published.run_id, trade_id=trade_id)
    )
    assert detail.case is not None
    summary = next(case for case in listing.cases if case.trade_id == trade_id)
    assert detail.case.case_id == summary.case_id
    assert detail.case.bars[0].bar_index == summary.window_start_index
    assert len(detail.case.bars) == summary.bar_count
    assert detail.case.bars[0].timestamp.startswith("2024-01-01T")
    assert detail.case.bars[0].timestamp.endswith("+00:00")


def test_query_reports_a_trade_outside_the_saved_selection(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path, kind="busy")
    service = _service(published)
    listing = RunCasesResponse.model_validate(service.get_run_cases(published.run_id))
    selected = {case.trade_id for case in listing.cases}
    observations = service.load_scope(published.run_id).observations
    missing = next(
        trade_id
        for trade_id in range(len(observations.trades))
        if trade_id not in selected
    )
    response = RunCasesResponse.model_validate(
        service.get_run_cases(published.run_id, trade_id=missing)
    )
    assert response.availability == "not_selected"
    assert response.reason == "trade_outside_saved_cases"
    assert response.case is None
    assert response.case_count == len(listing.cases)


def test_query_by_case_id_reaches_a_rejected_attempt(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path, kind="rejected")
    service = _service(published)
    listing = RunCasesResponse.model_validate(service.get_run_cases(published.run_id))
    case = listing.cases[0]
    assert case.trade_id is None
    detail = RunCasesResponse.model_validate(
        service.get_run_cases(published.run_id, case_id=case.case_id)
    )
    assert detail.case is not None
    assert detail.case.case_id == case.case_id
    assert detail.case.bars[0].bar_index == case.window_start_index
    assert detail.cases[0].rejections


def test_query_reports_a_case_outside_the_saved_selection(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    response = RunCasesResponse.model_validate(
        _service(published).get_run_cases(published.run_id, case_id="long_entry-999")
    )
    assert response.availability == "not_selected"
    assert response.reason == "case_not_found"


def test_query_refuses_two_selectors(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    service = _service(published)
    for run_id in (published.run_id, "missing"):
        response = service.get_run_cases(run_id, trade_id=0, case_id="long_entry-3")
        assert response["success"] is False
        assert response["code"] == "invalid_history_query"


def test_query_reports_an_unknown_run(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    response = _service(published).get_run_cases("missing")
    assert response["success"] is False
    assert response["code"] == "run_not_found"


def test_query_rejects_a_non_integer_trade_id(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    response = _service(published).get_run_cases(
        published.run_id, trade_id=cast("int", "3")
    )
    assert response["success"] is False
    assert response["code"] == "invalid_history_query"


def test_query_reports_a_scope_without_case_evidence(tmp_path: Path) -> None:
    from tradingdev.adapters.storage.trade_cases import TradeCaseStore
    from tradingdev.domain.performance.trade_cases import build_trade_case_artifacts

    published = publish_case_run(tmp_path, with_cases=False)
    TradeCaseStore(published.workspace, published.store).publish(
        build_trade_case_artifacts(published.run_id, None, {})
    )
    response = RunCasesResponse.model_validate(
        _service(published).get_run_cases(published.run_id)
    )
    assert response.availability == "unavailable"
    assert response.reason == "case_scope_missing"


def test_query_reports_an_unavailable_volume_scope(tmp_path: Path) -> None:
    from dataclasses import replace as replace_dataclass

    from tests.trade_case_fixtures import fixture_result

    from tradingdev.adapters.storage.trade_cases import TradeCaseStore
    from tradingdev.domain.performance.trade_cases import (
        TradeCaseIdentity,
        build_trade_case_artifacts,
        build_trade_cases,
    )

    published = publish_case_run(tmp_path, with_cases=False)
    bundle = build_trade_cases(
        run_id=published.run_id,
        scope="full",
        result=replace_dataclass(fixture_result("flat"), mode="volume"),
        identity=TradeCaseIdentity(strategy_id="fixture"),
        manifest_hash=None,
        split="full",
        fold_index=None,
    )
    assert bundle.status == "unavailable"
    TradeCaseStore(published.workspace, published.store).publish(
        build_trade_case_artifacts(published.run_id, None, {"full": bundle})
    )
    response = RunCasesResponse.model_validate(
        _service(published).get_run_cases(published.run_id)
    )
    assert response.availability == "unavailable"
    assert response.reason == "unsupported_volume_accounting"


def test_query_reports_an_unknown_trade(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    response = RunCasesResponse.model_validate(
        _service(published).get_run_cases(published.run_id, trade_id=9_999)
    )
    assert response.availability == "not_selected"
    assert response.reason == "trade_not_found"


def test_legacy_run_without_cases_is_explicitly_unavailable(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path, with_cases=False)
    response = RunCasesResponse.model_validate(
        _service(published).get_run_cases(published.run_id)
    )
    assert response.availability == "unavailable"
    assert response.reason == "case_artifact_missing"
    assert response.detail == "此執行未保存案例資料"
    assert response.cases == []


def test_zero_trade_scope_reports_no_cases_and_its_reason(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path, kind="flat")
    response = RunCasesResponse.model_validate(
        _service(published).get_run_cases(published.run_id)
    )
    assert response.availability == "available"
    assert response.empty_reason == "no_trades"
    assert response.cases == []


def test_tampered_case_file_is_rejected_by_the_query(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    path = published.workspace.runs / published.run_id / "trade_cases.json"
    path.write_bytes(path.read_bytes().replace(b'"signal":1', b'"signal":0', 1))
    response = _service(published).get_run_cases(published.run_id)
    assert response["success"] is False
    assert response["code"] == "trade_case_artifact_invalid"


def test_query_does_not_write_download_or_rerun(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    service = _service(published)
    run_dir = published.workspace.runs / published.run_id
    before = {
        path.relative_to(published.workspace.root): (
            path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in published.workspace.root.rglob("*")
        if path.is_file()
    }
    service.get_run_cases(published.run_id)
    service.get_run_cases(published.run_id, trade_id=0)
    after = {
        path.relative_to(published.workspace.root): (
            path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in published.workspace.root.rglob("*")
        if path.is_file()
    }
    assert after == before
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "observations.json",
        "performance.json",
        "trade_cases.json",
    ]


def test_cases_survive_removal_of_the_pickle_and_market_cache(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    service = _service(published)
    expected = RunCasesResponse.model_validate(service.get_run_cases(published.run_id))
    for name in ("pipeline_result.pkl", "strategy.py", "config.yaml"):
        (published.workspace.runs / published.run_id / name).unlink(missing_ok=True)
    shutil.rmtree(published.workspace.raw_data, ignore_errors=True)
    shutil.rmtree(published.workspace.processed_data, ignore_errors=True)
    after = RunCasesResponse.model_validate(service.get_run_cases(published.run_id))
    assert after == expected


def test_report_renders_the_same_saved_bars_offline(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    result = _report(published, ["overview", "cases"])
    assert result["success"] is True, result
    html = _html(published, result)
    listing = RunCasesResponse.model_validate(
        _service(published).get_run_cases(published.run_id)
    )
    first = listing.cases[0]
    detail = RunCasesResponse.model_validate(
        _service(published).get_run_cases(published.run_id, trade_id=first.trade_id)
    )
    assert detail.case is not None
    assert "<svg" in html
    assert first.case_id in html
    for bar in detail.case.bars[:3]:
        assert bar.timestamp in html
    assert "來源：已保存執行案例（非合成、非重新執行）" in html
    assert "節選" in html
    assert "不是完整行為或績效代表" in html


def test_report_states_missing_case_evidence(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path, with_cases=False)
    result = _report(published, ["overview", "cases"])
    assert result["success"] is True, result
    html = _html(published, result)
    assert "案例不可取得" in html
    assert "此執行未保存案例資料" in html


def test_report_fails_instead_of_publishing_tampered_cases(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path)
    path = published.workspace.runs / published.run_id / "trade_cases.json"
    path.write_bytes(path.read_bytes().replace(b'"signal":1', b'"signal":0', 1))
    result = _report(published, ["overview", "cases"])
    assert result["success"] is False
    assert result["code"] in {
        "trade_case_artifact_invalid",
        "case_evidence_invalid",
        "report_generation_failed",
    }
    assert not (published.workspace.root / "reports").exists()


def test_report_manifest_records_case_availability_without_the_section(
    tmp_path: Path,
) -> None:
    published = publish_case_run(tmp_path)
    result = _report(published, ["overview"])
    assert result["success"] is True, result
    manifest_id = str(result["manifest_artifact_id"])
    artifact = published.store.get_artifact(manifest_id)
    assert artifact is not None
    from pathlib import Path as _Path

    manifest = _Path(str(artifact["path"])).read_text(encoding="utf-8")
    assert '"case_count"' in manifest
    assert '"cases"' in manifest


def _rewrite_with_valid_digest(published: PublishedCaseRun, tampered: object) -> None:
    """Simulate a corrupted producer: new bytes with a matching registered digest."""
    import hashlib

    from tradingdev.adapters.storage.trade_cases import TradeCaseStore
    from tradingdev.domain.performance.trade_cases import TradeCaseArtifacts

    artifacts = TradeCaseArtifacts.model_validate(tampered)
    content = TradeCaseStore._encode(artifacts)
    path = published.workspace.runs / published.run_id / "trade_cases.json"
    path.write_bytes(content)
    with published.store.connection() as connection:
        connection.execute(
            "update artifacts set sha256 = ? where artifact_id = ?",
            (hashlib.sha256(content).hexdigest(), f"{published.run_id}:trade_cases"),
        )


def _tampered_artifacts(published: PublishedCaseRun) -> object:
    artifacts = published.cases
    bundle = artifacts.scopes["full"]
    case = bundle.cases[0]
    bar = case.bars[0].model_copy(update={"close": case.bars[0].close + 1.0})
    tampered_case = case.model_copy(update={"bars": (bar, *case.bars[1:])})
    tampered_bundle = bundle.model_copy(
        update={"cases": (tampered_case, *bundle.cases[1:])}
    )
    return artifacts.model_copy(update={"scopes": {"full": tampered_bundle}})


def test_semantically_tampered_cases_are_rejected_even_with_a_valid_digest(
    tmp_path: Path,
) -> None:
    published = publish_case_run(tmp_path)
    _rewrite_with_valid_digest(published, _tampered_artifacts(published))
    response = _service(published).get_run_cases(published.run_id)
    assert response["success"] is False
    assert response["code"] == "case_evidence_invalid"


def test_report_refuses_semantically_tampered_cases_with_a_valid_digest(
    tmp_path: Path,
) -> None:
    published = publish_case_run(tmp_path)
    _rewrite_with_valid_digest(published, _tampered_artifacts(published))
    result = _report(published, ["overview", "cases"])
    assert result["success"] is False
    assert result["code"] == "case_evidence_invalid"
    assert not (published.workspace.root / "reports").exists()


def test_report_marks_a_rejected_attempt_without_a_fill(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path, kind="rejected")
    result = _report(published, ["overview", "cases"])
    assert result["success"] is True, result
    html = _html(published, result)
    assert "沒有交易引用（委託被拒絕）" in html
    assert "拒絕（size_is_zero）" in html
    assert "未成交，不是買入或賣出" in html
    assert "依委託規則" not in html


def test_report_marks_an_open_position_without_an_exit(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path, kind="open")
    result = _report(published, ["overview", "cases"])
    assert result["success"] is True, result
    html = _html(published, result)
    assert "期末未出場" in html
    assert "（窗外）" in html


def test_report_states_no_trades_for_an_empty_scope(tmp_path: Path) -> None:
    published = publish_case_run(tmp_path, kind="flat")
    result = _report(published, ["overview", "cases"])
    assert result["success"] is True, result
    html = _html(published, result)
    assert "此執行沒有成交，因此沒有成交案例。" in html
    assert "data-availability='empty'" in html
