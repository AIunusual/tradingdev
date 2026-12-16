"""Saved performance report versions are found and delivered without regeneration."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from mcp_types import CallToolResult
from tests.app.test_report_service import _save
from tests.mcp.http_harness import http_plan_server

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.artifact_service import ArtifactService
from tradingdev.app.job_store import JobStore
from tradingdev.app.report_service import ReportService
from tradingdev.app.trade_history_service import TradeHistoryService
from tradingdev.mcp.strict_server import StrictMCPServer
from tradingdev.mcp.tools import artifacts as artifact_tools
from tradingdev.mcp.tools import history as history_tools

if TYPE_CHECKING:
    from mcp.server import MCPServer


def _server(workspace: WorkspacePaths, store: SQLiteStore) -> MCPServer:
    server = StrictMCPServer("report-version-lookup")
    artifact_tools.register(server, ArtifactService(workspace=workspace, store=store))
    history_tools.register(
        server,
        TradeHistoryService(workspace=workspace, store=store),
        ReportService(workspace=workspace, store=store),
    )
    return server


def _call(server: MCPServer, name: str, **arguments: Any) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        result = await server.call_tool(name, arguments)
        assert isinstance(result, CallToolResult)
        assert result.structured_content is not None
        payload = result.structured_content
        assert isinstance(payload, dict)
        response = payload.get("result", payload)
        assert isinstance(response, dict)
        return response

    return asyncio.run(run())


def _seed(
    workspace: WorkspacePaths, store: SQLiteStore
) -> tuple[ReportService, dict[str, Any], dict[str, Any]]:
    reports = ReportService(workspace=workspace, store=store)
    _save((workspace, store, reports))
    first = reports.generate_report(["run"], sections=["overview", "settings"])
    second = reports.generate_report(["run"], sections=["settings"])
    assert first["success"] and second["success"]
    assert first["report_id"] != second["report_id"]
    return reports, first, second


def _manifest(
    server: MCPServer, manifest_id: str, registered_sha256: str
) -> dict[str, Any]:
    chunks: list[str] = []
    offset = 0
    while True:
        page = _call(
            server,
            "get_artifact",
            artifact_id=manifest_id,
            include_content=True,
            offset=offset,
            expected_sha256=registered_sha256,
        )
        assert page["success"] is True, page
        chunks.append(page["content"])
        info = page["content_page"]
        assert info["content_sha256"] == registered_sha256
        if info["next_offset"] is None:
            assert page["artifact"]["sha256"] == registered_sha256
            break
        offset = info["next_offset"]
    manifest = json.loads("".join(chunks))
    assert isinstance(manifest, dict)
    return manifest


def test_mcp_finds_both_saved_versions_and_their_differences(tmp_path: Path) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    _, first, second = _seed(workspace, store)
    artifacts_before = len(store.list_artifacts("run"))
    server = _server(workspace, store)

    manifests = _call(
        server,
        "list_artifacts",
        run_id="run",
        artifact_type="research_report_manifest",
    )
    html_pages = _call(
        server, "list_artifacts", run_id="run", artifact_type="research_report_html"
    )
    assert manifests["total"] == 2 and html_pages["total"] == 2

    found: dict[tuple[str, ...], str] = {}
    for row in manifests["items"]:
        manifest = _manifest(server, row["artifact_id"], row["sha256"])
        assert manifest["run_ids"] == ["run"]
        assert manifest["report_id"] == manifest["content_sha256"]
        found[tuple(manifest["sections"])] = manifest["report_id"]
    assert set(found) == {("overview", "settings"), ("settings",)}
    assert found[("overview", "settings")] == first["report_id"]
    assert found[("settings",)] == second["report_id"]

    html_ids = {row["artifact_id"] for row in html_pages["items"]}
    assert f"report:{first['report_id']}:html" in html_ids
    assert f"report:{second['report_id']}:html" in html_ids
    matching = [key for key in found if "settings" in key]
    assert len(matching) == 2
    distinguishing = {"overview" in key for key in matching}
    assert distinguishing == {True, False}

    missing = _call(
        server,
        "get_artifact",
        artifact_id="report:" + "0" * 64 + ":manifest",
        include_content=True,
    )
    assert missing["success"] is False and missing["code"] == "artifact_not_found"
    assert len(store.list_artifacts("run")) == artifacts_before
    assert JobStore(workspace=workspace, store=store).list_all_jobs() == []


def test_lookup_guidance_uses_saved_artifacts_and_waits_for_choice(
    tmp_path: Path,
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = _server(workspace, store)
    descriptions = {
        tool.name: tool.description or "" for tool in asyncio.run(server.list_tools())
    }
    root = Path(__file__).parents[2]
    report_doc = (root / "docs" / "reports.md").read_text(encoding="utf-8")
    lookup_doc = (root / "docs" / "run_artifacts.md").read_text(encoding="utf-8")

    sections = descriptions["get_report_sections"]
    assert "previously published" in sections
    assert "list_artifacts" in sections and "get_artifact" in sections
    assert "wait for the user's choice" in sections
    assert "do not call generate_report" in sections

    listing = descriptions["list_artifacts"]
    assert "research_report_manifest" in listing
    assert "research_report_html" in listing
    assert "get_artifact" in listing
    flat_listing = " ".join(listing.split())
    assert "scope may be unknown" in flat_listing
    assert "metadata.run_ids" in listing

    reading = descriptions["get_artifact"]
    assert "saved report manifest" in reading
    assert "expected_sha256" in reading
    assert "including the first" in reading
    assert "mid-read changes" in reading

    assert "Finding a previously published report version" in report_doc
    assert "run_id=None" in report_doc
    assert "metadata.run_ids" in report_doc
    assert "wait for the user's choice" in report_doc
    assert "one or more runs" in lookup_doc
    assert "metadata.run_ids" in lookup_doc
    assert "never regenerate" in report_doc


def test_lookup_guidance_covers_unknown_report_scope(
    tmp_path: Path,
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = _server(workspace, store)
    descriptions = {
        tool.name: tool.description or "" for tool in asyncio.run(server.list_tools())
    }
    root = Path(__file__).parents[2]
    report_doc = (root / "docs" / "reports.md").read_text(encoding="utf-8")
    lookup_doc = (root / "docs" / "run_artifacts.md").read_text(encoding="utf-8")

    listing = descriptions["list_artifacts"]
    flat_listing = " ".join(listing.split())
    assert "scope may be unknown" in flat_listing
    assert "also without it" in flat_listing
    assert "metadata.run_ids" in listing

    flat_report_doc = " ".join(report_doc.split())
    assert "Do not infer the saved report's scope from the request" in flat_report_doc
    assert "regardless of whether the scope is known" in flat_report_doc
    assert "metadata.run_ids" in report_doc

    assert "including when the scope is unknown" in lookup_doc
    assert "without a run filter" in lookup_doc
    assert "metadata.run_ids" in lookup_doc


def test_lookup_guidance_honors_explicit_report_scope(tmp_path: Path) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = _server(workspace, store)
    descriptions = {
        tool.name: tool.description or "" for tool in asyncio.run(server.list_tools())
    }
    root = Path(__file__).parents[2]
    report_doc = (root / "docs" / "reports.md").read_text(encoding="utf-8")
    lookup_doc = (root / "docs" / "run_artifacts.md").read_text(encoding="utf-8")
    requirements = (root / "docs" / "requirements" / "results.md").read_text(
        encoding="utf-8"
    )

    flat_listing = " ".join(descriptions["list_artifacts"].split())
    assert "explicit scope" in flat_listing
    assert "exact equality" in flat_listing
    assert "containment" in flat_listing
    assert "fixed_comparison.candidates" in flat_listing
    assert "failed candidates" in flat_listing

    flat_report_doc = " ".join(report_doc.split())
    assert "explicitly limits the scope" in flat_report_doc
    assert "complete saved scope equals the requested set" in flat_report_doc
    assert "an A+B report never satisfies a request for only A" in flat_report_doc
    assert "when the requested scope is unknown" in flat_report_doc
    assert "Compare the complete saved scope" in flat_report_doc
    assert "ordinary report" in flat_report_doc
    assert "fixed_comparison.candidates" in flat_report_doc
    assert "failed, cancelled and not-run candidates" in flat_report_doc

    assert "exact equality for an explicitly requested scope" in lookup_doc
    assert "containment when the scope is unknown" in lookup_doc
    assert "fixed_comparison.candidates" in lookup_doc
    assert "failed candidates omitted" in lookup_doc
    assert "完全相等" in requirements
    assert "fixed_comparison.candidates" in requirements
    assert "含失敗、取消與未執行候選" in requirements


def test_registered_report_identity_and_hash_verify_http_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check() -> None:
        async with (
            http_plan_server(monkeypatch) as runtime,
            runtime.connect() as client,
        ):
            workspace = WorkspacePaths(runtime.root / "workspace")
            store = SQLiteStore(workspace)
            _, first, _ = _seed(workspace, store)
            listed = await client.call(
                "list_artifacts",
                run_id="run",
                artifact_type="research_report_html",
            )
            matching = [
                row
                for row in listed["items"]
                if row["artifact_id"] == first["artifact_id"]
            ]
            assert len(matching) == 1
            row = matching[0]
            assert row["sha256"] == first["sha256"]

            result = await client.call(
                "get_artifact_download",
                artifact_id=row["artifact_id"],
                expected_sha256=row["sha256"],
            )
            assert result["success"] is True
            async with httpx.AsyncClient() as reader:
                response = await reader.get(result["download_url"])
                assert response.status_code == 200
                content = response.content
            assert hashlib.sha256(content).hexdigest() == row["sha256"]
            assert content == Path(first["path"]).read_bytes()

            # Losing the original saved sources must not affect the intact report.
            for source in store.list_artifacts("run"):
                if source["artifact_type"] in {"performance_json", "observations_json"}:
                    Path(source["path"]).rename(f"{source['path']}.unavailable")
            refreshed = await client.call(
                "get_artifact_download",
                artifact_id=row["artifact_id"],
                expected_sha256=row["sha256"],
            )
            assert refreshed["success"] is True
            async with httpx.AsyncClient() as reader:
                after = await reader.get(refreshed["download_url"])
                assert after.status_code == 200 and after.content == content
            assert runtime.context.service.jobs.list_all_jobs() == []

    asyncio.run(check())


def test_changed_saved_html_is_refused_by_registered_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check() -> None:
        async with (
            http_plan_server(monkeypatch) as runtime,
            runtime.connect() as client,
        ):
            workspace = WorkspacePaths(runtime.root / "workspace")
            store = SQLiteStore(workspace)
            _, first, _ = _seed(workspace, store)
            path = Path(first["path"])
            path.write_bytes(path.read_bytes() + b"<!-- changed -->")
            rejected = await client.call(
                "get_artifact_download",
                artifact_id=first["artifact_id"],
                expected_sha256=first["sha256"],
            )
            assert rejected["success"] is False
            assert rejected["code"] == "artifact_delivery_invalid"
            assert "download_url" not in rejected
            assert "bytes changed" in rejected["error"]

            path.unlink()
            missing = await client.call(
                "get_artifact_download",
                artifact_id=first["artifact_id"],
                expected_sha256=first["sha256"],
            )
            assert missing["success"] is False
            assert missing["code"] == "artifact_delivery_invalid"
            assert "download_url" not in missing
            assert runtime.context.service.jobs.list_all_jobs() == []

    asyncio.run(check())


def test_paged_manifest_copy_rejects_changed_bytes(tmp_path: Path) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    _, _, second = _seed(workspace, store)
    server = _server(workspace, store)
    manifest_id = f"report:{second['report_id']}:manifest"
    first_page = _call(
        server, "get_artifact", artifact_id=manifest_id, include_content=True
    )
    assert first_page["success"] is True
    observed = first_page["content_page"]["content_sha256"]
    record = store.get_artifact(manifest_id)
    assert record is not None
    path = Path(record["path"])
    assert path.exists()
    path.write_bytes(b"{}")
    rejected = _call(
        server,
        "get_artifact",
        artifact_id=manifest_id,
        include_content=True,
        expected_sha256=observed,
    )
    assert rejected["success"] is False
    assert rejected["code"] == "artifact_content_changed"


def test_artifact_read_failure_paths_are_explicit(tmp_path: Path) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    service = ArtifactService(workspace=workspace, store=store)
    text = workspace.root / "note.txt"
    text.write_text("hello", encoding="utf-8")
    binary = workspace.root / "blob.bin"
    binary.write_bytes(b"\xff\xfe")
    directory = workspace.root / "folder"
    directory.mkdir()
    for artifact_id, path in (
        ("note", text),
        ("blob", binary),
        ("folder", directory),
    ):
        store.create_artifact(
            artifact_id=artifact_id,
            run_id=None,
            artifact_type="fixture",
            path=path,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            if path.is_file()
            else None,
        )

    metadata = service.get_artifact("note")
    assert metadata["success"] is True and "content" not in metadata
    assert service.get_artifact("note", offset=1)["code"] == "invalid_artifact_request"
    assert (
        service.get_artifact("note", expected_sha256="0" * 64)["code"]
        == "invalid_artifact_request"
    )
    assert (
        service.get_artifact("note", include_content=True, offset=-1)["code"]
        == "invalid_artifact_request"
    )

    text.unlink()
    assert (
        service.get_artifact("note", include_content=True)["code"]
        == "artifact_file_missing"
    )
    assert (
        service.get_artifact("blob", include_content=True)["code"]
        == "artifact_not_text"
    )
    assert (
        service.get_artifact("folder", include_content=True)["code"]
        == "artifact_file_unreadable"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        service.read_download("blob", "not-a-hash")


def test_manifest_lookup_rejects_change_before_the_first_page(tmp_path: Path) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    _, _, second = _seed(workspace, store)
    manifest_id = f"report:{second['report_id']}:manifest"
    record = store.get_artifact(manifest_id)
    assert record is not None
    path = Path(record["path"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["commentary"] = [{"title": "changed", "text": "tampered before read"}]
    path.write_text(json.dumps(payload), encoding="utf-8")

    server = _server(workspace, store)
    with pytest.raises(AssertionError, match="artifact_content_changed"):
        _manifest(server, manifest_id, str(record["sha256"]))


def test_multi_run_report_is_found_by_unfiltered_manifest_lookup(
    tmp_path: Path,
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    reports = ReportService(workspace=workspace, store=store)
    _save((workspace, store, reports))
    _save((workspace, store, reports), run_id="run-b")
    made = reports.generate_report(["run", "run-b"], sections=["settings"])
    assert made["success"] is True
    report_id = made["report_id"]
    manifest_id = f"report:{report_id}:manifest"
    artifacts_before = len(store.list_artifacts())
    server = _server(workspace, store)

    scoped = _call(
        server,
        "list_artifacts",
        run_id="run",
        artifact_type="research_report_manifest",
    )
    assert all(item["artifact_id"] != manifest_id for item in scoped["items"])

    items: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = _call(
            server,
            "list_artifacts",
            artifact_type="research_report_manifest",
            offset=offset,
        )
        items.extend(page["items"])
        if page["next_offset"] is None:
            break
        offset = page["next_offset"]
    found = [item for item in items if item["artifact_id"] == manifest_id]
    assert len(found) == 1
    assert found[0]["run_id"] is None

    record = _call(server, "get_artifact", artifact_id=manifest_id)
    assert record["success"] is True
    assert record["artifact"]["metadata"]["run_ids"] == ["run", "run-b"]
    manifest = _manifest(server, manifest_id, found[0]["sha256"])
    assert manifest["run_ids"] == ["run", "run-b"]
    assert manifest["sections"] == ["settings"]

    html = _call(server, "get_artifact", artifact_id=f"report:{report_id}:html")
    assert html["success"] is True
    assert html["artifact"]["sha256"] == made["sha256"]

    assert len(store.list_artifacts()) == artifacts_before
    assert JobStore(workspace=workspace, store=store).list_all_jobs() == []
