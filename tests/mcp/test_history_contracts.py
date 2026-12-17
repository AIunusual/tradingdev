"""History/report contracts through real MCP dispatch and persisted observations."""

from __future__ import annotations

import asyncio
import base64
import csv
import io
import math
import re
from pathlib import Path
from statistics import mean, stdev
from typing import TYPE_CHECKING, Any, get_args

import pytest
from jsonschema import Draft202012Validator
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp_types import CallToolResult
from pydantic import ValidationError
from tests.strategy_fixtures import GENERATED_PROGRAM

from tradingdev.adapters.storage.execution_manifests import ExecutionManifestStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths, sha256_file
from tradingdev.adapters.storage.performance import PerformanceStore
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.contracts.common import ContractModel, ErrorResponse
from tradingdev.app.contracts.history import (
    FindRunsResponse,
    HistoryQueryError,
    RunAccountHistoryResponse,
    RunEquityResponse,
    RunExecutionsResponse,
    RunTradesResponse,
)
from tradingdev.app.contracts.reports import ReportResponse, ReportSectionCatalog
from tradingdev.app.contracts.statistics import (
    BreakevenSummaryRecord,
    DSRRecord,
    PerformanceSummaryRecord,
    PSRRecord,
    SharpeIntervalRecord,
    StatisticsAnalysisResponse,
    StatisticsQueryError,
    TradeSummaryRecord,
)
from tradingdev.app.report_service import ReportService
from tradingdev.app.statistics_service import StatisticsService
from tradingdev.app.trade_history_service import TradeHistoryService
from tradingdev.domain.execution import ExecutionManifest
from tradingdev.domain.performance.artifacts import (
    PerformanceScope,
    ScopeObservations,
    build_artifacts,
)
from tradingdev.domain.strategies.execution import StrategyExecution
from tradingdev.mcp.strict_server import StrictMCPServer
from tradingdev.mcp.tools import history, runs

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(params=[MCPServer, StrictMCPServer], ids=["sdk", "strict"])
def context(
    tmp_path: Path, request: pytest.FixtureRequest
) -> Iterator[
    tuple[WorkspacePaths, SQLiteStore, MCPServer, TradeHistoryService, ReportService]
]:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    service = TradeHistoryService(workspace=workspace, store=store)
    reports = ReportService(workspace=workspace, store=store)
    server: MCPServer = request.param("history-contract-test")
    history.register(server, service, reports)
    _publish(workspace, store)
    yield workspace, store, server, service, reports


def _publish(
    workspace: WorkspacePaths,
    store: SQLiteStore,
    *,
    run_id: str = "run",
    missing_entry: bool = False,
    timestamps: bool = True,
    settings: dict[str, Any] | None = None,
    equity_curve: list[float] | None = None,
) -> None:
    params = {"fast": 12, "slow": 26, "nested": {"signal": 9}}
    config = {
        "strategy": {"id": "macd_fixture", "parameters": {"fast": 12}},
        "backtest": {
            "symbol": "BTC/USDT",
            "timeframe": "1d",
            "start_date": "2024-01-01",
            "end_date": "2024-01-03",
            "init_cash": 1000.0,
            "fees": 0.0004,
            "slippage": 0.0,
        },
    }
    manifest = ExecutionManifest.create(
        kind="backtest",
        config=config,
        strategy_execution=StrategyExecution(
            kind="generated", program=GENERATED_PROGRAM, constructor_kwargs=params
        ),
    )
    path = ExecutionManifestStore(workspace).publish(run_id, manifest)
    store.create_run(
        run_id=run_id,
        job_id="job",
        strategy_id="macd_fixture",
        artifact_dir=path.parent,
        manifest_hash=manifest.manifest_hash,
        metrics={"total_pnl": 15.0},
        dataset_id="historical-data-fingerprint",
    )
    store.create_artifact(
        artifact_id=f"{run_id}:execution_manifest",
        run_id=run_id,
        artifact_type="execution_manifest",
        path=path,
        sha256=sha256_file(path),
    )
    scope = PerformanceScope.model_validate(
        {
            "mode": "signal",
            "values": {"total_pnl": 15.0},
            "parameters": params,
            "metadata": {
                "execution_context": config["backtest"],
                "settings": settings
                if settings is not None
                else {
                    "initial_cash": 1000.0,
                    "frequency": "1d",
                    "periods_per_year": 365.0,
                    "risk_free_rate": 0.0,
                    "return_std_ddof": 1,
                    "period_pnl_ddof": 0,
                    "missing_dates": "not_filled",
                    "trade_scope": "closed",
                    "calendar_timezone": "UTC",
                },
            },
        }
    )
    values = [1000.0, 1010.0, 1015.0] if equity_curve is None else equity_curve
    curve: list[float | None] = [*values]
    observations = ScopeObservations(
        init_cash=1000.0,
        equity_curve=curve,
        returns=[
            0.0,
            *[
                (later - earlier) / earlier
                for earlier, later in zip(values, values[1:], strict=False)
            ],
        ],
        timestamps=[f"2024-01-{day:02d}T00:00:00Z" for day in range(1, len(values) + 1)]
        if timestamps
        else None,
        trades=[
            {
                "entry_idx": 0,
                "exit_idx": 1,
                "direction": 1,
                "status": "closed",
                "size": 0.01,
                "entry_price": 100.0,
                "exit_price": 110.0,
                "entry_fees": 0.1,
                "exit_fees": 0.11,
                "fee": 0.21,
                "net_pnl": 0.79,
            },
            {
                "entry_idx": 1,
                "exit_idx": 2,
                "direction": -1,
                "status": "open",
                "size": 0.02,
                "entry_price": 110.0,
                "exit_price": 105.0,
                "entry_fees": 0.11,
                "exit_fees": 0.0,
                "fee": 0.11,
                "net_pnl": -0.01,
            },
        ],
    )
    if missing_entry:
        observations.trades[0].pop("entry_idx")
    PerformanceStore(workspace, store).publish(
        build_artifacts(
            run_id,
            manifest.manifest_hash,
            "full",
            {"full": scope},
            {"full": observations},
        )
    )


async def _call(
    server: MCPServer, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    """Validate the actual structured MCP payload against its advertised schema."""
    result = await server.call_tool(name, arguments)
    assert isinstance(result, CallToolResult)
    assert result.structured_content is not None
    payload = result.structured_content
    assert isinstance(payload, dict)
    tool = next(tool for tool in await server.list_tools() if tool.name == name)
    assert tool.output_schema is not None
    Draft202012Validator(tool.output_schema).validate(payload)
    response = payload.get("result", payload)
    assert isinstance(response, dict)
    return response


def test_history_tool_schemas_and_real_paginated_queries(
    context: tuple[
        WorkspacePaths, SQLiteStore, MCPServer, TradeHistoryService, ReportService
    ],
) -> None:
    _, _, server, _, _ = context

    async def check() -> None:
        tools = {tool.name: tool for tool in await server.list_tools()}
        assert set(tools) == {
            "find_runs",
            "get_run_trades",
            "get_run_equity",
            "get_run_executions",
            "get_run_account_history",
            "get_report_sections",
            "get_run_diagnostics",
            "generate_report",
        }
        for name, tool in tools.items():
            Draft202012Validator.check_schema(tool.input_schema)
            assert tool.output_schema is not None
            Draft202012Validator.check_schema(tool.output_schema)
            if isinstance(server, StrictMCPServer):
                assert tool.input_schema["additionalProperties"] is False
            assert tool.annotations is not None
            assert tool.annotations.read_only_hint is (name != "generate_report")
            assert tool.annotations.destructive_hint is False
            assert tool.annotations.open_world_hint is False
        assert "run_id" in tools["get_run_trades"].input_schema["required"]
        assert "scope" not in tools["get_run_trades"].input_schema["required"]
        # Strategy parameter names are dynamic even though top-level names are closed.
        Draft202012Validator(tools["find_runs"].input_schema).validate(
            {"parameters": {"user_parameter": {"leaf": 7}}}
        )
        found = FindRunsResponse.model_validate(
            await _call(
                server,
                "find_runs",
                {
                    "strategy_id": "macd_fixture",
                    "parameters": {"nested": {"signal": 9}},
                    "symbol": "BTC/USDT",
                    "timeframe": "1d",
                    "limit": 1,
                },
            )
        )
        assert found.complete and found.matched == 1
        assert found.runs[0].parameters == {
            "fast": 12,
            "slow": 26,
            "nested": {"signal": 9},
        }
        first = RunTradesResponse.model_validate(
            await _call(server, "get_run_trades", {"run_id": "run", "limit": 1})
        )
        assert first.next_offset == 1 and first.trades[0].trade_id == 0
        second = RunTradesResponse.model_validate(
            await _call(
                server, "get_run_trades", {"run_id": "run", "offset": 1, "limit": 1}
            )
        )
        assert second.trades[0].trade_id == 1 and second.next_offset is None
        selected = RunTradesResponse.model_validate(
            await _call(
                server,
                "get_run_trades",
                {
                    "run_id": "run",
                    "scope": "full",
                    "status": "open",
                    "direction": "short",
                    "entry_start": "2024-01-02",
                    "entry_end": "2024-01-02",
                },
            )
        )
        assert selected.matched == 1 and selected.total == 2
        assert selected.trades[0].exit_timestamp is None
        assert selected.trades[0].exit_price is None
        assert selected.trades[0].mark_timestamp == "2024-01-03T00:00:00+00:00"
        assert selected.trades[0].mark_price == 105.0
        assert selected.trades[0].record["exit_price"] == 105.0
        equity = RunEquityResponse.model_validate(
            await _call(
                server,
                "get_run_equity",
                {
                    "run_id": "run",
                    "start": "2024-01-02",
                    "end": "2024-01-03",
                    "limit": 1,
                },
            )
        )
        assert equity.init_cash == 1000 and equity.equity_basis == "account_equity"
        assert equity.total == 3 and equity.matched == 2 and equity.next_offset == 1
        assert equity.points[0].bar_index == 1 and equity.points[0].equity == 1010.0
        executions = RunExecutionsResponse.model_validate(
            await _call(server, "get_run_executions", {"run_id": "run"})
        )
        assert executions.availability == "not_recorded"
        assert executions.records == [] and executions.total == 0
        accounts = RunAccountHistoryResponse.model_validate(
            await _call(server, "get_run_account_history", {"run_id": "run"})
        )
        assert accounts.availability == "not_recorded"
        assert accounts.states == [] and accounts.total == 0

    asyncio.run(check())


def test_trade_date_filter_excludes_individual_unknown_times_through_mcp(
    context: tuple[
        WorkspacePaths, SQLiteStore, MCPServer, TradeHistoryService, ReportService
    ],
) -> None:
    workspace, store, server, _, _ = context
    _publish(workspace, store, run_id="mixed", missing_entry=True)
    _publish(workspace, store, run_id="missing_series", timestamps=False)

    async def check() -> None:
        unfiltered = RunTradesResponse.model_validate(
            await _call(server, "get_run_trades", {"run_id": "mixed"})
        )
        assert unfiltered.total == unfiltered.matched == 2
        assert [trade.trade_id for trade in unfiltered.trades] == [0, 1]
        assert unfiltered.trades[0].entry_timestamp is None
        selected = RunTradesResponse.model_validate(
            await _call(
                server,
                "get_run_trades",
                {
                    "run_id": "mixed",
                    "entry_start": "2024-01-02",
                    "entry_end": "2024-01-02",
                },
            )
        )
        assert (selected.total, selected.matched, selected.next_offset) == (2, 1, None)
        assert [trade.trade_id for trade in selected.trades] == [1]
        assert selected.trades[0].entry_timestamp == "2024-01-02T00:00:00+00:00"
        missing = HistoryQueryError.model_validate(
            await _call(
                server,
                "get_run_trades",
                {"run_id": "missing_series", "entry_start": "2024-01-01"},
            )
        )
        assert missing.code == "timestamps_unavailable"

    asyncio.run(check())


def test_report_catalogue_and_composition_are_real_reusable_artifacts(
    context: tuple[
        WorkspacePaths, SQLiteStore, MCPServer, TradeHistoryService, ReportService
    ],
) -> None:
    workspace, store, server, _, _ = context
    before = {
        path: path.read_bytes() for path in (workspace.runs / "run").glob("*.json")
    }

    async def check() -> None:
        catalog = ReportSectionCatalog.model_validate(
            await _call(server, "get_report_sections", {})
        )
        assert [section.id for section in catalog.sections] == [
            "overview",
            "research",
            "settings",
            "metrics",
            "benchmark",
            "equity",
            "ledger",
            "trades",
            "limitations",
            "provenance",
            "ml",
        ]
        assert catalog.templates["standard"] == [
            section.id for section in catalog.sections if section.id != "ml"
        ]
        assert catalog.templates["ml_research"] == ["ml"]
        assert catalog.templates["trades"] == [
            "overview",
            "research",
            "ledger",
            "trades",
            "provenance",
        ]
        args = {
            "run_ids": ["run"],
            "sections": ["overview", "settings", "metrics", "trades"],
            "commentary": [
                {"title": "使用者觀察", "text": "<script>unsafe()</script> 僅為解讀"}
            ],
        }
        report = ReportResponse.model_validate(
            await _call(server, "generate_report", args)
        )
        assert report.scope_count == 1 and report.run_ids == ["run"]
        path = Path(report.path)
        assert path.is_relative_to(workspace.root / "reports")
        assert path.is_file() and report.sha256 == sha256_file(path)
        assert "&lt;script&gt;unsafe()&lt;/script&gt;" in path.read_text()
        assert "<script>unsafe()</script>" not in path.read_text()
        assert "<th>進場時間（UTC）</th>" in path.read_text()
        assert "<th>單邊手續費率</th>" in path.read_text()
        assert "<th>總淨損益</th>" in path.read_text()
        assert "<th>執行識別碼</th>" in path.read_text()
        encoded = re.findall(
            r"data-table-csv='trades-0-0' data-csv='([^']*)'", path.read_text()
        )
        assert len(encoded) == 1
        rows = list(
            csv.DictReader(
                io.StringIO(base64.b64decode(encoded[0]).decode("utf-8-sig"))
            )
        )
        assert rows and "淨損益（報價貨幣）" in rows[0]
        assert "net_pnl" not in rows[0]
        assert list(rows[0])[:4] == [
            "序號",
            "進場時間（UTC）",
            "平倉時間（UTC）",
            "期末估值時間（UTC）",
        ]
        assert "<th>淨損益（報價貨幣）</th>" in path.read_text()
        assert "data-table-json='0:0:trades'" in path.read_text()
        assert "href='#result-0-0'" in path.read_text()
        assert "href='#overview'" in path.read_text()
        assert store.get_artifact(report.artifact_id) is not None
        assert store.get_artifact(report.manifest_artifact_id) is not None
        again = ReportResponse.model_validate(
            await _call(server, "generate_report", args)
        )
        assert again == report
        commentary_only = ReportResponse.model_validate(
            await _call(server, "generate_report", {"run_ids": ["run"], "sections": []})
        )
        assert commentary_only.report_id != report.report_id

    asyncio.run(check())
    assert before == {path: path.read_bytes() for path in before}


@pytest.mark.parametrize(
    ("name", "arguments", "code"),
    [
        ("find_runs", {"limit": 501}, "invalid_history_query"),
        ("get_run_trades", {"run_id": "run", "offset": -1}, "invalid_history_query"),
        (
            "get_run_trades",
            {"run_id": "run", "entry_start": "yesterday"},
            "invalid_history_query",
        ),
        (
            "get_run_trades",
            {"run_id": "run", "scope": "made_up"},
            "unknown_history_scope",
        ),
        ("get_run_equity", {"run_id": "run", "limit": 0}, "invalid_history_query"),
        (
            "get_run_equity",
            {"run_id": "run", "start": "2025-01-01", "end": "2024-01-01"},
            "invalid_history_query",
        ),
        ("get_run_equity", {"run_id": "missing"}, "run_not_found"),
        ("get_run_executions", {"run_id": "missing"}, "run_not_found"),
        ("get_run_account_history", {"run_id": "missing"}, "run_not_found"),
        (
            "get_run_executions",
            {"run_id": "run", "limit": 501},
            "invalid_history_query",
        ),
        (
            "get_run_account_history",
            {"run_id": "run", "offset": -1},
            "invalid_history_query",
        ),
        ("generate_report", {"run_ids": []}, "invalid_report_runs"),
        (
            "generate_report",
            {"run_ids": ["run"], "sections": ["missing"]},
            "invalid_report_sections",
        ),
        (
            "generate_report",
            {"run_ids": ["run"], "sections": ["executions"]},
            "invalid_report_sections",
        ),
        (
            "generate_report",
            {"run_ids": ["run"], "sections": ["account_history"]},
            "invalid_report_sections",
        ),
        (
            "generate_report",
            {"run_ids": ["run"], "commentary": [{"title": "", "text": "x"}]},
            "invalid_report_commentary",
        ),
        ("generate_report", {"run_ids": ["missing"]}, "run_not_found"),
    ],
)
def test_expected_application_errors_match_advertised_union(
    context: tuple[
        WorkspacePaths, SQLiteStore, MCPServer, TradeHistoryService, ReportService
    ],
    name: str,
    arguments: dict[str, Any],
    code: str,
) -> None:
    response = asyncio.run(_call(context[2], name, arguments))
    parsed = (
        ErrorResponse.model_validate(response)
        if name == "generate_report"
        else HistoryQueryError.model_validate(response)
    )
    assert parsed.code == code
    if code == "unknown_history_scope":
        assert response["available_scopes"] == ["full"]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("get_run_trades", {}),
        ("get_run_trades", {"run_id": "run", "direction": "both"}),
        ("get_run_trades", {"run_id": "run", "status": "filled"}),
        ("get_run_equity", {"run_id": "run", "limit": 1.5}),
        ("get_run_executions", {"run_id": "run", "status": "open"}),
        ("get_run_executions", {"run_id": "run", "side": "long"}),
        ("get_run_account_history", {}),
        ("generate_report", {"run_ids": "run"}),
        (
            "generate_report",
            {
                "run_ids": ["run"],
                "commentary": [{"title": "x", "text": "y", "html": True}],
            },
        ),
    ],
)
def test_invalid_typed_arguments_are_rejected_before_service_dispatch(
    context: tuple[
        WorkspacePaths, SQLiteStore, MCPServer, TradeHistoryService, ReportService
    ],
    name: str,
    arguments: dict[str, Any],
) -> None:
    with pytest.raises(ToolError):
        asyncio.run(context[2].call_tool(name, arguments))
    assert not (context[0].root / "reports").exists()


def test_strict_boundary_rejects_unknown_names_for_every_history_tool(
    tmp_path: Path,
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = StrictMCPServer("history-unknown-arguments")
    history.register(
        server,
        TradeHistoryService(workspace=workspace, store=store),
        ReportService(workspace=workspace, store=store),
    )

    async def check() -> None:
        for tool in await server.list_tools():
            with pytest.raises(ToolError, match="Unknown arguments.*unexpected"):
                await server.call_tool(tool.name, {"unexpected": True})

    asyncio.run(check())


@pytest.mark.parametrize(
    "name",
    [
        "find_runs",
        "get_run_trades",
        "get_run_equity",
        "get_run_executions",
        "get_run_account_history",
        "get_report_sections",
        "generate_report",
    ],
)
@pytest.mark.parametrize(
    "broken", [{"success": True}, {"success": False, "error": "missing code"}]
)
def test_service_schema_drift_is_not_returned_as_an_unvalidated_payload(
    context: tuple[
        WorkspacePaths, SQLiteStore, MCPServer, TradeHistoryService, ReportService
    ],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    broken: dict[str, Any],
) -> None:
    _, _, server, service, reports = context
    target = reports if name in {"generate_report", "get_report_sections"} else service
    monkeypatch.setattr(target, name, lambda *_args, **_kwargs: broken)
    arguments: dict[str, Any] = {}
    if name in {
        "get_run_trades",
        "get_run_equity",
        "get_run_executions",
        "get_run_account_history",
    }:
        arguments["run_id"] = "run"
    if name == "generate_report":
        arguments["run_ids"] = ["run"]
    with pytest.raises(
        UnexpectedToolError, match=f"^Error executing tool {name}$"
    ) as caught:
        asyncio.run(server.call_tool(name, arguments))
    assert isinstance(caught.value.__cause__, ValidationError)


def test_statistics_tools_share_one_service_and_keep_unavailable_explicit(
    context: tuple[
        WorkspacePaths, SQLiteStore, MCPServer, TradeHistoryService, ReportService
    ],
) -> None:
    workspace, store, _, _, _ = context
    server = MCPServer("statistics-contract-test")
    statistics = StatisticsService(workspace=workspace, store=store)
    runs.register_statistics(server, statistics)

    async def check() -> None:
        tools = {tool.name: tool for tool in await server.list_tools()}
        assert "analyze_run_statistics" in tools
        assert tools["analyze_run_statistics"].annotations is not None
        assert tools["analyze_run_statistics"].annotations.read_only_hint is False
        payload = await _call(
            server, "analyze_run_statistics", {"run_id": "run", "scope": "full"}
        )
        response = StatisticsAnalysisResponse.model_validate(payload)
        assert response.summary.status == "available"
        assert response.inference.interval.status == "unavailable"
        assert response.inference.interval.unavailable is not None
        assert response.inference.interval.unavailable.next_step
        saved = await _call(
            server,
            "analyze_run_statistics",
            {"run_id": "run", "scope": "full", "save_artifact": True},
        )
        artifact = StatisticsAnalysisResponse.model_validate(saved).artifact
        assert artifact is not None and artifact.artifact_type == "statistics_analysis"
        missing = await _call(
            server, "analyze_run_statistics", {"run_id": "unknown", "scope": None}
        )
        error = StatisticsQueryError.model_validate(missing)
        assert error.success is False and error.code == "run_not_found"

    asyncio.run(check())


def test_statistics_mcp_reports_missing_return_ddof(tmp_path: Path) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    settings = {
        "initial_cash": 1000.0,
        "frequency": "1d",
        "periods_per_year": 365.0,
        "risk_free_rate": 0.0,
        "period_pnl_ddof": 0,
        "missing_dates": "not_filled",
        "trade_scope": "closed",
        "calendar_timezone": "UTC",
    }
    _publish(workspace, store, settings=settings)
    server = MCPServer("statistics-missing-ddof-test")
    runs.register_statistics(
        server, StatisticsService(workspace=workspace, store=store)
    )

    async def check() -> None:
        payload = await _call(
            server, "analyze_run_statistics", {"run_id": "run", "scope": "full"}
        )
        response = StatisticsAnalysisResponse.model_validate(payload)
        assert response.settings.return_std_ddof is None
        assert response.summary.result is not None
        assert response.summary.result.sharpe_ratio is None
        assert response.summary.result.return_information_ratio is None
        unavailable = response.summary.result.unavailable
        assert unavailable["sharpe_ratio"] == "unsupported_return_std_ddof"
        assert unavailable["return_information_ratio"] == "unsupported_return_std_ddof"
        guidance = response.metric_guidance["unsupported_return_std_ddof"]
        assert (
            guidance.reason == "unsupported_return_std_ddof"
            and "ddof=1" in guidance.next_step
        )
        assert response.source.source_hash[:12] in guidance.source

    asyncio.run(check())


def _resolve(schema: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    """Follow local references so a client-visible node can be inspected."""
    seen: set[str] = set()
    while "$ref" in node:
        reference = node["$ref"]
        assert reference.startswith("#/"), reference
        assert reference not in seen, reference
        seen.add(reference)
        target: Any = schema
        for key in reference[2:].split("/"):
            target = target[key.replace("~1", "/").replace("~0", "~")]
        node = target
    return node


def _success_response(schema: dict[str, Any]) -> dict[str, Any]:
    """The advertised success shape, not the query-error alternative."""
    for branch in schema["properties"]["result"]["anyOf"]:
        node = _resolve(schema, branch)
        if node["properties"].get("success", {}).get("const") is True:
            return node
    raise AssertionError("the registered schema advertises no success response")


def _record_schema(
    schema: dict[str, Any], response: dict[str, Any], *path: str
) -> dict[str, Any]:
    """Resolve one result block to the record object clients must be able to read."""
    node = response
    for name in path:
        node = _resolve(schema, node["properties"][name])
    node = _resolve(schema, node["properties"]["result"])
    branches = [branch for branch in node["anyOf"] if branch != {"type": "null"}]
    assert len(branches) == 1, path
    return _resolve(schema, branches[0])


def _accepts_null(schema: dict[str, Any], node: dict[str, Any]) -> bool:
    """Whether the advertised value may be null, independent of schema style."""
    node = _resolve(schema, node)
    if node.get("type") == "null":
        return True
    if isinstance(node.get("type"), list) and "null" in node["type"]:
        return True
    if "const" in node and node["const"] is None:
        return True
    return any(
        _accepts_null(schema, branch)
        for branch in (*node.get("anyOf", ()), *node.get("oneOf", ()))
    )


def _assert_record_contract(
    schema: dict[str, Any], node: dict[str, Any], record: type[ContractModel]
) -> None:
    """The advertised object and the formal record must declare the same contract."""
    fields = record.model_fields
    assert set(node["properties"]) == set(fields)
    assert set(node.get("required", [])) == {
        name for name, field in fields.items() if field.is_required()
    }
    for name, field in fields.items():
        nullable = type(None) in get_args(field.annotation)
        assert _accepts_null(schema, node["properties"][name]) is nullable, name


@pytest.mark.parametrize(
    ("path", "record"),
    [
        (("summary",), PerformanceSummaryRecord),
        (("breakeven",), BreakevenSummaryRecord),
        (("inference", "interval"), SharpeIntervalRecord),
        (("inference", "psr"), PSRRecord),
        (("inference", "dsr"), DSRRecord),
    ],
    ids=["summary", "breakeven", "interval", "psr", "dsr"],
)
def test_registered_result_blocks_publish_their_contract(
    tmp_path: Path, path: tuple[str, ...], record: type[ContractModel]
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = MCPServer("statistics-schema-contract-test")
    runs.register_statistics(
        server, StatisticsService(workspace=workspace, store=store)
    )

    async def check() -> tuple[dict[str, Any], dict[str, Any]]:
        tools = {tool.name: tool for tool in await server.list_tools()}
        schema = tools["analyze_run_statistics"].output_schema
        assert schema is not None
        node = _record_schema(schema, _success_response(schema), *path)
        _assert_record_contract(schema, node, record)
        return schema, node

    schema, node = asyncio.run(check())
    if path == ("summary",):
        for group in ("closed_trades", "marked_trades"):
            _assert_record_contract(
                schema, _resolve(schema, node["properties"][group]), TradeSummaryRecord
            )


def test_statistics_schema_states_both_ratio_bases(tmp_path: Path) -> None:
    """A client with only tools/list must see why the two ratios differ."""
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = MCPServer("statistics-schema-basis-test")
    runs.register_statistics(
        server, StatisticsService(workspace=workspace, store=store)
    )

    async def check() -> tuple[dict[str, Any], dict[str, Any], str]:
        tools = {tool.name: tool for tool in await server.list_tools()}
        tool = tools["analyze_run_statistics"]
        assert tool.output_schema is not None
        assert tool.description is not None
        summary = _record_schema(
            tool.output_schema, _success_response(tool.output_schema), "summary"
        )
        return tool.output_schema, summary, tool.description

    schema, summary, description = asyncio.run(check())
    ratio = summary["properties"]["return_information_ratio"]["description"]
    sharpe = summary["properties"]["sharpe_ratio"]["description"]
    assert "without subtracting the risk-free rate" in ratio
    assert "subtracts this run's risk_free_rate" in sharpe
    for name in ("return_information_ratio", "sharpe_ratio"):
        assert _accepts_null(schema, summary["properties"][name]), name
    assert "output schema" in description
    assert "may be null" in description


def test_statistics_schema_documents_only_implemented_behaviour(tmp_path: Path) -> None:
    """The published prose must not promise reasons or refusals the service omits."""
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = MCPServer("statistics-schema-accuracy-test")
    runs.register_statistics(
        server, StatisticsService(workspace=workspace, store=store)
    )

    async def check() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        tools = {tool.name: tool for tool in await server.list_tools()}
        schema = tools["analyze_run_statistics"].output_schema
        assert schema is not None
        response = _success_response(schema)
        return (
            schema,
            _record_schema(schema, response, "summary"),
            _record_schema(schema, response, "breakeven"),
        )

    schema, summary, breakeven = asyncio.run(check())
    # The two frozen inputs can be null without an entry in unavailable.
    unavailable = summary["properties"]["unavailable"]["description"]
    assert "init_cash" in unavailable
    assert "periods_per_year" in unavailable
    # avg_loss is a magnitude, not a signed mean.
    assert "absolute" in breakeven["properties"]["avg_loss"]["description"]
    # The DSR objective gate belongs to the population change, not this contract.
    response = _success_response(schema)
    inference = _resolve(schema, response["properties"]["inference"])
    dsr = inference["properties"]["dsr"]["description"]
    assert "non-Sharpe" not in dsr
    assert "objective" not in dsr


def _validate_advertised(
    schema: dict[str, Any], node: dict[str, Any], value: Any
) -> None:
    """Validate a returned block against the schema the client was given."""
    Draft202012Validator({**node, "$defs": schema["$defs"]}).validate(value)


def test_saved_backtest_exposes_both_ratios_through_the_registered_tool(
    tmp_path: Path,
) -> None:
    """Recompute both ratios from saved equity and the frozen risk-free rate."""
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = MCPServer("statistics-ratio-contract-test")
    runs.register_statistics(
        server, StatisticsService(workspace=workspace, store=store)
    )
    settings = {
        "initial_cash": 1000.0,
        "frequency": "1d",
        "periods_per_year": 365.0,
        "risk_free_rate": 0.05,
        "return_std_ddof": 1,
        "period_pnl_ddof": 0,
        "missing_dates": "not_filled",
        "trade_scope": "closed",
        "calendar_timezone": "UTC",
    }
    _publish(workspace, store, settings=settings)

    async def check() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        tools = {tool.name: tool for tool in await server.list_tools()}
        schema = tools["analyze_run_statistics"].output_schema
        assert schema is not None
        payload = await _call(
            server, "analyze_run_statistics", {"run_id": "run", "scope": "full"}
        )
        node = _record_schema(schema, _success_response(schema), "summary")
        return payload, schema, node

    payload, schema, node = asyncio.run(check())
    response = StatisticsAnalysisResponse.model_validate(payload)
    summary = response.summary.result
    assert response.summary.status == "available"
    assert summary is not None
    values = [1000.0, 1010.0, 1015.0]
    opening = [1000.0, *values[:-1]]
    returns = [
        (value - start) / start for value, start in zip(values, opening, strict=True)
    ]
    daily_rate = math.expm1(math.log1p(0.05) / 365.0)
    excess = [value - daily_rate for value in returns]
    expected_ratio = mean(returns) / stdev(returns) * math.sqrt(365.0)
    expected_sharpe = mean(excess) / stdev(excess) * math.sqrt(365.0)
    assert summary.risk_free_rate == 0.05
    ratio = summary.return_information_ratio
    sharpe = summary.sharpe_ratio
    assert ratio is not None and sharpe is not None
    assert ratio == pytest.approx(expected_ratio, rel=1e-12)
    assert sharpe == pytest.approx(expected_sharpe, rel=1e-12)
    # The only difference between the two ratios is the daily risk-free rate.
    assert ratio - sharpe == pytest.approx(
        daily_rate / stdev(returns) * math.sqrt(365.0), rel=1e-12
    )
    # Block available, one nested metric absent: the rest of the block survives.
    assert summary.closed_trades.profit_factor is None
    assert summary.closed_trades.unavailable["profit_factor"] == "unbounded"
    assert summary.closed_trades.total_trades == 1
    assert summary.total_pnl == 15.0
    _validate_advertised(schema, node, payload["summary"]["result"])


def test_flat_equity_advertises_nullable_ratios_with_their_reason(
    tmp_path: Path,
) -> None:
    """An absent ratio must be a declared null, not an undeclared value."""
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = MCPServer("statistics-null-ratio-test")
    runs.register_statistics(
        server, StatisticsService(workspace=workspace, store=store)
    )
    _publish(workspace, store, equity_curve=[1000.0] * 5)

    async def check() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        tools = {tool.name: tool for tool in await server.list_tools()}
        schema = tools["analyze_run_statistics"].output_schema
        assert schema is not None
        payload = await _call(
            server, "analyze_run_statistics", {"run_id": "run", "scope": "full"}
        )
        node = _record_schema(schema, _success_response(schema), "summary")
        return payload, schema, node

    payload, schema, node = asyncio.run(check())
    response = StatisticsAnalysisResponse.model_validate(payload)
    summary = response.summary.result
    assert response.summary.status == "available"
    assert summary is not None
    assert summary.sharpe_ratio is None
    assert summary.return_information_ratio is None
    assert summary.unavailable["sharpe_ratio"] == "zero_denominator"
    assert summary.unavailable["return_information_ratio"] == "zero_denominator"
    assert summary.total_pnl == 0.0
    _validate_advertised(schema, node, payload["summary"]["result"])


def test_unavailable_summary_block_keeps_the_published_fields(tmp_path: Path) -> None:
    """A whole-block refusal must not remove the contract clients look up."""
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = MCPServer("statistics-block-refusal-test")
    runs.register_statistics(
        server, StatisticsService(workspace=workspace, store=store)
    )
    _publish(
        workspace,
        store,
        settings={
            "initial_cash": 1000.0,
            "periods_per_year": 365.0,
            "risk_free_rate": 0.0,
            "return_std_ddof": 1,
            "period_pnl_ddof": 0,
            "missing_dates": "not_filled",
            "trade_scope": "closed",
            "calendar_timezone": "UTC",
        },
    )

    async def check() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Any]:
        tools = {tool.name: tool for tool in await server.list_tools()}
        schema = tools["analyze_run_statistics"].output_schema
        assert schema is not None
        response_schema = _success_response(schema)
        payload = await _call(
            server, "analyze_run_statistics", {"run_id": "run", "scope": "full"}
        )
        return (
            payload,
            schema,
            _record_schema(schema, response_schema, "summary"),
            _resolve(schema, response_schema["properties"]["summary"]),
        )

    payload, schema, node, outcome = asyncio.run(check())
    response = StatisticsAnalysisResponse.model_validate(payload)
    assert response.summary.status == "unavailable"
    assert response.summary.result is None
    problem = response.summary.unavailable
    assert problem is not None and problem.reason == "missing_frequency"
    assert problem.next_step and response.source.source_hash[:12] in problem.source
    assert set(node["properties"]) == set(PerformanceSummaryRecord.model_fields)
    assert "sharpe_ratio" in node["properties"]
    assert "return_information_ratio" in node["properties"]
    _validate_advertised(schema, outcome, payload["summary"])
