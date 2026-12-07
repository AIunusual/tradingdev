"""Issue #78: typed drawdown segments and verifiable PnL contribution evidence."""

from __future__ import annotations

import asyncio
import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from mcp.server import MCPServer
from tests.app.test_diagnostics import analysis
from tests.app.test_report_service import _payload, _scope
from tests.app.test_research_notes import draft
from tests.mcp.test_history_contracts import _call

from tradingdev.adapters.reporting.drawdown_diagnostics import (
    MAX_SEGMENTS,
    DrawdownContributionDiagnostics,
)
from tradingdev.adapters.reporting.maverick_diagnostics import MaverickDiagnostics
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.performance import PerformanceStore
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.contracts.research_notes import NoteExport, NoteSaved
from tradingdev.app.report_service import ReportService
from tradingdev.app.research_note_service import ResearchNoteService
from tradingdev.app.trade_history_service import TradeHistoryService
from tradingdev.domain.backtest.execution_records import AccountState
from tradingdev.domain.diagnostics import (
    DiagnosticContext,
    DiagnosticResult,
    MetricEvidence,
)
from tradingdev.domain.performance.artifacts import (
    ObservationsBundle,
    PerformanceArtifacts,
    ScopeObservations,
    build_artifacts,
)
from tradingdev.domain.presentation.reports import REPORT_TEMPLATE_VERSION
from tradingdev.mcp.strict_server import StrictMCPServer
from tradingdev.mcp.tools import history

if TYPE_CHECKING:
    from collections.abc import Sequence

TIMESTAMPS = tuple(f"2024-01-{day:02d}T00:00:00Z" for day in range(1, 11))


def _flat_accounts(equity: Sequence[float | None]) -> list[AccountState]:
    """Cash-only bars: the whole observed equity change is cash, position is zero."""
    return [
        AccountState(
            bar_index=index,
            timestamp=TIMESTAMPS[index],
            cash=value,
            free_cash=value,
            position=0.0,
            asset_value=0.0,
            equity=value,
            mark_price=100.0,
        )
        for index, raw in enumerate(equity)
        if (value := raw) is not None
    ]


def _observations(
    equity: Sequence[float | None],
    *,
    trades: list[dict[str, Any]] | None = None,
    accounts: bool = True,
    volume: bool = False,
) -> ScopeObservations:
    return ScopeObservations(
        init_cash=None if volume else 100.0,
        equity_curve=list(equity),
        returns=None if volume else [0.0] * len(equity),
        timestamps=list(TIMESTAMPS[: len(equity)]),
        trades=[] if trades is None else trades,
        execution_records=None,
        account_history=None if volume or not accounts else _flat_accounts(equity),
    )


def _context(
    observations: ScopeObservations,
    *,
    mode: str = "signal",
    dataset_id: str = "historical-data-fingerprint",
) -> DiagnosticContext:
    scope = _scope(
        mode=mode,
        values={"total_pnl": 15.0},
        metadata={"execution_context": {"symbol": "BTC/USDT", "timeframe": "1d"}},
    )
    from tradingdev.domain.diagnostics import DiagnosticDataIdentity

    return DiagnosticContext(
        performance=scope,
        observations=observations,
        run_id="run",
        scope="full",
        data_identity=DiagnosticDataIdentity(
            manifest_hash=None,
            dataset_id=dataset_id,
            source_hash=None,
            config_hash=None,
            strategy_id="fixture",
            mode=mode,
            init_cash=observations.init_cash,
            fees=0.0004,
            slippage=0.0,
            timeframe="1d",
        ),
    )


def _segment(result: DiagnosticResult, rank: int = 1) -> Any:
    candidates = [
        item.segment
        for finding in result.findings
        for item in finding.evidence
        if item.segment is not None and item.segment.selection_rank == rank
    ]
    assert len(candidates) == 1, [finding.code for finding in result.findings]
    return candidates[0]


def _publish(
    workspace: WorkspacePaths,
    store: SQLiteStore,
    observations: ScopeObservations,
    *,
    mode: str = "signal",
    run_id: str = "run",
) -> None:
    store.create_run(
        run_id=run_id,
        job_id="job",
        strategy_id="fixture",
        artifact_dir=workspace.runs / run_id,
        manifest_hash=None,
        metrics={"total_pnl": 15.0},
        dataset_id="historical-data-fingerprint",
    )
    scope = _scope(
        mode=mode,
        values={"total_pnl": 15.0},
        metadata={"execution_context": {"symbol": "BTC/USDT", "timeframe": "1d"}},
    )
    PerformanceStore(workspace, store).publish(
        build_artifacts(run_id, None, "full", {"full": scope}, {"full": observations})
    )


class _CustomProvider:
    """A deliberately minimal replacement provider for injection checks."""

    def diagnose(self, context: DiagnosticContext) -> DiagnosticResult:
        return DiagnosticResult(
            provider="custom",
            version="custom-1",
            source="test-local",
            status="evaluated",
            findings=[],
            evaluated_rules=["custom"],
            unavailable_rules={},
            limitations=["Injected in a test."],
        )


def test_hand_computable_peak_trough_recovery_residual() -> None:
    equity = [100.0, 110.0, 90.0, 115.0]
    trades = [
        {
            "entry_idx": 1,
            "exit_idx": 2,
            "direction": 1,
            "status": "closed",
            "entry_price": 100.0,
            "exit_price": 92.0,
            "fee": 0.2,
            "net_pnl": -8.0,
        }
    ]
    result = DrawdownContributionDiagnostics().diagnose(
        _context(_observations(equity, trades=trades))
    )
    segment = _segment(result)
    assert segment.status == "recovered"
    assert segment.peak.bar_index == 1
    assert segment.trough.bar_index == 2
    assert segment.recovery is not None and segment.recovery.bar_index == 3
    assert segment.amount == pytest.approx(20.0)
    assert segment.fraction == pytest.approx(20.0 / 110.0)
    assert segment.period.basis == "account_equity"
    assert segment.attribution.attributed_pnl == pytest.approx(-8.0)
    assert segment.attribution.residual_pnl == pytest.approx(-12.0)
    assert segment.attribution.status == "partial"
    assert segment.attribution.account_interval_change == pytest.approx(-20.0)
    assert result.data_identity is not None
    assert result.data_identity.dataset_id == "historical-data-fingerprint"


def test_multiple_segments_unrecovered_and_capacity() -> None:
    equity = [100.0, 110.0, 100.0, 115.0, 105.0, 120.0, 110.0, 125.0, 115.0, 130.0]
    result = DrawdownContributionDiagnostics().diagnose(_context(_observations(equity)))
    segments = [
        item.segment
        for finding in result.findings
        for item in finding.evidence
        if item.segment is not None
    ]
    assert len(segments) == MAX_SEGMENTS == 3
    assert [segment.selection_rank for segment in segments] == [1, 2, 3]
    assert [segment.peak.bar_index for segment in segments] == [1, 3, 5]
    assert all(segment.status == "recovered" for segment in segments)
    assert all(segment.amount == pytest.approx(10.0) for segment in segments)

    unrecovered = DrawdownContributionDiagnostics().diagnose(
        _context(_observations([100.0, 120.0, 90.0]))
    )
    segment = _segment(unrecovered)
    assert segment.status == "unrecovered"
    assert segment.recovery is None
    assert segment.amount == pytest.approx(30.0)
    assert "未恢復" in unrecovered.findings[0].observation


def test_zero_trade_open_and_cross_segment_trades_are_related_only() -> None:
    equity = [100.0, 110.0, 90.0, 115.0]
    no_trades = DrawdownContributionDiagnostics().diagnose(
        _context(_observations(equity))
    )
    segment = _segment(no_trades)
    assert segment.attribution.attributed_pnl == pytest.approx(0.0)
    assert segment.attribution.residual_pnl == pytest.approx(-20.0)
    assert segment.attribution.residual_reason

    trades = [
        {
            "entry_idx": 1,
            "exit_idx": 2,
            "status": "closed",
            "direction": 1,
            "net_pnl": -8.0,
        },
        {
            "entry_idx": 1,
            "exit_idx": 2,
            "status": "open",
            "direction": -1,
            "net_pnl": 3.0,
        },
        {
            "entry_idx": 0,
            "exit_idx": 3,
            "status": "closed",
            "direction": 1,
            "net_pnl": -5.0,
        },
    ]
    result = DrawdownContributionDiagnostics().diagnose(
        _context(_observations(equity, trades=trades))
    )
    segment = _segment(result)
    assert segment.attribution.attributed_pnl == pytest.approx(-8.0)
    assert segment.attribution.residual_pnl == pytest.approx(-12.0)
    included = [
        trade
        for trade in segment.attribution.related_trades
        if trade.included_in_contribution
    ]
    assert len(included) == 1
    assert included[0].trade_id == 0
    excluded = [
        trade
        for trade in segment.attribution.related_trades
        if not trade.included_in_contribution
    ]
    assert {trade.trade_id for trade in excluded} == {1, 2}
    reasons = " ".join(trade.reason or "" for trade in excluded)
    assert "open" in reasons and "crosses_segment_boundary" in reasons


def test_missing_account_history_volume_and_corrupt_source_degrade() -> None:
    equity = [100.0, 110.0, 90.0, 115.0]
    trades = [
        {
            "entry_idx": 1,
            "exit_idx": 2,
            "status": "closed",
            "direction": 1,
            "net_pnl": -8.0,
        }
    ]
    missing = DrawdownContributionDiagnostics().diagnose(
        _context(_observations(equity, trades=trades, accounts=False))
    )
    segment = _segment(missing)
    assert segment.attribution.account_interval_change is None
    assert segment.attribution.account_reason == "account_history_unavailable"
    assert segment.attribution.attributed_pnl == pytest.approx(-8.0)

    volume = DrawdownContributionDiagnostics().diagnose(
        _context(_observations([0.0, 10.0, -10.0, 5.0], volume=True), mode="volume")
    )
    segment = _segment(volume)
    assert segment.period.basis == "cumulative_pnl"
    assert segment.fraction is None
    assert segment.fraction_unavailable_reason == (
        "cumulative_pnl_basis_has_no_stable_denominator"
    )
    assert segment.attribution.account_reason == "unsupported_volume_accounting"
    assert segment.amount == pytest.approx(20.0)

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ScopeObservations.model_validate(
            {
                "init_cash": 100.0,
                "equity_curve": equity,
                "returns": None,
                "timestamps": list(TIMESTAMPS[:4]),
                "trades": [
                    {
                        "entry_idx": 1,
                        "exit_idx": 99,
                        "status": "closed",
                        "net_pnl": -8.0,
                    }
                ],
            }
        )


def test_wrong_saved_source_identity_is_rejected_before_diagnosis() -> None:
    observations = _observations([100.0, 110.0, 90.0, 115.0])
    scope = _scope(values={"total_pnl": 15.0})
    bundle = build_artifacts(
        "run", None, "full", {"full": scope}, {"full": observations}
    )
    with pytest.raises(ValueError, match="identities differ"):
        PerformanceArtifacts(
            performance=bundle.performance,
            observations=ObservationsBundle(
                run_id="other-run",
                manifest_hash=None,
                scopes=bundle.observations.scopes,
            ),
        )


def test_references_resolve_and_cost_not_double_counted() -> None:
    equity = [100.0, 110.0, 90.0, 115.0]
    trades = [
        {
            "entry_idx": 1,
            "exit_idx": 2,
            "status": "closed",
            "direction": 1,
            "entry_price": 100.0,
            "exit_price": 92.0,
            "fee": 0.2,
            "net_pnl": -8.0,
        }
    ]
    observations = _observations(equity, trades=trades)
    result = DrawdownContributionDiagnostics().diagnose(_context(observations))
    segment = _segment(result)
    assert observations.timestamps is not None
    for reference in (segment.peak, segment.trough, segment.recovery):
        assert reference is not None
        assert 0 <= reference.bar_index < len(observations.equity_curve)
        assert reference.timestamp == observations.timestamps[reference.bar_index]
        assert reference.equity == observations.equity_curve[reference.bar_index]
    for reference in segment.attribution.related_trades:
        assert 0 <= reference.trade_id < len(observations.trades)
        raw = observations.trades[reference.trade_id]
        assert reference.entry_bar_index == raw["entry_idx"]
        assert reference.exit_bar_index == raw["exit_idx"]
    assert "net_pnl_includes_recorded_fees" in segment.attribution.cost_basis
    assert segment.attribution.attributed_pnl == pytest.approx(-8.0)
    assert segment.attribution.attributed_pnl != pytest.approx(-8.2)


def test_non_finite_gap_is_bridged_and_reported() -> None:
    equity: list[float | None] = [100.0, 110.0, None, 90.0, 115.0]
    observations = _observations(equity, accounts=False)
    result = DrawdownContributionDiagnostics().diagnose(_context(observations))
    segment = _segment(result)
    assert segment.peak.bar_index == 1
    assert segment.trough.bar_index == 3
    assert segment.recovery is not None and segment.recovery.bar_index == 4
    assert segment.amount == pytest.approx(20.0)
    assert segment.gap_bridged is True
    assert "non_finite_equity_observations_bridged" in (segment.gap_reason or "")


def test_volume_zero_drawdown_uses_pnl_unit_and_keeps_fraction_unavailable() -> None:
    result = DrawdownContributionDiagnostics().diagnose(
        _context(_observations([5.0, 5.0, 5.0], volume=True), mode="volume")
    )
    assert result.status == "evaluated"
    finding = next(item for item in result.findings if item.code == "no_drawdown")
    assert finding.evidence[0].value == pytest.approx(0.0)
    assert finding.evidence[0].unit == "pnl"
    assert "比例" in finding.observation


def test_zero_drawdown_with_non_positive_equity_uses_pnl_unit() -> None:
    result = DrawdownContributionDiagnostics().diagnose(
        _context(_observations([0.0, 0.0]))
    )
    finding = next(item for item in result.findings if item.code == "no_drawdown")
    assert finding.evidence[0].value == pytest.approx(0.0)
    assert finding.evidence[0].unit == "pnl"
    assert "比例不適用" in finding.observation


def test_unknown_status_inside_segment_is_not_boundary_crossing() -> None:
    trades: list[dict[str, Any]] = [
        {"entry_idx": 1, "exit_idx": 2, "status": None, "net_pnl": -5.0},
        {"entry_idx": 0, "exit_idx": 3, "status": "unknown", "net_pnl": -5.0},
    ]
    observations = _observations([100.0, 110.0, 90.0, 115.0], trades=trades)
    segment = _segment(
        DrawdownContributionDiagnostics().diagnose(_context(observations))
    )
    inside, crossing = segment.attribution.related_trades
    assert inside.status == "unknown"
    assert inside.reason == "unknown_trade_status"
    assert crossing.reason == "crosses_segment_boundary"


def test_missing_pnl_is_reported_when_residual_is_zero() -> None:
    trades = [
        {"entry_idx": 1, "exit_idx": 2, "status": "closed", "net_pnl": -2.5}
        for _ in range(8)
    ]
    trades.append({"entry_idx": 1, "exit_idx": 2, "status": "closed", "net_pnl": None})
    observations = _observations([100.0, 110.0, 90.0, 115.0], trades=trades)
    segment = _segment(
        DrawdownContributionDiagnostics().diagnose(_context(observations))
    )
    attribution = segment.attribution
    assert attribution.status == "partial"
    assert attribution.residual_pnl == pytest.approx(0.0)
    assert attribution.residual_reason is None
    assert "1_trade_net_pnl_unavailable" in (attribution.missing_evidence_reason or "")


def test_unrecovered_episode_flags_gap_after_trough() -> None:
    observations = _observations([110.0, 90.0, None, 100.0], accounts=False)
    segment = _segment(
        DrawdownContributionDiagnostics().diagnose(_context(observations))
    )
    assert segment.status == "unrecovered"
    assert segment.peak.bar_index == 0
    assert segment.trough.bar_index == 1
    assert segment.gap_bridged is True
    assert "1_non_finite_equity_observations_bridged" in (segment.gap_reason or "")


@pytest.mark.parametrize("server_type", [MCPServer, StrictMCPServer])
def test_provider_injection_and_mcp_report_parity(
    tmp_path: Path, server_type: type[MCPServer]
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    trades = [
        {
            "entry_idx": 1,
            "exit_idx": 2,
            "status": "closed",
            "direction": 1,
            "net_pnl": -8.0,
        }
    ]
    observations = _observations([100.0, 110.0, 90.0, 115.0], trades=trades)
    _publish(workspace, store, observations)
    providers = (_CustomProvider(), DrawdownContributionDiagnostics())
    reports = ReportService(
        workspace=workspace, store=store, diagnostic_providers=providers
    )
    server = server_type("issue-78-parity")
    history.register(
        server, TradeHistoryService(workspace=workspace, store=store), reports
    )

    async def check() -> None:
        response = await _call(server, "get_run_diagnostics", {"run_id": "run"})
        assert response["success"] is True
        assert [item["provider"] for item in response["diagnostics"]] == [
            "custom",
            "drawdown_contribution",
        ]
        generated = reports.generate_report(["run"], sections=[])
        assert generated["success"], generated
        payload = _payload(Path(generated["path"]))
        assert payload["runs"][0]["scopes"][0]["diagnostics"] == response["diagnostics"]

    asyncio.run(check())


def test_diagnostics_tool_description_states_evidence_limits(
    tmp_path: Path,
) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    server = MCPServer("issue-78-description")
    history.register(
        server,
        TradeHistoryService(workspace=workspace, store=store),
        ReportService(workspace=workspace, store=store),
    )
    tool = next(
        item
        for item in asyncio.run(server.list_tools())
        if item.name == "get_run_diagnostics"
    )
    description = " ".join((tool.description or "").split())
    for phrase in (
        "At most three segments",
        "eight related trade references",
        "gap flag",
        "closed trades whose entry and exit bars",
        "open-position reason is for contained trades",
    ):
        assert phrase in description


def test_maverick_rules_remain_heuristic_only() -> None:
    result = MaverickDiagnostics().diagnose(
        _context(_observations([100.0, 110.0, 90.0, 115.0]))
    )
    assert result.provider == "maverick"
    assert all(
        not isinstance(item, MetricEvidence) or item.segment is None
        for finding in result.findings
        for item in finding.evidence
    )
    assert "Fixed heuristic thresholds" in " ".join(result.limitations)
    assert "drawdown" in result.evaluated_rules or not result.findings


def test_html_zip_evidence_and_template_upgrade(tmp_path: Path) -> None:
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    trades = [
        {
            "entry_idx": 1,
            "exit_idx": 2,
            "status": "closed",
            "direction": 1,
            "net_pnl": -8.0,
        }
    ]
    observations = _observations([100.0, 110.0, 90.0, 115.0], trades=trades)
    _publish(workspace, store, observations)
    reports = ReportService(workspace=workspace, store=store)
    generated = reports.generate_report(["run"], sections=[], analysis=analysis())
    assert generated["success"], generated
    path = Path(generated["path"])
    html = path.read_text()
    payload = _payload(path)
    evidence = payload["runs"][0]["scopes"][0]["diagnostics"][1]["findings"][0][
        "evidence"
    ][0]
    assert evidence["segment"]["attribution"]["residual_pnl"] == pytest.approx(-12.0)
    assert "回撤區段" in html
    assert "residual_pnl" in html
    assert "尚未驗證" in html
    manifest = json.loads(path.with_name("manifest.json").read_text())
    assert manifest["template_version"] == REPORT_TEMPLATE_VERSION

    notes = ResearchNoteService(workspace, store)
    saved = notes.save(draft(generated["artifact_id"]))
    assert isinstance(saved, NoteSaved)
    exported = notes.export(saved.note_id, saved.version)
    assert isinstance(exported, NoteExport)
    with zipfile.ZipFile(Path(exported.path)) as archive:
        report_html = archive.read("reports/1.html").decode()
    assert "residual_pnl" in report_html
    assert "未執行的實驗" in report_html or "下一步研究建議" in report_html


def test_zero_drawdown_and_insufficient_equity_are_distinct() -> None:
    zero = DrawdownContributionDiagnostics().diagnose(
        _context(_observations([100.0, 100.0, 100.0]))
    )
    evidence = [
        item
        for finding in zero.findings
        for item in finding.evidence
        if item.metric == "drawdown"
    ]
    assert evidence and evidence[0].value == pytest.approx(0.0)
    assert all(item.segment is None for item in evidence)
    assert zero.status == "evaluated"

    unavailable = DrawdownContributionDiagnostics().diagnose(
        _context(_observations([100.0]))
    )
    assert unavailable.status == "unavailable"
    assert (
        unavailable.unavailable_rules["drawdown_segments"]
        == "insufficient_equity_observations"
    )
    assert not unavailable.findings
