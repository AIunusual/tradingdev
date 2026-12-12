"""Discover and rank recorded evaluations through in-process MCP dispatch."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pytest
from mcp.server import MCPServer
from mcp_types import CallToolResult
from tests.data_cache import cached_market_path, seed_market_cache
from tests.mcp.ml_fixtures import model_pair

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.contracts.ml import (
    EvaluationSeriesReadResponse,
    LeaderboardPageResponse,
    LeaderboardRow,
    LeaderboardSkipped,
    MlContractResponse,
)
from tradingdev.app.ml_service import MLService
from tradingdev.domain.ml.evaluation.catalog import SIGNAL_METRIC_CATALOG
from tradingdev.domain.ml.leaderboard import (
    EvaluationContext,
    LeaderboardEntry,
    ProducerSource,
)
from tradingdev.domain.ml.registry import LeaderboardStore
from tradingdev.mcp.tools import ml

if TYPE_CHECKING:
    from pathlib import Path

_ROWS = 300
_GOOD_MODEL = "a" * 16
_BAD_MODEL = "b" * 16


def _write_bars(workspace: WorkspacePaths, symbol: str) -> None:
    index = np.arange(_ROWS, dtype=float)
    close = 100.0 + 10.0 * np.sin(index / 5.0) + index * 0.01
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=_ROWS, freq="h", tz="UTC"),
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(_ROWS, 10.0),
        }
    )
    seed_market_cache(workspace.processed_data, frame, symbol=symbol)


@pytest.fixture
def workspace(tmp_path: Path) -> WorkspacePaths:
    paths = WorkspacePaths(tmp_path / "workspace")
    paths.ensure()
    _write_bars(paths, "BTC/USDT")
    return paths


@pytest.fixture
def mcp(workspace: WorkspacePaths) -> MCPServer:
    server = MCPServer("test-ml")
    ml.register(server, MLService(workspace=workspace))
    return server


def _dispatch(mcp: MCPServer, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async def call() -> dict[str, Any]:
        result = await mcp.call_tool(name, arguments)
        assert isinstance(result, CallToolResult)
        assert result.structured_content is not None
        payload = result.structured_content
        assert isinstance(payload, dict)
        response = payload.get("result", payload)
        assert isinstance(response, dict)
        return response

    return asyncio.run(call())


def _signal_rows(board: LeaderboardPageResponse) -> list[LeaderboardRow]:
    """The placed rows of a signal fixture, narrowed to their own model.

    One page shape now carries both sources, so a reader that wants
    ``model_id`` has to say which kind of row it is reading. Every fixture in
    this module records signal evaluations, so a run row here would mean the
    tool answered from the wrong source.
    """
    rows = [row for row in board.ranked if isinstance(row, LeaderboardRow)]
    assert len(rows) == len(board.ranked), "signal fixture returned a run row"
    return rows


def _signal_skipped(board: LeaderboardPageResponse) -> list[LeaderboardSkipped]:
    rows = [row for row in board.skipped if isinstance(row, LeaderboardSkipped)]
    assert len(rows) == len(board.skipped), "signal fixture returned a run row"
    return rows


@pytest.fixture
def recorded(mcp: MCPServer, workspace: WorkspacePaths) -> str:
    """Build a dataset and record two evaluations of opposite quality."""
    built = _dispatch(
        mcp,
        "build_dataset",
        {
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "feature_set": "returns",
        },
    )
    dataset_id = built["dataset"]["dataset_id"]
    frame = pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()
    service = MLService(workspace=workspace)
    for model_id, quality in ((_BAD_MODEL, -1.0), (_GOOD_MODEL, 1.0)):
        service.evaluate_signal(
            [
                float((value + 0.002 * np.sin(index)) * quality)
                for index, value in enumerate(realized)
            ],
            realized,
            window=20,
            record=True,
            model_id=model_id,
            dataset_id=dataset_id,
        )
    return str(dataset_id)


def test_contract_exposes_separate_ranking_sources(mcp: MCPServer) -> None:
    """Discovery names one tool and points each source at its own definitions."""
    payload = _dispatch(mcp, "get_ml_contract", {})
    contract = MlContractResponse.model_validate(payload)
    assert "leaderboard_metrics" not in payload
    ranking = contract.ranking
    assert ranking.tool == "rank_candidates"
    sources = {source.source: source for source in ranking.sources}
    assert set(sources) == {"signal", "run"}
    signal = sources["signal"]
    run = sources["run"]
    assert signal.metric_prefix == "signal."
    assert run.metric_prefix == "run."
    assert signal.metrics is not None
    expected = {
        f"signal.{name}": definition.optimization_direction
        for name, definition in SIGNAL_METRIC_CATALOG.items()
        if definition.optimization_direction is not None
    }
    assert {option.id: option.direction for option in signal.metrics} == expected
    assert {"signal.ic_mean": "fraction", "signal.ic_std": "fraction"}.items() <= {
        (option.id, option.unit) for option in signal.metrics
    }
    # Full definitions must be MCP-readable, not hidden in a repository path.
    definitions = {option.id: option.description for option in signal.metrics}
    expected_definitions = {
        f"signal.{name}": definition.description
        for name, definition in SIGNAL_METRIC_CATALOG.items()
        if definition.optimization_direction is not None
    }
    assert definitions == expected_definitions
    assert all(option.description for option in signal.metrics)
    assert "docs/" not in signal.definition_entry
    assert "description" in contract.guidance["ranking"]
    # The backtest side deliberately does not duplicate the performance catalog.
    assert run.metrics is None
    assert run.metric_catalog_tool == "get_metric_catalog"
    assert "runs" in run.candidate_selection
    assert "dataset_id" in signal.candidate_selection
    assert "rank_candidates" in contract.guidance["ranking"]
    assert "get_metric_catalog" in contract.guidance["ranking"]


def test_contract_validators_refuse_mixed_sources_and_mixed_pages() -> None:
    """The discriminators and page modes are enforced, not decorative."""
    bad_rows = LeaderboardPageResponse.model_construct(
        success=True,
        metric="signal.x",
        direction="maximize",
        source="signal",
        n_candidates=1,
        n_ranked=1,
        context=None,
        families=None,
        parameter_axes=None,
        market_comparison=None,
        ranked=cast("Any", [SimpleNamespace(source="run")]),
        skipped=[],
        caveats=[],
        n_skipped=0,
        offset=0,
        limit=20,
        next_offset=None,
    )
    validate_rows = cast("Any", LeaderboardPageResponse.validate_one_source)
    with pytest.raises(ValueError, match="cannot appear in a signal ranking"):
        validate_rows(bad_rows)

    validate_page = cast("Any", EvaluationSeriesReadResponse.one_mode_only)
    discovery_with_rows = SimpleNamespace(
        mode="discovery", artifact_id="a" * 16, manifest=None, rows=[object()]
    )
    with pytest.raises(ValueError, match="discovery page cannot carry row data"):
        validate_page(discovery_with_rows)

    rows_without_manifest = SimpleNamespace(
        mode="rows", artifact_id="a" * 16, manifest=None, items=[]
    )
    with pytest.raises(ValueError, match="row page needs its artifact and manifest"):
        validate_page(rows_without_manifest)


def test_only_rank_candidates_is_registered(mcp: MCPServer) -> None:
    """The old tool name is gone rather than kept as a second entry point."""

    async def tools() -> list[Any]:
        return list(await mcp.list_tools())

    entries = {tool.name: tool for tool in asyncio.run(tools())}
    assert "rank_candidates" in entries
    assert "leaderboard" not in entries
    tool = entries["rank_candidates"]
    assert tool.input_schema["required"] == ["metric"]
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True


@pytest.mark.parametrize(
    "metric", ["ic_mean", "", ".", "signal.", "run.", "foo.ic_mean"]
)
def test_rank_candidates_requires_an_explicit_known_source(
    mcp: MCPServer, metric: str
) -> None:
    """A bare or unknown source is refused with an actionable correction."""
    payload = _dispatch(mcp, "rank_candidates", {"metric": metric})
    assert payload["success"] is False
    assert payload["code"] == "invalid_rank_request"
    for hint in ("signal.", "run.", "get_ml_contract", "get_metric_catalog"):
        assert hint in payload["error"], hint


def test_evaluate_signal_record_returns_the_stored_entry(
    mcp: MCPServer, workspace: WorkspacePaths, recorded: str
) -> None:
    pair = model_pair(MLService(workspace=workspace))
    assert pair["dataset_id"] == recorded
    arguments: dict[str, Any] = {**pair, "window": 20, "record": True}
    payload = _dispatch(
        mcp,
        "evaluate_signal",
        arguments,
    )
    assert payload["success"] is True
    assert payload["model_id"] == pair["model_id"]
    assert payload["dataset_id"] == pair["dataset_id"]
    assert payload["recorded"]["n_candidates"] == 3
    assert payload["recorded"]["replaced"] is False
    repeated = _dispatch(mcp, "evaluate_signal", arguments)
    assert repeated["recorded"]["entry_id"] == payload["recorded"]["entry_id"]
    assert repeated["recorded"]["replaced"] is True
    assert repeated["recorded"]["n_candidates"] == 3

    frame = pd.read_parquet(workspace.ml_datasets / recorded / "dataset.parquet")
    caller = MLService(workspace=workspace).evaluate_signal(
        np.random.default_rng(190).normal(size=len(frame)).tolist(),
        frame["forward_return"].astype(float).tolist(),
        model_id=pair["model_id"],
        dataset_id=pair["dataset_id"],
        window=20,
        record=True,
    )
    assert caller["recorded"]["replaced"] is False
    assert caller["recorded"]["n_candidates"] == 4
    board = LeaderboardPageResponse.model_validate(
        _dispatch(
            mcp,
            "rank_candidates",
            {"metric": "signal.hit_rate", "dataset_id": recorded},
        )
    )
    same_model = [
        row for row in _signal_rows(board) if row.model_id == pair["model_id"]
    ]
    assert {row.producer_source for row in same_model} == {
        ProducerSource.BACKEND_MODEL,
        ProducerSource.CALLER_ARRAY,
    }
    assert len(same_model) == 2


def test_leaderboard_pages_ranked_and_skipped_without_losing_total_counts(
    mcp: MCPServer, workspace: WorkspacePaths, recorded: str
) -> None:
    """Unavailable metrics are still discoverable after ranked rows run out."""
    service = MLService(workspace=workspace)
    frame = pd.read_parquet(workspace.ml_datasets / recorded / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()
    skipped_ids = set()
    for label in ("c", "d", "e"):
        # Perfect rank correlation has zero variance, so Rank ICIR is unavailable.
        result = service.evaluate_signal(
            realized,
            realized,
            window=20,
            record=True,
            model_id=label * 16,
            dataset_id=recorded,
        )
        skipped_ids.add(result["recorded"]["entry_id"])
    ranked_models = []
    received_skipped = set()
    for offset in range(3):
        board = LeaderboardPageResponse.model_validate(
            _dispatch(
                mcp,
                "rank_candidates",
                {
                    "metric": "signal.rank_icir",
                    "dataset_id": recorded,
                    "offset": offset,
                    "limit": 1,
                },
            )
        )
        assert board.n_candidates == 5
        assert board.n_ranked == 2 and board.n_skipped == 3
        assert board.offset == offset and board.limit == 1
        assert len(board.skipped) == 1 and board.skipped[0].reason
        assert _signal_skipped(board)[0].producer_source is ProducerSource.CALLER_ARRAY
        assert board.next_offset == (offset + 1 if offset < 2 else None)
        assert board.caveats
        received_skipped.add(_signal_skipped(board)[0].entry_id)
        if offset < 2:
            assert len(board.ranked) == 1
            assert board.ranked[0].rank == offset + 1
            ranked_models.append(_signal_rows(board)[0].model_id)
        else:
            assert board.ranked == []
    assert ranked_models == [_GOOD_MODEL, _BAD_MODEL]
    assert received_skipped == skipped_ids


@pytest.mark.parametrize("offset,expected_models", [(1, [_BAD_MODEL]), (2, [])])
def test_leaderboard_last_page_and_exact_end_keep_totals(
    mcp: MCPServer, recorded: str, offset: int, expected_models: list[str]
) -> None:
    board = LeaderboardPageResponse.model_validate(
        _dispatch(
            mcp,
            "rank_candidates",
            {
                "metric": "signal.ic_mean",
                "dataset_id": recorded,
                "offset": offset,
                "limit": 1,
            },
        )
    )
    assert [row.model_id for row in _signal_rows(board)] == expected_models
    assert board.n_candidates == board.n_ranked == 2
    assert board.n_skipped == 0 and board.skipped == []
    assert board.next_offset is None


@pytest.mark.parametrize(
    "page_options",
    [{"offset": -1}, {"offset": 3}, {"limit": 0}, {"limit": -1}, {"limit": 101}],
)
def test_leaderboard_rejects_invalid_page_requests(
    mcp: MCPServer, recorded: str, page_options: dict[str, int]
) -> None:
    payload = _dispatch(
        mcp,
        "rank_candidates",
        {"metric": "signal.ic_mean", "dataset_id": recorded, **page_options},
    )
    assert payload["success"] is False
    assert payload["code"] == "invalid_rank_request"
    assert "ranked" not in payload and "skipped" not in payload


def test_leaderboard_ranks_the_recorded_candidates(
    mcp: MCPServer, recorded: str
) -> None:
    payload = _dispatch(
        mcp, "rank_candidates", {"metric": "signal.ic_mean", "dataset_id": recorded}
    )
    board = LeaderboardPageResponse.model_validate(payload)
    assert board.n_candidates == 2
    assert [row.model_id for row in _signal_rows(board)] == [_GOOD_MODEL, _BAD_MODEL]
    assert board.ranked[0].rank == 1
    assert board.offset == 0 and board.limit == 20 and board.next_offset is None
    assert board.n_ranked == 2 and board.n_skipped == 0
    assert board.caveats


def test_leaderboard_can_query_old_and_rebuilt_dataset_versions(
    mcp: MCPServer, workspace: WorkspacePaths
) -> None:
    records: dict[str, str] = {}
    for version in (1, 2):
        if version == 2:
            source = cached_market_path(workspace.processed_data)
            frame = pd.read_parquet(source)
            frame["close"] *= np.linspace(1.0, 1.2, len(frame))
            seed_market_cache(workspace.processed_data, frame)
        built = _dispatch(
            mcp,
            "build_dataset",
            {
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-01-31",
                "feature_set": "returns",
            },
        )
        assert built["success"] is True
        dataset_id = built["dataset"]["dataset_id"]
        frame = pd.read_parquet(built["dataset"]["path"])
        realized = frame["forward_return"].astype(float).tolist()
        evaluated = MLService(workspace=workspace).evaluate_signal(
            realized,
            realized,
            window=20,
            record=True,
            dataset_id=dataset_id,
            model_id=_GOOD_MODEL,
        )
        assert evaluated["success"] is True
        records[dataset_id] = evaluated["recorded"]["entry_id"]
    assert len(records) == 2
    unfiltered = _dispatch(mcp, "rank_candidates", {"metric": "signal.ic_mean"})
    assert unfiltered["success"] is False
    assert unfiltered["code"] == "invalid_rank_request"
    for dataset_id, entry_id in records.items():
        board = LeaderboardPageResponse.model_validate(
            _dispatch(
                mcp,
                "rank_candidates",
                {"metric": "signal.ic_mean", "dataset_id": dataset_id},
            )
        )
        assert board.n_candidates == board.n_ranked == 1
        placed = _signal_rows(board)[0]
        assert placed.dataset_id == dataset_id
        assert placed.entry_id == entry_id


@pytest.mark.parametrize("dataset_id", ["", "invalid", "ds_" + "0" * 16])
def test_leaderboard_dataset_filter_refuses_invalid_ids(
    mcp: MCPServer, recorded: str, dataset_id: str
) -> None:
    payload = _dispatch(
        mcp,
        "rank_candidates",
        {"metric": "signal.ic_mean", "dataset_id": dataset_id, "allow_mixed": True},
    )
    assert payload["success"] is False
    assert payload["code"] == "invalid_rank_request"
    assert "dataset_id" in payload["error"]


def test_leaderboard_refuses_a_metric_without_a_direction(
    mcp: MCPServer, recorded: str
) -> None:
    payload = _dispatch(mcp, "rank_candidates", {"metric": "signal.n_periods"})
    assert payload["success"] is False
    assert "no optimisation direction" in payload["error"]


def test_leaderboard_reports_an_empty_store(mcp: MCPServer) -> None:
    payload = _dispatch(mcp, "rank_candidates", {"metric": "signal.ic_mean"})
    assert payload["success"] is False
    assert "no recorded evaluations" in payload["error"]


def test_a_qualified_metric_reports_the_source_it_read(
    mcp: MCPServer, recorded: str
) -> None:
    """The prefix is required, and the response repeats it verbatim."""
    qualified = _dispatch(
        mcp, "rank_candidates", {"metric": "signal.ic_mean", "dataset_id": recorded}
    )

    assert qualified["success"] is True
    assert qualified["metric"] == "signal.ic_mean"
    assert qualified["source"] == "signal"
    assert all(row["source"] == "signal" for row in qualified["ranked"])


def test_every_row_states_the_source_it_was_measured_from(
    mcp: MCPServer, recorded: str
) -> None:
    board = LeaderboardPageResponse.model_validate(
        _dispatch(
            mcp, "rank_candidates", {"metric": "signal.ic_mean", "dataset_id": recorded}
        )
    )

    assert board.source == "signal"
    assert {row.source for row in board.ranked} == {"signal"}


def test_leaderboard_is_advertised_read_only(mcp: MCPServer) -> None:
    async def tools() -> list[Any]:
        return list(await mcp.list_tools())

    entries = {tool.name: tool for tool in asyncio.run(tools())}
    assert entries["rank_candidates"].annotations is not None
    assert entries["rank_candidates"].annotations.read_only_hint is True
    assert "dataset_id" in entries["rank_candidates"].input_schema["properties"]
    assert "dataset_id" not in entries["rank_candidates"].input_schema["required"]


@pytest.mark.parametrize("n_contexts", [10, 100, 1000])
def test_large_mixed_leaderboard_bounds_success_and_rejection(
    mcp: MCPServer, workspace: WorkspacePaths, n_contexts: int
) -> None:
    entries = [
        LeaderboardEntry(
            entry_id=f"{index:016x}",
            label=f"model-{index}",
            context=EvaluationContext(
                f"S{index:04d}/USDT", "1h", "2024-01-01", "2024-07-01", 1
            ),
            metrics={"ic_mean": 0.5, "ic_t_stat": 4.0, "n_periods": 100.0},
            n_observations=1000,
            model_id=f"{index:016x}",
            dataset_id=f"ds_{index:016x}",
        )
        for index in range(n_contexts)
    ]
    store = LeaderboardStore(workspace.ml_leaderboard)
    store.path.write_text(
        "".join(json.dumps(entry.to_record()) + "\n" for entry in entries),
        encoding="utf-8",
    )
    rejected = _dispatch(
        mcp, "rank_candidates", {"metric": "signal.ic_mean", "limit": 1}
    )
    assert rejected["success"] is False
    assert rejected["code"] == "invalid_rank_request"
    assert f"{n_contexts} distinct contexts" in rejected["error"]
    assert f"{n_contexts - 3} omitted" in rejected["error"]
    assert "showing 3 examples" in rejected["error"]
    assert "dataset_id" in rejected["error"] and "Filter by" in rejected["error"]
    assert len(json.dumps(rejected)) < 2000

    allowed = _dispatch(
        mcp,
        "rank_candidates",
        {"metric": "signal.ic_mean", "limit": 1, "allow_mixed": True},
    )
    board = LeaderboardPageResponse.model_validate(allowed)
    assert board.n_candidates == board.n_ranked == n_contexts
    assert board.n_skipped == 0 and len(board.ranked) == 1
    assert board.context == "mixed" and board.next_offset == 1
    assert board.caveats
    assert len(json.dumps(allowed)) < 2000

    filtered = LeaderboardPageResponse.model_validate(
        _dispatch(
            mcp,
            "rank_candidates",
            {"metric": "signal.ic_mean", "limit": 1, "symbol": "S0000/USDT"},
        )
    )
    assert filtered.n_candidates == filtered.n_ranked == 1
    assert filtered.next_offset is None
    assert _signal_rows(filtered)[0].entry_id == entries[0].entry_id


def test_parameter_surface_opt_in_reaches_service_and_preserves_row_metadata(
    mcp: MCPServer,
    workspace: WorkspacePaths,
    recorded: str,
) -> None:
    frame = pd.read_parquet(workspace.ml_datasets / recorded / "dataset.parquet")
    realized = frame["forward_return"].astype(float).tolist()
    MLService(workspace=workspace).evaluate_signal(
        realized,
        realized,
        dataset_id=recorded,
        window=30,
        record=True,
    )
    args = {"metric": "signal.ic_mean", "dataset_id": recorded}
    assert _dispatch(mcp, "rank_candidates", args)["success"] is False
    board = LeaderboardPageResponse.model_validate(
        _dispatch(mcp, "rank_candidates", {**args, "allow_parameter_axes": True})
    )
    assert board.parameter_axes is not None
    assert board.parameter_axes["window"] == [20, 30]
    assert board.n_candidates == 3
    rows = _signal_rows(board)
    assert {row.window for row in rows} == {20, 30}
    assert all(row.signal_fingerprint for row in rows)
    assert any("surface" in text for text in board.caveats)


def test_leaderboard_family_filter_reaches_the_service(
    mcp: MCPServer, recorded: str
) -> None:
    rejected = _dispatch(
        mcp, "rank_candidates", {"metric": "signal.icir", "family": "ensemble"}
    )
    assert rejected["success"] is False
    assert rejected["code"] == "invalid_rank_request"

    board = LeaderboardPageResponse.model_validate(
        _dispatch(
            mcp, "rank_candidates", {"metric": "signal.icir", "family": "ml_model"}
        )
    )
    assert board.families == {"ml_model": 2}
    assert {row.method_family for row in _signal_rows(board)} == {"ml_model"}


def test_evaluate_signal_records_a_rule_without_a_model(
    mcp: MCPServer, workspace: WorkspacePaths
) -> None:
    built = _dispatch(
        mcp,
        "build_dataset",
        {
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "feature_set": "technical",
        },
    )
    dataset_id = built["dataset"]["dataset_id"]
    frame = pd.read_parquet(workspace.ml_datasets / dataset_id / "dataset.parquet")
    level = float(frame["rsi_14"].median())

    result = _dispatch(
        mcp,
        "evaluate_signal",
        {
            "dataset_id": dataset_id,
            "column": "rsi_14",
            "threshold": level,
            "direction": "below",
            "window": 20,
            "record": True,
        },
    )

    assert result["success"] is True
    assert result["recorded"]["method_family"] == "rule"
    assert result["recorded"]["method_name"] == f"rsi_14 < {level:g}"
    assert "model_id" not in result


def test_evaluate_signal_refuses_a_model_and_a_rule_together(
    mcp: MCPServer, recorded: str
) -> None:
    rejected = _dispatch(
        mcp,
        "evaluate_signal",
        {
            "dataset_id": recorded,
            "model_id": _GOOD_MODEL,
            "column": "rsi_14",
            "threshold": 50.0,
        },
    )
    assert rejected["success"] is False
    assert rejected["code"] == "invalid_signal"


def test_leaderboard_rows_expose_the_training_dataset_field(
    mcp: MCPServer, recorded: str
) -> None:
    """Every row carries the key, so a client never has to guess its presence.

    The fixture records hand-built signals under caller-declared model IDs, so no
    artifact exists to read a training dataset from and the value stays unknown.
    What the value is when an artifact does exist is pinned by the service-level
    tests, not here.
    """
    payload = _dispatch(mcp, "rank_candidates", {"metric": "signal.icir"})
    rows = [row for group in ("ranked", "skipped") for row in payload[group]]
    assert rows, "fixture must rank at least one candidate"
    assert all(row["training_dataset_id"] == "" for row in rows)
