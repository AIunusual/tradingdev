"""Fixed executed fixtures for saved trade-case evidence.

The engine-backed fixtures run the real signal engine on a deterministic hourly
frame; the hand-built fixtures cover evidence the current engine cannot produce
(an order attempt rejected before any fill, and a trade still open at the end).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.performance import PerformanceStore
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.adapters.storage.trade_cases import TradeCaseStore
from tradingdev.domain.backtest.engines import create_backtest_engine
from tradingdev.domain.backtest.execution_records import (
    AccountSnapshot,
    AccountState,
    ExecutionRecord,
    MarketReference,
)
from tradingdev.domain.backtest.result import BacktestResult
from tradingdev.domain.backtest.schemas import BacktestConfig
from tradingdev.domain.performance.artifacts import (
    ObservationsBundle,
    PerformanceArtifacts,
    build_artifacts,
    scope_from_backtest,
)
from tradingdev.domain.performance.trade_cases import (
    TradeCaseArtifacts,
    TradeCaseIdentity,
    build_trade_case_artifacts,
    build_trade_cases,
)

if TYPE_CHECKING:
    from pathlib import Path

BARS = 24
INIT_CASH = 10_000.0
FEES = 0.001
SLIPPAGE = 0.002


def market_frame(bars: int = BARS) -> pd.DataFrame:
    """Deterministic hourly bars; each row moves by one quote unit."""
    timestamps = pd.date_range("2024-01-01", periods=bars, freq="h", tz="UTC")
    step = np.arange(bars, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 100.0 + step,
            "high": 102.0 + step,
            "low": 99.0 + step,
            "close": 101.0 + step,
            "signal": 0,
        }
    )


def _mixed_frame() -> pd.DataFrame:
    frame = market_frame()
    frame.loc[2:6, "signal"] = 1
    frame.loc[10:13, "signal"] = -1
    frame.loc[14:22, "signal"] = 1
    return frame


def _flat_frame() -> pd.DataFrame:
    return market_frame()


def _flip_at_end_frame() -> pd.DataFrame:
    """A reversal on the final bar, immediately followed by the liquidation."""
    frame = market_frame(24)
    frame.loc[10:21, "signal"] = -1
    frame.loc[22:23, "signal"] = 1
    return frame


def _enter_at_end_frame() -> pd.DataFrame:
    """Flat until the final bar, where the signal enters and is liquidated."""
    frame = market_frame(24)
    frame.loc[22:23, "signal"] = 1
    return frame


def _varied_frame() -> pd.DataFrame:
    """Ten early long entries and one later short entry, ending flat."""
    frame = market_frame(56)
    for index in range(10):
        start = 2 + index * 4
        frame.loc[start : start + 1, "signal"] = 1
    frame.loc[44:45, "signal"] = -1
    return frame


def _busy_frame() -> pd.DataFrame:
    """Twelve alternating long entries, ending flat so nothing is liquidated."""
    frame = market_frame(48)
    for index in range(12):
        start = 2 + index * 4
        frame.loc[start : start + 1, "signal"] = 1
    return frame


def _config(frame: pd.DataFrame) -> BacktestConfig:
    timestamps = pd.DatetimeIndex(frame["timestamp"])
    return BacktestConfig(
        symbol="BTCUSDT",
        timeframe="1h",
        start_date=timestamps[0].to_pydatetime(),
        end_date=timestamps[-1].to_pydatetime(),
        init_cash=INIT_CASH,
        fees=FEES,
        slippage=SLIPPAGE,
    )


@cache
def engine_result(kind: str = "mixed") -> BacktestResult:
    """Run the real engine once per process; callers must treat it as read-only."""
    frames = {
        "mixed": _mixed_frame,
        "flat": _flat_frame,
        "busy": _busy_frame,
        "varied": _varied_frame,
        "flip_at_end": _flip_at_end_frame,
        "enter_at_end": _enter_at_end_frame,
    }
    frame = frames[kind]()
    return create_backtest_engine(_config(frame)).run(frame)


def _account_states(
    frame: pd.DataFrame, position: float, cash: float
) -> list[AccountState]:
    timestamps = pd.DatetimeIndex(frame["timestamp"])
    states = []
    for index in range(len(frame)):
        close = float(frame["close"].iloc[index])
        states.append(
            AccountState(
                bar_index=index,
                timestamp=timestamps[index].isoformat(),
                cash=cash,
                free_cash=cash,
                position=position,
                asset_value=position * close,
                equity=cash + position * close,
                mark_price=close,
            )
        )
    return states


def _open_position_result() -> BacktestResult:
    """A trade that is still open at the last bar; the engine cannot produce it."""
    frame = market_frame(12)
    size = 96.0
    requested = float(frame["open"].iloc[3])
    filled = requested * (1 + SLIPPAGE)
    fees = size * filled * FEES
    cash = INIT_CASH - size * filled - fees
    states = _account_states(frame, size, cash)
    execution = ExecutionRecord(
        execution_id=0,
        order_id=0,
        bar_index=3,
        timestamp=states[3].timestamp,
        status="filled",
        status_info=None,
        side="buy",
        requested_size=size,
        requested_size_kind="finite",
        requested_size_type="amount",
        requested_direction="long",
        requested_price=requested,
        requested_fee_rate=FEES,
        requested_fixed_fees=0.0,
        requested_slippage=SLIPPAGE,
        filled_size=size,
        filled_price=filled,
        fees=fees,
        market=MarketReference(
            open=requested,
            high=float(frame["high"].iloc[3]),
            low=float(frame["low"].iloc[3]),
            close=float(frame["close"].iloc[3]),
        ),
        valuation_price=requested,
        before=AccountSnapshot(
            cash=INIT_CASH,
            position=0.0,
            free_cash=INIT_CASH,
            debt=0.0,
            equity=INIT_CASH,
        ),
        after=AccountSnapshot(
            cash=cash,
            position=size,
            free_cash=cash,
            debt=0.0,
            equity=cash + size * requested,
        ),
    )
    trade = {
        "direction": 1,
        "entry_idx": 3,
        "exit_idx": 3,
        "entry_price": filled,
        "exit_price": filled,
        "size": size,
        "size_quote": size * filled,
        "entry_fees": fees,
        "exit_fees": 0.0,
        "fee": fees,
        "gross_pnl": 0.0,
        "net_pnl": -fees,
        "status": "open",
    }
    return BacktestResult(
        metrics={"total_pnl": -fees},
        equity_curve=np.asarray([state.equity for state in states], dtype=np.float64),
        trades=[trade],
        timestamps=pd.DatetimeIndex(frame["timestamp"]).to_numpy(),
        init_cash=INIT_CASH,
        mode="signal",
        execution_records=[execution],
        account_history=states,
        market_bars=frame[["open", "high", "low", "close"]].to_numpy(dtype=float),
        bar_signals=np.asarray([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64),
        bar_targets=np.asarray([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64),
        terminal_liquidation_bar=None,
    )


def _rejected_result() -> BacktestResult:
    """One rejected attempt and no fill; the engine never logs a zero-size order."""
    frame = market_frame(12)
    states = _account_states(frame, 0.0, INIT_CASH)
    execution = ExecutionRecord(
        execution_id=0,
        order_id=None,
        bar_index=4,
        timestamp=states[4].timestamp,
        status="rejected",
        status_info="size_is_zero",
        side=None,
        requested_size=0.0,
        requested_size_kind="finite",
        requested_size_type="value",
        requested_direction="long",
        requested_price=float(frame["open"].iloc[4]),
        requested_fee_rate=FEES,
        requested_fixed_fees=0.0,
        requested_slippage=SLIPPAGE,
        filled_size=None,
        filled_price=None,
        fees=None,
        market=MarketReference(
            open=float(frame["open"].iloc[4]),
            high=float(frame["high"].iloc[4]),
            low=float(frame["low"].iloc[4]),
            close=float(frame["close"].iloc[4]),
        ),
        valuation_price=float(frame["open"].iloc[4]),
        before=AccountSnapshot(
            cash=INIT_CASH,
            position=0.0,
            free_cash=INIT_CASH,
            debt=0.0,
            equity=INIT_CASH,
        ),
        after=AccountSnapshot(
            cash=INIT_CASH,
            position=0.0,
            free_cash=INIT_CASH,
            debt=0.0,
            equity=INIT_CASH,
        ),
    )
    return BacktestResult(
        metrics={"total_pnl": 0.0},
        equity_curve=np.full(len(frame), INIT_CASH, dtype=np.float64),
        trades=[],
        timestamps=pd.DatetimeIndex(frame["timestamp"]).to_numpy(),
        init_cash=INIT_CASH,
        mode="signal",
        execution_records=[execution],
        account_history=states,
        market_bars=frame[["open", "high", "low", "close"]].to_numpy(dtype=float),
        bar_signals=np.zeros(len(frame), dtype=np.int64),
        bar_targets=np.zeros(len(frame), dtype=np.int64),
        terminal_liquidation_bar=None,
    )


def fixture_result(kind: str = "mixed") -> BacktestResult:
    """Return one named fixture result without mutating the shared engine run."""
    if kind in {"mixed", "flat", "busy", "varied", "flip_at_end", "enter_at_end"}:
        return engine_result(kind)
    if kind == "open":
        return _open_position_result()
    if kind == "rejected":
        return _rejected_result()
    raise ValueError(f"Unknown case fixture: {kind}")


def case_identity() -> TradeCaseIdentity:
    return TradeCaseIdentity(
        strategy_id="fixture",
        revision_id="rev-1",
        source_hash="a" * 64,
        parameters={"window": 3},
        dataset_id="sha256:" + "b" * 64,
        symbol="BTCUSDT",
        timeframe="1h",
    )


def observations_bundle(result: BacktestResult) -> ObservationsBundle:
    """Build the observation artifact that a case bundle is verified against."""
    scope, observations = scope_from_backtest(result)
    return build_artifacts(
        "run", None, "full", {"full": scope}, {"full": observations}
    ).observations


@dataclass(frozen=True)
class PublishedCaseRun:
    """One run published exactly as a completed execution would publish it."""

    workspace: WorkspacePaths
    store: SQLiteStore
    run_id: str
    result: BacktestResult
    performance: PerformanceArtifacts
    cases: TradeCaseArtifacts


def publish_case_run(
    tmp_path: Path,
    kind: str = "mixed",
    *,
    run_id: str = "run",
    with_cases: bool = True,
) -> PublishedCaseRun:
    """Publish performance and case evidence for one fixed executed result."""
    workspace = WorkspacePaths(tmp_path / "workspace")
    store = SQLiteStore(workspace)
    result = fixture_result(kind)
    scope, observations = scope_from_backtest(result)
    performance = build_artifacts(
        run_id, None, "full", {"full": scope}, {"full": observations}
    )
    cases = build_trade_case_artifacts(
        run_id,
        None,
        {
            "full": build_trade_cases(
                run_id=run_id,
                scope="full",
                result=result,
                identity=case_identity(),
                manifest_hash=None,
                split="full",
                fold_index=None,
            )
        },
    )
    store.create_run(
        run_id=run_id,
        job_id=run_id,
        strategy_id="fixture",
        artifact_dir=workspace.runs / run_id,
        metrics=scope.values,
    )
    PerformanceStore(workspace, store).publish(performance)
    if with_cases:
        TradeCaseStore(workspace, store).publish(cases)
    return PublishedCaseRun(
        workspace=workspace,
        store=store,
        run_id=run_id,
        result=result,
        performance=performance,
        cases=cases,
    )
