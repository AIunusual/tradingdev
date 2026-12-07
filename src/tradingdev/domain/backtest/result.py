"""Backtest result container with raw data for analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from tradingdev.domain.backtest.execution_records import (
        AccountState,
        ExecutionRecord,
    )
    from tradingdev.domain.performance.catalog import MetricScalar


@dataclass
class BacktestResult:
    """Holds both summary metrics and raw data from a backtest run.

    Attributes:
        metrics: Complete flat metric mapping; unavailable values are ``None``.
        equity_curve: Per-bar equity values.  For volume mode this is
            cumulative P&L starting from zero; for signal mode it is
            the portfolio value starting from ``init_cash``.
        trades: List of trade records, each a dict with keys like
            ``direction``, ``entry_price``, ``exit_price``, ``size_quote``,
            ``gross_pnl``, ``fee``, ``net_pnl``.
        timestamps: Per-bar timestamps (numpy datetime64 array), if available.
        init_cash: Starting capital.  ``None`` for volume mode.
        mode: Backtest mode (``"signal"`` or ``"volume"``).
        metric_metadata: Definitions version, provider versions, settings, and
            per-metric reasons for unavailable values.
        returns: Simple per-bar returns aligned to ``timestamps``; ``None``
            without a capital basis. Daily risk statistics aggregate these.
        execution_records: Native order attempts and account transitions; ``None``
            when not recorded, and an empty list when recorded without orders.
        account_history: Per-bar generic VectorBT cash, assets and equity; these
            are not exchange wallet balances or perpetual margin snapshots.
        market_bars: Per-bar ``open``/``high``/``low``/``close`` copied from the
            executed frame. ``None`` when the frame lacked any of those columns or
            when the signal column was missing, null, boolean, non-integral, or
            outside ``-1``/``0``/``1``, because bars and signals are captured
            together; an empty frame instead records empty arrays.
            Captured for bounded case evidence only; it is not a market-data cache.
        bar_signals: The strategy's own per-bar signal before the one-bar
            execution delay, or ``None`` when the capture was withheld.
        bar_targets: The per-bar target direction the engine actually applied, or
            ``None`` when the capture was withheld.
        terminal_liquidation_bar: Index of the appended final-close liquidation,
            or ``None`` when no position remained open at the end.
        terminal_liquidation_execution_id: Execution ID of exactly that appended
            fill, so case evidence can label it without relabelling other fills
            that happened on the same bar.
    """

    metrics: dict[str, MetricScalar]
    equity_curve: npt.NDArray[np.float64]
    trades: list[dict[str, Any]] = field(default_factory=list)
    timestamps: npt.NDArray[Any] | None = None
    init_cash: float | None = None
    mode: str = "signal"
    metric_metadata: dict[str, Any] = field(default_factory=dict)
    returns: npt.NDArray[np.float64] | None = None
    execution_records: list[ExecutionRecord] | None = None
    account_history: list[AccountState] | None = None
    market_bars: npt.NDArray[np.float64] | None = None
    bar_signals: npt.NDArray[np.int64] | None = None
    bar_targets: npt.NDArray[np.int64] | None = None
    terminal_liquidation_bar: int | None = None
    terminal_liquidation_execution_id: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Persist the executed result without the case-capture scratch arrays.

        Case evidence is saved once, as ``trade_cases.json``, where the window
        cap applies. Keeping the full-length arrays in the pipeline pickle would
        persist an unbounded second copy of the executed market for every scope.
        """
        state = dict(self.__dict__)
        for name in ("market_bars", "bar_signals", "bar_targets"):
            state[name] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
