"""Abstract base class for backtest engines."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from tradingdev.domain.backtest.result import BacktestResult


class BaseBacktestEngine(ABC):
    """Base interface for backtest execution engines.

    Subclasses implement different execution modes (signal-based,
    volume-based, etc.) while sharing common configuration.
    """

    def __init__(
        self,
        init_cash: float | None = None,
        fees: float = 0.0006,
        slippage: float = 0.0005,
        freq: str = "1h",
        position_size: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        signal_as_position: bool = False,
        re_entry_after_sl: bool = True,
        periods_per_year: float | None = None,
        risk_free_rate: float = 0.0,
        required_return: float = 0.0,
    ) -> None:
        if init_cash is not None and (not math.isfinite(init_cash) or init_cash <= 0):
            raise ValueError("init_cash must be finite and positive")
        if periods_per_year is not None and (
            not math.isfinite(periods_per_year) or periods_per_year <= 0
        ):
            raise ValueError("periods_per_year must be finite and positive")
        # A rebate is not a fee: the execution ledger and the saved case model
        # both record a non-negative cost, so a negative rate is rejected here
        # instead of surfacing as unavailable case evidence after the run.
        if any(not math.isfinite(value) or value < 0 for value in (fees, slippage)):
            raise ValueError("fees and slippage must be finite and non-negative")
        if any(
            not math.isfinite(value) or value <= -1
            for value in (risk_free_rate, required_return)
        ):
            raise ValueError(
                "Annual risk-free and target rates must be finite and greater than -1"
            )
        self._periods_per_year = periods_per_year
        self._risk_free_rate = risk_free_rate
        self._required_return = required_return
        self._init_cash = init_cash
        self._fees = fees
        self._slippage = slippage
        self._freq = freq
        self._position_size = position_size
        self._stop_loss = stop_loss
        self._take_profit = take_profit
        self._signal_as_position = signal_as_position
        self._re_entry_after_sl = re_entry_after_sl

    @abstractmethod
    def run(self, df: pd.DataFrame) -> BacktestResult:
        """Run backtest on a DataFrame with a ``signal`` column.

        Args:
            df: DataFrame with at least ``close`` and ``signal``.

        Returns:
            BacktestResult containing metrics, equity curve, and trades.
        """
        ...
