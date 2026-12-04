"""Signal-mode backtest engine using vectorbt."""

from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import vectorbt as vbt
from vectorbt.portfolio.enums import (
    Direction,
    OrderStatus,
    ProcessOrderState,
    SizeType,
)
from vectorbt.portfolio.nb import order_nb, process_order_nb

from tradingdev.domain.backtest.base_engine import BaseBacktestEngine
from tradingdev.domain.backtest.execution_policy import signal_execution_defaults
from tradingdev.domain.backtest.execution_records import extract_execution_records
from tradingdev.domain.backtest.metrics import (
    calculate_metrics,
    calculate_metrics_from_simulation,
    normalized_trades,
    timestamp_index,
)
from tradingdev.domain.backtest.result import BacktestResult
from tradingdev.shared.utils.logger import setup_logger

if TYPE_CHECKING:
    import numpy.typing as npt
    import pandas as pd

logger = setup_logger(__name__)


class SignalBacktestEngine(BaseBacktestEngine):
    """Backtest using vectorbt ``Portfolio.from_signals``.

    Supports all-in or fixed-size positions with optional SL/TP.
    The signal is shifted by 1 bar to avoid look-ahead bias.
    Remaining positions close at the final close with both execution costs.
    """

    def run(self, df: pd.DataFrame) -> BacktestResult:
        """Run signal-mode backtest.

        Execution uses the **open** price of the bar following the
        signal (after ``shift(1)``) to avoid look-ahead bias.
        """
        init_cash = self._init_cash
        if init_cash is None:
            msg = "SignalBacktestEngine requires init_cash to be set"
            raise ValueError(msg)

        timestamps = timestamp_index(df)
        market = df.copy()
        if timestamps is not None:
            market.index = timestamps
        if market.empty:
            analysis = calculate_metrics_from_simulation(
                np.array([], dtype=np.float64),
                [],
                init_cash,
                timestamps,
                periods_per_year=self._periods_per_year,
                risk_free_rate=self._risk_free_rate,
                required_return=self._required_return,
                frequency=self._freq,
            )
            return BacktestResult(
                metrics=analysis.metrics,
                equity_curve=np.array([], dtype=np.float64),
                init_cash=init_cash,
                metric_metadata=analysis.metadata,
                returns=analysis.returns,
                timestamps=None if timestamps is None else timestamps.to_numpy(),
                execution_records=[],
                account_history=[],
                market_bars=np.zeros((0, 4), dtype=np.float64),
                bar_signals=np.zeros(0, dtype=np.int64),
                bar_targets=np.zeros(0, dtype=np.int64),
            )
        close = market["close"].astype(float)
        if not np.all(np.isfinite(close)) or (close <= 0).any():
            raise ValueError("Prices must be finite and positive")
        open_ = market["open"].astype(float) if "open" in market.columns else close
        if not np.all(np.isfinite(open_)) or (open_ <= 0).any():
            raise ValueError("Prices must be finite and positive")
        signal = market["signal"].shift(1).fillna(0).astype(int)

        entries = (signal == 1) & (signal.shift(1) != 1)
        exits = (signal != 1) & (signal.shift(1) == 1)
        short_entries = (signal == -1) & (signal.shift(1) != -1)
        short_exits = (signal != -1) & (signal.shift(1) == -1)

        logger.info(
            "Running backtest (signal mode): init_cash=%.0f, fees=%.4f, slippage=%.4f",
            init_cash,
            self._fees,
            self._slippage,
        )

        kwargs: dict[str, Any] = {
            **signal_execution_defaults(),
            "close": close,
            "open": open_,
            "price": open_,
            "entries": entries,
            "exits": exits,
            "short_entries": short_entries,
            "short_exits": short_exits,
            "init_cash": init_cash,
            "fees": self._fees,
            "slippage": self._slippage,
            "freq": self._freq,
            "log": True,
            "use_stops": self._stop_loss is not None or self._take_profit is not None,
        }

        if self._position_size is not None:
            kwargs["size"] = self._position_size
            kwargs["size_type"] = "value"

        if self._stop_loss is not None:
            kwargs["sl_stop"] = self._stop_loss

        if self._take_profit is not None:
            kwargs["tp_stop"] = self._take_profit

        pf = vbt.Portfolio.from_signals(**kwargs)
        pf, liquidation_bar, liquidation_id = _liquidate_at_last_close(
            pf, self._fees, self._slippage
        )

        analysis = calculate_metrics(
            pf,
            timestamps=timestamps,
            periods_per_year=self._periods_per_year,
            risk_free_rate=self._risk_free_rate,
            required_return=self._required_return,
            frequency=self._freq,
        )
        metrics = analysis.metrics
        logger.info(
            "Backtest complete: %d trades",
            metrics["total_trades"],
        )

        equity_curve = np.asarray(pf.value(), dtype=np.float64)
        trades = normalized_trades(pf.trades)
        execution_records, account_history = extract_execution_records(
            pf, market, timestamps
        )
        market_bars, bar_signals, bar_targets = _captured_bars(market, signal)

        return BacktestResult(
            metrics=metrics,
            equity_curve=equity_curve,
            trades=trades,
            timestamps=None if timestamps is None else timestamps.to_numpy(),
            init_cash=init_cash,
            mode="signal",
            metric_metadata=analysis.metadata,
            returns=analysis.returns,
            execution_records=execution_records,
            account_history=account_history,
            market_bars=market_bars,
            bar_signals=bar_signals,
            bar_targets=bar_targets,
            terminal_liquidation_bar=liquidation_bar,
            terminal_liquidation_execution_id=liquidation_id,
        )


def _signal_values(values: npt.NDArray[np.object_]) -> npt.NDArray[np.int64] | None:
    """Read ``-1``/``0``/``1`` without truncating, whatever the container dtype.

    The shared signal contract accepts finite real values, so an ``object`` column
    of integers is legal input and must still produce case evidence. Booleans and
    non-integral numbers are refused: casting first would publish a ``1`` for a
    signal the strategy never emitted.
    """
    if values.dtype.kind in {"i", "u", "f"}:
        if not np.isin(values, (-1, 0, 1)).all():
            return None
        return values.astype(np.int64)
    converted: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            return None
        # Compare the recorded value exactly. Converting first would let a tiny
        # Fraction underflow to 0.0 and publish a signal the strategy never
        # emitted.
        if value == -1:
            converted.append(-1)
        elif value == 0:
            converted.append(0)
        elif value == 1:
            converted.append(1)
        else:
            return None
    return np.asarray(converted, dtype=np.int64)


def _captured_bars(
    market: pd.DataFrame, applied_target: pd.Series
) -> tuple[
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.int64] | None,
    npt.NDArray[np.int64] | None,
]:
    """Copy the executed OHLC and signals for bounded case evidence.

    ``market["signal"]`` is the strategy's decision at that bar's close, before
    the one-bar execution delay; ``applied_target`` is the shifted direction the
    engine applied on that same bar. Nothing is re-read or re-simulated later. A
    frame without OHLC, or a signal outside the documented ``-1``/``0``/``1``
    vocabulary, captures no case evidence instead of publishing a guessed bar
    shape.
    """
    if not {"open", "high", "low", "close"} <= set(market.columns):
        return None, None, None
    raw = market["signal"]
    if raw.isna().any():
        return None, None, None
    signals = _signal_values(raw.to_numpy())
    if signals is None:
        return None, None, None
    bars = market[["open", "high", "low", "close"]].to_numpy(dtype=np.float64)
    return (
        cast("npt.NDArray[np.float64]", bars),
        signals,
        cast("npt.NDArray[np.int64]", applied_target.to_numpy()),
    )


def _liquidate_at_last_close(
    portfolio: vbt.Portfolio, fees: float, slippage: float
) -> tuple[vbt.Portfolio, int | None, int | None]:
    """Append a real closing fill after the final bar's ordinary executions.

    Preserve the original bar index and every signal/stop fill, including an
    entry or reversal at the final open. Native order processing supplies the
    matching cash, fee, debt, trade and execution-log accounting. An unfillable
    close fails the run instead of publishing a partly liquidated account.

    Return the liquidation bar index and the exact execution ID of the appended
    fill, or ``None`` when nothing was appended, so case evidence can label that
    fill from the engine rather than guess it from a price, a bar or an order
    position.
    """
    original_logs = portfolio.logs.records_arr
    if not len(original_logs):
        return portfolio, None, None
    last = original_logs[-1]
    position = float(last["new_position"])
    if position == 0:
        return portfolio, None, None
    original_orders = portfolio.orders.records_arr
    orders = np.empty(len(original_orders) + 1, dtype=original_orders.dtype)
    orders[:-1] = original_orders
    logs = np.empty(len(original_logs) + 1, dtype=original_logs.dtype)
    logs[:-1] = original_logs
    close = float(portfolio.close.iloc[-1])
    state = ProcessOrderState(
        cash=float(last["new_cash"]),
        position=position,
        debt=float(last["new_debt"]),
        free_cash=float(last["new_free_cash"]),
        val_price=close,
        value=float(portfolio.value().iloc[-1]),
        oidx=len(original_orders),
        lidx=len(original_logs),
    )
    order = order_nb(
        size=-position,
        price=close,
        size_type=SizeType.Amount,
        direction=Direction.Both,
        fees=fees,
        slippage=slippage,
        min_size=0.0,
        allow_partial=False,
        log=True,
    )
    result, state = process_order_nb(
        len(portfolio.close) - 1, 0, 0, state, True, order, orders, logs
    )
    if result.status != OrderStatus.Filled or state.position != 0:
        raise ValueError("Terminal liquidation could not close the entire position")
    return (
        portfolio.replace(
            order_records=orders[: state.oidx], log_records=logs[: state.lidx]
        ),
        int(len(portfolio.close) - 1),
        int(logs[state.lidx - 1]["id"]),
    )
