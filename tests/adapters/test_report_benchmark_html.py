"""The benchmark section states saved evidence without repeating whole series."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
import pytest

from tradingdev.adapters.reporting.html import _benchmark, _case_candle_chart
from tradingdev.adapters.reporting.tables import _benchmark_row


def _bars(count: int) -> list[str]:
    return [
        stamp.isoformat().replace("+00:00", "Z")
        for stamp in pd.date_range("2024-01-01", periods=count, freq="h", tz="UTC")
    ]


def _scope(**changes: Any) -> dict[str, Any]:
    scope: dict[str, Any] = {
        "scope_id": "full",
        "kind": "backtest",
        "observations": {
            "init_cash": 1000.0,
            "timestamps": _bars(3),
            "equity_curve": [1000.0, 1010.0, 1020.0],
        },
        "values": {"total_return": 0.02, "total_pnl": 20.0},
        "definitions": {
            "total_return": {"unit": "fraction"},
            "total_pnl": {"unit": "amount"},
        },
        "benchmark": None,
    }
    scope.update(changes)
    return scope


def _available(count: int = 3, **changes: Any) -> dict[str, Any]:
    stamps = _bars(count)
    benchmark: dict[str, Any] = {
        "status": "available",
        "asset_class": "crypto",
        "definition": {
            "id": "crypto_btc_buy_and_hold",
            "asset_class": "crypto",
            "symbol": "BTC/USDT",
            "label": "BTC/USDT 買進持有",
            "weighting": "buy_and_hold",
            "rationale": "加密貨幣策略的機會成本基準是持有比特幣。",
        },
        "source": "binance_vision",
        "market_type": "futures/um",
        "dataset_id": "BTC/USDT:1h:2024-01-01:2024-01-03",
        "reused_run_frame": True,
        "init_cash": 1000.0,
        "capital_basis": "run_init_cash",
        "fees": 0.001,
        "slippage": 0.0,
        "coverage": {
            "scope_bars": count,
            "aligned_bars": count,
            "missing_bars": 0,
            "complete": True,
            "start": stamps[0],
            "end": stamps[-1],
        },
        "timestamps": stamps,
        "equity_curve": [1000.0 + index for index in range(count)],
        "returns": [0.0 for _ in range(count)],
        "values": {"total_return": 0.1, "total_pnl": 100.0},
        "metadata": {"benchmark": {"weighting": "buy_and_hold"}},
    }
    benchmark.update(changes)
    return benchmark


def _cells(row: str) -> list[str]:
    return [cell.split(">", 1)[1].split("<", 1)[0] for cell in row.split("<td")[1:]]


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ("liquidated_at_last_close", "期末權益為平倉後現金"),
        ("not_liquidated_marked_at_last_close", "未計入出場成本"),
        (None, "是否平倉及扣出場成本未知"),
    ],
)
def test_benchmark_explanation_uses_the_saved_exit_policy(
    policy: str | None, expected: str
) -> None:
    benchmark = _available(metadata={"benchmark": {"exit": policy}})
    html = _benchmark(_scope(benchmark=benchmark))
    assert expected in html
    alternatives = {
        "期末權益為平倉後現金",
        "未計入出場成本",
        "是否平倉及扣出場成本未知",
    }
    assert all(text not in html for text in alternatives - {expected})


def test_invalid_benchmark_execution_has_an_explanatory_label() -> None:
    benchmark = _available(status="unavailable", reason="invalid_benchmark_execution")
    html = _benchmark(_scope(benchmark=benchmark))
    assert "基準成交設定或計算金額無效，無法建立基準" in html
    assert "未識別原因" not in html


def test_benchmark_details_do_not_repeat_the_full_series() -> None:
    count = 1000
    stamps = _bars(count)
    scope = _scope(
        observations={
            "init_cash": 1000.0,
            "timestamps": stamps,
            "equity_curve": [1000.0 for _ in range(count)],
        },
        benchmark=_available(count),
    )
    fragment = _benchmark(scope)
    details = fragment.split("<pre>")[-1].split("</pre>")[0]
    # The chart already carries both paths; the inspectable block must not
    # repeat 1,000 timestamps, closes and returns as indented JSON.
    assert "equity_curve" not in details
    assert "timestamps" not in details
    assert "returns" not in details
    assert "coverage" in details
    assert fragment.count("<polyline") >= 2


def test_fold_summary_does_not_promise_that_a_rerun_adds_a_baseline() -> None:
    fragment = _benchmark(_scope(kind="fold_summary", observations=None))
    assert "各折彙總" in fragment
    assert "重新執行" not in fragment


def test_scope_without_saved_evidence_names_the_optimization_gap() -> None:
    fragment = _benchmark(_scope())
    assert "沒有保存 benchmark 證據" in fragment
    assert "參數搜尋" in fragment


def test_normalized_baseline_withholds_amounts_instead_of_mixing_units() -> None:
    fragment = _benchmark(
        _scope(benchmark=_available(capital_basis="normalized_unit", init_cash=1.0))
    )
    row = fragment.split("<th>總淨損益</th>", 1)[1].split("</tr>", 1)[0]
    cells = _cells(row)
    assert cells[0] != "—"  # the strategy's realized amount stays visible
    assert cells[1] == "—"  # a one-unit baseline amount is not comparable
    assert cells[2] == "—"  # so no difference is computed


def test_partial_baseline_never_subtracts_returns_from_different_periods() -> None:
    scope = _scope(
        benchmark=_available(
            coverage={
                "scope_bars": 3,
                "aligned_bars": 2,
                "missing_bars": 1,
                "complete": False,
            }
        )
    )
    row = _benchmark_row(scope)
    assert row["excess_return"] is None
    assert row["benchmark_coverage"] == "2/3"
    fragment = _benchmark(scope)
    result_row = fragment.split("<th>累積報酬率</th>", 1)[1].split("</tr>", 1)[0]
    assert _cells(result_row)[2] == "—"


def _case_with_slipped_fill() -> dict[str, Any]:
    def bar(index: int, fills: tuple[dict[str, Any], ...]) -> dict[str, Any]:
        return {
            "bar_index": index,
            "timestamp": f"2024-01-01T0{index}:00:00Z",
            "open": 100.0,
            "high": 100.01,
            "low": 99.99,
            "close": 100.0,
            "signal": 0,
            "target_position": 0,
            "position_after": 0.0 if not fills else 1.0,
            "fills": fills,
            "rejections": (),
        }

    return {
        "case_id": "long_entry-trade-0",
        "kind": "long_entry",
        "trade_id": 0,
        "direction": "long",
        "anchor_bar_index": 1,
        "entry_bar_index": 1,
        "exit_bar_index": None,
        "entry_in_window": True,
        "exit_in_window": False,
        "window_start_index": 0,
        "bars": [
            bar(0, ()),
            bar(
                1,
                (
                    {
                        "execution_id": 0,
                        "order_id": 0,
                        "side": "buy",
                        "price": 100.05,
                        "fees": 0.1,
                        "slippage_cost": 0.05,
                        "reason": "order",
                    },
                ),
            ),
        ],
    }


def test_case_chart_keeps_a_slipped_fill_inside_the_plot() -> None:
    """A fill outside the candle range must not be drawn off the viewBox."""
    svg = _case_candle_chart(_case_with_slipped_fill())
    centres = [
        float(value) for value in re.findall(r'<circle [^>]*cy="([-\d.]+)"', svg)
    ]
    assert centres
    assert all(0.0 <= centre <= 300.0 for centre in centres)
