"""Natural request reaches saved-run statistics without executing a strategy."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest

from tests.app.test_statistics_analysis import _publish
from tests.e2e.conversation import visible_text
from tests.e2e.llm_client import ToolCall
from tests.e2e.test_llm_comparison import _run
from tests.integration.mcp_harness import temporary_mcp_workspace
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore

if TYPE_CHECKING:
    from tests.e2e.conversation import ModelTurn

REQUEST = (
    "我要把已保存結果 statrun 的統計分析放進研究紀錄，不要重新執行策略或抓行情。"
    "請回覆一個 JSON 物件，欄位是「結果代號」、「整段淨損益」、「PSR百分比」、"
    "「DSR」、「DSR原因碼」、「損益兩平勝率」、「勝率原因碼」和「勝率下一步」。數值用數字，百分比四捨五入到小數兩位；"
    "不可計算的值填 null，原因碼與下一步沿用分析回覆的原文。"
)


def _verify_analysis(calls: list[ToolCall], read_only: set[str], reply: str) -> None:
    assert {call.name for call in calls} <= read_only | {"analyze_run_statistics"}
    evidence = [
        call.result
        for call in calls
        if call.name == "analyze_run_statistics"
        and call.arguments.get("run_id") == "statrun"
        and isinstance(call.result, dict)
        and call.result.get("success") is True
        and call.result["source"]["run_id"] == "statrun"
        and call.result["summary"]["status"] == "available"
        and call.result["inference"]["dsr"]["status"] == "unavailable"
    ]
    assert evidence
    record = json.loads(visible_text(reply))
    assert record["結果代號"] == "statrun"
    assert record["整段淨損益"] == 29
    assert record["PSR百分比"] == 97.35
    assert record["DSR"] is None
    assert record["DSR原因碼"] == "not_selected_training_scope"
    assert record["損益兩平勝率"] is None
    assert record["勝率原因碼"] == "no_trades"
    assert any(
        item["breakeven"]["result"]["unavailable"]["breakeven_win_rate"] == "no_trades"
        and record["勝率下一步"] == item["metric_guidance"]["no_trades"]["next_step"]
        for item in evidence
    )


def test_statistics_reply_requires_saved_evidence_after_recovery() -> None:
    args = {"run_id": "statrun"}
    result = {
        "success": True,
        "source": args,
        "summary": {"status": "available"},
        "inference": {"dsr": {"status": "unavailable"}},
        "breakeven": {"result": {"unavailable": {"breakeven_win_rate": "no_trades"}}},
        "metric_guidance": {"no_trades": {"next_step": "Inspect saved trades."}},
    }
    calls = [
        ToolCall("analyze_run_statistics", args, None),
        ToolCall("analyze_run_statistics", args, result),
    ]
    record = {
        "結果代號": "statrun",
        "整段淨損益": 29,
        "PSR百分比": 97.35,
        "DSR": None,
        "DSR原因碼": "not_selected_training_scope",
        "損益兩平勝率": None,
        "勝率原因碼": "no_trades",
        "勝率下一步": "Inspect saved trades.",
    }
    reply = json.dumps(record, ensure_ascii=False)
    _verify_analysis(calls, set(), reply)
    for wrong in (
        {"整段淨損益": 30, "觀察數": 29},
        {"DSR": 0.5, "DSR原因碼": None},
        {"PSR百分比": None},
        {"勝率下一步": "Execute a new strategy."},
    ):
        with pytest.raises(AssertionError):
            _verify_analysis(calls, set(), json.dumps(record | wrong))
    with pytest.raises(AssertionError):
        _verify_analysis([*calls, ToolCall("ensure_data", {}, None)], set(), reply)


@pytest.mark.live_llm
def test_natural_request_uses_saved_statistics_analysis(
    pytestconfig: pytest.Config,
) -> None:
    with temporary_mcp_workspace() as harness:
        workspace = WorkspacePaths(harness.workspace)
        _publish(workspace, SQLiteStore(workspace), run_id="statrun")
        turns: list[ModelTurn] = []
        observed: list[ToolCall] = []

        async def observe_final(turn: ModelTurn) -> None:
            turns.append(turn)

        read_only = asyncio.run(
            _run(harness, pytestconfig, observe_final, observed, REQUEST)
        )
        assert len(turns) == 1
        _verify_analysis(observed, read_only, turns[0].text)
        print(turns[0].text, flush=True)
    assert not harness.root.exists()
