"""Offline checks for the CodeBuddy CLI to MCP conversation bridge."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING, Any

import pytest

from tests.e2e import codebuddy_harness

if TYPE_CHECKING:
    from pathlib import Path


def _event(message: dict[str, Any]) -> dict[str, Any]:
    return {"type": "assistant", "message": message}


def _tool_use(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return _event(
        {
            "content": [
                {"type": "tool_use", "id": call_id, "name": name, "input": arguments}
            ]
        }
    )


def _tool_result(call_id: str, payload: Any) -> dict[str, Any]:
    return _event(
        {
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                }
            ]
        }
    )


def _mcp_turn() -> list[dict[str, Any]]:
    return [
        _tool_use("internal-1", "WaitForMcpServers", {"servers": ["tradingdev"]}),
        _tool_result("internal-1", {"ready": True}),
        _tool_use("internal-2", "ToolSearch", {"tool_names": ["list_strategies"]}),
        _tool_result("internal-2", ["mcp__tradingdev__list_strategies"]),
        _tool_use(
            "mcp-1",
            "DeferExecuteTool",
            {
                "toolName": "mcp__tradingdev__list_strategies",
                "params": {"kind": "bundled"},
            },
        ),
        _tool_result("mcp-1", {"offset": 0, "items": []}),
    ]


def test_deferred_mcp_call_becomes_provider_neutral_tool_call() -> None:
    calls = codebuddy_harness.codebuddy_calls(_mcp_turn())

    assert [(call.name, call.arguments) for call in calls] == [
        ("list_strategies", {"kind": "bundled"})
    ]
    assert calls[0].result == {"offset": 0, "items": []}


def test_internal_discovery_tools_are_not_reported_as_mcp_calls() -> None:
    events = _mcp_turn()[:4]

    assert codebuddy_harness.codebuddy_calls(events) == []


def test_tools_outside_the_scenario_allowlist_are_rejected() -> None:
    events = [
        _tool_use(
            "disallowed",
            "DeferExecuteTool",
            {
                "toolName": "mcp__tradingdev__get_artifact",
                "params": {"artifact_id": "a"},
            },
        ),
        _tool_result("disallowed", {"success": True}),
    ]

    with pytest.raises(AssertionError, match="get_artifact"):
        codebuddy_harness.codebuddy_calls(events, allowed_tools={"list_strategies"})


def test_native_cli_tools_are_rejected_instead_of_being_reported() -> None:
    events = [
        _tool_use("native", "Bash", {"command": "echo hi"}),
        _tool_result("native", "hi"),
    ]

    with pytest.raises(AssertionError, match="Bash"):
        codebuddy_harness.codebuddy_calls(events)


def test_stream_input_uses_the_verified_user_message_schema() -> None:
    assert codebuddy_harness.stream_user_message("提供連結") == {
        "type": "user",
        "message": {"role": "user", "content": "提供連結"},
    }


def test_environment_drops_workbuddy_desktop_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in codebuddy_harness.DESKTOP_OVERRIDE_KEYS:
        monkeypatch.setenv(key, "desktop-context")
    monkeypatch.setenv("TRADINGDEV_TEST_ONLY", "kept")

    environment = codebuddy_harness.codebuddy_environment()

    assert all(
        key not in environment for key in codebuddy_harness.DESKTOP_OVERRIDE_KEYS
    )
    assert environment["TRADINGDEV_TEST_ONLY"] == "kept"


def test_command_keeps_the_session_isolated(tmp_path: Path) -> None:
    config = tmp_path / "mcp.json"

    command = codebuddy_harness.codebuddy_command(tmp_path, "default-model", config)

    assert "--print" in command
    assert "--output-format" in command and "stream-json" in command
    assert "--input-format" in command and "stream-json" in command
    assert "--model" in command and "default-model" in command
    assert "--strict-mcp-config" in command
    assert str(config) in command
    assert "--no-session-persistence" in command
    assert any(item.startswith("WaitForMcpServers") for item in command)


def test_http_mcp_config_uses_the_explicit_type(tmp_path: Path) -> None:
    config = codebuddy_harness.mcp_config("http://127.0.0.1:8123/mcp")

    assert config == {
        "mcpServers": {
            "tradingdev": {"type": "http", "url": "http://127.0.0.1:8123/mcp"}
        }
    }


def test_final_turn_text_uses_the_success_result() -> None:
    events = [
        _event({"content": [{"type": "text", "text": "progress"}]}),
        {"type": "result", "subtype": "success", "result": "final answer"},
    ]

    assert codebuddy_harness.final_turn_text(events) == "final answer"


def test_run_codebuddy_drives_two_stream_turns_and_reaps_the_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for index, line in enumerate(sys.stdin):\n"
        "    message = json.loads(line)['message']['content']\n"
        "    assert message\n"
        "    tool = 'list_strategies' if index == 0 else 'get_artifact'\n"
        "    def emit(event): print(json.dumps(event), flush=True)\n"
        "    emit({'type': 'system', 'subtype': 'init', 'tools': []})\n"
        "    emit({'type': 'assistant', 'message': {'content': [\n"
        "        {'type': 'tool_use', 'id': f'c{index}', 'name': 'DeferExecuteTool',\n"
        "         'input': {'toolName': "
        "f'mcp__tradingdev__{tool}', 'params': {}}}]}})\n"
        "    emit({'type': 'assistant', 'message': {'content': [\n"
        "        {'type': 'tool_result', 'tool_use_id': f'c{index}', 'content': [\n"
        "            {'type': 'text', 'text': '{\"success\": true}'}]}]}})\n"
        "    emit({'type': 'result', 'subtype': 'success',\n"
        "          'result': f'reply {index}'})\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    events_path = tmp_path / "events.jsonl"
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_EVENTS", str(events_path))
    turns: list[tuple[int, str, list[str]]] = []

    async def user(turn: Any) -> str | None:
        turns.append((turn.number, turn.text, [call.name for call in turn.calls]))
        return "第二次" if turn.number == 1 else None

    calls = asyncio.run(
        codebuddy_harness.run_codebuddy(
            tmp_path,
            "第一次",
            model="default-model",
            timeout_seconds=30,
            user_reply=user,
            tool_names=["list_strategies", "get_artifact"],
        )
    )

    assert [(call.name, call.result) for call in calls] == [
        ("list_strategies", {"success": True}),
        ("get_artifact", {"success": True}),
    ]
    assert turns == [
        (1, "reply 0", ["list_strategies"]),
        (2, "reply 1", ["get_artifact"]),
    ]
    logged = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert any(event.get("type") == "result" for event in logged)
    assert "[codebuddy] MCP call list_strategies" in capsys.readouterr().out
