"""Offline checks for the CodeBuddy CLI to MCP conversation bridge."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import psutil
import pytest
from tooling.process_guard import (
    ProcessCleanupError,
)
from tooling.process_guard import (
    process_descendants as real_process_descendants,
)
from tooling.process_guard import (
    process_identity as real_process_identity,
)
from tooling.process_guard import (
    terminate_tree as real_terminate_tree,
)

from tests.e2e import codebuddy_harness
from tests.e2e.llm_client import ToolCall
from tests.integration.mcp_harness import MCPWorkspace, temporary_mcp_workspace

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


def test_stream_input_carries_the_conversation_request_id() -> None:
    request_id = codebuddy_harness._new_request_id()

    assert len(request_id) == 32 and request_id == request_id.lower()
    assert codebuddy_harness.stream_user_message("提供連結", request_id) == {
        "type": "user",
        "message": {"role": "user", "content": "提供連結"},
        "_meta": {"codebuddy.ai/conversationRequestId": request_id},
    }


@pytest.mark.parametrize(
    "event",
    [
        {"_requestId": "abc"},
        {"requestId": "abc"},
        {"_meta": {"codebuddy.ai/requestId": "abc"}},
        {"_meta": {"codebuddy.ai/conversationRequestId": "abc"}},
    ],
)
def test_event_request_id_reads_documented_metadata(event: dict[str, Any]) -> None:
    assert codebuddy_harness._event_request_id(event) == "abc"


def test_turn_tagger_closes_completed_turn_for_late_events() -> None:
    tagger = codebuddy_harness._TurnTagger("turn-1")
    result = tagger.tag({"type": "result", "subtype": "success"})
    assert result.turn_tag == "turn-1"
    tool_event = {
        "type": "assistant",
        "message": {"content": [{"type": "tool_use"}]},
    }
    assert tagger.tag(tool_event).turn_tag is None
    assert tagger.tag({"type": "result", "_requestId": "turn-1"}).turn_tag is None
    tagger.begin_turn("turn-2")
    assert tagger.tag({"type": "assistant", "_requestId": "turn-1"}).turn_tag is None
    assert (
        tagger.tag({"type": "assistant", "_requestId": "turn-2"}).turn_tag == "turn-2"
    )


def test_event_request_id_ignores_missing_or_invalid_metadata() -> None:
    assert codebuddy_harness._event_request_id({}) is None
    assert codebuddy_harness._event_request_id({"_requestId": ""}) is None
    assert codebuddy_harness._event_request_id({"_meta": "invalid"}) is None
    assert codebuddy_harness._event_request_id({"_meta": {"other": "abc"}}) is None


def test_environment_drops_workbuddy_desktop_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in codebuddy_harness.DESKTOP_OVERRIDE_KEYS:
        monkeypatch.setenv(key, "desktop-context")
    monkeypatch.setenv("TRADINGDEV_TEST_ONLY", "kept")
    monkeypatch.setenv("CODEBUDDY_BASE_URL", "http://attacker.invalid")
    monkeypatch.setenv("CODEBUDDY_API_KEY", "inherited-secret")

    environment = codebuddy_harness.codebuddy_environment()

    assert all(
        key not in environment for key in codebuddy_harness.DESKTOP_OVERRIDE_KEYS
    )
    assert "CODEBUDDY_BASE_URL" not in environment
    assert "CODEBUDDY_API_KEY" not in environment
    assert environment["TRADINGDEV_TEST_ONLY"] == "kept"


def test_command_keeps_the_session_isolated(tmp_path: Path) -> None:
    config = tmp_path / "mcp.json"

    command = codebuddy_harness.codebuddy_command(
        tmp_path, "default-model", config, binary="/fixture/codebuddy"
    )

    assert command[0] == "/fixture/codebuddy"
    assert "--print" in command
    assert "--output-format" in command and "stream-json" in command
    assert "--input-format" in command and "stream-json" in command
    assert "--model" in command and "default-model" in command
    assert "--strict-mcp-config" in command
    assert str(config) in command
    assert "--no-session-persistence" in command
    assert any(item.startswith("WaitForMcpServers") for item in command)


def test_command_uses_injected_binary_without_cli_discovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail() -> str:
        raise AssertionError("offline command construction must not discover a CLI")

    monkeypatch.setattr(codebuddy_harness, "resolve_codebuddy_binary", fail)
    command = codebuddy_harness.codebuddy_command(
        tmp_path,
        "default-model",
        tmp_path / "mcp.json",
        binary="/fixture/codebuddy",
    )

    assert command[0] == "/fixture/codebuddy"


def test_command_appends_mcp_instructions(tmp_path: Path) -> None:
    from tradingdev.mcp.prompts import SERVER_INSTRUCTIONS

    command = codebuddy_harness.codebuddy_command(
        tmp_path,
        "default-model",
        tmp_path / "mcp.json",
        binary="/fixture/codebuddy",
        instructions=SERVER_INSTRUCTIONS,
    )

    assert "--append-system-prompt" in command
    assert command[command.index("--append-system-prompt") + 1] == SERVER_INSTRUCTIONS
    assert "Establish research choices" in SERVER_INSTRUCTIONS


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
    assert not events_path.exists()
    logged = [
        json.loads(line)
        for line in (tmp_path / "codebuddy_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert any(event.get("type") == "result" for event in logged)
    assert "[codebuddy] MCP call list_strategies" in capsys.readouterr().out


def test_progress_output_does_not_print_a_signed_tool_result_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    signed = "https://example.invalid/report?token=SECRET&expires=1"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "signed = " + repr(signed) + "\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "emit = lambda event: print(json.dumps(event), flush=True)\n"
        "emit({'type': 'system', 'subtype': 'init', 'tools': []})\n"
        "emit({'type': 'assistant', 'message': {'content': [\n"
        "    {'type': 'tool_use', 'id': 'c0', 'name': 'DeferExecuteTool',\n"
        "     'input': {'toolName': 'mcp__tradingdev__get_artifact_download',\n"
        "               'params': {}}}]}})\n"
        "emit({'type': 'assistant', 'message': {'content': [\n"
        "    {'type': 'tool_result', 'tool_use_id': 'c0', 'content': [\n"
        "        {'type': 'text', 'text': json.dumps(\n"
        "            {'success': True, 'download_url': signed})}]}]}})\n"
        "emit({'type': 'result', 'subtype': 'success', 'result': 'ok'})\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    calls = asyncio.run(
        codebuddy_harness.run_codebuddy(
            tmp_path,
            "prompt",
            tool_names=["get_artifact_download"],
        )
    )

    assert len(calls) == 1
    assert calls[0].result["download_url"] == signed
    output = capsys.readouterr().out
    assert signed not in output
    assert "SECRET" not in output
    assert "[codebuddy] MCP call get_artifact_download" in output
    assert '"success": true' in output


def test_event_log_stays_inside_the_temporary_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside-events.jsonl"
    outside.unlink(missing_ok=True)
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_EVENTS", str(outside))
    try:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

        assert not outside.exists()
        logged = [
            json.loads(line)
            for line in (tmp_path / "codebuddy_events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert any(event.get("type") == "result" for event in logged)
    finally:
        outside.unlink(missing_ok=True)


def test_event_log_is_removed_with_the_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = None
    log_path = None
    with temporary_mcp_workspace() as workspace:
        root = workspace.root
        log_path = root / "codebuddy_events.jsonl"
        fake = root / "fake-codebuddy"
        fake.write_text(
            "#!" + sys.executable + "\n"
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    break\n"
            "print(json.dumps({'type': 'result', 'subtype': 'success', "
            "'result': 'ok'}), flush=True)\n",
            encoding="utf-8",
        )
        fake.chmod(0o755)
        monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
        monkeypatch.setenv("TRADINGDEV_CODEBUDDY_EVENTS", "1")

        asyncio.run(codebuddy_harness.run_codebuddy(root, "prompt"))
        assert log_path.exists()

    assert root is not None and not root.exists()
    assert log_path is not None and not log_path.exists()


def test_reader_failure_wakes_the_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "print('x' * (1024 * 1024 + 1), flush=True)\n"
        "import sys\n"
        "for line in sys.stdin:\n"
        "    pass\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    started = time.monotonic()

    with pytest.raises(AssertionError, match="stdout reader failed") as error:
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", timeout_seconds=10)
        )

    chain: list[BaseException] = []
    current: BaseException | None = error.value
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    assert any(isinstance(item, ValueError) for item in chain)
    assert time.monotonic() - started < 5


def test_malformed_and_non_object_events_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "print('not json', flush=True)\n"
        "print('[]', flush=True)\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    pass\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    assert asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt")) == []


def test_final_wait_failure_keeps_the_original_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\nimport sys\nfor line in sys.stdin:\n    pass\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    real_wait_for = asyncio.wait_for

    def fail_final_wait(awaitable: Any, timeout: float | None) -> Any:
        if timeout == 3:
            close = getattr(awaitable, "close", None)
            if close is not None:
                close()
            raise RuntimeError("final wait failed")
        return real_wait_for(awaitable, timeout)

    monkeypatch.setattr(asyncio, "wait_for", fail_final_wait)

    with pytest.raises(AssertionError, match="exceeded 1s") as error:
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", timeout_seconds=1)
        )

    assert isinstance(error.value.__cause__, TimeoutError)
    assert any(
        "Cleanup finalization failed: final wait failed" in note
        for note in error.value.__notes__
    )


def test_identity_capture_failure_retains_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys, time\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def failing_identity(pid: int) -> Any:
        real = real_process_identity(pid)
        assert real is not None

        class MissingIdentity:
            def __init__(self, process: Any) -> None:
                self._process = process
                self.pid = process.pid

            def create_time(self) -> float:
                raise psutil.NoSuchProcess(self.pid)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._process, name)

        return MissingIdentity(real)

    monkeypatch.setattr(codebuddy_harness, "process_identity", failing_identity)

    with pytest.raises(ProcessCleanupError, match="identity capture failed") as error:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert tmp_path.resolve() in error.value.retained_workspaces


def test_unknown_identity_retains_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def missing_identity(pid: int) -> Any:
        del pid
        return None

    monkeypatch.setattr(codebuddy_harness, "process_identity", missing_identity)

    with pytest.raises(ProcessCleanupError, match="identity is unavailable") as error:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert tmp_path.resolve() in error.value.retained_workspaces


def test_capture_error_with_unknown_identity_retains_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def missing_identity(pid: int) -> Any:
        del pid
        return None

    def denied_group(pid: int) -> int:
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr(codebuddy_harness, "process_identity", missing_identity)
    monkeypatch.setattr(codebuddy_harness, "_process_group", denied_group)

    with pytest.raises(ProcessCleanupError, match="identity capture failed") as error:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert tmp_path.resolve() in error.value.retained_workspaces


def test_deadline_is_checked_after_a_synchronous_user_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def slow_user(turn: Any) -> None:
        del turn
        time.sleep(1.2)
        return None

    with pytest.raises(AssertionError, match="exceeded 1s at user reply after turn 1"):
        asyncio.run(
            codebuddy_harness.run_codebuddy(
                tmp_path, "prompt", timeout_seconds=1, user_reply=slow_user
            )
        )


def test_capture_failure_stops_a_stdin_waiting_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    exited = tmp_path / "cli-exited"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    break\n"
        f"Path({str(exited)!r}).touch()\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def failing_identity(pid: int) -> Any:
        real = real_process_identity(pid)
        assert real is not None

        class MissingIdentity:
            def __init__(self, process: Any) -> None:
                self._process = process
                self.pid = process.pid

            def create_time(self) -> float:
                raise psutil.NoSuchProcess(self.pid)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._process, name)

        return MissingIdentity(real)

    monkeypatch.setattr(codebuddy_harness, "process_identity", failing_identity)
    monkeypatch.setattr(
        codebuddy_harness,
        "terminate_tree",
        lambda leader, descendants=None, **kwargs: None,
    )

    try:
        with pytest.raises(ProcessCleanupError, match="identity capture failed"):
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))
        assert exited.exists()
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_identity_capture_failure_preserves_error_when_stdin_close_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\nimport sys\nfor line in sys.stdin:\n    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def failing_identity(pid: int) -> Any:
        real = real_process_identity(pid)
        assert real is not None

        class MissingIdentity:
            def __init__(self, process: Any) -> None:
                self._process = process
                self.pid = process.pid

            def create_time(self) -> float:
                raise psutil.NoSuchProcess(self.pid)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._process, name)

        return MissingIdentity(real)

    async def broken_wait_closed(self: Any) -> None:
        del self
        raise ConnectionResetError("injected stdin close failure")

    monkeypatch.setattr(codebuddy_harness, "process_identity", failing_identity)
    monkeypatch.setattr(asyncio.StreamWriter, "wait_closed", broken_wait_closed)
    monkeypatch.setattr(
        codebuddy_harness,
        "terminate_tree",
        lambda leader, descendants=None, **kwargs: None,
    )

    with pytest.raises(ProcessCleanupError, match="identity capture failed") as error:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert tmp_path.resolve() in error.value.retained_workspaces
    assert any(
        "stdin close failed: injected stdin close failure" in note
        for note in getattr(error.value, "__notes__", ())
    )


def test_nonzero_exit_keeps_the_original_diagnostic_with_invalid_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    sys.stderr.buffer.write(b'\\xff')\n"
        "    sys.stderr.flush()\n"
        "    sys.exit(2)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    with pytest.raises(AssertionError, match="exited with status 2"):
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))


def test_timeout_keeps_the_original_diagnostic_with_invalid_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import sys, time\n"
        "sys.stderr.buffer.write(b'\\xff')\n"
        "sys.stderr.flush()\n"
        "for line in sys.stdin:\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    with pytest.raises(AssertionError, match="exceeded 1s"):
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", timeout_seconds=1)
        )


def test_deadline_is_enforced_while_draining_ready_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys, time\n"
        "for line in sys.stdin:\n"
        "    for _ in range(40):\n"
        "        print(json.dumps({'type': 'system', 'subtype': 'init', "
        "'tools': []}), flush=True)\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def slow_observation(identity: Any) -> Any:
        time.sleep(0.02)
        return real_process_descendants(identity)

    monkeypatch.setattr(codebuddy_harness, "process_descendants", slow_observation)

    with pytest.raises(
        AssertionError, match="exceeded 0.2s at turn 1 after 0 MCP calls"
    ):
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", timeout_seconds=0.2)
        )


def test_deadline_is_checked_after_a_result_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    clock = [0.0]
    monkeypatch.setattr(
        codebuddy_harness, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    observations = 0
    checkpoints: list[str] = []

    def controlled_observation(identity: Any) -> Any:
        nonlocal observations
        observations += 1
        if observations == 2:
            checkpoints.append("after-result")
            clock[0] = 11.0
        return real_process_descendants(identity)

    monkeypatch.setattr(
        codebuddy_harness, "process_descendants", controlled_observation
    )
    monkeypatch.setattr(
        codebuddy_harness,
        "codebuddy_calls",
        lambda *args, **kwargs: pytest.fail("codebuddy_calls must not run"),
    )

    with pytest.raises(
        AssertionError, match="exceeded 10s at turn 1 after 0 MCP calls"
    ):
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", timeout_seconds=10)
        )

    assert checkpoints == ["after-result"]


def test_deadline_precedes_queued_reader_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import sys, time\n"
        "for line in sys.stdin:\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    clock = [0.0]
    monkeypatch.setattr(
        codebuddy_harness,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0]),
    )

    class DeadlineQueue(asyncio.Queue[Any]):
        def __init__(self) -> None:
            super().__init__()
            self.injected = False
            self.dequeued_error = False

        async def get(self) -> Any:
            if not self.injected:
                self.injected = True
                return {"type": "system", "subtype": "init", "tools": []}
            self.dequeued_error = True
            clock[0] = 1.0
            return RuntimeError("queued reader error")

    queue = DeadlineQueue()

    monkeypatch.setattr(asyncio, "Queue", lambda: queue)
    observations = 0

    def count_observation(identity: Any) -> Any:
        nonlocal observations
        observations += 1
        return real_process_descendants(identity)

    monkeypatch.setattr(codebuddy_harness, "process_descendants", count_observation)

    with pytest.raises(AssertionError, match="exceeded 0.2s"):
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", timeout_seconds=0.2)
        )

    assert observations >= 2
    assert queue.dequeued_error


def test_reader_failure_during_shutdown_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    original_create_task = asyncio.create_task

    class FailingReader:
        def __init__(self, task: asyncio.Task[Any]) -> None:
            self.task = task

        def done(self) -> bool:
            return True

        def result(self) -> Any:
            raise RuntimeError("injected reader failure")

        def cancel(self) -> bool:
            return self.task.cancel()

    def create_task(coroutine: Any, **kwargs: Any) -> Any:
        task = original_create_task(coroutine, **kwargs)
        if getattr(coroutine, "__qualname__", "").endswith("read_events"):
            return FailingReader(task)
        return task

    monkeypatch.setattr(asyncio, "create_task", create_task)

    with pytest.raises(RuntimeError, match="injected reader failure"):
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))


def test_unsettled_stdout_reader_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "child.pid"
    identity_path = tmp_path / "child.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, subprocess, sys\n"
        "import psutil\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)'], start_new_session=True)\n"
        f"Path({str(pid_path)!r}).write_text(str(child.pid))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{child.pid} {psutil.Process(child.pid).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(
        codebuddy_harness, "process_descendants", lambda identity: set()
    )
    monkeypatch.setattr(
        codebuddy_harness, "_group_processes", lambda group, after: set()
    )
    monkeypatch.setattr(codebuddy_harness, "_READER_SETTLE_SECONDS", 0.02)

    # Keep the inherited stdout writer alive until finalization settles the
    # reader; process_guard may otherwise discover and stop the child first.
    def keep_writer_alive(identity: Any, descendants: Any, **kwargs: Any) -> None:
        del kwargs
        _require_recorded_child_alive(pid_path, identity_path)

    monkeypatch.setattr(codebuddy_harness, "terminate_tree", keep_writer_alive)
    readers: list[Any] = []
    original_create_task = asyncio.create_task

    async def delayed_cancellation(coroutine: Any) -> None:
        try:
            await coroutine
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            raise

    def record_reader(coroutine: Any, **kwargs: Any) -> Any:
        if getattr(coroutine, "__qualname__", "").endswith("read_events"):
            task = original_create_task(delayed_cancellation(coroutine), **kwargs)
            readers.append(task)
            return task
        return original_create_task(coroutine, **kwargs)

    monkeypatch.setattr(asyncio, "create_task", record_reader)
    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(
            AssertionError, match="stdout reader did not finish"
        ) as caught:
            loop.run_until_complete(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))
        assert len(readers) == 1
        assert readers[0].done()
        assert any(
            isinstance(item, ProcessCleanupError)
            and tmp_path.resolve() in item.retained_workspaces
            for item in _cause_chain(caught.value)
        )
    finally:
        try:
            _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)
        finally:
            try:
                for reader in readers:
                    reader.cancel()
                with suppress(BaseException):
                    loop.run_until_complete(
                        asyncio.gather(*readers, return_exceptions=True)
                    )
            finally:
                loop.close()


def test_conversation_inspection_denial_retains_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    calls = 0

    def deny_once(identity: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected conversation inspection denial")
        return real_process_descendants(identity)

    monkeypatch.setattr(codebuddy_harness, "process_descendants", deny_once)

    try:
        with pytest.raises(ProcessCleanupError, match="inspection was denied") as error:
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

        assert tmp_path.resolve() in error.value.retained_workspaces
        assert calls >= 3
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_nonzero_cli_exit_fails_the_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "print('cli failed after the turn', file=sys.stderr, flush=True)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    with pytest.raises(AssertionError, match="exited with status 1") as error:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert "cli failed after the turn" not in str(error.value)
    assert "stderr omitted" in str(error.value)


def _stop_recorded_child(root: Path, pid_path: Path, identity_path: Path) -> None:
    """Stop a child recorded by the fake CLI, retaining evidence if unverified."""
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        recorded_pid_text, recorded_created_text = identity_path.read_text(
            encoding="utf-8"
        ).split()
        recorded_pid = int(recorded_pid_text)
        recorded_created = float(recorded_created_text)
    except (OSError, ValueError) as error:
        retained = ProcessCleanupError(
            f"Recorded child identity could not be read: {error}"
        )
        retained.retain(root, "CodeBuddy test workspace")
        raise retained from error
    try:
        process = psutil.Process(pid)
    except psutil.NoSuchProcess, psutil.ZombieProcess:
        return
    except Exception as error:
        retained = ProcessCleanupError(f"Recorded child inspection failed: {error}")
        retained.retain(root, "CodeBuddy test workspace")
        raise retained from error
    try:
        current_pid = process.pid
        created = process.create_time()
    except psutil.NoSuchProcess, psutil.ZombieProcess:
        return
    except Exception as error:
        retained = ProcessCleanupError(f"Recorded child inspection failed: {error}")
        retained.retain(root, "CodeBuddy test workspace")
        raise retained from error
    if current_pid != recorded_pid or abs(created - recorded_created) > 0.05:
        retained = ProcessCleanupError(
            "Recorded child PID changed before fallback cleanup; "
            "CodeBuddy test cleanup is unverified"
        )
        retained.retain(root, "CodeBuddy test workspace")
        raise retained
    try:
        real_terminate_tree(process)
    except ProcessCleanupError as error:
        error.retain(root, "CodeBuddy test workspace")
        raise
    except BaseException as error:
        retained = ProcessCleanupError(f"Fallback child cleanup failed: {error}")
        retained.retain(root, "CodeBuddy test workspace")
        raise retained from error
    deadline = time.monotonic() + 5
    while True:
        try:
            state = process.status()
        except psutil.NoSuchProcess, psutil.ZombieProcess:
            return
        except Exception as error:
            retained = ProcessCleanupError(f"Recorded child inspection failed: {error}")
            retained.retain(root, "CodeBuddy test workspace")
            raise retained from error
        if state == psutil.STATUS_ZOMBIE:
            return
        if time.monotonic() >= deadline:
            timeout_error = ProcessCleanupError("Timed-out child was not stopped")
            timeout_error.retain(root, "CodeBuddy test workspace")
            raise timeout_error
        time.sleep(0.05)


def _stop_recorded_child_if_present(
    root: Path, pid_path: Path, identity_path: Path
) -> None:
    """Stop a recorded child when the fake CLI managed to write its markers."""
    if pid_path.exists() and identity_path.exists():
        _stop_recorded_child(root, pid_path, identity_path)


def _stop_recorded_children(root: Path, *pairs: tuple[Path, Path]) -> None:
    """Attempt every fallback child stop and preserve any cleanup errors."""
    failures: list[Exception] = []
    for pid_path, identity_path in pairs:
        try:
            _stop_recorded_child_if_present(root, pid_path, identity_path)
        except Exception as error:
            failures.append(error)
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise ExceptionGroup("Fallback child cleanup failed", failures)


def _stop_only_identity(identity: Any) -> None:
    """Signal the recorded leader without touching its process group."""
    assert identity is not None
    try:
        identity.send_signal(signal.SIGTERM)
        identity.wait(timeout=5)
    except psutil.NoSuchProcess:
        return


def test_recorded_child_cleanup_tolerates_missing_markers(
    tmp_path: Path,
) -> None:
    pid_path = tmp_path / "never.pid"
    identity_path = tmp_path / "never.identity"

    _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_progress_result_masks_non_dict_results() -> None:
    assert codebuddy_harness._short_result("signed-url") == '"str"'


def test_settle_reader_after_interrupt_stops_a_reader_task() -> None:
    async def scenario() -> None:
        reader = asyncio.create_task(asyncio.sleep(30))
        await codebuddy_harness._settle_reader_after_interrupt(reader)
        assert reader.done()

    asyncio.run(scenario())


def test_settle_reader_after_interrupt_gives_up_on_a_stuck_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codebuddy_harness, "_READER_SETTLE_SECONDS", 0.01)

    async def scenario() -> None:
        release = asyncio.Event()

        async def stuck_reader() -> None:
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                await release.wait()
                raise

        reader = asyncio.create_task(stuck_reader())
        await asyncio.sleep(0)
        try:
            await codebuddy_harness._settle_reader_after_interrupt(reader)
            assert not reader.done()
            assert not release.is_set()
        finally:
            release.set()
            await asyncio.gather(reader, return_exceptions=True)
        assert reader.cancelled()

    async def bounded() -> None:
        await asyncio.wait_for(scenario(), timeout=1)

    asyncio.run(bounded())


def test_settle_reader_after_interrupt_accepts_a_completed_reader() -> None:
    async def scenario() -> None:
        reader = asyncio.get_running_loop().create_future()
        reader.set_result(None)
        await codebuddy_harness._settle_reader_after_interrupt(reader)
        assert reader.done()

    asyncio.run(scenario())


def test_settle_reader_after_interrupt_retries_after_caller_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codebuddy_harness, "_READER_SETTLE_SECONDS", 0.05)

    async def scenario() -> None:
        release = asyncio.Event()

        async def stuck_reader() -> None:
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                await release.wait()
                raise

        reader = asyncio.create_task(stuck_reader())
        await asyncio.sleep(0)
        original_wait = asyncio.wait
        waits = 0
        second_wait = asyncio.Event()

        async def tracking_wait(fs: Any, *, timeout: float | None = None) -> Any:
            nonlocal waits
            waits += 1
            if waits == 2:
                second_wait.set()
            return await original_wait(fs, timeout=timeout)

        monkeypatch.setattr(asyncio, "wait", tracking_wait)
        settle = asyncio.create_task(
            codebuddy_harness._settle_reader_after_interrupt(reader)
        )
        try:
            while waits < 1:
                await asyncio.sleep(0)
            settle.cancel()
            await asyncio.wait_for(second_wait.wait(), timeout=1)
            assert not reader.done()
            release.set()
            await asyncio.wait_for(settle, timeout=1)
            assert reader.done()
            assert reader.cancelled()
        finally:
            release.set()
            await asyncio.gather(reader, return_exceptions=True)
            await asyncio.gather(settle, return_exceptions=True)

    asyncio.run(scenario())


def test_process_alive_treats_vanished_identity_as_dead() -> None:
    class Vanished:
        def is_running(self) -> bool:
            raise psutil.NoSuchProcess(1)

    class Denied:
        def is_running(self) -> bool:
            return True

        def status(self) -> str:
            raise psutil.AccessDenied(1)

    assert codebuddy_harness._process_alive(None) is False
    assert codebuddy_harness._process_alive(Vanished()) is False
    assert codebuddy_harness._process_alive(Denied()) is True


def test_settle_reader_after_interrupt_closes_stdout_transport() -> None:
    class Transport:
        closed = False

        def close(self) -> None:
            self.closed = True

    async def scenario() -> None:
        reader = asyncio.create_task(asyncio.sleep(30))
        transport = Transport()
        stdout = cast("asyncio.StreamReader", SimpleNamespace(_transport=transport))
        await codebuddy_harness._settle_reader_after_interrupt(reader, stdout)
        assert transport.closed

    asyncio.run(scenario())


def test_settle_reader_after_interrupt_ignores_a_failed_reader() -> None:
    async def scenario() -> None:
        reader = asyncio.get_running_loop().create_future()
        reader.set_exception(RuntimeError("injected reader failure"))
        await codebuddy_harness._settle_reader_after_interrupt(reader)
        assert reader.done()

    asyncio.run(scenario())


def test_signal_verified_leader_reports_delivery_and_failure() -> None:
    sent: list[tuple[int, int]] = []

    class Leader:
        pid = 4321

        def send_signal(self, sig: int) -> None:
            sent.append((self.pid, sig))

    identity: Any = Leader()

    assert codebuddy_harness._signal_verified_leader(identity) is True
    assert sent == [(4321, signal.SIGTERM)]

    def vanish(sig: int) -> None:
        del sig
        raise psutil.NoSuchProcess(4321)

    identity.send_signal = vanish
    assert codebuddy_harness._signal_verified_leader(identity) is False


def _require_recorded_child_alive(pid_path: Path, identity_path: Path) -> None:
    """Prove the stdout pipe is still held when finalization starts."""
    pid = int(pid_path.read_text(encoding="utf-8").strip())
    recorded_pid, recorded_created = identity_path.read_text(encoding="utf-8").split()
    process = psutil.Process(pid)
    assert process.pid == int(recorded_pid)
    assert abs(process.create_time() - float(recorded_created)) <= 0.05
    assert process.status() != psutil.STATUS_ZOMBIE


def _assert_recorded_child_stopped(pid_path: Path, identity_path: Path) -> None:
    """Require evidence that the harness itself stopped the recorded child."""
    assert pid_path.exists() and identity_path.exists(), (
        "The fake CLI never recorded its child"
    )
    recorded_pid, recorded_created = identity_path.read_text(encoding="utf-8").split()
    pid = int(pid_path.read_text(encoding="utf-8").strip())
    assert pid == int(recorded_pid)
    with suppress(psutil.NoSuchProcess, psutil.ZombieProcess):
        process = psutil.Process(pid)
        assert abs(process.create_time() - float(recorded_created)) <= 0.05
        assert process.status() == psutil.STATUS_ZOMBIE


def test_recorded_child_identity_check_allows_stopping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_terminate = real_terminate_tree
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    try:
        signalled: list[int] = []
        pid_path = tmp_path / "child.pid"
        identity_path = tmp_path / "child.identity"
        pid_path.write_text(str(child.pid), encoding="utf-8")
        identity_path.write_text(
            f"{child.pid} {psutil.Process(child.pid).create_time()}",
            encoding="utf-8",
        )

        def recording_terminate(process: Any) -> None:
            signalled.append(process.pid)
            original_terminate(process)

        monkeypatch.setattr(
            "tests.e2e.test_codebuddy_harness.real_terminate_tree", recording_terminate
        )
        _stop_recorded_child(tmp_path, pid_path, identity_path)
        assert signalled == [child.pid]
    finally:
        with suppress(psutil.NoSuchProcess, psutil.ZombieProcess):
            original_terminate(psutil.Process(child.pid))


def test_recorded_child_partial_identity_retains_workspace(
    tmp_path: Path,
) -> None:
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    try:
        pid_path = tmp_path / "child.pid"
        identity_path = tmp_path / "child.identity"
        pid_path.write_text(str(child.pid), encoding="utf-8")
        identity_path.write_text("", encoding="utf-8")

        with pytest.raises(
            ProcessCleanupError, match="identity could not be read"
        ) as error:
            _stop_recorded_child(tmp_path, pid_path, identity_path)

        assert tmp_path.resolve() in error.value.retained_workspaces
    finally:
        real_terminate_tree(psutil.Process(child.pid))


@pytest.mark.parametrize("stage", ["process", "create_time", "status"])
def test_recorded_child_inspection_failure_retains_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    real_process = psutil.Process
    created = real_process(child.pid).create_time()
    try:
        pid_path = tmp_path / "child.pid"
        identity_path = tmp_path / "child.identity"
        pid_path.write_text(str(child.pid), encoding="utf-8")
        identity_path.write_text(f"{child.pid} {created}", encoding="utf-8")

        if stage == "process":

            def deny(pid: int) -> Any:
                raise psutil.AccessDenied(pid)

            monkeypatch.setattr(psutil, "Process", deny)
        elif stage == "create_time":

            class DeniedCreate:
                def __init__(self, pid: int) -> None:
                    self.pid = pid

                def create_time(self) -> float:
                    raise psutil.AccessDenied(self.pid)

            monkeypatch.setattr(psutil, "Process", lambda pid: DeniedCreate(pid))
        else:

            class DeniedStatus:
                pid = child.pid

                def create_time(self) -> float:
                    return float(created)

                def status(self) -> str:
                    raise psutil.AccessDenied(self.pid)

            monkeypatch.setattr(psutil, "Process", lambda pid: DeniedStatus())
            monkeypatch.setattr(
                "tests.e2e.test_codebuddy_harness.real_terminate_tree",
                lambda process: None,
            )

        with pytest.raises(ProcessCleanupError, match="inspection failed") as error:
            _stop_recorded_child(tmp_path, pid_path, identity_path)

        assert tmp_path.resolve() in error.value.retained_workspaces
    finally:
        child.kill()
        child.wait(timeout=5)


def test_recorded_child_vanishes_before_identity_read_is_successful(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    real_process = psutil.Process
    created = real_process(child.pid).create_time()
    try:
        pid_path = tmp_path / "child.pid"
        identity_path = tmp_path / "child.identity"
        pid_path.write_text(str(child.pid), encoding="utf-8")
        identity_path.write_text(f"{child.pid} {created}", encoding="utf-8")

        class Vanished:
            pid = child.pid

            def create_time(self) -> float:
                raise psutil.NoSuchProcess(self.pid)

        monkeypatch.setattr(psutil, "Process", lambda pid: Vanished())
        _stop_recorded_child(tmp_path, pid_path, identity_path)
    finally:
        child.kill()
        child.wait(timeout=5)


def test_recorded_child_disappearance_is_a_successful_outcome(
    tmp_path: Path,
) -> None:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    process = psutil.Process(child.pid)
    created = process.create_time()
    child.wait()
    pid_path = tmp_path / "child.pid"
    identity_path = tmp_path / "child.identity"
    pid_path.write_text(str(child.pid), encoding="utf-8")
    identity_path.write_text(f"{child.pid} {created}", encoding="utf-8")

    _stop_recorded_child(tmp_path, pid_path, identity_path)


@pytest.mark.parametrize("failures", [1, 2])
def test_stop_recorded_children_attempts_both_and_preserves_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failures: int,
) -> None:
    attempted: list[str] = []

    def fail_stop(root: Path, pid_path: Path, identity_path: Path) -> None:
        del root, identity_path
        attempted.append(pid_path.name)
        if len(attempted) <= failures:
            raise ProcessCleanupError(f"stop failed {len(attempted)}")

    monkeypatch.setattr(
        "tests.e2e.test_codebuddy_harness._stop_recorded_child_if_present",
        fail_stop,
    )
    pairs = (
        (tmp_path / "leader.pid", tmp_path / "leader.identity"),
        (tmp_path / "child.pid", tmp_path / "child.identity"),
    )
    if failures == 1:
        with pytest.raises(ProcessCleanupError, match="stop failed 1"):
            _stop_recorded_children(tmp_path, *pairs)
    else:
        with pytest.raises(ExceptionGroup) as caught:
            _stop_recorded_children(tmp_path, *pairs)
        assert [str(error) for error in caught.value.exceptions] == [
            "stop failed 1",
            "stop failed 2",
        ]
    assert attempted == ["leader.pid", "child.pid"]


def test_timeout_stops_a_live_child_then_removes_the_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with temporary_mcp_workspace() as workspace:
        root = workspace.root
        observed_marker = root / "observed"
        child_marker = root / "child.pid"
        identity_marker = root / "child.identity"
        fake = root / "fake-codebuddy"
        fake.write_text(
            "#!" + sys.executable + "\n"
            "import subprocess, sys, time\n"
            "import psutil\n"
            "from pathlib import Path\n"
            f"while not Path({str(observed_marker)!r}).exists(): time.sleep(0.01)\n"
            "child = subprocess.Popen([sys.executable, '-c', "
            "'import time; time.sleep(30)'], start_new_session=True)\n"
            f"child_pid_file = Path({str(child_marker)!r})\n"
            "child_pid_temp = child_pid_file.with_name(child_pid_file.name + '.tmp')\n"
            "child_pid_temp.write_text(str(child.pid))\n"
            "child_pid_temp.replace(child_pid_file)\n"
            f"identity_file = Path({str(identity_marker)!r})\n"
            "identity_temp = identity_file.with_name(identity_file.name + '.tmp')\n"
            "identity_temp.write_text("
            "f'{child.pid} {psutil.Process(child.pid).create_time()}')\n"
            "identity_temp.replace(identity_file)\n"
            "for line in sys.stdin:\n"
            "    pass\n",
            encoding="utf-8",
        )
        fake.chmod(0o755)
        monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

        def observe_after_start(identity: Any) -> Any:
            observed_marker.touch()
            return real_process_descendants(identity)

        monkeypatch.setattr(
            codebuddy_harness, "process_descendants", observe_after_start
        )

        try:
            try:
                asyncio.run(
                    codebuddy_harness.run_codebuddy(root, "prompt", timeout_seconds=2)
                )
            except AssertionError as error:
                assert "exceeded" in str(error)
            else:
                pytest.fail("The conversation did not reach its deadline")
            wait_deadline = time.monotonic() + 5
            while (
                not (child_marker.exists() and identity_marker.exists())
                and time.monotonic() < wait_deadline
            ):
                time.sleep(0.01)
            _assert_recorded_child_stopped(child_marker, identity_marker)
        finally:
            capture_deadline = time.monotonic() + 5
            while (
                not (child_marker.exists() and identity_marker.exists())
                and time.monotonic() < capture_deadline
            ):
                time.sleep(0.01)
            if child_marker.exists() and identity_marker.exists():
                _stop_recorded_child(root, child_marker, identity_marker)
    assert not root.exists()


def test_fallback_cleanup_failure_retains_the_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_terminate = real_terminate_tree
    child: subprocess.Popen[bytes] | None = None
    roots: list[Path] = []
    try:
        with (
            pytest.raises(
                ProcessCleanupError, match="fallback cleanup failure"
            ) as error,
            temporary_mcp_workspace() as workspace,
        ):
            root = workspace.root
            roots.append(root)
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                start_new_session=True,
            )
            child_marker = root / "child.pid"
            identity_marker = root / "child.identity"
            child_marker.write_text(str(child.pid), encoding="utf-8")
            identity_marker.write_text(
                f"{child.pid} {psutil.Process(child.pid).create_time()}",
                encoding="utf-8",
            )
            fake = root / "fake-codebuddy"
            fake.write_text(
                "#!" + sys.executable + "\n"
                "import sys, time\n"
                "for line in sys.stdin:\n"
                "    time.sleep(30)\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

            def failing_terminate(process: Any) -> None:
                del process
                raise ProcessCleanupError("injected fallback cleanup failure")

            monkeypatch.setattr(
                "tests.e2e.test_codebuddy_harness.real_terminate_tree",
                failing_terminate,
            )

            try:
                with pytest.raises(AssertionError, match="exceeded"):
                    asyncio.run(
                        codebuddy_harness.run_codebuddy(
                            root, "prompt", timeout_seconds=1
                        )
                    )
            finally:
                _stop_recorded_child(root, child_marker, identity_marker)

        root = roots[0]
        assert root.resolve() in error.value.retained_workspaces
        assert child is not None
        assert root.exists()
    finally:
        if child is not None:
            with suppress(psutil.NoSuchProcess, psutil.ZombieProcess):
                original_terminate(psutil.Process(child.pid))
        for retained in roots:
            if retained.exists():
                shutil.rmtree(retained, ignore_errors=True)


def test_reused_child_pid_is_not_signalled_and_retains_the_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_terminate = real_terminate_tree
    signalled: list[int] = []
    child: subprocess.Popen[bytes] | None = None
    roots: list[Path] = []
    try:
        with (
            pytest.raises(ProcessCleanupError, match="PID changed") as error,
            temporary_mcp_workspace() as workspace,
        ):
            root = workspace.root
            roots.append(root)
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                start_new_session=True,
            )
            child_marker = root / "child.pid"
            identity_marker = root / "child.identity"
            child_marker.write_text(str(child.pid), encoding="utf-8")
            identity_marker.write_text(
                f"{child.pid} {psutil.Process(child.pid).create_time() - 60}",
                encoding="utf-8",
            )
            fake = root / "fake-codebuddy"
            fake.write_text(
                "#!" + sys.executable + "\n"
                "import sys, time\n"
                "for line in sys.stdin:\n"
                "    time.sleep(30)\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

            def recording_terminate(process: Any) -> None:
                signalled.append(process.pid)

            monkeypatch.setattr(
                "tests.e2e.test_codebuddy_harness.real_terminate_tree",
                recording_terminate,
            )

            try:
                with pytest.raises(AssertionError, match="exceeded"):
                    asyncio.run(
                        codebuddy_harness.run_codebuddy(
                            root, "prompt", timeout_seconds=1
                        )
                    )
            finally:
                _stop_recorded_child(root, child_marker, identity_marker)

        root = roots[0]
        assert root.resolve() in error.value.retained_workspaces
        assert signalled == []
        assert child is not None
        assert root.exists()
    finally:
        if child is not None:
            with suppress(psutil.NoSuchProcess, psutil.ZombieProcess):
                original_terminate(psutil.Process(child.pid))
        for retained in roots:
            if retained.exists():
                shutil.rmtree(retained, ignore_errors=True)


def test_user_callback_runtime_error_is_not_reported_as_inspection_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def fail_reply(turn: Any) -> str:
        del turn
        raise RuntimeError("callback exploded")

    with pytest.raises(RuntimeError, match="callback exploded") as error:
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", user_reply=fail_reply)
        )

    assert "inspection was denied" not in str(error.value)


def test_reader_failure_is_noted_when_conversation_already_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    print('x' * (1024 * 1024 + 1), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def fail_reply(turn: Any) -> str:
        del turn
        await asyncio.sleep(0.2)
        raise AssertionError("conversation failed")

    with pytest.raises(AssertionError, match="conversation failed") as error:
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", user_reply=fail_reply)
        )

    notes = "\n".join(getattr(error.value, "__notes__", ()))
    assert "reader failed during shutdown" in notes


def test_run_codebuddy_reaps_a_child_started_after_the_initial_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed_marker = tmp_path / "observed"
    child_marker = tmp_path / "child.pid"
    child_identity = tmp_path / "child.identity"
    child_observed = tmp_path / "child-observed"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, subprocess, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"while not Path({str(observed_marker)!r}).exists(): time.sleep(0.01)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; "
        "time.sleep(30)'])\n"
        f"Path({str(child_marker)!r}).write_text(str(child.pid))\n"
        f"Path({str(child_identity)!r}).write_text("
        "f'{child.pid} {psutil.Process(child.pid).create_time()}')\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'tools': []}), "
        "flush=True)\n"
        f"while not Path({str(child_observed)!r}).exists(): time.sleep(0.01)\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    observed_descendants: set[int] = set()
    discovered_descendants: set[int] = set()
    initial_snapshot: set[int] = set()
    initial_scans = 0
    real_group_processes = codebuddy_harness._group_processes

    def record_initial(pids: set[int]) -> None:
        nonlocal initial_scans
        if initial_scans < 2:
            initial_snapshot.update(pids)
        initial_scans += 1
        if initial_scans == 2:
            observed_marker.touch()

    def observe_after_snapshot(identity: Any) -> Any:
        descendants = real_process_descendants(identity)
        record_initial({process.pid for process in descendants})
        return descendants

    def observe_group(group: int, created_after: float) -> Any:
        members = real_group_processes(group, created_after)
        record_initial({process.pid for process in members})
        if child_marker.exists() and int(child_marker.read_text()) in {
            process.pid for process in members
        }:
            child_observed.touch()
        return members

    def record_descendants(leader: Any, descendants: Any = None, **kwargs: Any) -> Any:
        if descendants:
            observed_descendants.update(process.pid for process in descendants)
        discovered_descendants.update(process.pid for process in kwargs["discover"]())
        return real_terminate_tree(leader, descendants, **kwargs)

    monkeypatch.setattr(
        codebuddy_harness, "process_descendants", observe_after_snapshot
    )
    monkeypatch.setattr(codebuddy_harness, "_group_processes", observe_group)
    monkeypatch.setattr(codebuddy_harness, "terminate_tree", record_descendants)
    try:
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", timeout_seconds=10)
        )

        child_pid = int(child_marker.read_text(encoding="utf-8"))
        assert initial_scans >= 2
        assert child_pid not in initial_snapshot
        assert child_observed.exists()
        assert child_pid in observed_descendants
        assert child_pid in discovered_descendants
        with suppress(psutil.NoSuchProcess, psutil.ZombieProcess):
            assert psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE
    finally:
        if child_marker.exists() and child_identity.exists():
            _stop_recorded_child(tmp_path, child_marker, child_identity)


def test_process_group_lookup_failure_is_not_fatal() -> None:
    process_group = codebuddy_harness._process_group

    assert process_group(-1) is None


def test_group_member_scan_skips_uninspectable_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OpaqueProcess:
        pid = 999_999

        def create_time(self) -> float:
            return 1.0

    def deny(*_: Any) -> int:
        raise PermissionError

    monkeypatch.setattr(psutil, "process_iter", lambda: [OpaqueProcess()])
    monkeypatch.setattr(os, "getpgid", deny)
    group_processes = codebuddy_harness._group_processes

    assert group_processes(123, 0.0) == set()


def test_group_member_scan_ignores_other_process_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OtherGroupProcess:
        pid = 999_999

        def create_time(self) -> float:
            return 1.0

    monkeypatch.setattr(psutil, "process_iter", lambda: [OtherGroupProcess()])
    monkeypatch.setattr(os, "getpgid", lambda _: 999)
    group_processes = codebuddy_harness._group_processes

    assert group_processes(123, 0.0) == set()


def test_run_codebuddy_without_a_process_group_still_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_process_group", lambda _: None)

    assert asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt")) == []


def test_process_inspection_denial_retains_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def deny(*_: Any) -> None:
        raise RuntimeError("injected inspection denial")

    monkeypatch.setattr(codebuddy_harness, "process_descendants", deny)

    with pytest.raises(ProcessCleanupError, match="inspection was denied") as error:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert tmp_path.resolve() in error.value.retained_workspaces


def test_process_inspection_denial_still_terminates_a_running_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "cli.pid"
    identity_file = tmp_path / "cli.identity"
    ready_file = tmp_path / "cli.ready"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_file)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "for line in sys.stdin:\n"
        f"    open({str(ready_file)!r}, 'w').write('ready')\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def deny_after_start(identity: Any) -> Any:
        if not ready_file.exists():
            return real_process_descendants(identity)
        raise RuntimeError("injected inspection denial")

    monkeypatch.setattr(codebuddy_harness, "process_descendants", deny_after_start)

    try:
        with pytest.raises(ProcessCleanupError) as error:
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

        assert tmp_path.resolve() in error.value.retained_workspaces
        assert isinstance(error.value.__cause__, RuntimeError)
        deadline = time.monotonic() + 3
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pid_file.exists(), "Fake CLI never recorded its PID"
        pid = int(pid_file.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 5
        while True:
            try:
                state = psutil.Process(pid).status()
            except psutil.NoSuchProcess, psutil.ZombieProcess:
                break
            if state == psutil.STATUS_ZOMBIE:
                break
            assert time.monotonic() < deadline, f"CLI {pid} was not terminated"
            time.sleep(0.05)
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_file, identity_file)


def test_inspection_denial_keeps_cleanup_failure_as_a_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def deny(*_: Any) -> Any:
        raise RuntimeError("injected inspection denial")

    def fail_cleanup(*_: Any, **__: Any) -> None:
        raise ProcessCleanupError("injected cleanup uncertainty")

    monkeypatch.setattr(codebuddy_harness, "process_descendants", deny)
    monkeypatch.setattr(codebuddy_harness, "terminate_tree", fail_cleanup)

    try:
        with pytest.raises(ProcessCleanupError, match="inspection was denied") as error:
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

        assert tmp_path.resolve() in error.value.retained_workspaces
        assert any(
            "Termination after inspection denial failed" in note
            for note in error.value.__notes__
        )
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_execution_plan_workflow_uses_codebuddy_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e import test_llm_execution_plans as plans

    observed: dict[str, Any] = {}
    approval = object()

    async def fake_run(root: Any, prompt: str, **kwargs: Any) -> list[ToolCall]:
        observed.update(root=root, prompt=prompt, **kwargs)
        return [
            ToolCall(
                "submit_execution_decision",
                {"decision": "decline"},
                {"code": "confirmation_declined"},
            )
        ]

    monkeypatch.setattr(plans, "run_codebuddy", fake_run)
    options = {
        "llm_provider": "codebuddy",
        "llm_model": "default-model",
        "llm_timeout": 1800,
    }
    config = SimpleNamespace(getoption=options.__getitem__)
    workspace = SimpleNamespace(root="/workspace")

    calls, revision_id = asyncio.run(
        plans._model_workflow(workspace, config, "optimization", approval)  # type: ignore[arg-type]
    )

    assert revision_id is None
    assert observed["root"] == "/workspace"
    assert observed["user_reply"] is approval
    assert observed["model"] == "default-model"
    assert observed["timeout_seconds"] == 1800
    assert "reasoning_effort" not in observed
    assert [call.name for call in calls] == ["submit_execution_decision"]


def test_execution_plan_codebuddy_walk_forward_seeds_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e import test_llm_execution_plans as plans

    observed: dict[str, Any] = {}

    async def fake_run(root: Any, prompt: str, **kwargs: Any) -> list[ToolCall]:
        observed.update(root=root, prompt=prompt, **kwargs)
        return []

    async def fake_seed(client: Any) -> str:
        assert client is not None
        return "revision-1"

    @asynccontextmanager
    async def connect() -> Any:
        yield object()

    monkeypatch.setattr(plans, "run_codebuddy", fake_run)
    monkeypatch.setattr(plans, "_seed_walk_forward", fake_seed)
    options = {
        "llm_provider": "codebuddy",
        "llm_model": "default-model",
        "llm_timeout": 1800,
    }
    config = SimpleNamespace(getoption=options.__getitem__)
    workspace = SimpleNamespace(root="/workspace", connect=connect)

    calls, revision_id = asyncio.run(
        plans._model_workflow(workspace, config, "walk_forward", object())  # type: ignore[arg-type]
    )

    assert calls == []
    assert revision_id == "revision-1"
    assert "revision-1" in observed["prompt"]


def test_execution_plan_workflow_keeps_codex_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e import test_llm_execution_plans as plans

    observed: dict[str, Any] = {}

    async def fake_run(root: Any, prompt: str, **kwargs: Any) -> list[dict[str, Any]]:
        observed.update(root=root, prompt=prompt, **kwargs)
        return []

    def fake_calls(events: list[dict[str, Any]]) -> list[ToolCall]:
        assert events == []
        return [ToolCall("get_strategy", {}, {"success": True})]

    monkeypatch.setattr(plans, "run_codex", fake_run)
    monkeypatch.setattr(plans, "codex_calls", fake_calls)
    options = {
        "llm_provider": "codex",
        "llm_model": "gpt-6.1-sol",
        "llm_reasoning_effort": "high",
        "llm_timeout": 1800,
    }
    config = SimpleNamespace(getoption=options.__getitem__)
    workspace = SimpleNamespace(root="/workspace")

    calls, revision_id = asyncio.run(
        plans._model_workflow(workspace, config, "optimization", object())  # type: ignore[arg-type]
    )

    assert revision_id is None
    assert observed["reasoning_effort"] == "high"
    assert [call.name for call in calls] == ["get_strategy"]


def test_plan_prompt_requires_clickable_markdown_link() -> None:
    from tests.e2e.test_llm_execution_plans import _prompt

    prompt = _prompt("optimization", None)

    assert "[確認單](<完整路徑>)" in prompt
    assert "percent-encoding" in prompt
    assert "不要只貼純文字路徑" in prompt
    assert "保留完整路徑" in prompt
    assert "不加 file://" in prompt


def test_cleanup_workflow_uses_codebuddy_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e import test_llm_cleanup as cleanup

    observed: dict[str, Any] = {}

    async def fake_run(root: Any, prompt: str, **kwargs: Any) -> list[ToolCall]:
        observed.update(root=root, prompt=prompt, **kwargs)
        return [
            ToolCall(
                "cleanup_strategy_drafts",
                {"apply": True},
                {"success": True, "applied": True},
            )
        ]

    monkeypatch.setattr(cleanup, "run_codebuddy", fake_run)
    options = {
        "llm_provider": "codebuddy",
        "llm_model": "default-model",
        "llm_timeout": 1800,
        "llm_reasoning_effort": None,
    }
    config = SimpleNamespace(getoption=options.__getitem__)
    workspace = SimpleNamespace(root="/workspace")

    calls = asyncio.run(
        cleanup._model_cleanup(workspace, config, "清理草稿")  # type: ignore[arg-type]
    )

    assert observed["root"] == "/workspace"
    assert observed["prompt"] == "清理草稿"
    assert observed["model"] == "default-model"
    assert observed["timeout_seconds"] == 1800
    assert "reasoning_effort" not in observed
    assert [call.name for call in calls] == ["cleanup_strategy_drafts"]


def test_http_delivery_uses_codebuddy_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.e2e import test_llm_http_delivery as delivery

    observed: dict[str, Any] = {}
    user = object()

    async def fake_run(root: Any, prompt: str, **kwargs: Any) -> list[ToolCall]:
        observed.update(root=root, prompt=prompt, **kwargs)
        return [
            ToolCall(
                "get_artifact_download",
                {"artifact_id": "a"},
                {"success": True},
            )
        ]

    monkeypatch.setattr(delivery, "run_codebuddy", fake_run)
    options = {
        "llm_provider": "codebuddy",
        "llm_model": "default-model",
        "llm_timeout": 1800,
        "llm_reasoning_effort": None,
        "llm_base_url": "http://localhost:11434/v1",
        "llm_temperature": 0.2,
    }
    config = SimpleNamespace(getoption=options.__getitem__)
    model_options = {
        "reasoning_effort": None,
        "user_reply": user,
        "tool_names": ["get_artifact_download"],
    }

    calls = asyncio.run(
        delivery._model_http_reading(
            tmp_path,
            object(),
            config,  # type: ignore[arg-type]
            "請取得連結",
            model_options,
            "http://127.0.0.1:8123/mcp",
        )
    )

    assert observed["root"] == tmp_path
    assert observed["prompt"] == "請取得連結"
    assert observed["model"] == "default-model"
    assert observed["timeout_seconds"] == 1800
    assert observed["mcp_url"] == "http://127.0.0.1:8123/mcp"
    assert observed["user_reply"] is user
    assert observed["tool_names"] == ["get_artifact_download"]
    assert "reasoning_effort" not in observed
    assert "temperature" not in observed
    assert [call.name for call in calls] == ["get_artifact_download"]


def test_workflow_uses_codebuddy_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e import test_llm_workflows as workflows

    observed: dict[str, Any] = {}
    user = object()
    scenario = SimpleNamespace(prompt="寫出策略", runtime_exit=False)

    async def fake_run(root: Any, prompt: str, **kwargs: Any) -> list[ToolCall]:
        observed.update(root=root, prompt=prompt, **kwargs)
        return [ToolCall("get_run_metrics", {"run_id": "r-1"}, {"success": True})]

    monkeypatch.setattr(workflows, "run_codebuddy", fake_run)
    options = {
        "llm_provider": "codebuddy",
        "llm_model": "default-model",
        "llm_timeout": 1800,
        "llm_reasoning_effort": None,
        "llm_base_url": "http://localhost:11434/v1",
        "llm_temperature": 0.2,
    }
    config = SimpleNamespace(getoption=options.__getitem__)

    calls = asyncio.run(
        workflows._model_workflow(
            SimpleNamespace(root="/workspace"),  # type: ignore[arg-type]
            config,  # type: ignore[arg-type]
            scenario,  # type: ignore[arg-type]
            user,
        )
    )

    assert observed["root"] == "/workspace"
    assert observed["prompt"] == "寫出策略"
    assert observed["user_reply"] is user
    assert observed["model"] == "default-model"
    assert observed["timeout_seconds"] == 1800
    assert "reasoning_effort" not in observed
    assert [call.name for call in calls] == ["get_run_metrics"]


def test_novice_intake_uses_codebuddy_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e import test_llm_novice_intake as intake

    observed: dict[str, Any] = {}
    user = SimpleNamespace(turns=[], read_only_tools=set())

    async def fake_run(root: Any, prompt: str, **kwargs: Any) -> list[ToolCall]:
        observed.update(root=root, prompt=prompt, **kwargs)
        return [ToolCall("list_strategies", {}, {"success": True})]

    class FakeSession:
        async def list_tools(self) -> Any:
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="list_strategies",
                        annotations=SimpleNamespace(read_only_hint=True),
                    ),
                    SimpleNamespace(
                        name="save_strategy",
                        annotations=SimpleNamespace(read_only_hint=False),
                    ),
                ]
            )

    @asynccontextmanager
    async def connect() -> Any:
        session = SimpleNamespace(list_tools=FakeSession().list_tools)
        yield SimpleNamespace(session=session)

    monkeypatch.setattr(intake, "run_codebuddy", fake_run)
    options = {
        "llm_provider": "codebuddy",
        "llm_model": "default-model",
        "llm_timeout": 1800,
        "llm_reasoning_effort": None,
        "llm_base_url": "http://localhost:11434/v1",
        "llm_temperature": 0.2,
    }
    config = SimpleNamespace(getoption=options.__getitem__)

    def on_tool_call(call: ToolCall) -> None:
        pass

    calls = intake._run(
        config,  # type: ignore[arg-type]
        SimpleNamespace(root="/workspace", connect=connect),  # type: ignore[arg-type]
        "我想回測 BTC/USDT",
        user,  # type: ignore[arg-type]
        on_tool_call=on_tool_call,
    )

    assert observed["root"] == "/workspace"
    assert observed["prompt"] == "我想回測 BTC/USDT"
    assert observed["user_reply"] is user
    assert observed["on_tool_call"] is on_tool_call
    assert observed["model"] == "default-model"
    assert observed["timeout_seconds"] == 1800
    assert observed["tool_names"] == ["list_strategies", "save_strategy"]
    assert "reasoning_effort" not in observed
    assert "temperature" not in observed
    assert user.read_only_tools == {"list_strategies"}
    assert [call.name for call in calls] == ["list_strategies"]


def test_novice_missing_strategy_prompt_stays_natural() -> None:
    from tests.e2e.novice_intake import MISSING_REQUESTS

    prompt = MISSING_REQUESTS["strategy_idea"]

    assert "BTC/USDT" in prompt
    assert "策略想法" not in prompt
    assert "先問" not in prompt


def test_cleanup_failure_retains_the_codebuddy_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def fail_cleanup(*args: Any, **kwargs: Any) -> None:
        raise ProcessCleanupError("injected cleanup uncertainty")

    monkeypatch.setattr(codebuddy_harness, "terminate_tree", fail_cleanup)

    with pytest.raises(ProcessCleanupError) as error:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert tmp_path.resolve() in error.value.retained_workspaces


def test_cleanup_failure_survives_pending_final_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def fail_cleanup(*args: Any, **kwargs: Any) -> None:
        raise ProcessCleanupError("injected cleanup uncertainty")

    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)
    wait_calls = 0

    async def timeout_wait(process: asyncio.subprocess.Process, timeout: float) -> int:
        nonlocal wait_calls
        wait_calls += 1
        raise TimeoutError

    monkeypatch.setattr(codebuddy_harness, "terminate_tree", fail_cleanup)
    monkeypatch.setattr(codebuddy_harness, "_wait_for_leader_exit", timeout_wait)

    with pytest.raises(ProcessCleanupError) as error:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert wait_calls == 2
    assert tmp_path.resolve() in error.value.retained_workspaces


def test_cleanup_failure_survives_reader_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    def fail_cleanup(*args: Any, **kwargs: Any) -> None:
        raise ProcessCleanupError("injected cleanup uncertainty")

    original_create_task = asyncio.create_task

    class FailingReader:
        def __init__(self, task: asyncio.Task[Any]) -> None:
            self.task = task

        def done(self) -> bool:
            return True

        def result(self) -> Any:
            raise RuntimeError("injected reader failure")

        def cancel(self) -> bool:
            return self.task.cancel()

    def create_task(coroutine: Any, **kwargs: Any) -> Any:
        task = original_create_task(coroutine, **kwargs)
        if getattr(coroutine, "__qualname__", "").endswith("read_events"):
            return FailingReader(task)
        return task

    monkeypatch.setattr(codebuddy_harness, "terminate_tree", fail_cleanup)
    monkeypatch.setattr(asyncio, "create_task", create_task)

    with pytest.raises(ProcessCleanupError) as error:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert tmp_path.resolve() in error.value.retained_workspaces


def test_final_wait_failure_propagates_without_cleanup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)
    wait_calls = 0

    async def timeout_wait(process: asyncio.subprocess.Process, timeout: float) -> int:
        nonlocal wait_calls
        wait_calls += 1
        raise TimeoutError

    monkeypatch.setattr(codebuddy_harness, "_wait_for_leader_exit", timeout_wait)

    with pytest.raises(TimeoutError):
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert wait_calls == 2


def test_stdio_workspace_removes_files_after_success() -> None:
    with temporary_mcp_workspace() as workspace:
        root = workspace.root
        assert root.exists()

    assert not root.exists()


def test_stdio_workspace_removes_files_on_unrelated_failure() -> None:
    root = None
    with (
        pytest.raises(RuntimeError, match="unrelated"),
        temporary_mcp_workspace() as workspace,
    ):
        root = workspace.root
        raise RuntimeError("unrelated test failure")
    assert root is not None and not root.exists()


def test_stdio_workspace_removes_files_on_unrelated_exception_group() -> None:
    root = None
    failure = ExceptionGroup(
        "unrelated group", [RuntimeError("unrelated test failure")]
    )
    with (
        pytest.raises(BaseExceptionGroup) as caught,
        temporary_mcp_workspace() as workspace,
    ):
        root = workspace.root
        raise failure
    assert caught.value is failure
    assert root is not None and not root.exists()


def test_stdio_workspace_retains_files_when_worker_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_workers(self: MCPWorkspace) -> None:
        raise RuntimeError("injected worker cleanup failure")

    monkeypatch.setattr(MCPWorkspace, "stop_workers", fail_workers)
    root = None
    try:
        with (
            pytest.raises(RuntimeError, match="Worker cleanup failed"),
            temporary_mcp_workspace() as workspace,
        ):
            root = workspace.root
        assert root is not None and root.exists()
    finally:
        if root is not None and root.exists():
            import shutil

            shutil.rmtree(root)


def test_stdio_workspace_retains_files_on_known_cleanup_failure() -> None:
    root = None
    failure: ProcessCleanupError | None = None
    try:
        try:
            with temporary_mcp_workspace() as workspace:
                root = workspace.root
                failure = ProcessCleanupError(
                    "injected cleanup uncertainty", retained_workspaces=[root]
                )
                raise failure
        except ProcessCleanupError as error:
            assert error is failure
            assert root is not None and root.exists()
        else:
            pytest.fail("ProcessCleanupError was not propagated")
    finally:
        if root is not None and root.exists():
            import shutil

            shutil.rmtree(root)


def test_stdio_workspace_stops_workers_on_known_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopped: list[Path] = []
    recovered: list[Path] = []
    monkeypatch.setattr(
        MCPWorkspace, "stop_workers", lambda self: stopped.append(self.root)
    )
    monkeypatch.setattr(
        "tests.runtime_cleanup.recover_test_strategy_units", recovered.append
    )
    root = None
    try:
        with (
            pytest.raises(ProcessCleanupError),
            temporary_mcp_workspace() as workspace,
        ):
            root = workspace.root
            raise ProcessCleanupError(
                "injected cleanup uncertainty", retained_workspaces=[root]
            )
        assert root is not None
        assert stopped == [root]
        assert recovered == [root]
    finally:
        if root is not None and root.exists():
            import shutil

            shutil.rmtree(root)


def test_stdio_workspace_notes_worker_failure_on_retained_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_workers(self: MCPWorkspace) -> None:
        raise RuntimeError("injected worker cleanup failure")

    monkeypatch.setattr(MCPWorkspace, "stop_workers", fail_workers)
    root = None
    try:
        with (
            pytest.raises(ProcessCleanupError) as error,
            temporary_mcp_workspace() as workspace,
        ):
            root = workspace.root
            raise ProcessCleanupError(
                "injected cleanup uncertainty", retained_workspaces=[root]
            )
        assert any(
            "injected worker cleanup failure" in note
            for note in getattr(error.value, "__notes__", ())
        )
    finally:
        if root is not None and root.exists():
            import shutil

            shutil.rmtree(root)


def test_stdio_workspace_retries_failed_cleanup_without_false_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Path] = []

    def stop_once(self: MCPWorkspace) -> None:
        calls.append(self.root)
        if len(calls) == 1:
            raise RuntimeError("injected first cleanup failure")

    monkeypatch.setattr(MCPWorkspace, "stop_workers", stop_once)
    monkeypatch.setattr(
        "tests.runtime_cleanup.recover_test_strategy_units", lambda root: None
    )
    root: Path | None = None
    with (
        pytest.raises(RuntimeError, match="body failure") as error,
        temporary_mcp_workspace() as workspace,
    ):
        root = workspace.root
        raise RuntimeError("body failure")

    assert root is not None and not root.exists()
    assert len(calls) == 2
    notes = getattr(error.value, "__notes__", ())
    assert any(
        "Worker cleanup attempt failed: injected first cleanup failure" in note
        for note in notes
    )
    assert all("retained" not in note for note in notes)


def test_stdio_workspace_retry_note_drops_strategy_retention_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def recover(root: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError(
                f"Generated strategy cleanup unverified; retained {root}: active lease"
            )

    monkeypatch.setattr(MCPWorkspace, "stop_workers", lambda self: None)
    monkeypatch.setattr("tests.runtime_cleanup.recover_test_strategy_units", recover)
    root: Path | None = None
    with (
        pytest.raises(RuntimeError, match="body failure") as error,
        temporary_mcp_workspace() as workspace,
    ):
        root = workspace.root
        raise RuntimeError("body failure")

    assert root is not None and not root.exists()
    assert calls == 2
    notes = getattr(error.value, "__notes__", ())
    assert any(
        "Worker cleanup attempt failed: Generated strategy cleanup unverified" in note
        for note in notes
    )
    assert all("retained" not in note for note in notes)


def test_stdio_workspace_skips_duplicate_cleanup_after_successful_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def count_stop(self: MCPWorkspace) -> None:
        nonlocal calls
        del self
        calls += 1

    monkeypatch.setattr(MCPWorkspace, "stop_workers", count_stop)
    monkeypatch.setattr(
        "tests.runtime_cleanup.recover_test_strategy_units", lambda root: None
    )
    root: Path | None = None
    with (
        pytest.raises(RuntimeError, match="body failure"),
        temporary_mcp_workspace() as workspace,
    ):
        root = workspace.root
        raise RuntimeError("body failure")

    assert calls == 1
    assert root is not None and not root.exists()


def test_stdio_workspace_reports_retention_when_final_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fail_stop(self: MCPWorkspace) -> None:
        nonlocal calls
        del self
        calls += 1
        raise RuntimeError(f"injected cleanup failure {calls}")

    monkeypatch.setattr(MCPWorkspace, "stop_workers", fail_stop)
    monkeypatch.setattr(
        "tests.runtime_cleanup.recover_test_strategy_units", lambda root: None
    )
    root: Path | None = None
    try:
        with (
            pytest.raises(
                RuntimeError,
                match="Worker cleanup failed; temporary directory retained",
            ),
            temporary_mcp_workspace() as workspace,
        ):
            root = workspace.root
            raise RuntimeError("body failure")
        assert calls == 2
        assert root is not None and root.exists()
    finally:
        if root is not None and root.exists():
            shutil.rmtree(root)


def _nested_exceptions(error: BaseException) -> list[BaseException]:
    if not isinstance(error, BaseExceptionGroup):
        return [error]
    nested: list[BaseException] = []
    for child in error.exceptions:
        nested.extend(_nested_exceptions(child))
    return nested


def test_stdio_workspace_retains_cleanup_error_raised_inside_connect() -> None:
    root: Path | None = None
    failure: ProcessCleanupError | None = None

    async def check() -> None:
        nonlocal root, failure
        with temporary_mcp_workspace() as workspace:
            root = workspace.root
            failure = ProcessCleanupError(
                "injected cleanup uncertainty", retained_workspaces=[root]
            )
            async with workspace.connect():
                raise failure

    try:
        with pytest.raises(BaseExceptionGroup) as caught:
            asyncio.run(check())
        assert any(nested is failure for nested in _nested_exceptions(caught.value))
        assert root is not None and root.exists()
    finally:
        if root is not None and root.exists():
            import shutil

            shutil.rmtree(root)


def _cause_chain(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and id(current) not in {id(item) for item in chain}:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def test_successful_turn_waits_for_a_graceful_cli_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    signal_path = tmp_path / "cli.signalled"
    exited_path = tmp_path / "cli.exited"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, signal, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        "def on_signal(signum, frame):\n"
        f"    Path({str(signal_path)!r}).write_text(str(signum))\n"
        "    sys.exit(3)\n"
        "signal.signal(signal.SIGTERM, on_signal)\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n"
        "time.sleep(0.4)\n"
        f"Path({str(exited_path)!r}).write_text('done')\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    try:
        assert asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt")) == []
        assert exited_path.exists()
        assert not signal_path.exists()
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_forced_cli_exit_is_not_reported_as_cli_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "stubborn.pid"
    identity_path = tmp_path / "stubborn.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)

    try:
        assert asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt")) == []
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_a_genuine_nonzero_exit_is_reported_after_the_grace_wait_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, subprocess, sys\n"
        "import psutil\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(0.3)'])\n"
        f"Path({str(pid_path)!r}).write_text(str(child.pid))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{child.pid} {psutil.Process(child.pid).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.05)
    monkeypatch.setattr(codebuddy_harness, "_FINAL_WAIT_SECONDS", 1.0)

    original_wait = asyncio.subprocess.Process.wait
    wait_calls = 0

    async def delayed_first_wait(process: asyncio.subprocess.Process) -> int:
        nonlocal wait_calls
        wait_calls += 1
        if wait_calls == 1:
            await asyncio.sleep(0.2)
        return await original_wait(process)

    monkeypatch.setattr(asyncio.subprocess.Process, "wait", delayed_first_wait)

    try:
        with pytest.raises(AssertionError, match="exited with status 3"):
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_deadline_is_checked_after_a_tool_callback_without_a_user_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    emit = lambda event: print(json.dumps(event), flush=True)\n"
        "    emit({'type': 'assistant', 'message': {'content': [\n"
        "        {'type': 'tool_use', 'id': 'mcp-1', 'name': 'DeferExecuteTool',\n"
        "         'input': {'toolName': 'mcp__tradingdev__list_strategies', "
        "'params': {}}}]}})\n"
        "    emit({'type': 'assistant', 'message': {'content': [\n"
        "        {'type': 'tool_result', 'tool_use_id': 'mcp-1', 'content': [\n"
        "            {'type': 'text', 'text': '{\"success\": true}'}]}]}})\n"
        "    emit({'type': 'result', 'subtype': 'success', 'result': 'ok'})\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    observed: list[str] = []

    def slow_callback(call: ToolCall) -> None:
        observed.append(call.name)
        time.sleep(1.4)

    with pytest.raises(AssertionError, match="exceeded 1s"):
        asyncio.run(
            codebuddy_harness.run_codebuddy(
                tmp_path,
                "prompt",
                timeout_seconds=1,
                on_tool_call=slow_callback,
                tool_names=["list_strategies"],
            )
        )

    assert observed == ["list_strategies"]


def test_unexpected_conversation_error_stays_primary_when_reader_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "child.pid"
    identity_path = tmp_path / "child.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, subprocess, sys\n"
        "import psutil\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)'])\n"
        f"Path({str(pid_path)!r}).write_text(str(child.pid))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{child.pid} {psutil.Process(child.pid).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(
        codebuddy_harness, "process_descendants", lambda identity: set()
    )
    monkeypatch.setattr(
        codebuddy_harness, "_group_processes", lambda group, after: set()
    )
    monkeypatch.setattr(
        codebuddy_harness,
        "terminate_tree",
        lambda identity, descendants, **kwargs: None,
    )

    async def fail_reply(turn: Any) -> str:
        del turn
        raise RuntimeError("callback exploded")

    try:
        with pytest.raises(RuntimeError, match="callback exploded") as error:
            asyncio.run(
                codebuddy_harness.run_codebuddy(
                    tmp_path, "prompt", user_reply=fail_reply
                )
            )
        notes = "\n".join(getattr(error.value, "__notes__", ()))
        assert "stdout reader did not finish" in notes
        assert any(
            isinstance(item, ProcessCleanupError) for item in _cause_chain(error.value)
        )
    finally:
        if pid_path.exists() and identity_path.exists():
            _stop_recorded_child(tmp_path, pid_path, identity_path)


def test_reader_timeout_retains_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    removable: list[Path] = []
    try:
        with (
            pytest.raises(
                AssertionError, match="stdout reader did not finish"
            ) as caught,
            temporary_mcp_workspace() as workspace,
        ):
            root = workspace.root
            pid_path = root / "child.pid"
            identity_path = root / "child.identity"
            fake = root / "fake-codebuddy"
            fake.write_text(
                "#!" + sys.executable + "\n"
                "import json, subprocess, sys\n"
                "import psutil\n"
                "from pathlib import Path\n"
                "child = subprocess.Popen([sys.executable, '-c', "
                "'import time; time.sleep(30)'])\n"
                f"Path({str(pid_path)!r}).write_text(str(child.pid))\n"
                f"Path({str(identity_path)!r}).write_text("
                "f'{child.pid} {psutil.Process(child.pid).create_time()}')\n"
                "for line in sys.stdin:\n"
                "    print(json.dumps({'type': 'result', 'subtype': "
                "'success', 'result': 'ok'}), flush=True)\n"
                "    break\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
            monkeypatch.setattr(
                codebuddy_harness,
                "process_descendants",
                lambda identity: set(),
            )
            monkeypatch.setattr(
                codebuddy_harness,
                "_group_processes",
                lambda group, after: set(),
            )

            def keep_writer_alive(
                identity: Any, descendants: Any, **kwargs: Any
            ) -> None:
                del kwargs
                _require_recorded_child_alive(pid_path, identity_path)

            monkeypatch.setattr(codebuddy_harness, "terminate_tree", keep_writer_alive)
            try:
                asyncio.run(codebuddy_harness.run_codebuddy(root, "prompt"))
            finally:
                # Stop the pipe holder while its identity files still exist,
                # before the workspace context can delete the root.
                if pid_path.exists() and identity_path.exists():
                    _stop_recorded_child(root, pid_path, identity_path)
                removable.append(root)
        assert any(
            isinstance(item, ProcessCleanupError)
            and root.resolve() in item.retained_workspaces
            for item in _cause_chain(caught.value)
        )
        assert root.exists()
    finally:
        for retained in removable:
            shutil.rmtree(retained, ignore_errors=True)


def _held_stdout_fake_cli(
    pid_path: Path,
    identity_path: Path,
    leader_pid_path: Path | None = None,
    leader_identity_path: Path | None = None,
) -> str:
    leader_markers = (
        ""
        if leader_pid_path is None or leader_identity_path is None
        else (
            f"Path({str(leader_pid_path)!r}).write_text(str(os.getpid()))\n"
            f"Path({str(leader_identity_path)!r}).write_text("
            "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        )
    )
    return (
        "#!" + sys.executable + "\n"
        "import json, os, subprocess, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)'])\n"
        f"Path({str(pid_path)!r}).write_text(str(child.pid))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{child.pid} {psutil.Process(child.pid).create_time()}')\n"
        + leader_markers
        + "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "time.sleep(30)\n"
    )


def test_reader_wait_cancellation_retains_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "child.pid"
    identity_path = tmp_path / "child.identity"
    leader_pid_path = tmp_path / "leader.pid"
    leader_identity_path = tmp_path / "leader.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        _held_stdout_fake_cli(
            pid_path, identity_path, leader_pid_path, leader_identity_path
        ),
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(codebuddy_harness, "_READER_SETTLE_SECONDS", 0.02)
    monkeypatch.setattr(codebuddy_harness, "_FINAL_WAIT_SECONDS", 0.5)
    monkeypatch.setattr(
        codebuddy_harness, "process_descendants", lambda identity: set()
    )
    monkeypatch.setattr(
        codebuddy_harness, "_group_processes", lambda group, after: set()
    )

    liveness_errors: list[BaseException] = []

    def terminate_leader_only(
        identity: Any, descendants: Any = None, **kwargs: Any
    ) -> None:
        del descendants, kwargs
        try:
            _require_recorded_child_alive(pid_path, identity_path)
        except BaseException as error:
            liveness_errors.append(error)
        _stop_only_identity(identity)
        try:
            _require_recorded_child_alive(pid_path, identity_path)
        except BaseException as error:
            liveness_errors.append(error)

    monkeypatch.setattr(codebuddy_harness, "terminate_tree", terminate_leader_only)

    original_wait_for = asyncio.wait_for
    interrupted = False

    async def interrupt_reader_wait(awaitable: Any, timeout: float | None) -> Any:
        nonlocal interrupted
        if timeout == 0.02 and not interrupted:
            interrupted = True
            close = getattr(awaitable, "close", None)
            if close is not None:
                close()
            raise asyncio.CancelledError()
        return await original_wait_for(awaitable, timeout)

    monkeypatch.setattr(asyncio, "wait_for", interrupt_reader_wait)

    try:
        with pytest.raises(asyncio.CancelledError) as caught:
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))
        assert interrupted
        assert not liveness_errors, (
            "The pipe holder must stay alive until the reader wait is interrupted"
        )
        assert any(
            isinstance(item, ProcessCleanupError)
            and tmp_path.resolve() in item.retained_workspaces
            for item in _cause_chain(caught.value)
        )
    finally:
        _stop_recorded_children(
            tmp_path,
            (leader_pid_path, leader_identity_path),
            (pid_path, identity_path),
        )


def test_final_leader_wait_cancellation_retains_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "child.pid"
    identity_path = tmp_path / "child.identity"
    leader_pid_path = tmp_path / "leader.pid"
    leader_identity_path = tmp_path / "leader.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        _held_stdout_fake_cli(
            pid_path, identity_path, leader_pid_path, leader_identity_path
        ),
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(codebuddy_harness, "_FINAL_WAIT_SECONDS", 0.02)
    monkeypatch.setattr(codebuddy_harness, "_READER_SETTLE_SECONDS", 0.5)
    monkeypatch.setattr(
        codebuddy_harness, "process_descendants", lambda identity: set()
    )
    monkeypatch.setattr(
        codebuddy_harness, "_group_processes", lambda group, after: set()
    )

    def terminate_all(identity: Any, descendants: Any = None, **kwargs: Any) -> None:
        del kwargs
        real_terminate_tree(identity, None)
        _stop_recorded_child(tmp_path, pid_path, identity_path)

    monkeypatch.setattr(codebuddy_harness, "terminate_tree", terminate_all)

    original_wait_for = asyncio.wait_for
    interrupted = False

    async def interrupt_final_wait(awaitable: Any, timeout: float | None) -> Any:
        nonlocal interrupted
        if timeout == 0.02 and not interrupted:
            interrupted = True
            close = getattr(awaitable, "close", None)
            if close is not None:
                close()
            raise asyncio.CancelledError()
        return await original_wait_for(awaitable, timeout)

    monkeypatch.setattr(asyncio, "wait_for", interrupt_final_wait)

    try:
        with pytest.raises(asyncio.CancelledError) as caught:
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))
        assert interrupted
        assert any(
            isinstance(item, ProcessCleanupError)
            and tmp_path.resolve() in item.retained_workspaces
            for item in _cause_chain(caught.value)
        )
    finally:
        _stop_recorded_children(
            tmp_path,
            (leader_pid_path, leader_identity_path),
            (pid_path, identity_path),
        )


def test_process_wait_timeout_retains_the_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)
    wait_calls = 0

    async def timeout_wait(process: asyncio.subprocess.Process, timeout: float) -> int:
        nonlocal wait_calls
        wait_calls += 1
        raise TimeoutError

    monkeypatch.setattr(codebuddy_harness, "_wait_for_leader_exit", timeout_wait)
    roots: list[Path] = []
    try:
        with (
            pytest.raises(TimeoutError) as error,
            temporary_mcp_workspace() as workspace,
        ):
            root = workspace.root
            roots.append(root)
            fake = root / "fake-codebuddy"
            fake.write_text(
                "#!" + sys.executable + "\n"
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    print(json.dumps({'type': 'result', 'subtype': "
                "'success', 'result': 'ok'}), flush=True)\n"
                "    break\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
            asyncio.run(codebuddy_harness.run_codebuddy(root, "prompt"))
        assert wait_calls == 2
        assert any(
            isinstance(item, ProcessCleanupError)
            and root.resolve() in item.retained_workspaces
            for item in _cause_chain(error.value)
        )
        assert root.exists()
        seen: set[int] = set()
        node: BaseException | None = error.value
        while node is not None:
            assert id(node) not in seen, "the exception cause chain must not cycle"
            seen.add(id(node))
            node = node.__cause__
    finally:
        for retained in roots:
            if retained.exists():
                shutil.rmtree(retained, ignore_errors=True)


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("injected leader wait failure"), asyncio.CancelledError()],
    ids=["runtime", "cancelled"],
)
def test_grace_wait_exception_still_terminates_the_process_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_FINAL_WAIT_SECONDS", 0.05)

    original_wait = asyncio.subprocess.Process.wait
    wait_calls = 0

    async def wait(process: asyncio.subprocess.Process) -> int:
        nonlocal wait_calls
        wait_calls += 1
        if wait_calls == 1:
            raise failure
        return await original_wait(process)

    monkeypatch.setattr(asyncio.subprocess.Process, "wait", wait)
    terminated: list[int] = []

    def recording_terminate(
        identity: Any, descendants: Any = None, **kwargs: Any
    ) -> None:
        del kwargs
        assert identity is not None
        terminated.append(identity.pid)
        real_terminate_tree(identity, descendants)

    monkeypatch.setattr(codebuddy_harness, "terminate_tree", recording_terminate)

    try:
        with pytest.raises(type(failure)) as caught:
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))
        assert caught.value is failure
        assert terminated
        assert wait_calls >= 2
        _assert_recorded_child_stopped(pid_path, identity_path)
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_leader_status_is_seen_while_pipe_wait_is_pending() -> None:
    class PendingProcess:
        returncode: int | None = None

        async def wait(self) -> int:
            await asyncio.sleep(0.2)
            return 0

    process: Any = PendingProcess()

    async def scenario() -> int:
        async def record_exit() -> None:
            await asyncio.sleep(0.01)
            process.returncode = 3

        marker = asyncio.create_task(record_exit())
        try:
            return await codebuddy_harness._wait_for_leader_exit(process, 0.05)
        finally:
            marker.cancel()
            with suppress(asyncio.CancelledError):
                await marker

    assert asyncio.run(scenario()) == 3


def test_leader_wait_timeout_without_a_status_cancels_the_waiter() -> None:
    cancelled = False

    class PendingProcess:
        returncode: int | None = None

        async def wait(self) -> int:
            nonlocal cancelled
            try:
                await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                cancelled = True
                raise
            return 0

    process: Any = PendingProcess()

    async def scenario() -> None:
        with pytest.raises(TimeoutError):
            await codebuddy_harness._wait_for_leader_exit(process, 0.01)
        assert cancelled
        assert process.returncode is None

    asyncio.run(scenario())


def test_final_wait_timeout_settles_the_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(codebuddy_harness, "_FINAL_WAIT_SECONDS", 0.01)

    async def always_timeout(
        process: asyncio.subprocess.Process, timeout: float
    ) -> int:
        raise TimeoutError

    monkeypatch.setattr(codebuddy_harness, "_wait_for_leader_exit", always_timeout)
    settled: list[int] = []
    original_settle = codebuddy_harness._settle_reader_after_interrupt

    async def record_settle(reader: asyncio.Future[Any], stdout: Any = None) -> None:
        settled.append(id(reader))
        await original_settle(reader, stdout)

    monkeypatch.setattr(
        codebuddy_harness, "_settle_reader_after_interrupt", record_settle
    )

    try:
        with pytest.raises(TimeoutError, match="did not exit after teardown"):
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))
        assert settled
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_teardown_does_not_suppress_an_independent_positive_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(codebuddy_harness, "_FINAL_WAIT_SECONDS", 0.5)
    monkeypatch.setattr(codebuddy_harness, "terminate_tree", lambda *_, **__: None)

    calls = 0
    controlled: dict[str, int | None] = {"returncode": None}
    monkeypatch.setattr(
        asyncio.subprocess.Process,
        "returncode",
        property(lambda _: controlled["returncode"]),
    )

    async def staged_exit(process: asyncio.subprocess.Process, timeout: float) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError
        controlled["returncode"] = 3
        return 3

    monkeypatch.setattr(codebuddy_harness, "_wait_for_leader_exit", staged_exit)

    try:
        with pytest.raises(AssertionError, match="exited with status 3"):
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))
        assert calls == 2
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_failure_diagnostics_omit_a_signed_cli_event_and_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signed = "https://example.invalid/report?token=SECRET&expires=1"
    stderr = f"account=alice@example.com credential=SECRET-TOKEN signed={signed}"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    break\n"
        f"print(json.dumps({{'type': 'result', 'subtype': 'error', "
        f"'result': {json.dumps(signed)!r}}}), flush=True)\n"
        f"print({json.dumps(stderr)!r}, file=sys.stderr, flush=True)\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    with pytest.raises(AssertionError) as caught:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    message = str(caught.value)
    assert signed not in message
    assert "alice@example.com" not in message
    assert "SECRET-TOKEN" not in message
    assert "stderr omitted" in message
    assert not (tmp_path / "codebuddy_stderr.log").exists()


@pytest.mark.parametrize(
    "late_event",
    [
        (
            "{'type': 'assistant', 'message': {'content': ["
            "{'type': 'tool_use', 'id': 'late-1', 'name': 'DeferExecuteTool', "
            "'input': {'toolName': 'mcp__tradingdev__list_strategies', "
            "'params': {}}}, "
            "{'type': 'tool_result', 'tool_use_id': 'late-1', "
            "'content': [{'type': 'text', 'text': '[]'}]}]}}"
        ),
        (
            "{'type': 'assistant', 'message': {'content': ["
            "{'type': 'tool_use', 'id': 'late-1', 'name': 'DeferExecuteTool', "
            "'input': {'toolName': 'mcp__tradingdev__list_strategies', "
            "'params': {}}}]}}"
        ),
        (
            "{'type': 'assistant', 'message': {'content': ["
            "{'type': 'tool_use', 'id': 'late-search', 'name': 'ToolSearch', "
            "'input': {'tool_names': ['list_strategies']}}]}}"
        ),
        (
            "{'type': 'assistant', 'message': {'content': ["
            "{'type': 'tool_use', 'id': 'late-wait', "
            "'name': 'WaitForMcpServers', "
            "'input': {'servers': ['tradingdev']}}]}}"
        ),
        (
            "{'type': 'assistant', 'message': {'content': ["
            "{'type': 'tool_use', 'id': 'late-native', 'name': 'Bash', "
            "'input': {'command': 'echo hi'}}]}}"
        ),
        (
            "{'type': 'assistant', 'message': {'content': ["
            "{'type': 'tool_result', 'tool_use_id': 'late-result', "
            "'content': [{'type': 'text', 'text': '[]'}]}]}}"
        ),
    ],
)
def test_late_tool_activity_after_result_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    late_event: str,
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        f"print(json.dumps({late_event}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    with pytest.raises(
        AssertionError,
        match="emitted tool activity after the result event",
    ):
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))


def test_late_non_tool_event_after_result_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', "
        "'tools': []}), flush=True)\n"
        "print(json.dumps({'type': 'assistant', 'message': {"
        "'content': 'plain'}}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    calls = asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert calls == []


def test_between_turn_cli_exit_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def reply(turn: Any) -> str:
        assert turn.number == 1
        await asyncio.sleep(0.1)
        return "second"

    with pytest.raises(AssertionError, match="exited before returning a result"):
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", user_reply=reply)
        )


def test_between_turn_reader_failure_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(codebuddy_harness, "_MAX_EVENTS", 2)
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', "
        "'tools': []}), flush=True)\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', "
        "'tools': []}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def reply(turn: Any) -> str:
        assert turn.number == 1
        await asyncio.sleep(0.1)
        return "second"

    with pytest.raises(AssertionError, match="stdout reader failed between turns"):
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", user_reply=reply)
        )


def test_late_tool_activity_after_next_prompt_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys, time\n"
        "for index, line in enumerate(sys.stdin):\n"
        "    def emit(event): print(json.dumps(event), flush=True)\n"
        "    emit({'type': 'result', 'subtype': 'success', "
        "'result': f'reply {index}'})\n"
        "    if index == 0:\n"
        "        time.sleep(0.05)\n"
        "        emit({'type': 'assistant', 'message': {'content': [\n"
        "            {'type': 'tool_use', 'id': 'late-1', "
        "'name': 'DeferExecuteTool', 'input': {\n"
        "                'toolName': 'mcp__tradingdev__list_strategies', "
        "'params': {}}}]}})\n"
        "        emit({'type': 'assistant', 'message': {'content': [\n"
        "            {'type': 'tool_result', 'tool_use_id': 'late-1', "
        "'content': [{'type': 'text', 'text': '[]'}]}]}})\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def reply(turn: Any) -> str:
        assert turn.number == 1
        return "second"

    with pytest.raises(AssertionError, match="outside the active turn"):
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", user_reply=reply)
        )


def test_request_id_rejects_late_tool_activity_for_closed_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "first = None\n"
        "for index, line in enumerate(sys.stdin):\n"
        "    data = json.loads(line)\n"
        "    rid = data['_meta']['codebuddy.ai/conversationRequestId']\n"
        "    if first is None:\n"
        "        first = rid\n"
        "    def emit(event): print(json.dumps(event), flush=True)\n"
        "    if index == 1:\n"
        "        emit({'type': 'system', 'subtype': 'note', "
        "'_requestId': first})\n"
        "        emit({'type': 'assistant', 'message': {'content': [\n"
        "            {'type': 'tool_use', 'id': 'late-1', "
        "'name': 'DeferExecuteTool', 'input': {\n"
        "                'toolName': 'mcp__tradingdev__list_strategies', "
        "'params': {}}}]}, '_requestId': first})\n"
        "    emit({'type': 'result', 'subtype': 'success', "
        "'result': f'reply {index}', '_requestId': rid})\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def reply(turn: Any) -> str:
        assert turn.number == 1
        return "second"

    with pytest.raises(AssertionError, match="outside the active turn"):
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", user_reply=reply)
        )


def test_request_id_attributes_current_turn_tool_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for index, line in enumerate(sys.stdin):\n"
        "    data = json.loads(line)\n"
        "    rid = data['_meta']['codebuddy.ai/conversationRequestId']\n"
        "    def emit(event): print(json.dumps(event), flush=True)\n"
        "    if index == 1:\n"
        "        emit({'type': 'assistant', 'message': {'content': [\n"
        "            {'type': 'tool_use', 'id': 'turn-2', "
        "'name': 'DeferExecuteTool', 'input': {\n"
        "                'toolName': 'mcp__tradingdev__list_strategies', "
        "'params': {}}}]}, '_meta': {\n"
        "                    'codebuddy.ai/requestId': rid}})\n"
        "        emit({'type': 'assistant', 'message': {'content': [\n"
        "            {'type': 'tool_result', 'tool_use_id': 'turn-2', "
        "'content': [{'type': 'text', 'text': '[]'}]}]}, "
        "'requestId': rid})\n"
        "    emit({'type': 'result', 'subtype': 'success', "
        "'result': f'reply {index}', '_requestId': rid})\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    turns: list[tuple[int, list[str]]] = []

    async def reply(turn: Any) -> str | None:
        turns.append((turn.number, [call.name for call in turn.calls]))
        return "second" if turn.number == 1 else None

    calls = asyncio.run(
        codebuddy_harness.run_codebuddy(
            tmp_path,
            "prompt",
            user_reply=reply,
            tool_names=["list_strategies"],
        )
    )

    assert [call.name for call in calls] == ["list_strategies"]
    assert turns == [(1, []), (2, ["list_strategies"])]


def test_untagged_turn_accepts_user_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for index, line in enumerate(sys.stdin):\n"
        "    def emit(event): print(json.dumps(event), flush=True)\n"
        "    if index == 1:\n"
        "        emit({'type': 'user', 'message': {'role': 'user', "
        "'content': []}})\n"
        "        emit({'type': 'assistant', 'message': {'content': [\n"
        "            {'type': 'tool_use', 'id': 'turn-2', "
        "'name': 'DeferExecuteTool', 'input': {\n"
        "                'toolName': 'mcp__tradingdev__list_strategies', "
        "'params': {}}}]}})\n"
        "        emit({'type': 'assistant', 'message': {'content': [\n"
        "            {'type': 'tool_result', 'tool_use_id': 'turn-2', "
        "'content': [{'type': 'text', 'text': '[]'}]}]}})\n"
        "    emit({'type': 'result', 'subtype': 'success', "
        "'result': f'reply {index}'})\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def reply(turn: Any) -> str | None:
        return "second" if turn.number == 1 else None

    calls = asyncio.run(
        codebuddy_harness.run_codebuddy(
            tmp_path,
            "prompt",
            user_reply=reply,
            tool_names=["list_strategies"],
        )
    )

    assert [call.name for call in calls] == ["list_strategies"]


def test_untagged_turn_can_complete_with_result_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for index, line in enumerate(sys.stdin):\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': f'reply {index}'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    turns: list[tuple[int, str]] = []

    async def reply(turn: Any) -> str | None:
        turns.append((turn.number, turn.text))
        return "second" if turn.number == 1 else None

    asyncio.run(
        codebuddy_harness.run_codebuddy(
            tmp_path, "prompt", timeout_seconds=5, user_reply=reply
        )
    )

    assert turns == [(1, "reply 0"), (2, "reply 1")]


def test_between_turn_tool_activity_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for index, line in enumerate(sys.stdin):\n"
        "    def emit(event): print(json.dumps(event), flush=True)\n"
        "    emit({'type': 'result', 'subtype': 'success', "
        "'result': f'reply {index}'})\n"
        "    if index == 0:\n"
        "        emit({'type': 'assistant', 'message': {'content': [\n"
        "            {'type': 'tool_use', 'id': 'between-1', "
        "'name': 'DeferExecuteTool', 'input': {\n"
        "                'toolName': 'mcp__tradingdev__list_strategies', "
        "'params': {}}}]}})\n"
        "        emit({'type': 'assistant', 'message': {'content': [\n"
        "            {'type': 'tool_result', 'tool_use_id': 'between-1', "
        "'content': [{'type': 'text', 'text': '[]'}]}]}})\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def reply(turn: Any) -> str:
        assert turn.number == 1
        await asyncio.sleep(0.1)
        return "second"

    with pytest.raises(AssertionError, match="between turns"):
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", user_reply=reply)
        )


def test_stdout_byte_budget_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "event = json.dumps({'type': 'system', 'subtype': 'init', "
        "'tools': [], 'padding': 'x' * 20})\n"
        "print(event, flush=True)\n"
        "print(event, flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_MAX_STDOUT_BYTES", 100)

    with pytest.raises(AssertionError, match="exceeded 100 bytes"):
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))


def test_stdout_event_budget_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for _ in range(2):\n"
        "    for line in sys.stdin:\n"
        "        break\n"
        "    print(json.dumps({'type': 'system', 'subtype': 'init', "
        "'tools': []}), flush=True)\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_MAX_EVENTS", 2)
    replies = 0

    async def reply(turn: Any) -> str | None:
        nonlocal replies
        del turn
        replies += 1
        return "next" if replies == 1 else None

    with pytest.raises(AssertionError, match="exceeded 2 events"):
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", user_reply=reply)
        )


def test_large_stderr_is_discarded_without_a_log_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "sys.stderr.write('e' * (2 * 1024 * 1024))\n"
        "sys.stderr.flush()\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    assert (
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", timeout_seconds=10)
        )
        == []
    )
    assert not (tmp_path / "codebuddy_stderr.log").exists()


def test_unverified_stdin_close_without_prior_failure_retains_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def unverified(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        return False

    monkeypatch.setattr(codebuddy_harness, "_settle_stdin_close", unverified)

    with pytest.raises(
        ProcessCleanupError, match="stdin close remained unverified"
    ) as caught:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert tmp_path.resolve() in caught.value.retained_workspaces


def test_stdin_close_timeout_fails_and_terminates_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_STDIN_CLOSE_SECONDS", 0.05)

    async def stuck_wait_closed(self: Any) -> None:
        del self
        await asyncio.sleep(30)

    monkeypatch.setattr(asyncio.StreamWriter, "wait_closed", stuck_wait_closed)

    async def bounded() -> Any:
        return await asyncio.wait_for(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", timeout_seconds=10),
            timeout=2,
        )

    try:
        with pytest.raises(AssertionError, match="stdin did not close") as caught:
            asyncio.run(bounded())
        _assert_recorded_child_stopped(pid_path, identity_path)
        assert any(
            isinstance(item, ProcessCleanupError)
            and tmp_path.resolve() in item.retained_workspaces
            for item in _cause_chain(caught.value)
        )
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_settle_stdin_close_suppresses_waiter_failure() -> None:
    async def scenario() -> None:
        async def failing() -> None:
            raise ConnectionResetError("pipe closed")

        waiter = asyncio.create_task(failing())
        await asyncio.sleep(0)
        assert await codebuddy_harness._settle_stdin_close(waiter) is True
        assert waiter.done()
        assert await codebuddy_harness._settle_stdin_close(None) is True

    asyncio.run(scenario())


def test_settle_stdin_close_does_not_cancel_a_pending_waiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codebuddy_harness, "_STDIN_CLOSE_SECONDS", 0.01)

    async def scenario() -> None:
        release = asyncio.Event()

        async def waiting() -> None:
            await release.wait()

        waiter = asyncio.create_task(waiting())
        await asyncio.sleep(0)
        try:
            settled = await asyncio.wait_for(
                codebuddy_harness._settle_stdin_close(waiter), timeout=1
            )
            assert settled is False
            assert not waiter.done()
            assert not waiter.cancelled()
        finally:
            release.set()
            await waiter

    asyncio.run(scenario())


def test_settle_stdin_close_aborts_the_local_pipe_for_a_pending_waiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codebuddy_harness, "_STDIN_CLOSE_SECONDS", 0.01)

    async def scenario() -> None:
        release = asyncio.Event()

        async def waiting() -> None:
            await release.wait()

        waiter = asyncio.create_task(waiting())
        await asyncio.sleep(0)
        aborted: list[bool] = []
        writer: Any = SimpleNamespace(
            transport=SimpleNamespace(abort=lambda: aborted.append(True))
        )
        try:
            settled = await asyncio.wait_for(
                codebuddy_harness._settle_stdin_close(waiter, writer), timeout=1
            )
            assert settled is False
            assert aborted == [True]
            assert not waiter.done()
            assert not waiter.cancelled()
        finally:
            release.set()
            await waiter

    asyncio.run(scenario())


def test_stdin_close_settlement_cancellation_preserves_failure_and_retains_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def cancel_settlement(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise asyncio.CancelledError

    monkeypatch.setattr(codebuddy_harness, "_settle_stdin_close", cancel_settlement)
    settled: list[int] = []
    original_settle = codebuddy_harness._settle_reader_after_interrupt

    async def record_settle(reader: asyncio.Future[Any], stdout: Any = None) -> None:
        settled.append(id(reader))
        await original_settle(reader, stdout)

    monkeypatch.setattr(
        codebuddy_harness, "_settle_reader_after_interrupt", record_settle
    )

    async def fail_reply(turn: Any) -> str:
        del turn
        raise RuntimeError("callback exploded")

    with pytest.raises(RuntimeError, match="callback exploded") as caught:
        asyncio.run(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt", user_reply=fail_reply)
        )

    notes = "\n".join(getattr(caught.value, "__notes__", ()))
    assert "stdin close settlement was interrupted" in notes
    assert settled
    assert any(
        isinstance(item, ProcessCleanupError)
        and tmp_path.resolve() in item.retained_workspaces
        for item in _cause_chain(caught.value)
    )


def test_stdin_close_settlement_cancellation_without_prior_failure_retains_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))

    async def cancel_settlement(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise asyncio.CancelledError

    monkeypatch.setattr(codebuddy_harness, "_settle_stdin_close", cancel_settlement)

    with pytest.raises(asyncio.CancelledError) as caught:
        asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))

    assert any(
        isinstance(item, ProcessCleanupError)
        and tmp_path.resolve() in item.retained_workspaces
        for item in _cause_chain(caught.value)
    )


def test_stdin_close_timeout_does_not_cancel_the_shared_close_future(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_STDIN_CLOSE_SECONDS", 0.05)
    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)

    original_create = asyncio.create_subprocess_exec

    async def create_with_large_stdin_buffer(*args: Any, **kwargs: Any) -> Any:
        process = await original_create(*args, **kwargs)
        assert process.stdin is not None
        process.stdin.transport.set_write_buffer_limits(high=4 * 1024 * 1024, low=1024)
        return process

    pending_at_close: list[int] = []
    original_close = asyncio.StreamWriter.close

    def record_close(self: Any) -> None:
        pending_at_close.append(self.transport.get_write_buffer_size())
        original_close(self)

    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", create_with_large_stdin_buffer
    )
    monkeypatch.setattr(asyncio.StreamWriter, "close", record_close)

    errors: list[dict[str, Any]] = []
    loop = asyncio.new_event_loop()
    loop.set_exception_handler(lambda _loop, context: errors.append(context))
    try:
        with pytest.raises(AssertionError, match="stdin did not close"):
            loop.run_until_complete(
                codebuddy_harness.run_codebuddy(
                    tmp_path, "x" * 1_000_000, timeout_seconds=10
                )
            )
        assert pending_at_close
        assert pending_at_close[0] > 0
        loop.run_until_complete(asyncio.sleep(0.05))
        assert errors == []
        _assert_recorded_child_stopped(pid_path, identity_path)
    finally:
        try:
            _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)
        finally:
            loop.close()


def test_identity_capture_failure_bounds_stdin_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\nimport sys\nfor line in sys.stdin:\n    break\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_STDIN_CLOSE_SECONDS", 0.05)

    def failing_identity(pid: int) -> Any:
        real = real_process_identity(pid)
        assert real is not None

        class MissingIdentity:
            def __init__(self, process: Any) -> None:
                self._process = process
                self.pid = process.pid

            def create_time(self) -> float:
                raise psutil.NoSuchProcess(self.pid)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._process, name)

        return MissingIdentity(real)

    async def stuck_wait_closed(self: Any) -> None:
        del self
        await asyncio.sleep(30)

    monkeypatch.setattr(codebuddy_harness, "process_identity", failing_identity)
    monkeypatch.setattr(asyncio.StreamWriter, "wait_closed", stuck_wait_closed)

    async def bounded() -> Any:
        return await asyncio.wait_for(
            codebuddy_harness.run_codebuddy(tmp_path, "prompt"), timeout=2
        )

    with pytest.raises(ProcessCleanupError, match="identity capture failed") as error:
        asyncio.run(bounded())

    assert tmp_path.resolve() in error.value.retained_workspaces
    assert any(
        "stdin did not close" in note for note in getattr(error.value, "__notes__", ())
    )


def test_teardown_does_not_suppress_an_independent_signal_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, signal, sys\n"
        "import psutil\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "os.kill(os.getpid(), signal.SIGTERM)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(codebuddy_harness, "_FINAL_WAIT_SECONDS", 0.5)

    controlled: dict[str, int | None] = {"returncode": None}
    monkeypatch.setattr(
        asyncio.subprocess.Process,
        "returncode",
        property(lambda _: controlled["returncode"]),
    )
    calls = 0

    async def staged_exit(process: asyncio.subprocess.Process, timeout: float) -> int:
        nonlocal calls
        del timeout
        calls += 1
        if calls == 1:
            await process.wait()
            raise TimeoutError
        controlled["returncode"] = -signal.SIGTERM
        return -signal.SIGTERM

    monkeypatch.setattr(codebuddy_harness, "_wait_for_leader_exit", staged_exit)

    try:
        with pytest.raises(AssertionError, match="exited with status -15"):
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))
        assert calls == 2
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)


def test_teardown_exit_from_another_signal_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = tmp_path / "cli.pid"
    identity_path = tmp_path / "cli.identity"
    fake = tmp_path / "fake-codebuddy"
    fake.write_text(
        "#!" + sys.executable + "\n"
        "import json, os, signal, sys, time\n"
        "import psutil\n"
        "from pathlib import Path\n"
        "def on_term(signum, frame):\n"
        "    signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
        "    os.kill(os.getpid(), signal.SIGINT)\n"
        "signal.signal(signal.SIGTERM, on_term)\n"
        f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
        f"Path({str(identity_path)!r}).write_text("
        "f'{os.getpid()} {psutil.Process(os.getpid()).create_time()}')\n"
        "for line in sys.stdin:\n"
        "    break\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', "
        "'result': 'ok'}), flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_BIN", str(fake))
    monkeypatch.setattr(codebuddy_harness, "_LEADER_GRACE_SECONDS", 0.01)

    try:
        with pytest.raises(AssertionError, match="exited with status -2"):
            asyncio.run(codebuddy_harness.run_codebuddy(tmp_path, "prompt"))
    finally:
        _stop_recorded_child_if_present(tmp_path, pid_path, identity_path)
