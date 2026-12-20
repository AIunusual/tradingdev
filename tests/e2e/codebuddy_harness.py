"""Drive a real CodeBuddy CLI headless session against an isolated TradingDev MCP."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import nullcontext, suppress
from typing import TYPE_CHECKING, Any

import psutil
from tooling.environment import DESKTOP_OVERRIDE_KEYS as DESKTOP_OVERRIDE_KEYS
from tooling.environment import codebuddy_clean_environment, resolve_codebuddy_binary
from tooling.process_guard import (
    ProcessCleanupError,
    process_descendants,
    process_identity,
    terminate_tree,
)

from tests.e2e.codex_harness import LIFECYCLE_TOOLS, runtime_environment
from tests.e2e.llm_client import ToolCall, tool_payload
from tradingdev.mcp.prompts import SERVER_INSTRUCTIONS

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tests.e2e.conversation import UserReply

DISCOVERY_TOOLS = ("WaitForMcpServers", "ToolSearch")
INTERNAL_TOOLS = (*DISCOVERY_TOOLS, "DeferExecuteTool")
MCP_PREFIX = "mcp__tradingdev__"
_LEADER_GRACE_SECONDS = 5.0
_FINAL_WAIT_SECONDS = 3.0
_READER_SETTLE_SECONDS = 1.0
_STDIN_CLOSE_SECONDS = 2.0
_MAX_STDOUT_BYTES = 64 * 1024 * 1024
_MAX_EVENTS = 10_000


def _attach_retention_marker(
    error: BaseException, marker: ProcessCleanupError, detail: str
) -> None:
    """Keep the primary failure while making its retained workspace discoverable."""
    error.add_note(detail)
    current = error
    while current.__cause__ is not None:
        current = current.__cause__
    current.__cause__ = marker


def _process_group(pid: int) -> int | None:
    """Capture the dedicated process group created for this CLI session."""
    try:
        return os.getpgid(pid)
    except ProcessLookupError, PermissionError:
        return None


def _group_processes(group: int, created_after: float) -> set[psutil.Process]:
    """Find children born in this CLI's group, even after its leader exits."""
    members: set[psutil.Process] = set()
    for process in psutil.process_iter():
        try:
            if process.pid == os.getpid():
                continue
            if process.create_time() < created_after:
                continue
            if os.getpgid(process.pid) != group:
                continue
            members.add(process)
        except (
            psutil.NoSuchProcess,
            psutil.ZombieProcess,
            psutil.AccessDenied,
            ProcessLookupError,
            PermissionError,
            KeyError,
            TypeError,
            ValueError,
        ):
            continue
    return members


def _process_alive(identity: psutil.Process | None) -> bool:
    if identity is None:
        return False
    try:
        return bool(identity.is_running() and identity.status() != psutil.STATUS_ZOMBIE)
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied, PermissionError:
        return True


def _signal_verified_leader(identity: psutil.Process) -> bool:
    """Send SIGTERM to a verified live leader and report delivery."""
    try:
        identity.send_signal(signal.SIGTERM)
    except psutil.NoSuchProcess, psutil.AccessDenied, PermissionError:
        return False
    return True


def _short(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= 600 else text[:600] + " [truncated]"


def _short_result(value: Any) -> str:
    """Log only scalar status fields; results may carry signed URLs."""
    if not isinstance(value, dict):
        return _short(type(value).__name__)
    scalar = (bool, int, float, type(None))
    status = {
        key: value[key]
        for key in ("success", "status", "state", "code", "count", "total")
        if key in value and isinstance(value[key], scalar)
    }
    return _short(status)


async def _settle_stdin_close(
    waiter: asyncio.Task[None] | None,
    writer: asyncio.StreamWriter | None = None,
) -> bool:
    """Retrieve a shielded stdin close waiter without cancelling its future.

    Returns whether the waiter completed within the bounded teardown wait. If
    it is still pending, force the local pipe closed through its transport
    without cancelling the shared close future so a later pipe close cannot
    produce stray loop errors, and report the shutdown as unverified.
    """
    if waiter is None:
        return True
    settled = waiter.done()
    try:
        if not settled:
            done, _ = await asyncio.wait({waiter}, timeout=_STDIN_CLOSE_SECONDS)
            settled = waiter in done
        if not settled:
            transport = getattr(writer, "transport", None)
            if transport is not None:
                with suppress(Exception):
                    transport.abort()
                with suppress(Exception):
                    await asyncio.wait({waiter}, timeout=_STDIN_CLOSE_SECONDS)
    finally:
        if waiter.done():
            with suppress(asyncio.CancelledError, Exception):
                waiter.result()
    return settled


async def _settle_reader_after_interrupt(
    reader: asyncio.Future[Any],
    stdout: asyncio.StreamReader | None = None,
) -> None:
    """Stop a shielded stdout reader and close its read transport."""
    try:
        reader.cancel()
        for _ in range(2):
            try:
                done, _ = await asyncio.wait({reader}, timeout=_READER_SETTLE_SECONDS)
            except asyncio.CancelledError:
                if reader.done():
                    return
                continue
            if reader in done:
                try:
                    reader.result()
                except asyncio.CancelledError:
                    return
                except Exception:
                    return
                return
    finally:
        transport = getattr(stdout, "_transport", None)
        if transport is not None:
            with suppress(Exception):
                transport.close()


async def _wait_for_leader_exit(
    process: asyncio.subprocess.Process, timeout: float
) -> int:
    """Observe the child's status without waiting for inherited stdout pipes."""
    waiter = asyncio.create_task(process.wait())
    try:
        return await asyncio.wait_for(waiter, timeout)
    except TimeoutError as error:
        if process.returncode is not None:
            return process.returncode
        raise error


class _TaggedEvent(dict[str, Any]):
    """A stdout event carrying its enqueue-time turn attribution."""

    turn_tag: str | None = None


class _TurnTagger:
    """Assign stdout events to turns at enqueue time from protocol metadata."""

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self._open = True
        self._announced = True

    def begin_turn(self, request_id: str) -> None:
        self.request_id = request_id
        self._open = True
        self._announced = False

    def tag(self, event: dict[str, Any]) -> _TaggedEvent:
        request_id = _event_request_id(event)
        event_type = event.get("type")
        subtype = event.get("subtype")
        if request_id is not None:
            current = self._open and request_id == self.request_id
            tag = self.request_id if current else None
        elif not self._open:
            current = False
            tag = None
        elif self._announced:
            current = True
            tag = self.request_id
        elif (
            event_type == "user"
            or event_type == "result"
            or (event_type == "system" and subtype in {"init", "usage_update"})
        ):
            current = True
            tag = self.request_id
            self._announced = True
        else:
            current = False
            tag = None
        tagged = _TaggedEvent(event)
        tagged.turn_tag = tag
        if current and event_type == "result":
            self._open = False
            self._announced = False
        return tagged


_STDERR_OMITTED = "stderr omitted; raw CLI output is not included in diagnostics"


def _new_request_id() -> str:
    return uuid.uuid7().hex


def _event_request_id(event: dict[str, Any]) -> str | None:
    """Read the CLI turn request id from documented output metadata fields."""
    for key in ("_requestId", "requestId"):
        value = event.get(key)
        if isinstance(value, str) and value:
            return value
    meta = event.get("_meta")
    if isinstance(meta, dict):
        for key in ("codebuddy.ai/requestId", "codebuddy.ai/conversationRequestId"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def stream_user_message(content: str, request_id: str | None = None) -> dict[str, Any]:
    """Use the stream-json input schema verified against the installed CLI."""
    message: dict[str, Any] = {
        "type": "user",
        "message": {"role": "user", "content": content},
    }
    if request_id is not None:
        message["_meta"] = {"codebuddy.ai/conversationRequestId": request_id}
    return message


def codebuddy_environment() -> dict[str, str]:
    """Keep the CLI on its own logged-in account, not the desktop context."""
    return codebuddy_clean_environment()


def mcp_config(mcp_url: str | None = None, root: Path | None = None) -> dict[str, Any]:
    """Describe only the isolated TradingDev server with an explicit transport."""
    if mcp_url is not None:
        server: dict[str, Any] = {"type": "http", "url": mcp_url}
    else:
        assert root is not None, "stdio MCP needs an isolated workspace root"
        server = {
            "type": "stdio",
            "command": sys.executable,
            "args": [
                "-m",
                "tradingdev.mcp.server",
                "--workspace",
                str(root / "workspace"),
            ],
            "cwd": str(root),
            "env": runtime_environment(root),
        }
    return {"mcpServers": {"tradingdev": server}}


def codebuddy_command(
    root: Path,
    model: str,
    config: Path,
    *,
    binary: str | None = None,
    instructions: str | None = None,
) -> list[str]:
    """Build the bounded, non-persistent headless CLI invocation.

    The CLI does not forward MCP initialization instructions to the model by
    itself, so the caller supplies the server's own instructions explicitly.
    Offline tests inject a binary instead of requiring an installed CLI.
    """
    del root
    return [
        binary or resolve_codebuddy_binary(),
        "-p",
        "--print",
        "--model",
        model,
        *(["--append-system-prompt", instructions] if instructions else []),
        "--output-format",
        "stream-json",
        "--input-format",
        "stream-json",
        "-y",
        "--tools",
        ",".join(INTERNAL_TOOLS),
        "--strict-mcp-config",
        "--mcp-config",
        str(config),
        "--no-session-persistence",
    ]


def codebuddy_calls(
    events: list[dict[str, Any]], *, allowed_tools: set[str] | None = None
) -> list[ToolCall]:
    """Translate deferred MCP calls; refuse native tools and unlisted MCP tools.

    CodeBuddy executes MCP tools inside the CLI, so an allowlist check here can
    only fail the scenario after the call. The CLI has no verified server-side
    tool allowlist; this guard keeps the shared assertion contract explicit.
    """
    results: dict[str, dict[str, Any]] = {}
    for event in events:
        message = event.get("message") or {}
        if not isinstance(message, dict):
            continue
        for block in message.get("content", []):
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_result"
                and isinstance(block.get("tool_use_id"), str)
            ):
                results[block["tool_use_id"]] = block

    calls: list[ToolCall] = []
    for event in events:
        message = event.get("message") or {}
        if not isinstance(message, dict):
            continue
        for block in message.get("content", []):
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            name = block.get("name")
            arguments = block.get("input")
            if name in DISCOVERY_TOOLS:
                continue
            if name != "DeferExecuteTool" or not isinstance(arguments, dict):
                raise AssertionError(f"CodeBuddy used a non-MCP tool: {name}")
            tool_name = arguments.get("toolName")
            if not isinstance(tool_name, str) or not tool_name.startswith(MCP_PREFIX):
                raise AssertionError(f"Unexpected deferred tool name: {tool_name}")
            actual_name = tool_name.removeprefix(MCP_PREFIX)
            if allowed_tools is not None and actual_name not in allowed_tools:
                raise AssertionError(
                    f"CodeBuddy called disallowed MCP tool: {actual_name}"
                )
            params = arguments.get("params") or {}
            if not isinstance(params, dict):
                raise AssertionError(f"Invalid MCP tool arguments: {params}")
            block_id = block.get("id")
            result = results.get(block_id) if isinstance(block_id, str) else None
            if result is None:
                raise AssertionError(f"Missing tool result for {actual_name}")
            content = result.get("content")
            payload = tool_payload(
                {
                    "content": content if isinstance(content, list) else [],
                    "structuredContent": result.get("structuredContent"),
                }
            )
            calls.append(ToolCall(actual_name, params, payload))
    return calls


def _has_tool_activity(events: list[dict[str, Any]]) -> bool:
    """Detect any tool use or result block, including discovery tools."""
    for event in events:
        message = event.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") in {
                "tool_use",
                "tool_result",
            }:
                return True
    return False


def final_turn_text(events: list[dict[str, Any]]) -> str:
    """Read the completed assistant reply without treating tool progress as final."""
    for event in reversed(events):
        if event.get("type") == "result" and event.get("subtype") == "success":
            text = event.get("result")
            return text if isinstance(text, str) else ""
    return ""


async def run_codebuddy(
    root: Path,
    prompt: str,
    *,
    model: str | None = None,
    timeout_seconds: float = 300,
    max_tool_calls: int = 64,
    user_reply: UserReply | None = None,
    max_turns: int = 8,
    tool_names: list[str] | None = None,
    mcp_url: str | None = None,
    on_tool_call: Callable[[ToolCall], None] | None = None,
) -> list[ToolCall]:
    """Run one MCP-only conversation and always reap the CLI process tree."""
    from tests.e2e.conversation import ModelTurn
    from tests.llm_plugin import codebuddy_settings

    selected_model = codebuddy_settings(model)
    allowed = set(LIFECYCLE_TOOLS if tool_names is None else tool_names)
    config_path = root / "codebuddy_mcp.json"
    config_path.write_text(
        json.dumps(mcp_config(mcp_url, root), ensure_ascii=False), encoding="utf-8"
    )
    calls: list[ToolCall] = []
    events: list[dict[str, Any]] = []
    queue: asyncio.Queue[dict[str, Any] | None | BaseException] = asyncio.Queue()
    stage = "CLI startup"
    event_log_enabled = bool(os.environ.get("TRADINGDEV_CODEBUDDY_EVENTS", "").strip())
    event_log_path = root / "codebuddy_events.jsonl"
    with (
        event_log_path.open("a", encoding="utf-8")
        if event_log_enabled
        else nullcontext(None)
    ) as event_log:
        process = await asyncio.create_subprocess_exec(
            *codebuddy_command(
                root,
                selected_model,
                config_path,
                binary=resolve_codebuddy_binary(),
                instructions=SERVER_INSTRUCTIONS,
            ),
            cwd=root,
            env=codebuddy_environment(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            limit=1024 * 1024,
        )
        identity: psutil.Process | None = None
        group: int | None = None
        created_after = 0.0
        descendants: set[Any] = set()
        reader_error: BaseException | None = None
        capture_error: ProcessCleanupError | None = None
        deadline = time.monotonic() + timeout_seconds

        class ProcessInspectionDeniedError(RuntimeError):
            """Observing the CLI process tree was denied."""

        def observe_processes() -> None:
            try:
                descendants.update(process_descendants(identity))
                if group is not None:
                    descendants.update(_group_processes(group, created_after))
            except RuntimeError as error:
                raise ProcessInspectionDeniedError(str(error)) from error

        def discover_group_processes() -> set[psutil.Process]:
            if group is None:
                return set()
            return _group_processes(group, created_after)

        tagger = _TurnTagger(_new_request_id())

        async def read_events() -> None:
            nonlocal reader_error
            assert process.stdout is not None
            total_bytes = 0
            event_count = 0
            try:
                async for line in process.stdout:
                    total_bytes += len(line)
                    if total_bytes > _MAX_STDOUT_BYTES:
                        raise AssertionError(
                            f"CodeBuddy stdout exceeded {_MAX_STDOUT_BYTES} bytes"
                        )
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(event, dict):
                        event_count += 1
                        if event_count > _MAX_EVENTS:
                            raise AssertionError(
                                f"CodeBuddy stdout exceeded {_MAX_EVENTS} events"
                            )
                        await queue.put(tagger.tag(event))
                await queue.put(None)
            except Exception as error:
                reader_error = error
                await queue.put(error)

        async def send_message(content: str, request_id: str) -> None:
            assert process.stdin is not None
            payload = json.dumps(
                stream_user_message(content, request_id), ensure_ascii=False
            )
            process.stdin.write(payload.encode("utf-8") + b"\n")
            await process.stdin.drain()

        stdin_close_waiter: asyncio.Task[None] | None = None

        async def close_stdin() -> None:
            nonlocal stdin_close_waiter
            assert process.stdin is not None
            process.stdin.close()
            stdin_close_waiter = asyncio.ensure_future(process.stdin.wait_closed())
            done, _ = await asyncio.wait(
                {stdin_close_waiter}, timeout=_STDIN_CLOSE_SECONDS
            )
            if stdin_close_waiter not in done:
                raise TimeoutError
            stdin_close_waiter.result()

        reader = asyncio.create_task(read_events())
        turn_number = 1
        turn_event_start = 0
        turn_call_start = 0
        conversation_error: BaseException | None = None
        turn_completed = False
        leader_exit_code: int | None = None
        leader_grace_expired = False

        def check_deadline() -> None:
            if time.monotonic() >= deadline:
                raise TimeoutError

        def log_event(event: dict[str, Any]) -> None:
            if event_log is not None:
                event_log.write(
                    json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                event_log.flush()

        def record_event(event: dict[str, Any]) -> None:
            events.append(event)
            log_event(event)

        def audit_between_turns() -> None:
            nonlocal turn_event_start
            between: list[dict[str, Any]] = []
            while True:
                try:
                    queued = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if queued is None:
                    raise AssertionError(
                        "CodeBuddy CLI exited before returning a result"
                    )
                if isinstance(queued, BaseException):
                    raise AssertionError(
                        f"CodeBuddy stdout reader failed between turns: {queued}"
                    ) from queued
                record_event(queued)
                between.append(queued)
            if _has_tool_activity(between):
                raise AssertionError("CodeBuddy emitted tool activity between turns")
            turn_event_start = len(events)

        try:
            try:
                identity = process_identity(process.pid)
                group = _process_group(process.pid)
                created_after = (
                    identity.create_time() - 0.01 if identity is not None else 0.0
                )
            except psutil.NoSuchProcess as error:
                capture_error = ProcessCleanupError(
                    "Process identity capture failed; CodeBuddy cleanup is unverified"
                )
                capture_error.retain(root, "CodeBuddy test workspace")
                conversation_error = capture_error
                try:
                    await close_stdin()
                except TimeoutError:
                    capture_error.add_note(
                        "CodeBuddy stdin did not close within "
                        f"{_STDIN_CLOSE_SECONDS:g}s"
                    )
                except Exception as close_error:
                    capture_error.add_note(
                        f"CodeBuddy stdin close failed: {close_error}"
                    )
                raise capture_error from error
            async with asyncio.timeout(timeout_seconds):
                check_deadline()
                observe_processes()
                stage = f"turn {turn_number}"
                await send_message(prompt, tagger.request_id)
                while True:
                    event = await queue.get()
                    check_deadline()
                    observe_processes()
                    if isinstance(event, BaseException):
                        raise AssertionError(
                            f"CodeBuddy stdout reader failed at {stage}: {event}"
                        ) from event
                    if event is None:
                        raise AssertionError(
                            "CodeBuddy CLI exited before returning a result"
                        )
                    event_tag = getattr(event, "turn_tag", tagger.request_id)
                    if event_tag != tagger.request_id:
                        log_event(event)
                        if _has_tool_activity([event]):
                            raise AssertionError(
                                "CodeBuddy emitted tool activity outside "
                                "the active turn"
                            )
                        continue
                    record_event(event)
                    if event.get("type") != "result":
                        continue
                    check_deadline()
                    if event.get("subtype") != "success":
                        detail = _short_result(event)
                        raise AssertionError(f"CodeBuddy failed: {detail}")
                    turn_calls = codebuddy_calls(
                        events[turn_event_start:], allowed_tools=allowed
                    )
                    assert len(calls) + len(turn_calls) <= max_tool_calls, (
                        f"CodeBuddy exceeded {max_tool_calls} MCP tool calls"
                    )
                    for call in turn_calls:
                        print(
                            f"[codebuddy] MCP call {call.name} "
                            f"args={_short(call.arguments)} "
                            f"result={_short_result(call.result)}",
                            flush=True,
                        )
                        if on_tool_call is not None:
                            on_tool_call(call)
                    calls.extend(turn_calls)
                    text = final_turn_text(events[turn_event_start:])
                    stage = f"user reply after turn {turn_number}"
                    check_deadline()
                    if user_reply is None:
                        break
                    reply = await user_reply(
                        ModelTurn(turn_number, text, calls[turn_call_start:])
                    )
                    check_deadline()
                    if reply is None:
                        break
                    assert reply.strip(), "Test user reply must not be empty"
                    assert turn_number < max_turns, (
                        f"Model exceeded {max_turns} conversation turns"
                    )
                    audit_between_turns()
                    turn_number += 1
                    turn_call_start = len(calls)
                    tagger.begin_turn(_new_request_id())
                    stage = f"turn {turn_number}"
                    await send_message(reply, tagger.request_id)
            try:
                await close_stdin()
            except TimeoutError as error:
                raise AssertionError(
                    f"CodeBuddy stdin did not close within {_STDIN_CLOSE_SECONDS:g}s"
                ) from error
            turn_completed = True
        except ProcessCleanupError as exc:
            conversation_error = exc
            raise
        except ProcessInspectionDeniedError as exc:
            retained = ProcessCleanupError(
                "Process inspection was denied during the conversation; "
                "CodeBuddy cleanup is unverified"
            )
            retained.retain(root, "CodeBuddy test workspace")
            retained.add_note(str(exc))
            conversation_error = retained
            raise retained from exc
        except TimeoutError as exc:
            conversation_error = AssertionError(
                f"CodeBuddy exceeded {timeout_seconds:g}s at {stage} "
                f"after {len(calls)} MCP calls; {_STDERR_OMITTED}"
            )
            raise conversation_error from exc
        except AssertionError as exc:
            conversation_error = AssertionError(f"{exc}\nCodeBuddy {_STDERR_OMITTED}")
            raise conversation_error from exc
        except BaseException as exc:
            conversation_error = exc
            raise
        finally:
            cleanup_error: BaseException | None = capture_error
            grace_error: BaseException | None = None
            leader_exited_before_termination = False
            leader_signalled = False
            if (
                turn_completed
                and conversation_error is None
                and cleanup_error is None
                and identity is not None
            ):
                try:
                    leader_exit_code = await _wait_for_leader_exit(
                        process, _LEADER_GRACE_SECONDS
                    )
                except TimeoutError:
                    leader_grace_expired = True
                    # asyncio exposes the child status even when wait() itself
                    # is still pending on pipe closure; use it to distinguish a
                    # genuine exit from a status caused by our own signal.
                    leader_exited_before_termination = process.returncode is not None
                except BaseException as error:
                    # A cancellation or unexpected wait failure must not escape
                    # this finally before terminate_tree has stopped the CLI.
                    grace_error = error
                    conversation_error = error
            try:
                inspection_error: RuntimeError | None = None
                final_retained: ProcessCleanupError | None = (
                    capture_error
                    if isinstance(capture_error, ProcessCleanupError)
                    else None
                )
                if identity is None and cleanup_error is None:
                    inspection_error = RuntimeError(
                        "Process identity is unavailable; "
                        "CodeBuddy cleanup is unverified"
                    )
                    final_retained = ProcessCleanupError(
                        "Process identity is unavailable; "
                        "CodeBuddy cleanup is unverified"
                    )
                    final_retained.retain(root, "CodeBuddy test workspace")
                    cleanup_error = final_retained
                elif identity is not None:
                    try:
                        observe_processes()
                    except RuntimeError as error:
                        inspection_error = error
                        final_retained = ProcessCleanupError(
                            "Process inspection was denied; "
                            "CodeBuddy cleanup is unverified"
                        )
                        final_retained.retain(root, "CodeBuddy test workspace")
                        cleanup_error = final_retained
                if (
                    leader_grace_expired
                    and conversation_error is None
                    and cleanup_error is None
                    and identity is not None
                    and _process_alive(identity)
                ):
                    leader_signalled = _signal_verified_leader(identity)
                try:
                    terminate_tree(
                        identity,
                        descendants,
                        discover=discover_group_processes,
                    )
                except ProcessCleanupError as error:
                    error.retain(root, "CodeBuddy test workspace")
                    if cleanup_error is None:
                        cleanup_error = error
                        raise
                    assert final_retained is not None
                    final_retained.add_note(
                        f"Termination after inspection denial failed: {error}"
                    )
                if inspection_error is not None:
                    assert cleanup_error is not None
                    raise cleanup_error from inspection_error
            finally:
                try:
                    try:
                        stdin_settled = await _settle_stdin_close(
                            stdin_close_waiter, process.stdin
                        )
                    except BaseException as error:
                        detail = "CodeBuddy stdin close settlement was interrupted"
                        marker = ProcessCleanupError(detail)
                        marker.retain(root, "CodeBuddy test workspace")
                        error.add_note(detail)
                        error.__cause__ = marker
                        if conversation_error is None:
                            conversation_error = error
                        else:
                            _attach_retention_marker(conversation_error, marker, detail)
                        await _settle_reader_after_interrupt(reader, process.stdout)
                        raise error
                    if not stdin_settled:
                        detail = (
                            "CodeBuddy stdin close remained unverified during teardown"
                        )
                        marker = ProcessCleanupError(detail)
                        marker.retain(root, "CodeBuddy test workspace")
                        primary = (
                            conversation_error
                            if conversation_error is not None
                            else cleanup_error
                        )
                        if primary is not None:
                            _attach_retention_marker(primary, marker, detail)
                        else:
                            conversation_error = marker
                            raise marker
                    if leader_exit_code is None:
                        try:
                            exit_code = await _wait_for_leader_exit(
                                process, _FINAL_WAIT_SECONDS
                            )
                        except TimeoutError as error:
                            detail = "CodeBuddy leader did not exit after teardown"
                            marker = ProcessCleanupError(detail)
                            marker.retain(root, "CodeBuddy test workspace")
                            if conversation_error is not None:
                                # Keep the timeout in the attached marker's
                                # chain; the primary error stays primary.
                                marker.__cause__ = error
                                _attach_retention_marker(
                                    conversation_error, marker, detail
                                )
                                await _settle_reader_after_interrupt(
                                    reader, process.stdout
                                )
                                raise
                            error.add_note(detail)
                            await _settle_reader_after_interrupt(reader, process.stdout)
                            raise error from marker
                        except BaseException as error:
                            detail = "CodeBuddy final leader wait was interrupted"
                            marker = ProcessCleanupError(detail)
                            marker.retain(root, "CodeBuddy test workspace")
                            error.add_note(detail)
                            error.__cause__ = marker
                            if conversation_error is None:
                                conversation_error = error
                            else:
                                _attach_retention_marker(
                                    conversation_error, marker, detail
                                )
                            await _settle_reader_after_interrupt(reader, process.stdout)
                            raise error
                    else:
                        exit_code = leader_exit_code
                    if not reader.done():
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(reader),
                                timeout=_READER_SETTLE_SECONDS,
                            )
                        except TimeoutError as error:
                            await _settle_reader_after_interrupt(reader, process.stdout)
                            detail = "CodeBuddy stdout reader did not finish"
                            marker = ProcessCleanupError(detail)
                            marker.retain(root, "CodeBuddy test workspace")
                            marker.__cause__ = error
                            if conversation_error is not None:
                                _attach_retention_marker(
                                    conversation_error, marker, detail
                                )
                                raise
                            failure = AssertionError(detail)
                            conversation_error = failure
                            raise failure from marker
                        except BaseException as error:
                            detail = "CodeBuddy stdout reader wait was interrupted"
                            marker = ProcessCleanupError(detail)
                            marker.retain(root, "CodeBuddy test workspace")
                            error.add_note(detail)
                            error.__cause__ = marker
                            if conversation_error is None:
                                conversation_error = error
                            else:
                                _attach_retention_marker(
                                    conversation_error, marker, detail
                                )
                            await _settle_reader_after_interrupt(reader, process.stdout)
                            raise error
                    if reader.done():
                        reader.result()
                    if (
                        reader.done()
                        and conversation_error is None
                        and cleanup_error is None
                        and reader_error is None
                    ):
                        late_events: list[dict[str, Any]] = []
                        while True:
                            try:
                                queued = queue.get_nowait()
                            except asyncio.QueueEmpty:
                                break
                            if isinstance(queued, dict):
                                late_events.append(queued)
                        if _has_tool_activity(late_events):
                            failure = AssertionError(
                                "CodeBuddy emitted tool activity after the result event"
                            )
                            conversation_error = failure
                            raise failure
                    if reader_error is not None and cleanup_error is None:
                        detail = (
                            "CodeBuddy stdout reader failed during shutdown: "
                            f"{reader_error}"
                        )
                        if conversation_error is not None:
                            conversation_error.add_note(detail)
                        else:
                            raise AssertionError(detail) from reader_error
                    harness_signalled = (
                        leader_grace_expired
                        and leader_signalled
                        and not leader_exited_before_termination
                        and exit_code in {-signal.SIGTERM, -signal.SIGKILL}
                    )
                    if (
                        exit_code != 0
                        and not harness_signalled
                        and conversation_error is None
                        and cleanup_error is None
                        and reader_error is None
                    ):
                        failure = AssertionError(
                            f"CodeBuddy exited with status {exit_code}\n"
                            f"CodeBuddy {_STDERR_OMITTED}"
                        )
                        conversation_error = failure
                        raise failure
                except BaseException as final_error:
                    if cleanup_error is not None:
                        cleanup_error.add_note(
                            f"Cleanup finalization failed: {final_error}"
                        )
                        cause = cleanup_error.__cause__
                        raise cleanup_error from cause
                    if conversation_error is not None:
                        conversation_error.add_note(
                            f"Cleanup finalization failed: {final_error}"
                        )
                        cause = conversation_error.__cause__
                        raise conversation_error from cause
                    raise
            if grace_error is not None:
                raise grace_error
    return calls
