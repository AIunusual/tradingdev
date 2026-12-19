"""Offline Gemini REST adapter tests, schema checks, and stdio MCP round trip."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import traceback
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, create_autospec

import httpx
import pytest
from mcp import ClientSession
from mcp_types import CallToolResult, ListToolsResult, TextContent, Tool
from tooling.context_budget import audit_environment

from tests.e2e.gemini_client import (
    gemini_json_schema,
    gemini_thinking_config,
    run_gemini_model,
)
from tests.e2e.llm_client import ToolCall, run_direct_mcp_model
from tests.integration.mcp_harness import MCPClient, temporary_mcp_workspace
from tests.mcp.http_harness import http_plan_server
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.mcp.server import create_server

if TYPE_CHECKING:
    from tests.e2e.conversation import ModelTurn

_EMPTY_LIST_PAGE = {
    "items": [],
    "offset": 0,
    "limit": 20,
    "total": 0,
    "next_offset": None,
}
_FORBIDDEN_SCHEMA_KEYS = frozenset(
    {
        "$defs",
        "$ref",
        "$schema",
        "const",
        "discriminator",
        "exclusiveMaximum",
        "exclusiveMinimum",
        "oneOf",
        "propertyNames",
    }
)


def _mock_client(
    *, extra_tools: list[Tool] | None = None
) -> tuple[MCPClient, AsyncMock]:
    session = create_autospec(ClientSession, instance=True)
    session.list_tools.return_value = ListToolsResult(
        tools=[
            Tool(
                name="list_strategies",
                description="List strategies.",
                input_schema={"type": "object", "properties": {}},
            ),
            *(extra_tools or []),
        ]
    )
    session.call_tool.return_value = CallToolResult(
        content=[], structured_content=deepcopy(_EMPTY_LIST_PAGE)
    )
    return MCPClient(session, "Use MCP tools."), session.call_tool


def _gemini_response(
    parts: list[dict[str, Any]],
    *,
    finish_reason: str = "STOP",
    usage: dict[str, int] | None = None,
    model_version: str | None = None,
) -> httpx.Response:
    payload: dict[str, Any] = {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                "finishReason": finish_reason,
            }
        ]
    }
    if usage is not None:
        payload["usageMetadata"] = usage
    if model_version is not None:
        payload["modelVersion"] = model_version
    return httpx.Response(200, json=payload)


def _collect_schema_keys(node: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(key)
            if key == "properties" and isinstance(value, dict):
                for prop_schema in value.values():
                    found.update(_collect_schema_keys(prop_schema))
            else:
                found.update(_collect_schema_keys(value))
    elif isinstance(node, list):
        for item in node:
            found.update(_collect_schema_keys(item))
    return found


def test_gemini_schema_sanitizer_handles_all_registered_product_tools() -> None:
    async def inspect() -> list[dict[str, Any]]:
        with audit_environment() as root:
            server = create_server(WorkspacePaths(root / "workspace"))
            return [
                tool.model_dump(mode="json", by_alias=True)
                for tool in await server.list_tools()
            ]

    tools = asyncio.run(inspect())
    assert len(tools) >= 60
    by_name = {tool["name"]: gemini_json_schema(tool["inputSchema"]) for tool in tools}
    for name, cleaned in by_name.items():
        assert cleaned.get("type") == "object", name
        leaked = _collect_schema_keys(cleaned) & _FORBIDDEN_SCHEMA_KEYS
        assert not leaked, f"{name} retained unsupported Gemini schema keys: {leaked}"
        assert json.loads(json.dumps(cleaned)) == cleaned

    # Nested dictionary value schemas (e.g., parameter_descriptions) must keep
    # their inner field definitions intact after $ref inlining.
    evidence_text = json.dumps(by_name["save_research_evidence"])
    for field in ("parameter_descriptions", "label", "description", "unit"):
        assert field in evidence_text


def test_gemini_schema_sanitizer_breaks_recursive_refs_and_keeps_property_names() -> (
    None
):
    raw_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": {
            "JsonValue": {
                "anyOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"$ref": "#/$defs/JsonValue"}},
                    {
                        "type": "object",
                        "additionalProperties": {"$ref": "#/$defs/JsonValue"},
                    },
                ]
            },
            "TaggedA": {
                "type": "object",
                "properties": {"kind": {"const": "a"}},
                "required": ["kind"],
            },
            "BoundedFloat": {
                "type": "number",
                "exclusiveMinimum": 0.0,
            },
        },
        "type": "object",
        "properties": {
            "discriminator": {"type": "string", "description": "User parameter name."},
            "payload": {"$ref": "#/$defs/JsonValue", "description": "Arbitrary JSON."},
            "mapping": {
                "type": "object",
                "propertyNames": {"type": "string", "pattern": "^/"},
                "additionalProperties": {"$ref": "#/$defs/TaggedA"},
            },
            "union": {
                "oneOf": [{"$ref": "#/$defs/TaggedA"}],
                "discriminator": {"propertyName": "kind"},
            },
            "positive_int": {"type": "integer", "exclusiveMinimum": 0},
            "ratio": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "exclusiveMaximum": 1.0,
                "description": "Train ratio.",
            },
            "tighter_min": {
                "type": "number",
                "minimum": 0.0,
                "exclusiveMinimum": 0.5,
            },
            "tighter_max": {
                "type": "number",
                "maximum": 1.0,
                "exclusiveMaximum": 0.8,
            },
            "ref_with_props": {
                "$ref": "#/$defs/BoundedFloat",
                "description": "Positive float.",
                "properties": {"discriminator": {"type": "string"}},
            },
        },
    }
    cleaned = gemini_json_schema(raw_schema)
    assert not (_collect_schema_keys(cleaned) & _FORBIDDEN_SCHEMA_KEYS)
    assert "discriminator" in cleaned["properties"]
    assert cleaned["properties"]["payload"]["description"] == "Arbitrary JSON."
    assert cleaned["properties"]["mapping"]["additionalProperties"]["properties"] == {
        "kind": {"enum": ["a"]}
    }
    assert cleaned["properties"]["union"] == {
        "anyOf": [
            {
                "type": "object",
                "properties": {"kind": {"enum": ["a"]}},
                "required": ["kind"],
            }
        ]
    }
    assert cleaned["properties"]["positive_int"] == {"type": "integer", "minimum": 1}
    assert cleaned["properties"]["ratio"] == {
        "type": "number",
        "minimum": 0.0,
        "maximum": 1.0,
        "description": "Train ratio. (must be > 0.0; must be < 1.0)",
    }
    assert cleaned["properties"]["tighter_min"] == {
        "type": "number",
        "minimum": 0.5,
        "description": "(must be > 0.5)",
    }
    assert cleaned["properties"]["tighter_max"] == {
        "type": "number",
        "maximum": 0.8,
        "description": "(must be < 0.8)",
    }
    assert cleaned["properties"]["ref_with_props"] == {
        "type": "number",
        "minimum": 0.0,
        "description": "Positive float. (must be > 0.0)",
        "properties": {"discriminator": {"type": "string"}},
    }


@pytest.mark.parametrize(
    ("model_id", "effort", "expected"),
    [
        ("gemini-2.5-pro", None, None),
        ("gemini-2.5-flash", "none", {"thinkingBudget": 0, "includeThoughts": False}),
        ("gemini-2.5-pro", "minimal", {"thinkingBudget": 512, "includeThoughts": True}),
        ("gemini-2.5-pro", "128", {"thinkingBudget": 128, "includeThoughts": True}),
        ("gemini-2.5-pro", "32768", {"thinkingBudget": 32768, "includeThoughts": True}),
        (
            "gemini-2.5-flash",
            "high",
            {"thinkingBudget": 24576, "includeThoughts": True},
        ),
        (
            "gemini-3.1-pro-preview",
            "high",
            {"thinkingLevel": "HIGH", "includeThoughts": True},
        ),
        (
            "gemini-3.8-flash",
            "low",
            {"thinkingLevel": "LOW", "includeThoughts": True},
        ),
        (
            "gemini-3.8-flash",
            "high",
            {"thinkingLevel": "HIGH", "includeThoughts": True},
        ),
        (
            "gemini-3.5-flash-lite",
            "minimal",
            {"thinkingLevel": "MINIMAL", "includeThoughts": True},
        ),
        ("gemini-4-neon", "low", {"thinkingLevel": "LOW", "includeThoughts": True}),
        ("gemini-4-neon", "xhigh", {"thinkingLevel": "XHIGH", "includeThoughts": True}),
        ("gemini-4-carbon", "high", {"thinkingLevel": "HIGH", "includeThoughts": True}),
        (
            "gemini-3.5-flash-lite",
            "none",
            {"thinkingBudget": 0, "includeThoughts": False},
        ),
        (
            "gemini-3.5-flash-lite",
            "2048",
            {"thinkingBudget": 2048, "includeThoughts": True},
        ),
        ("gemini-2.5-pro", "-1", {"thinkingBudget": -1, "includeThoughts": True}),
    ],
)
def test_gemini_thinking_config_matches_model_generation(
    model_id: str, effort: str | None, expected: dict[str, Any] | None
) -> None:
    assert gemini_thinking_config(model_id, effort) == expected


@pytest.mark.parametrize(
    ("model", "effort", "expected_levels", "disallowed"),
    [
        ("gemini-4-neon", "minimal", "low, medium, high, xhigh", ()),
        ("gemini-4-neon", "none", "low, medium, high, xhigh", ()),
        ("gemini-4.0-flash", "0", "low, medium, high, xhigh", ()),
        ("gemini-4-hydrogen", "-1", "low, medium, high, xhigh", ()),
        ("models/gemini-4-carbon", "2048", "low, medium, high", ("xhigh", "minimal")),
        ("gemini-4-carbon", "xhigh", "low, medium, high", ("xhigh", "minimal")),
        ("gemini-4-carbon", "minimal", "low, medium, high", ("xhigh", "minimal")),
    ],
)
def test_gemini_4_rejects_unsupported_efforts_before_first_request(
    model: str,
    effort: str,
    expected_levels: str,
    disallowed: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError, match=expected_levels) as config_error:
        gemini_thinking_config(model, effort)
    supported_hint = str(config_error.value).rsplit("must be one of ", 1)[-1]
    for item in disallowed:
        assert item not in supported_hint

    client, _ = _mock_client()

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("No HTTP request must be sent for invalid Gemini 4 effort")

    with pytest.raises(ValueError, match=expected_levels):
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model=model,
                api_key="fixture-key",
                reasoning_effort=effort,
                timeout_seconds=5,
                transport=httpx.MockTransport(fail_if_called),
            )
        )


@pytest.mark.parametrize(
    ("model", "effort"),
    [
        ("gemini-2.5-pro", "none"),
        ("gemini-2.5-pro", "0"),
        ("gemini-2.5-pro", "1"),
        ("gemini-2.5-pro", "127"),
        ("gemini-2.5-pro", "32769"),
        ("gemini-2.5-pro", "xhigh"),
        ("models/gemini-2.5-pro-preview-05-06", "0"),
    ],
)
def test_gemini_25_pro_rejects_disabled_or_out_of_range_thinking_budgets(
    model: str,
    effort: str,
) -> None:
    with pytest.raises(ValueError, match="128"):
        gemini_thinking_config(model, effort)

    client, _ = _mock_client()

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError(
            "No HTTP request must be sent for invalid Gemini 2.5 Pro effort"
        )

    with pytest.raises(ValueError, match="128"):
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model=model,
                api_key="fixture-key",
                reasoning_effort=effort,
                timeout_seconds=5,
                transport=httpx.MockTransport(fail_if_called),
            )
        )


def test_gemini_35_rejects_xhigh_before_first_request() -> None:
    model = "gemini-3.5-flash-lite"
    expected_msg = (
        "xhigh is supported only on gemini-4-neon, gemini-4-hydrogen, and gemini-helium"
    )
    with pytest.raises(ValueError, match=expected_msg):
        gemini_thinking_config(model, "xhigh")

    client, _ = _mock_client()

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("No HTTP request must be sent for xhigh on gemini-3.5")

    with pytest.raises(ValueError, match=expected_msg):
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model=model,
                api_key="fixture-key",
                reasoning_effort="xhigh",
                timeout_seconds=5,
                transport=httpx.MockTransport(fail_if_called),
            )
        )
    with pytest.raises(ValueError, match="thinking token budget"):
        gemini_thinking_config("gemini-2.5-flash", "xhigh")


@pytest.mark.parametrize(
    ("model", "effort"),
    [
        ("gemini-3.1-pro-preview", "minimal"),
        ("gemini-3.1-pro-preview", "none"),
        ("gemini-3.1-pro-preview", "xhigh"),
        ("gemini-3.1-pro-preview", "0"),
        ("gemini-3.1-pro-preview", "2048"),
        ("models/gemini-3.1-pro", "minimal"),
    ],
)
def test_gemini_31_pro_rejects_minimal_and_unsupported_efforts(
    model: str,
    effort: str,
) -> None:
    with pytest.raises(ValueError, match="low, medium, high"):
        gemini_thinking_config(model, effort)

    client, _ = _mock_client()

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError(
            "No HTTP request must be sent for invalid Gemini 3.1 Pro effort"
        )

    with pytest.raises(ValueError, match="low, medium, high"):
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model=model,
                api_key="fixture-key",
                reasoning_effort=effort,
                timeout_seconds=5,
                transport=httpx.MockTransport(fail_if_called),
            )
        )


def test_gemini_31_pro_and_flash_lite_supported_thinking_levels() -> None:
    for level in ("low", "medium", "high"):
        assert gemini_thinking_config("gemini-3.1-pro-preview", level) == {
            "thinkingLevel": level.upper(),
            "includeThoughts": True,
        }
    assert gemini_thinking_config("gemini-3.1-flash-lite", "minimal") == {
        "thinkingLevel": "MINIMAL",
        "includeThoughts": True,
    }
    with pytest.raises(ValueError, match="xhigh"):
        gemini_thinking_config("gemini-3.1-flash-lite", "xhigh")


@pytest.mark.parametrize(
    ("model", "effort"),
    [
        ("gemini-3.8-flash", "minimal"),
        ("gemini-3.8-flash", "none"),
        ("gemini-3.8-flash", "xhigh"),
        ("gemini-3.8-flash", "0"),
        ("gemini-3.8-flash", "2048"),
        ("models/gemini-3.8-flash-001", "minimal"),
    ],
)
def test_gemini_38_flash_rejects_minimal_and_unsupported_efforts(
    model: str,
    effort: str,
) -> None:
    with pytest.raises(ValueError, match="low, medium, high"):
        gemini_thinking_config(model, effort)

    client, _ = _mock_client()

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError(
            "No HTTP request must be sent for invalid Gemini 3.8 Flash effort"
        )

    with pytest.raises(ValueError, match="low, medium, high"):
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model=model,
                api_key="fixture-key",
                reasoning_effort=effort,
                timeout_seconds=5,
                transport=httpx.MockTransport(fail_if_called),
            )
        )


def test_gemini_temperature_rejects_3_6_plus_and_allows_omitted_or_earlier() -> None:
    client, _ = _mock_client()

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("No HTTP request must be sent for ignored temperature")

    for model, temp in (
        ("gemini-3.5-flash-lite", 0.4),
        ("gemini-3.6-flash", 0.4),
        ("gemini-3.8-flash", 0.0),
        ("gemini-4-neon", 0.2),
        ("models/gemini-4-carbon", 1.0),
        ("gemini-helium", 0.3),
    ):
        with pytest.raises(ValueError, match="ignores custom temperature"):
            asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model=model,
                    api_key="fixture-key",
                    temperature=temp,
                    timeout_seconds=5,
                    transport=httpx.MockTransport(fail_if_called),
                )
            )

    observed_configs: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        observed_configs.append(json.loads(request.content)["generationConfig"])
        return _gemini_response([{"text": "ok"}])

    allowed_cases: tuple[tuple[str, float | None, dict[str, Any]], ...] = (
        ("gemini-3.5-flash-lite", None, {"seed": 42}),
        ("gemini-3.8-flash", None, {"seed": 42}),
        ("gemini-4-neon", None, {"seed": 42}),
        ("gemini-helium", None, {"seed": 42}),
        ("gemini-3-flash", 0.4, {"seed": 42, "temperature": 0.4}),
        ("gemini-2.5-flash", 0.4, {"seed": 42, "temperature": 0.4}),
    )
    for allowed_model, allowed_temp, expected in allowed_cases:
        observed_configs.clear()
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model=allowed_model,
                api_key="fixture-key",
                temperature=allowed_temp,
                timeout_seconds=5,
                transport=httpx.MockTransport(respond),
            )
        )
        assert observed_configs == [expected]


def test_gemini_logs_served_model_version_substitution_and_unverified(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client, _ = _mock_client()
    for requested, served, expected_log in (
        (
            "gemini-3.5-flash-lite",
            "models/gemini-3.5-flash-lite-001",
            (
                "requested_model=gemini-3.5-flash-lite "
                "model_version=gemini-3.5-flash-lite-001"
            ),
        ),
        (
            "gemini-2.5-pro",
            "gemini-3.8-flash",
            (
                "requested_model=gemini-2.5-pro "
                "model_version=gemini-3.8-flash (substituted)"
            ),
        ),
        (
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            (
                "requested_model=gemini-3.5-flash "
                "model_version=gemini-3.5-flash-lite (substituted)"
            ),
        ),
        (
            "gemini-3.5-flash-lite",
            None,
            "requested_model=gemini-3.5-flash-lite model_version=unverified",
        ),
    ):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model=requested,
                api_key="fixture-key",
                timeout_seconds=5,
                transport=httpx.MockTransport(
                    lambda _req, mv=served: _gemini_response(
                        [{"text": "ok"}], model_version=mv
                    )
                ),
            )
        )
        out = capsys.readouterr().out
        assert expected_log in out
        if "substituted" not in expected_log:
            assert "(substituted)" not in out


def test_gemini_requires_mcp_instructions_and_nonempty_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _mock_client()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("No HTTP request must be sent when prerequisites fail")

    with pytest.raises(AssertionError, match="GEMINI_API_KEY"):
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model="gemini-2.5-pro",
                timeout_seconds=5,
                transport=httpx.MockTransport(fail_if_called),
            )
        )

    for bad_key in (
        "secret-ai-token\ninjected",
        "Bearer secret-ai-token",
        "secret-ai-token\x00tail",
        "secret-ai-token-金鑰",
    ):
        with pytest.raises(AssertionError, match="visible ASCII") as bad_failure:
            asyncio.run(
                run_gemini_model(
                    client,
                    "Check strategies",
                    model="gemini-2.5-pro",
                    api_key=bad_key,
                    timeout_seconds=5,
                    transport=httpx.MockTransport(fail_if_called),
                )
            )
        assert "secret-ai-token" not in str(bad_failure.value)

    client.instructions = "   "
    with pytest.raises(AssertionError, match="MCP initialization instructions"):
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model="gemini-2.5-pro",
                api_key="fixture-secret-key",
                timeout_seconds=5,
                transport=httpx.MockTransport(fail_if_called),
            )
        )


def test_gemini_preserves_thought_signatures_and_batches_parallel_tool_calls() -> None:
    async def run() -> None:
        extra = Tool(
            name="get_run",
            description="Read run.",
            input_schema={
                "type": "object",
                "properties": {"run_id": {"type": "string"}},
                "required": ["run_id"],
            },
        )
        client, call_tool = _mock_client(extra_tools=[extra])
        call_tool.side_effect = [
            CallToolResult(
                content=[TextContent(type="text", text='{"items": []}')],
                structured_content={"items": []},
            ),
            CallToolResult(
                content=[TextContent(type="text", text='{"success": true}')],
                structured_content={"success": True},
            ),
            CallToolResult(
                content=[],
                structured_content={"success": True, "second_turn": True},
            ),
        ]
        observed_requests: list[dict[str, Any]] = []
        observed_calls: list[ToolCall] = []
        turns: list[ModelTurn] = []
        secret = "super-secret-gemini-key"
        first_model_parts: list[dict[str, Any]] = [
            {"text": "Internal reasoning step 1", "thought": True},
            {
                "functionCall": {
                    "id": "call-a",
                    "name": "list_strategies",
                    "args": {},
                },
                "thoughtSignature": "sig-opaque-001",
            },
            {
                "functionCall": {
                    "id": "call-b",
                    "name": "get_run",
                    "args": {"run_id": "run-1"},
                },
                "thoughtSignature": "sig-opaque-002",
            },
        ]

        def respond(request: httpx.Request) -> httpx.Response:
            assert request.headers["x-goog-api-key"] == secret
            assert secret not in str(request.url)
            assert str(request.url) == (
                "https://generativelanguage.googleapis.com/v1beta/"
                "models/gemini-3.1-pro-preview:generateContent"
            )
            body = json.loads(request.content)
            observed_requests.append(body)
            step = len(observed_requests)
            if step == 1:
                return _gemini_response(
                    first_model_parts,
                    usage={
                        "promptTokenCount": 100,
                        "candidatesTokenCount": 25,
                        "thoughtsTokenCount": 40,
                    },
                )
            if step == 2:
                return _gemini_response(
                    [
                        {"text": "Hidden turn-1 thought", "thought": True},
                        {"text": "第一回合完成", "thoughtSignature": "sig-text-1"},
                    ]
                )
            if step == 3:
                return _gemini_response(
                    [
                        {
                            "functionCall": {
                                "name": "get_run",
                                "args": {"run_id": "run-2"},
                            },
                            "thoughtSignature": "sig-turn-2",
                        }
                    ]
                )
            return _gemini_response([{"text": "全部完成"}])

        async def user_reply(turn: ModelTurn) -> str | None:
            turns.append(turn)
            if turn.number == 1:
                assert turn.text == "第一回合完成"
                assert "Hidden" not in turn.text
                assert [c.name for c in turn.calls] == ["list_strategies", "get_run"]
                return "請繼續查 run-2"
            assert turn.number == 2
            assert turn.text == "全部完成"
            assert [c.name for c in turn.calls] == ["get_run"]
            return None

        calls = await run_gemini_model(
            client,
            "請先列出策略並查 run-1",
            model="models/gemini-3.1-pro-preview",
            api_key=secret,
            timeout_seconds=10,
            temperature=0.2,
            reasoning_effort="high",
            transport=httpx.MockTransport(respond),
            user_reply=user_reply,
            on_tool_call=observed_calls.append,
        )

        assert len(calls) == 3
        assert observed_calls == calls
        assert len(turns) == 2
        second_contents = observed_requests[1]["contents"]
        assert second_contents[0] == {
            "role": "user",
            "parts": [{"text": "請先列出策略並查 run-1"}],
        }
        # Model turn must preserve thought blocks and thoughtSignature verbatim.
        assert second_contents[1] == {"role": "model", "parts": first_model_parts}
        # Parallel tool calls must return in a single batched user message.
        assert second_contents[2] == {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call-a",
                        "name": "list_strategies",
                        "response": {
                            "structuredContent": {"items": []},
                            "isError": False,
                            "resultType": "complete",
                            "_meta": None,
                        },
                    }
                },
                {
                    "functionResponse": {
                        "id": "call-b",
                        "name": "get_run",
                        "response": {
                            "structuredContent": {"success": True},
                            "isError": False,
                            "resultType": "complete",
                            "_meta": None,
                        },
                    }
                },
            ],
        }
        assert observed_requests[0]["generationConfig"] == {
            "seed": 42,
            "temperature": 0.2,
            "thinkingConfig": {"thinkingLevel": "HIGH", "includeThoughts": True},
        }

    asyncio.run(run())


def test_gemini_http_error_redacts_api_key() -> None:
    client, _ = _mock_client()
    secret = "secret-ai-studio-token-999"

    def respond_json(request: httpx.Request) -> httpx.Response:
        prefix = f"Permission denied for key {secret} "
        padding = "x" * (1180 - len(prefix))
        return httpx.Response(
            403,
            json={"error": {"message": f"{prefix}{padding}{secret}"}},
            request=request,
        )

    with pytest.raises(httpx.HTTPStatusError) as failure:
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model="gemini-2.5-pro",
                api_key=secret,
                timeout_seconds=5,
                transport=httpx.MockTransport(respond_json),
            )
        )
    assert secret not in str(failure.value)
    assert "secret-ai-studio" not in str(failure.value)
    assert "[REDACTED]" in str(failure.value)

    escaped_secret = 'secret\\key"with/escapes'

    def respond_json_escaped(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            headers={"content-type": "application/json"},
            content=(
                b'{"error": {"message": "bad key: secret\\\\key\\u0022with/escapes"}}'
            ),
            request=request,
        )

    with pytest.raises(httpx.HTTPStatusError) as escaped_failure:
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model="gemini-3.5-flash-lite",
                api_key=escaped_secret,
                timeout_seconds=5,
                transport=httpx.MockTransport(respond_json_escaped),
            )
        )
    escaped_msg = str(escaped_failure.value)
    assert escaped_secret not in escaped_msg
    assert r"secret\\key\u0022with/escapes" not in escaped_msg
    assert "bad key: [REDACTED]" in escaped_msg

    def respond_plain_text(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            text=f"Permission denied for key {secret}",
            request=request,
        )

    with pytest.raises(httpx.HTTPStatusError) as text_failure:
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=5,
                transport=httpx.MockTransport(respond_plain_text),
            )
        )
    text_msg = str(text_failure.value)
    assert secret not in text_msg
    assert "Permission denied" not in text_msg
    assert "<non-JSON error body omitted" in text_msg

    def respond_redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": f"https://redirect.example/callback?key={secret}"},
            request=request,
        )

    with pytest.raises(httpx.HTTPStatusError) as redirect_failure:
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=5,
                transport=httpx.MockTransport(respond_redirect),
            )
        )
    assert redirect_failure.value.__cause__ is None
    formatted_trace = "".join(traceback.format_exception(redirect_failure.value))
    assert secret not in formatted_trace
    assert "[REDACTED]" in formatted_trace


@pytest.mark.parametrize(
    ("parts", "finish_reason", "match"),
    [
        (
            [{"functionCall": {"name": "get_strategy", "args": {}}}],
            "STOP",
            "get_strategy",
        ),
        ([{"text": "Truncated"}], "MAX_TOKENS", "MAX_TOKENS"),
        (
            [
                {"functionCall": {"id": "dup", "name": "list_strategies", "args": {}}},
                {"functionCall": {"id": "dup", "name": "list_strategies", "args": {}}},
            ],
            "STOP",
            "dup",
        ),
    ],
)
def test_gemini_rejects_out_of_scope_or_malformed_responses_without_side_effects(
    parts: list[dict[str, Any]], finish_reason: str, match: str
) -> None:
    extra = Tool(
        name="get_strategy",
        description="Outside scope.",
        input_schema={"type": "object", "properties": {}},
    )
    client, call_tool = _mock_client(extra_tools=[extra])

    def respond(request: httpx.Request) -> httpx.Response:
        return _gemini_response(parts, finish_reason=finish_reason)

    with pytest.raises(AssertionError, match=match):
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model="gemini-2.5-pro",
                api_key="fixture-key",
                timeout_seconds=5,
                tool_names=["list_strategies"],
                transport=httpx.MockTransport(respond),
            )
        )
    call_tool.assert_not_awaited()


def test_gemini_enforces_max_tool_calls_and_max_turns() -> None:
    client, call_tool = _mock_client()

    def respond_tool_calls(request: httpx.Request) -> httpx.Response:
        return _gemini_response(
            [
                {"functionCall": {"id": "c1", "name": "list_strategies", "args": {}}},
                {"functionCall": {"id": "c2", "name": "list_strategies", "args": {}}},
            ]
        )

    with pytest.raises(AssertionError, match="exceeded 1 MCP tool calls"):
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model="gemini-2.5-pro",
                api_key="fixture-key",
                timeout_seconds=5,
                max_tool_calls=1,
                transport=httpx.MockTransport(respond_tool_calls),
            )
        )
    call_tool.assert_not_awaited()

    def respond_text(request: httpx.Request) -> httpx.Response:
        return _gemini_response([{"text": "Need more input."}])

    async def always_reply(_turn: ModelTurn) -> str | None:
        return "繼續"

    with pytest.raises(AssertionError, match="exceeded 1 conversation turns"):
        asyncio.run(
            run_gemini_model(
                client,
                "Start",
                model="gemini-2.5-pro",
                api_key="fixture-key",
                timeout_seconds=5,
                max_turns=1,
                user_reply=always_reply,
                transport=httpx.MockTransport(respond_text),
            )
        )


def test_gemini_timeout_reports_stage_and_recent_tool_results() -> None:
    client, _ = _mock_client()
    step = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            return _gemini_response(
                [{"functionCall": {"name": "list_strategies", "args": {}}}]
            )
        raise httpx.ReadTimeout("simulated read timeout", request=request)

    with pytest.raises(AssertionError) as failure:
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model="gemini-2.5-pro",
                api_key="fixture-key",
                timeout_seconds=5,
                transport=httpx.MockTransport(respond),
            )
        )
    message = str(failure.value)
    assert "Gemini model exceeded 5s after 1 MCP calls" in message
    assert "stage: model round 2" in message
    assert "recent tool results: list_strategies:" in message


def test_gemini_handles_omitted_args_and_rejects_non_dict_args() -> None:
    client, call_tool = _mock_client()
    step = 0

    def respond_omitted(request: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            return _gemini_response([{"functionCall": {"name": "list_strategies"}}])
        return _gemini_response([{"text": "Done."}])

    calls = asyncio.run(
        run_gemini_model(
            client,
            "List",
            model="gemini-2.5-pro",
            api_key="fixture-key",
            timeout_seconds=5,
            transport=httpx.MockTransport(respond_omitted),
        )
    )
    assert len(calls) == 1 and calls[0].arguments == {}
    call_tool.assert_awaited_once_with("list_strategies", {})

    call_tool.reset_mock()

    def respond_bad_args(request: httpx.Request) -> httpx.Response:
        return _gemini_response(
            [{"functionCall": {"name": "list_strategies", "args": "[]"}}]
        )

    with pytest.raises(AssertionError):
        asyncio.run(
            run_gemini_model(
                client,
                "List",
                model="gemini-2.5-pro",
                api_key="fixture-key",
                timeout_seconds=5,
                transport=httpx.MockTransport(respond_bad_args),
            )
        )
    call_tool.assert_not_awaited()


def test_direct_mcp_model_rejects_unsupported_provider() -> None:
    client, _ = _mock_client()
    fake_config = SimpleNamespace(
        getoption=lambda name: {
            "llm_provider": "codex",
            "llm_model": "gpt-6.1-sol",
            "llm_timeout": 30.0,
            "llm_reasoning_effort": "high",
            "llm_temperature": None,
        }[name]
    )
    with pytest.raises(AssertionError, match="Unsupported direct MCP model provider"):
        asyncio.run(
            run_direct_mcp_model(
                client,
                "Check strategies",
                fake_config,  # type: ignore[arg-type]
            )
        )


@pytest.mark.integration
def test_gemini_client_round_trips_against_real_stdio_mcp_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-mock-transport-key")
    with temporary_mcp_workspace() as workspace:

        async def run() -> list[ToolCall]:
            step = 0

            def respond(request: httpx.Request) -> httpx.Response:
                nonlocal step
                step += 1
                if step == 1:
                    return _gemini_response(
                        [
                            {
                                "functionCall": {
                                    "name": "list_strategies",
                                    "args": {"kind": "bundled"},
                                },
                                "thoughtSignature": "sig-real-mcp",
                            }
                        ]
                    )
                body = json.loads(request.content)
                tool_turn = body["contents"][-1]["parts"][0]["functionResponse"]
                assert tool_turn["name"] == "list_strategies"
                items = tool_turn["response"]["structuredContent"]["items"]
                assert any(item["strategy_id"] == "kd_crossover" for item in items)
                return _gemini_response([{"text": "已取得內建策略清單。"}])

            fake_config = SimpleNamespace(
                getoption=lambda name: {
                    "llm_provider": "gemini",
                    "llm_model": "gemini-2.5-flash",
                    "llm_timeout": 30.0,
                    "llm_reasoning_effort": "low",
                    "llm_temperature": 0.0,
                    "gemini_base_url": "https://generativelanguage.googleapis.com/v1beta",
                }[name]
            )
            async with workspace.connect() as client:
                return await run_direct_mcp_model(
                    client,
                    "請列出內建策略",
                    fake_config,  # type: ignore[arg-type]
                    transport=httpx.MockTransport(respond),
                )

        calls = asyncio.run(run())
        assert len(calls) == 1
        assert calls[0].name == "list_strategies"
        assert calls[0].arguments == {"kind": "bundled"}
        assert any(
            item["strategy_id"] == "kd_crossover" for item in calls[0].result["items"]
        )


@pytest.mark.integration
def test_gemini_client_receives_real_mcp_schema_errors_and_repairs_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-mock-transport-key")
    with temporary_mcp_workspace() as workspace:
        step = 0

        async def run() -> list[ToolCall]:
            def respond(request: httpx.Request) -> httpx.Response:
                nonlocal step
                step += 1
                if step == 1:
                    return _gemini_response(
                        [
                            {
                                "functionCall": {
                                    "id": "list",
                                    "name": "list_strategies",
                                    "args": {"kind": "bundled"},
                                }
                            },
                            {
                                "functionCall": {
                                    "id": "semantic-missing",
                                    "name": "get_strategy",
                                    "args": {"strategy_id": "missing_strategy"},
                                }
                            },
                            {
                                "functionCall": {
                                    "id": "unknown-key",
                                    "name": "get_strategy",
                                    "args": {
                                        "strategy_id": "kd_crossover",
                                        "strateg_id": "typo",
                                    },
                                }
                            },
                            {
                                "functionCall": {
                                    "id": "missing-required",
                                    "name": "get_strategy",
                                    "args": {},
                                }
                            },
                        ]
                    )
                if step == 2:
                    body = json.loads(request.content)
                    user_turn = body["contents"][-1]
                    assert user_turn["role"] == "user"
                    parts = user_turn["parts"]
                    assert [p["functionResponse"]["id"] for p in parts] == [
                        "list",
                        "semantic-missing",
                        "unknown-key",
                        "missing-required",
                    ]
                    by_id = {
                        p["functionResponse"]["id"]: p["functionResponse"]["response"]
                        for p in parts
                    }

                    listed = by_id["list"]
                    assert listed["isError"] is False
                    assert any(
                        item["strategy_id"] == "kd_crossover"
                        for item in listed["structuredContent"]["items"]
                    )

                    semantic = by_id["semantic-missing"]
                    assert semantic["isError"] is False
                    semantic_result = semantic["structuredContent"]["result"]
                    assert semantic_result["success"] is False
                    assert "missing_strategy" in semantic_result["error"]

                    unknown_key = by_id["unknown-key"]
                    assert unknown_key["isError"] is True
                    assert any(
                        "Unknown arguments for get_strategy: strateg_id"
                        in item.get("text", "")
                        for item in unknown_key["content"]
                    )

                    missing_req = by_id["missing-required"]
                    assert missing_req["isError"] is True
                    assert any(
                        "strategy_id" in item.get("text", "")
                        for item in missing_req["content"]
                    )

                    return _gemini_response(
                        [
                            {
                                "functionCall": {
                                    "id": "repaired",
                                    "name": "get_strategy",
                                    "args": {"strategy_id": "kd_crossover"},
                                }
                            }
                        ]
                    )

                assert step == 3
                body = json.loads(request.content)
                repaired_parts = body["contents"][-1]["parts"]
                assert len(repaired_parts) == 1
                repaired_fr = repaired_parts[0]["functionResponse"]
                assert repaired_fr["id"] == "repaired"
                repaired_resp = repaired_fr["response"]
                assert repaired_resp["isError"] is False
                result = repaired_resp["structuredContent"]["result"]
                assert result["success"] is True
                assert result["strategy_id"] == "kd_crossover"
                assert result["source_code"]
                return _gemini_response([{"text": "已修復參數並讀取策略。"}])

            fake_config = SimpleNamespace(
                getoption=lambda name: {
                    "llm_provider": "gemini",
                    "llm_model": "gemini-3.5-flash-lite",
                    "llm_timeout": 30.0,
                    "llm_reasoning_effort": "low",
                    "llm_temperature": None,
                    "gemini_base_url": "https://generativelanguage.googleapis.com/v1beta",
                }[name]
            )
            async with workspace.connect() as client:
                return await run_direct_mcp_model(
                    client,
                    "請讀取內建策略",
                    fake_config,  # type: ignore[arg-type]
                    transport=httpx.MockTransport(respond),
                )

        calls = asyncio.run(run())
        assert step == 3
        assert len(calls) == 5
        assert calls[2].result["success"] is False
        assert (
            "Unknown arguments for get_strategy: strateg_id" in calls[2].result["error"]
        )
        assert calls[2].result["mcp_result"]["isError"] is True
        assert calls[3].result["success"] is False
        assert "strategy_id" in calls[3].result["error"]
        assert calls[3].result["mcp_result"]["isError"] is True
        assert calls[-1].arguments == {"strategy_id": "kd_crossover"}
        assert calls[-1].result["success"] is True


def test_gemini_429_rate_limit_retries_same_round_without_replaying_mcp_calls(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client, call_tool = _mock_client()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("tests.e2e.gemini_client.asyncio.sleep", fake_sleep)

    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return _gemini_response(
                [{"functionCall": {"name": "list_strategies", "args": {}}}]
            )
        if len(requests) == 2:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "message": ("Quota exceeded.\nPlease retry in 32.076202994s."),
                        "status": "RESOURCE_EXHAUSTED",
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [
                                    {
                                        "quotaId": (
                                            "GenerateContentInputTokens"
                                            "PerModelPerMinute-FreeTier"
                                        ),
                                        "description": (
                                            "Input tokens per minute limit exceeded."
                                        ),
                                    }
                                ],
                            },
                            {
                                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                "retryDelay": "32s",
                            },
                        ],
                    }
                },
                request=request,
            )
        return _gemini_response([{"text": "完成"}])

    calls = asyncio.run(
        run_gemini_model(
            client,
            "列出策略",
            model="gemini-3.5-flash-lite",
            api_key="test-key",
            timeout_seconds=120,
            transport=httpx.MockTransport(respond),
        )
    )

    assert len(calls) == 1
    assert call_tool.await_count == 1
    assert len(requests) == 3
    assert sleeps == [pytest.approx(32.076202994 + 0.5, rel=1e-4)]

    stdout = capsys.readouterr().out
    assert "waiting 32.6s before retry 1/6" in stdout
    assert "model round 3" not in stdout
    assert stdout.count("model round 2: request_chars=") == 1


def test_gemini_429_retry_delay_uses_retry_after_and_exponential_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_sleep(delay: float, recorded: list[float]) -> None:
        recorded.append(delay)

    # 1) Numeric Retry-After header
    numeric_sleeps: list[float] = []
    monkeypatch.setattr(
        "tests.e2e.gemini_client.asyncio.sleep",
        lambda delay: fake_sleep(delay, numeric_sleeps),
    )
    numeric_calls = 0

    def respond_numeric(request: httpx.Request) -> httpx.Response:
        nonlocal numeric_calls
        numeric_calls += 1
        if numeric_calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "4"},
                json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}},
                request=request,
            )
        return _gemini_response([{"text": "ok"}])

    client, _ = _mock_client()
    asyncio.run(
        run_gemini_model(
            client,
            "check",
            model="gemini-3.5-flash-lite",
            api_key="test-key",
            timeout_seconds=60,
            transport=httpx.MockTransport(respond_numeric),
        )
    )
    assert numeric_sleeps == [pytest.approx(4.5)]

    # 2) HTTP-date Retry-After header with frozen clock
    date_sleeps: list[float] = []
    monkeypatch.setattr(
        "tests.e2e.gemini_client.asyncio.sleep",
        lambda delay: fake_sleep(delay, date_sleeps),
    )
    fixed_now = datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC)
    # The parser only calls datetime.now(UTC); freeze it for an exact delay.
    monkeypatch.setattr(
        "tests.e2e.gemini_client.datetime",
        SimpleNamespace(now=lambda tz=None: fixed_now),
    )
    date_calls = 0
    retry_at = fixed_now + timedelta(seconds=6)
    retry_header = format_datetime(retry_at, usegmt=True)

    def respond_date(request: httpx.Request) -> httpx.Response:
        nonlocal date_calls
        date_calls += 1
        if date_calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": retry_header},
                text="rate limited",
                request=request,
            )
        return _gemini_response([{"text": "ok"}])

    asyncio.run(
        run_gemini_model(
            client,
            "check",
            model="gemini-3.5-flash-lite",
            api_key="test-key",
            timeout_seconds=60,
            transport=httpx.MockTransport(respond_date),
        )
    )
    assert date_sleeps == [pytest.approx(6.5)]

    # 3) Generic 429 body with no delay hint -> exponential backoff 5.0, 10.0
    fallback_sleeps: list[float] = []
    monkeypatch.setattr(
        "tests.e2e.gemini_client.asyncio.sleep",
        lambda delay: fake_sleep(delay, fallback_sleeps),
    )
    fallback_calls = 0

    def respond_fallback(request: httpx.Request) -> httpx.Response:
        nonlocal fallback_calls
        fallback_calls += 1
        if fallback_calls <= 2:
            return httpx.Response(
                429,
                json={"error": {"code": 429, "message": "Rate limit exceeded"}},
                request=request,
            )
        return _gemini_response([{"text": "ok"}])

    asyncio.run(
        run_gemini_model(
            client,
            "check",
            model="gemini-3.5-flash-lite",
            api_key="test-key",
            timeout_seconds=60,
            transport=httpx.MockTransport(respond_fallback),
        )
    )
    assert fallback_sleeps == [5.0, 10.0]


@pytest.mark.parametrize(
    "payload",
    [
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded for key secret-ai-studio-token-999",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": (
                                    "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
                                ),
                                "description": "Requests per day exceeded.",
                            }
                        ],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "10s",
                    },
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded for key secret-ai-studio-token-999",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": (
                                    "GenerateContentInputTokens"
                                    "PerModelPerMinute-FreeTier"
                                ),
                                "quotaValue": "0",
                            }
                        ],
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded for key secret-ai-studio-token-999",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": (
                                    "GenerateContentInputTokens"
                                    "PerModelPerMinute-FreeTier"
                                ),
                                "quotaValue": 0,
                            }
                        ],
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for metric, limit: 0, "
                    "key secret-ai-studio-token-999"
                ),
            }
        },
    ],
)
def test_gemini_429_non_retryable_quota_fails_immediately_with_redaction(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
) -> None:
    client, _ = _mock_client()
    secret = "secret-ai-studio-token-999"
    sleeps: list[float] = []
    requests = 0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("tests.e2e.gemini_client.asyncio.sleep", fake_sleep)

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(429, json=payload, request=request)

    with pytest.raises(httpx.HTTPStatusError) as failure:
        asyncio.run(
            run_gemini_model(
                client,
                "Check strategies",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=60,
                transport=httpx.MockTransport(respond),
            )
        )

    assert requests == 1
    assert sleeps == []
    assert secret not in str(failure.value)
    assert "[REDACTED]" in str(failure.value)


def test_gemini_429_structured_per_minute_quota_overrides_incidental_daily_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _mock_client()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("tests.e2e.gemini_client.asyncio.sleep", fake_sleep)

    requests = 0

    def respond_structured_per_minute(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if requests == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "message": (
                            "Quota exceeded (see per day and per minute limits); "
                            "please retry in 2s"
                        ),
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [
                                    {
                                        "quotaId": (
                                            "GenerateContentInputTokens"
                                            "PerModelPerMinute-FreeTier"
                                        ),
                                        "description": (
                                            "Input tokens per minute exceeded"
                                        ),
                                        "quotaValue": "250000",
                                    }
                                ],
                            },
                            {
                                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                "retryDelay": "2s",
                            },
                        ],
                    }
                },
                request=request,
            )
        return _gemini_response([{"text": "recovered"}])

    calls = asyncio.run(
        run_gemini_model(
            client,
            "Check",
            model="gemini-3.5-flash-lite",
            api_key="test-key",
            timeout_seconds=60,
            transport=httpx.MockTransport(respond_structured_per_minute),
        )
    )
    assert calls == []
    assert requests == 2
    assert sleeps == [pytest.approx(2.5)]

    # Malformed QuotaFailure without identifying fields falls back to message.
    sleeps.clear()
    fallback_requests = 0

    def respond_malformed_details(request: httpx.Request) -> httpx.Response:
        nonlocal fallback_requests
        fallback_requests += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "message": "Requests per day exceeded",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [{}],
                        }
                    ],
                }
            },
            request=request,
        )

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=60,
                transport=httpx.MockTransport(respond_malformed_details),
            )
        )
    assert fallback_requests == 1
    assert sleeps == []

    # Inconclusive QuotaFailure (no positive quotaValue or no interval) still honors
    # message-based `limit: 0`.
    for inconclusive_violation in (
        {"quotaMetric": "generativelanguage.googleapis.com/generate_content_requests"},
        {"quotaId": "GenerateContentInputTokensPerModelPerMinute-FreeTier"},
    ):
        sleeps.clear()
        inconclusive_requests = 0

        def respond_inconclusive(
            request: httpx.Request, violation: dict[str, Any] = inconclusive_violation
        ) -> httpx.Response:
            nonlocal inconclusive_requests
            inconclusive_requests += 1
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "message": "Quota exceeded, limit: 0; please retry in 2s",
                        "details": [
                            {
                                "@type": (
                                    "type.googleapis.com/google.rpc.QuotaFailure"
                                ),
                                "violations": [violation],
                            },
                            {
                                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                "retryDelay": "2s",
                            },
                        ],
                    }
                },
                request=request,
            )

        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model="gemini-3.5-flash-lite",
                    api_key="test-key",
                    timeout_seconds=60,
                    transport=httpx.MockTransport(respond_inconclusive),
                )
            )
        assert inconclusive_requests == 1
        assert sleeps == []

    # Scoped limit: 0 checks: fail fast whenever ANY limit: 0 entry cannot be matched
    # exclusively to a confirmed positive structured violation.
    for fail_payload in (
        # Multi-violation (one positive m1, one missing quotaValue m2) on separate lines
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for metric: m1, limit: 250000\n"
                    "Quota exceeded for metric: m2, limit: 0; please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            },
                            {"quotaMetric": "m2"},
                        ],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "2s",
                    },
                ],
            }
        },
        # Multi-violation on the same comma-separated line
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for m1, limit: 250000, m2, limit: 0; "
                    "please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            },
                            {"quotaMetric": "m2"},
                        ],
                    }
                ],
            }
        },
        # Generic unattributed limit: 0 alongside positive violation m1
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded, limit: 0; please retry in 2s",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        # Prefix collision: m10 must not match positive violation m1
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for metric: m10, limit: 0; please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        # Conflicting violations for the same metric m1 (one positive, one missing)
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for metric: m1, limit: 0; please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            },
                            {"quotaMetric": "m1"},
                        ],
                    }
                ],
            }
        },
        # Single comma-separated line: positive m1 then unattributed unlisted limit: 0
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for m1, limit: 250000, m_unlisted, limit: 0; "
                    "please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        # Single scope naming both positive m1 and non-positive m2 alongside limit: 0
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for m1 or m2, limit: 0; please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": 250000,
                            },
                            {"quotaMetric": "m2", "quotaValue": "bad-number"},
                        ],
                    }
                ],
            }
        },
        # Non-dict details / non-list violations / non-dict violation / per_day metric
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded; please retry in 2s",
                "details": [
                    "not-a-dict",
                    {"@type": 123, "violations": []},
                    {"@type": "type.googleapis.com/google.rpc.Other", "violations": []},
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": "not-a-list",
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            "not-a-dict",
                            {
                                "quotaMetric": "requests_per_day",
                                "quotaValue": True,
                            },
                        ],
                    },
                ],
            }
        },
        # quotaId per_day and quotaMetric perDay variants
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "requests_per_day"},
                        ],
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaMetric": "requestsPerDay"},
                        ],
                    }
                ],
            }
        },
        # Negative quotaValue & string "0.0" without limit: 0 in message fail fast
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded; please retry in 2s",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerSecond",
                                "quotaMetric": "m_neg",
                                "description": "Limit per second",
                                "quotaValue": -5,
                            }
                        ],
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded; please retry in 2s",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "m_zstr",
                                "quotaValue": "0.0",
                            }
                        ],
                    }
                ],
            }
        },
        # Whitespace/unparseable string quotaValue with limit: 0 fail fast
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded, limit: 0; please retry in 2s",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "   ",
                                "quotaMetric": "m_ws",
                                "description": "Other window",
                                "quotaValue": "   ",
                            },
                            {
                                "quotaId": "   ",
                                "quotaMetric": "m_bad",
                                "quotaValue": "bad-number",
                            },
                        ],
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "m_zero", "quotaValue": 0.0},
                        ],
                    }
                ],
            }
        },
        # Oversized negative integer must fail fast without float OverflowError
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded; please retry in 2s",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m_huge_neg",
                                "quotaValue": -(10**309),
                            }
                        ],
                    }
                ],
            }
        },
        # Non-token identifier ("custom:quota") with unattributed limit: 0 clause
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for other:quota, limit: 0; please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "custom:quota",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        # Description per day / zero limit in description
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaMetric": "m1",
                                "description": "Requests per day exceeded",
                            }
                        ],
                    }
                ],
            }
        },
        # Unlisted second quota after colon metadata is still caught
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for metric: m1, model: gemini-3.5-flash-lite, "
                    "m2, limit: 0; please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        # Unlisted second quota grouped with positive m1 in the same limit: 0 clause
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for metric m1 and m2, limit: 0; please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded for m1 and m2, limit: 0; please retry in 2s",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaMetric": "m1",
                                "description": "Free tier limit: 0",
                            }
                        ],
                    }
                ],
            }
        },
    ):
        sleeps.clear()
        scoped_fail_requests = 0

        def respond_scoped_fail(
            request: httpx.Request, body: dict[str, Any] = fail_payload
        ) -> httpx.Response:
            nonlocal scoped_fail_requests
            scoped_fail_requests += 1
            return httpx.Response(429, json=body, request=request)

        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model="gemini-3.5-flash-lite",
                    api_key="test-key",
                    timeout_seconds=60,
                    transport=httpx.MockTransport(respond_scoped_fail),
                )
            )
        assert scoped_fail_requests == 1
        assert sleeps == []

    # When limit: 0 is scoped to the exact positive per-minute quota OR message has a
    # non-zero limit (limit: 0.5), retry succeeds.
    for retry_payload in (
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for metric: m1, limit: 0; please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        # Oversized positive integer & string integer do not trigger float OverflowError
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded; please retry in 2s",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m_huge",
                                "quotaValue": 10**309,
                            }
                        ],
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded; please retry in 2s",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m_huge_str",
                                "quotaValue": "1" + "0" * 309,
                            }
                        ],
                    }
                ],
            }
        },
        # Non-token identifier ("custom:quota") matches its own limit: 0 clause
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for metric: custom:quota, limit: 0; "
                    "please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "custom:quota",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        # Metadata key/value ("model: ...") after metric does not trigger unlisted quota
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for metric: m1, model: gemini-3.5-flash-lite, "
                    "limit: 0; please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for free tier, metric: m1, and "
                    "model: gemini-3.5-flash-lite, limit: 0; please retry in 2s"
                ),
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded, limit: 0.5; please retry in 2s",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "InputTokensPerMinute",
                                "quotaMetric": "m1",
                                "quotaValue": "250000",
                            }
                        ],
                    }
                ],
            }
        },
    ):
        sleeps.clear()
        scoped_retry_requests = 0

        def respond_scoped_retry(
            request: httpx.Request, body: dict[str, Any] = retry_payload
        ) -> httpx.Response:
            nonlocal scoped_retry_requests
            scoped_retry_requests += 1
            if scoped_retry_requests == 1:
                return httpx.Response(429, json=body, request=request)
            return _gemini_response([{"text": "recovered"}])

        recovered = asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=60,
                transport=httpx.MockTransport(respond_scoped_retry),
            )
        )
        assert recovered == []
        assert scoped_retry_requests == 2
        assert sleeps == [pytest.approx(2.5)]


def test_gemini_429_skips_retry_when_delay_exceeds_remaining_timeout_or_max_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _mock_client()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("tests.e2e.gemini_client.asyncio.sleep", fake_sleep)

    # Subcase A: delay exceeds remaining timeout
    timeout_calls = 0

    def respond_long_delay(request: httpx.Request) -> httpx.Response:
        nonlocal timeout_calls
        timeout_calls += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "message": "Rate limited",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "32s",
                        }
                    ],
                }
            },
            request=request,
        )

    with pytest.raises(httpx.HTTPStatusError, match="rate-limit retry skipped"):
        asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=10,
                transport=httpx.MockTransport(respond_long_delay),
            )
        )
    assert timeout_calls == 1
    assert sleeps == []

    # Subcase B: consecutive 429s with Retry-After: 0 exceed max retries (6 retries)
    max_retry_calls = 0

    def respond_always_429(request: httpx.Request) -> httpx.Response:
        nonlocal max_retry_calls
        max_retry_calls += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "0"},
            json={"error": {"code": 429, "message": "Rate limited"}},
            request=request,
        )

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=60,
                transport=httpx.MockTransport(respond_always_429),
            )
        )
    assert max_retry_calls == 7
    assert sleeps == [0.0] * 6

    # Subcase C: HTTP 500 does not retry
    sleeps.clear()
    err_500_calls = 0

    def respond_500(request: httpx.Request) -> httpx.Response:
        nonlocal err_500_calls
        err_500_calls += 1
        return httpx.Response(500, text="Internal error", request=request)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=60,
                transport=httpx.MockTransport(respond_500),
            )
        )
    assert err_500_calls == 1
    assert sleeps == []


@pytest.mark.parametrize("bad_parts", [{}, "", False, 0])
def test_gemini_rejects_falsy_non_list_parts_and_accepts_null_or_omitted_parts(
    bad_parts: Any,
) -> None:
    client, _ = _mock_client()
    callback_called = False

    async def unexpected_reply(turn: ModelTurn) -> str | None:
        nonlocal callback_called
        callback_called = True
        return None

    def respond_bad(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": bad_parts},
                        "finishReason": "STOP",
                    }
                ]
            },
            request=request,
        )

    with pytest.raises(AssertionError):
        asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=5,
                transport=httpx.MockTransport(respond_bad),
                user_reply=unexpected_reply,
            )
        )
    assert not callback_called

    for empty_content in ({"role": "model"}, {"role": "model", "parts": None}):
        calls = asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=5,
                transport=httpx.MockTransport(
                    lambda req, c=empty_content: httpx.Response(
                        200,
                        json={"candidates": [{"content": c, "finishReason": "STOP"}]},
                        request=req,
                    )
                ),
            )
        )
        assert calls == []


def test_gemini_disables_env_proxies_for_loopback_http_and_keeps_https_proxy_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _mock_client()
    observed_trust_env: list[tuple[str, bool]] = []
    real_async_client = httpx.AsyncClient

    def spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        observed_trust_env.append((current_url, bool(kwargs.get("trust_env"))))
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr("tests.e2e.gemini_client.httpx.AsyncClient", spy_client)

    monkeypatch.setenv("GEMINI_API_KEY", "live-secret-must-not-be-sent")
    cases = [
        ("https://generativelanguage.googleapis.com/v1beta", True),
        ("HTTPS://generativelanguage.googleapis.com/v1beta", True),
        ("http://127.0.0.1:8080/v1beta", False),
        ("HTTP://127.0.0.1:8080/v1beta", False),
        ("http://localhost:8080/v1beta", False),
        ("http://[::1]:8080/v1beta", False),
    ]
    for current_url, is_https in cases:
        asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                base_url=current_url,
                api_key="test-key" if is_https else None,
                timeout_seconds=5,
                transport=httpx.MockTransport(
                    lambda _req: _gemini_response([{"text": "ok"}])
                ),
            )
        )
    assert observed_trust_env == cases

    with pytest.raises(AssertionError, match="plaintext loopback HTTP"):
        asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                base_url="http://127.0.0.1:8080/v1beta",
                api_key="explicit-key",
                timeout_seconds=5,
                transport=httpx.MockTransport(
                    lambda _req: _gemini_response([{"text": "should-not-send"}])
                ),
            )
        )

    # End-to-end check with no custom transport and a dead HTTP_PROXY:
    # loopback HTTP must connect directly and never route x-goog-api-key via proxy.
    monkeypatch.setattr("tests.e2e.gemini_client.httpx.AsyncClient", real_async_client)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    async def exercise_loopback() -> None:
        received_headers: list[str] = []
        body_bytes = json.dumps(
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "direct"}]},
                        "finishReason": "STOP",
                    }
                ]
            }
        ).encode("utf-8")

        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                header_block = await reader.readuntil(b"\r\n\r\n")
                text = header_block.decode("latin-1")
                received_headers.append(text)
                content_len = 0
                for line in text.splitlines():
                    if line.lower().startswith("content-length:"):
                        content_len = int(line.split(":", 1)[1].strip())
                if content_len:
                    await reader.readexactly(content_len)
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(body_bytes)}\r\n".encode("ascii")
                    + b"Connection: close\r\n\r\n"
                    + body_bytes
                )
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server:
            calls = await run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                base_url=f"http://127.0.0.1:{port}/v1beta",
                api_key=None,
                timeout_seconds=5,
            )
        assert calls == []
        assert len(received_headers) == 1
        assert "x-goog-api-key" not in received_headers[0].lower()
        assert "live-secret-must-not-be-sent" not in received_headers[0]

    asyncio.run(exercise_loopback())


@pytest.mark.parametrize(
    "bad_parts",
    [
        [None],
        [{"functionCall": {"name": "list_strategies", "args": {}}}, None],
        ["non-object"],
    ],
)
def test_gemini_rejects_non_object_part_elements_before_dispatch_or_history(
    bad_parts: list[Any],
) -> None:
    client, call_tool = _mock_client()
    callback_called = False

    async def unexpected_reply(turn: ModelTurn) -> str | None:
        nonlocal callback_called
        callback_called = True
        return None

    with pytest.raises(AssertionError):
        asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=5,
                transport=httpx.MockTransport(
                    lambda req: httpx.Response(
                        200,
                        json={
                            "candidates": [
                                {
                                    "content": {"role": "model", "parts": bad_parts},
                                    "finishReason": "STOP",
                                }
                            ]
                        },
                        request=req,
                    )
                ),
                user_reply=unexpected_reply,
            )
        )
    call_tool.assert_not_awaited()
    assert not callback_called


def test_gemini_redacts_key_from_visible_reply_logs_and_callbacks_preserving_history(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client, _ = _mock_client()
    secret = "secret-visible-reply-key-123"
    observed_requests: list[dict[str, Any]] = []
    callback_texts: list[str] = []

    raw_model_parts: list[dict[str, Any]] = [
        {
            "thought": True,
            "text": f"internal thought mentioning {secret}",
            "thoughtSignature": "sig-keep",
        },
        {"text": f"Echoing key {secret} in final text"},
    ]

    def respond(request: httpx.Request) -> httpx.Response:
        observed_requests.append(json.loads(request.content))
        if len(observed_requests) == 1:
            return _gemini_response(deepcopy(raw_model_parts))
        return _gemini_response([{"text": "done"}])

    async def user_reply(turn: ModelTurn) -> str | None:
        callback_texts.append(turn.text)
        assert secret not in turn.text
        if turn.number == 1:
            assert "[REDACTED]" in turn.text
            return "next turn"
        return None

    calls = asyncio.run(
        run_gemini_model(
            client,
            "check",
            model="gemini-3.5-flash-lite",
            api_key=secret,
            timeout_seconds=10,
            transport=httpx.MockTransport(respond),
            user_reply=user_reply,
        )
    )

    assert calls == []
    assert len(callback_texts) == 2
    assert secret not in capsys.readouterr().out
    assert observed_requests[1]["contents"][1] == {
        "role": "model",
        "parts": raw_model_parts,
    }


def test_gemini_does_not_return_success_when_final_callback_crosses_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _mock_client()
    now = 100.0
    monkeypatch.setattr("tests.e2e.gemini_client.time.monotonic", lambda: now)
    callback_ran = False

    async def slow_final_callback(turn: ModelTurn) -> str | None:
        nonlocal now, callback_ran
        callback_ran = True
        now += 15.0
        return None

    with pytest.raises(AssertionError, match="Gemini model exceeded"):
        asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=10.0,
                transport=httpx.MockTransport(
                    lambda _req: _gemini_response([{"text": "finished"}])
                ),
                user_reply=slow_final_callback,
            )
        )
    assert callback_ran is True

    # Deadline reached while processing HTTP response must prevent user_reply from
    # starting synchronous work at all (exact deadline == now boundary).
    now = 200.0
    pre_reply_called = False

    async def unreached_reply(turn: ModelTurn) -> str | None:
        nonlocal pre_reply_called
        pre_reply_called = True
        return None

    def slow_response(_req: httpx.Request) -> httpx.Response:
        nonlocal now
        now += 10.0
        return _gemini_response([{"text": "finished"}])

    with pytest.raises(AssertionError, match="Gemini model exceeded"):
        asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=10.0,
                transport=httpx.MockTransport(slow_response),
                user_reply=unreached_reply,
            )
        )
    assert pre_reply_called is False


def test_gemini_redacts_api_key_from_model_version_and_validation_assertions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client, _ = _mock_client()
    secret = "secret-provider-diag-key-456"

    asyncio.run(
        run_gemini_model(
            client,
            "Check",
            model="gemini-3.5-flash-lite",
            api_key=secret,
            timeout_seconds=5,
            transport=httpx.MockTransport(
                lambda _req: _gemini_response(
                    [{"text": "ok"}],
                    model_version=f"gemini-3.5-flash-lite-{secret}",
                )
            ),
        )
    )
    out = capsys.readouterr().out
    assert secret not in out
    assert "[REDACTED]" in out
    assert "(substituted)" in out

    asyncio.run(
        run_gemini_model(
            client,
            "Check",
            model="gemini-2.5-pro",
            api_key=secret,
            timeout_seconds=5,
            transport=httpx.MockTransport(
                lambda _req: _gemini_response(
                    [{"text": "ok"}],
                    model_version="gemini-2.5-pro-05-06",
                )
            ),
        )
    )
    assert "(substituted)" not in capsys.readouterr().out

    malformed_payloads: list[dict[str, Any]] = [
        {"candidates": [], "error": secret},
        {"candidates": [{"content": f"bad-{secret}"}]},
        {"candidates": [{"content": {"role": f"user-{secret}", "parts": []}}]},
        {"candidates": [{"content": {"role": "model", "parts": f"bad-{secret}"}}]},
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "truncated"}]},
                    "finishReason": f"BLOCKED-{secret}",
                }
            ]
        },
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"functionCall": {"name": f"tool-{secret}", "args": {}}}
                        ],
                    },
                    "finishReason": "STOP",
                }
            ]
        },
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "id": f"dup-{secret}",
                                    "name": "list_strategies",
                                    "args": {},
                                }
                            },
                            {
                                "functionCall": {
                                    "id": f"dup-{secret}",
                                    "name": "list_strategies",
                                    "args": {},
                                }
                            },
                        ],
                    },
                    "finishReason": "STOP",
                }
            ]
        },
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "list_strategies",
                                    "args": f"args-{secret}",
                                }
                            }
                        ],
                    },
                    "finishReason": "STOP",
                }
            ]
        },
    ]

    for malformed in malformed_payloads:
        with pytest.raises(AssertionError) as failure:
            asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model="gemini-3.5-flash-lite",
                    api_key=secret,
                    timeout_seconds=5,
                    transport=httpx.MockTransport(
                        lambda req, body=malformed: httpx.Response(
                            200, json=body, request=req
                        )
                    ),
                )
            )
        assert secret not in str(failure.value)


def test_gemini_enforces_deadline_on_transport_close_and_between_batched_tool_calls(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr("tests.e2e.gemini_client.time.monotonic", lambda: now)
    closed = False

    class SlowCloseTransport(httpx.MockTransport):
        async def aclose(self) -> None:
            nonlocal now, closed
            closed = True
            now += 15.0

    client, _ = _mock_client()
    with pytest.raises(AssertionError, match="Gemini HTTP client cleanup timed out"):
        asyncio.run(
            run_gemini_model(
                client,
                "check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=10.0,
                transport=SlowCloseTransport(
                    lambda _req: _gemini_response([{"text": "finished"}])
                ),
            )
        )
    assert closed is True

    batch_client, call_tool = _mock_client()
    now = 200.0

    def slow_first_callback(_call: ToolCall) -> None:
        nonlocal now
        now += 15.0

    with pytest.raises(AssertionError) as batch_failure:
        asyncio.run(
            run_gemini_model(
                batch_client,
                "check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=10.0,
                transport=httpx.MockTransport(
                    lambda _req: _gemini_response(
                        [
                            {
                                "functionCall": {
                                    "id": "call-1",
                                    "name": "list_strategies",
                                    "args": {},
                                }
                            },
                            {
                                "functionCall": {
                                    "id": "call-2",
                                    "name": "list_strategies",
                                    "args": {},
                                }
                            },
                        ]
                    )
                ),
                on_tool_call=slow_first_callback,
            )
        )
    assert call_tool.await_count == 1
    out = capsys.readouterr().out
    assert out.count("MCP tool list_strategies (model round 1): started") == 1
    failure_text = str(batch_failure.value)
    assert "after 1 MCP calls" in failure_text
    assert "recent tool results: list_strategies:" in failure_text


def test_gemini_redacts_escaped_secrets_and_tool_call_diagnostics(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e import gemini_client

    escaped_secret = "secret\\key'with\"escapes"
    client, _ = _mock_client()
    for bad_payload in (
        {"candidates": [{"content": {"role": f"user-{escaped_secret}", "parts": []}}]},
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "truncated"}]},
                    "finishReason": f"BLOCKED-{escaped_secret}",
                }
            ]
        },
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": f"tool-{escaped_secret}",
                                    "args": {},
                                }
                            }
                        ],
                    },
                    "finishReason": "STOP",
                }
            ]
        },
    ):
        with pytest.raises(AssertionError) as escaped_failure:
            asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model="gemini-3.5-flash-lite",
                    api_key=escaped_secret,
                    timeout_seconds=5,
                    transport=httpx.MockTransport(
                        lambda req, body=bad_payload: httpx.Response(
                            200, json=body, request=req
                        )
                    ),
                )
            )
        diag_text = str(escaped_failure.value)
        assert escaped_secret not in diag_text
        assert repr(escaped_secret)[1:-1] not in diag_text
        assert "[REDACTED]" in diag_text

    nested_diag = gemini_client._sanitize_diagnostic(
        {"nested": [f"prefix-{escaped_secret}", {"k": escaped_secret}]},
        escaped_secret,
    )
    assert escaped_secret not in nested_diag
    assert repr(escaped_secret)[1:-1] not in nested_diag
    assert "[REDACTED]" in nested_diag

    # Allowed tool call echoing secret: MCP and replay history stay intact, while
    # returned/recorded ToolCall diagnostics and progress output are redacted.
    secret = "secret-tool-arg-token-789"
    save_tool = Tool(
        name="save_note",
        description="Save note.",
        input_schema={"type": "object", "properties": {"note": {"type": "string"}}},
    )
    tool_client, call_tool = _mock_client(extra_tools=[save_tool])
    call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text=f'{{"saved": "res-{secret}"}}')],
        structured_content={"saved": f"res-{secret}"},
    )
    observed_requests: list[dict[str, Any]] = []
    callback_calls: list[ToolCall] = []
    turns: list[ModelTurn] = []

    def respond_tool(request: httpx.Request) -> httpx.Response:
        observed_requests.append(json.loads(request.content))
        if len(observed_requests) == 1:
            return _gemini_response(
                [
                    {
                        "functionCall": {
                            "id": "call-save",
                            "name": "save_note",
                            "args": {"note": f"arg-{secret}"},
                        },
                        "thoughtSignature": "sig-keep-arg",
                    }
                ]
            )
        return _gemini_response([{"text": "done"}])

    async def observe_turn(turn: ModelTurn) -> str | None:
        turns.append(turn)
        return None

    calls = asyncio.run(
        run_gemini_model(
            tool_client,
            "Save",
            model="gemini-3.5-flash-lite",
            api_key=secret,
            timeout_seconds=10,
            tool_names=["save_note"],
            transport=httpx.MockTransport(respond_tool),
            on_tool_call=callback_calls.append,
            user_reply=observe_turn,
        )
    )
    call_tool.assert_awaited_once_with("save_note", {"note": f"arg-{secret}"})
    assert observed_requests[1]["contents"][1]["parts"][0] == {
        "functionCall": {
            "id": "call-save",
            "name": "save_note",
            "args": {"note": f"arg-{secret}"},
        },
        "thoughtSignature": "sig-keep-arg",
    }
    assert observed_requests[1]["contents"][2]["parts"][0]["functionResponse"][
        "response"
    ]["structuredContent"] == {"saved": f"res-{secret}"}
    assert calls[0].arguments == {"note": "arg-[REDACTED]"}
    assert calls[0].result == {"saved": "res-[REDACTED]"}
    assert callback_calls[0].arguments == {"note": "arg-[REDACTED]"}
    assert turns[0].calls[0].arguments == {"note": "arg-[REDACTED]"}
    assert secret not in capsys.readouterr().out

    # Per-attempt deadline enforcement across 429 retry sleep.
    retry_requests = 0
    retry_sleeps: list[float] = []
    now = 300.0
    monkeypatch.setattr("tests.e2e.gemini_client.time.monotonic", lambda: now)

    async def slow_retry_sleep(delay: float) -> None:
        nonlocal now
        retry_sleeps.append(delay)
        now += 15.0

    monkeypatch.setattr("tests.e2e.gemini_client.asyncio.sleep", slow_retry_sleep)

    def respond_429(request: httpx.Request) -> httpx.Response:
        nonlocal retry_requests
        retry_requests += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "0"},
            json={"error": {"code": 429, "message": "Rate limited"}},
            request=request,
        )

    retry_client, _ = _mock_client()
    with pytest.raises(AssertionError, match="Gemini model exceeded"):
        asyncio.run(
            run_gemini_model(
                retry_client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=10.0,
                transport=httpx.MockTransport(respond_429),
            )
        )
    assert retry_sleeps == [0.0]
    assert retry_requests == 1


def test_gemini_rejects_unhashable_finish_reason_under_normal_and_optimize_modes() -> (
    None
):
    client, call_tool = _mock_client()
    secret = "secret-finish-reason-key-123"
    for malformed_reason in ([f"STOP-{secret}"], {"reason": f"STOP-{secret}"}):
        with pytest.raises(
            AssertionError, match="Gemini tool-call response stopped unexpectedly"
        ) as failure:
            asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model="gemini-3.5-flash-lite",
                    api_key=secret,
                    timeout_seconds=5,
                    transport=httpx.MockTransport(
                        lambda req, reason=malformed_reason: httpx.Response(
                            200,
                            json={
                                "candidates": [
                                    {
                                        "content": {
                                            "role": "model",
                                            "parts": [
                                                {
                                                    "functionCall": {
                                                        "name": "list_strategies",
                                                        "args": {},
                                                    }
                                                }
                                            ],
                                        },
                                        "finishReason": reason,
                                    }
                                ]
                            },
                            request=req,
                        )
                    ),
                )
            )
        assert secret not in str(failure.value)
        assert "[REDACTED]" in str(failure.value)
        assert call_tool.await_count == 0

    script = """
import asyncio, json
from types import SimpleNamespace
from unittest.mock import AsyncMock
import httpx
from mcp_types import ListToolsResult, Tool
from tests.e2e.gemini_client import run_gemini_model

client = SimpleNamespace(
    instructions="Check",
    session=SimpleNamespace(
        list_tools=AsyncMock(
            return_value=ListToolsResult(
                tools=[
                    Tool(
                        name="list_strategies",
                        description="list",
                        input_schema={},
                    )
                ]
            )
        ),
        call_tool=AsyncMock(),
    ),
)

async def exercise():
    for payload, expected_match in (
        (
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"functionCall": {"name": "evil_tool", "args": {}}}
                            ],
                        }
                    }
                ]
            },
            "Disallowed or invalid Gemini tool call",
        ),
        (
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "list_strategies",
                                        "args": {},
                                    }
                                }
                            ],
                        },
                        "finishReason": ["STOP"],
                    }
                ]
            },
            "Gemini tool-call response stopped unexpectedly",
        ),
    ):
        try:
            await run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key="opt-mode-secret",
                timeout_seconds=5,
                transport=httpx.MockTransport(
                    lambda req, body=payload: httpx.Response(
                        200, json=body, request=req
                    )
                ),
            )
        except AssertionError as exc:
            if expected_match not in str(exc):
                raise RuntimeError(
                    f"unexpected AssertionError under -O: {exc}"
                ) from None
            if client.session.call_tool.await_count != 0:
                raise RuntimeError("MCP call unexpectedly executed under -O")
        else:
            raise RuntimeError(f"expected AssertionError under -O for {expected_match}")

asyncio.run(exercise())
print("OK_UNDER_OPT")
"""
    opt_run = subprocess.run(
        [sys.executable, "-B", "-O", "-c", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert opt_run.returncode == 0, opt_run.stdout + opt_run.stderr
    assert "OK_UNDER_OPT" in opt_run.stdout


def test_gemini_bridge_hides_api_key_from_pytest_showlocals_output(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e.gemini_client import _SecretKey

    monkeypatch.setenv("PYTEST_ADDOPTS", "-k gemini_bridge_hides_api_key")
    secret = "secret-showlocals-key-987654"
    bad_secret = "bad key secret-invalid-showlocals-987"
    wrapped = _SecretKey(secret)
    assert secret not in str(wrapped)
    assert secret not in repr(wrapped)
    assert "[REDACTED]" in repr(wrapped)

    test_file = tmp_path / "test_leak.py"
    test_file.write_text(
        """
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import httpx
from mcp_types import ListToolsResult
from tests.e2e.gemini_client import run_gemini_model

def test_fail() -> None:
    client = SimpleNamespace(
        instructions="Check",
        session=SimpleNamespace(list_tools=AsyncMock(return_value=ListToolsResult(tools=[]))),
    )
    asyncio.run(
        run_gemini_model(
            client,
            "Check",
            model="gemini-3.5-flash-lite",
            timeout_seconds=5,
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    403,
                    text="Permission denied for secret-showlocals-key-987654",
                    request=req,
                )
            ),
        )
    )
""",
        encoding="utf-8",
    )
    base_env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_ADDOPTS": "",
        "PYTEST_PLUGINS": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-l",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            str(test_file),
        ],
        cwd=tmp_path,
        env={**base_env, "GEMINI_API_KEY": secret},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == pytest.ExitCode.TESTS_FAILED
    combined = result.stdout + result.stderr
    assert "HTTPStatusError" in combined
    assert secret not in combined

    invalid_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-l",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            str(test_file),
        ],
        cwd=tmp_path,
        env={**base_env, "GEMINI_API_KEY": bad_secret},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert invalid_result.returncode == pytest.ExitCode.TESTS_FAILED
    invalid_combined = invalid_result.stdout + invalid_result.stderr
    assert "AssertionError" in invalid_combined
    assert bad_secret not in invalid_combined


def test_gemini_edge_envelope_redaction_and_turn_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e import gemini_client

    secret = "secret-tuple-redact-111"
    assert gemini_client._redact_value(("a-secret", [secret]), "") == (
        "a-secret",
        [secret],
    )
    assert gemini_client._redact_value(("keep", [f"v-{secret}"]), secret) == (
        "keep",
        ["v-[REDACTED]"],
    )
    assert gemini_client._redact_secret("raw", "") == "raw"
    assert (
        gemini_client._gemini_model_version_summary(
            "gemini-3.5-flash-lite", {"modelVersion": "   "}
        )
        == " requested_model=gemini-3.5-flash-lite model_version=unverified"
    )
    assert (
        gemini_client._gemini_model_version_summary(
            "gemini-3.5-flash-lite", {"modelVersion": "gemini-3.5-flash-lite"}
        )
        == " requested_model=gemini-3.5-flash-lite model_version=gemini-3.5-flash-lite"
    )
    # Complete _parse_quota_value coverage for bool, float, inf, and non-finite strings.
    assert gemini_client._parse_quota_value(True) is None
    assert gemini_client._parse_quota_value(12.5) == 12.5
    assert gemini_client._parse_quota_value(float("inf")) is None
    assert gemini_client._parse_quota_value("inf") is None
    assert gemini_client._parse_quota_value("12.5") == 12.5
    assert gemini_client._parse_quota_value(10**309) == 10**309
    assert gemini_client._parse_quota_value(-(10**309)) == -(10**309)
    # Integer strings beyond Python's int-to-str digit limit must return None.
    previous_int_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        assert gemini_client._parse_quota_value("1" + "0" * 4300) is None
        assert (
            gemini_client._is_non_retryable_quota(
                {
                    "error": {
                        "code": 429,
                        "message": "Quota exceeded",
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [
                                    {
                                        "quotaId": "InputTokensPerMinute",
                                        "quotaValue": "1" + "0" * 4300,
                                    }
                                ],
                            }
                        ],
                    }
                }
            )
            is False
        )
    finally:
        sys.set_int_max_str_digits(previous_int_limit)

    no_desc_tool = Tool(name="get_job_status", description="", input_schema={})
    client, _ = _mock_client(extra_tools=[no_desc_tool])
    bad_payloads: tuple[Any, ...] = (
        [],
        {"candidates": "not-a-list"},
        {"candidates": ["not-a-dict"]},
        {
            "candidates": [
                {"content": {"role": "model", "parts": [{"functionCall": "bad"}]}}
            ]
        },
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"functionCall": {"name": 123}},
                        ],
                    }
                }
            ]
        },
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"functionCall": {"id": 123, "name": "list_strategies"}}
                        ],
                    }
                }
            ]
        },
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"functionCall": {"id": "", "name": "list_strategies"}}
                        ],
                    }
                }
            ]
        },
    )
    for bad_json in bad_payloads:
        with pytest.raises(AssertionError):
            asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model="gemini-3.5-flash-lite",
                    api_key=secret,
                    timeout_seconds=5,
                    transport=httpx.MockTransport(
                        lambda req, body=bad_json: httpx.Response(
                            200, json=body, request=req
                        )
                    ),
                )
            )

    with pytest.raises(AssertionError, match="must not be empty"):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=5,
                transport=httpx.MockTransport(
                    lambda _req: _gemini_response([{"text": "hi"}])
                ),
                user_reply=AsyncMock(return_value="   "),
            )
        )

    with pytest.raises(AssertionError, match="conversation turns"):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=5,
                max_turns=1,
                transport=httpx.MockTransport(
                    lambda _req: _gemini_response([{"text": "hi"}])
                ),
                user_reply=AsyncMock(return_value="continue"),
            )
        )

    # Pre-request deadline exceeded at round 2 start
    now = 500.0
    monkeypatch.setattr("tests.e2e.gemini_client.time.monotonic", lambda: now)

    async def expire_during_reply(_turn: ModelTurn) -> str | None:
        nonlocal now
        now += 15.0
        return "follow up"

    with pytest.raises(AssertionError, match="Gemini model exceeded"):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=10.0,
                transport=httpx.MockTransport(
                    lambda _req: _gemini_response([{"text": "hi"}])
                ),
                user_reply=expire_during_reply,
            )
        )

    # Polling pause on get_job_status-only batch
    now = 600.0
    poll_sleeps: list[float] = []

    async def record_poll_sleep(delay: float) -> None:
        poll_sleeps.append(delay)

    monkeypatch.setattr("tests.e2e.gemini_client.asyncio.sleep", record_poll_sleep)
    poll_step = 0

    def respond_poll(_req: httpx.Request) -> httpx.Response:
        nonlocal poll_step
        poll_step += 1
        if poll_step == 1:
            return _gemini_response(
                [{"functionCall": {"name": "get_job_status", "args": {}}}]
            )
        return _gemini_response([{"text": "job done"}])

    poll_calls = asyncio.run(
        run_gemini_model(
            client,
            "Poll job",
            model="gemini-3.5-flash-lite",
            api_key=secret,
            timeout_seconds=10.0,
            tool_names=["get_job_status"],
            transport=httpx.MockTransport(respond_poll),
        )
    )
    assert [c.name for c in poll_calls] == ["get_job_status"]
    assert poll_sleeps == [0.5]


@pytest.mark.integration
def test_gemini_client_round_trips_against_real_http_mcp_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-mock-transport-key")

    async def exercise() -> list[ToolCall]:
        step = 0
        observed_instructions: list[str] = []

        def respond(request: httpx.Request) -> httpx.Response:
            nonlocal step
            step += 1
            body = json.loads(request.content)
            observed_instructions.append(body["systemInstruction"]["parts"][0]["text"])
            if step == 1:
                return _gemini_response(
                    [
                        {
                            "functionCall": {
                                "name": "list_strategies",
                                "args": {"kind": "bundled"},
                            }
                        }
                    ]
                )
            tool_turn = body["contents"][-1]["parts"][0]["functionResponse"]
            assert tool_turn["name"] == "list_strategies"
            assert tool_turn["response"]["isError"] is False
            assert any(
                item["strategy_id"] == "kd_crossover"
                for item in tool_turn["response"]["structuredContent"]["items"]
            )
            return _gemini_response([{"text": "HTTP MCP 完成。"}])

        fake_config = SimpleNamespace(
            getoption=lambda name: {
                "llm_provider": "gemini",
                "llm_model": "gemini-3.5-flash-lite",
                "llm_timeout": 30.0,
                "llm_reasoning_effort": "low",
                "llm_temperature": None,
                "gemini_base_url": "https://generativelanguage.googleapis.com/v1beta",
            }[name]
        )
        async with (
            http_plan_server(monkeypatch) as runtime,
            runtime.connect() as client,
        ):
            assert client.instructions and "save_strategy" in client.instructions
            calls = await run_direct_mcp_model(
                client,
                "請列出內建策略",
                fake_config,  # type: ignore[arg-type]
                transport=httpx.MockTransport(respond),
            )
        assert step == 2
        assert observed_instructions and all(
            "save_strategy" in text for text in observed_instructions
        )
        return calls

    calls = asyncio.run(exercise())
    assert len(calls) == 1
    assert calls[0].name == "list_strategies"


@pytest.mark.integration
def test_stdio_mcp_workspace_excludes_gemini_api_key_from_server_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.client.stdio import stdio_client as original_stdio

    from tests.integration import mcp_harness

    monkeypatch.setenv("GEMINI_API_KEY", "secret-host-api-key")
    captured_envs: list[dict[str, str]] = []

    def spy_stdio(params: Any, **kwargs: Any) -> Any:
        captured_envs.append(dict(params.env or {}))
        return original_stdio(params, **kwargs)

    monkeypatch.setattr(mcp_harness, "stdio_client", spy_stdio)

    with temporary_mcp_workspace() as workspace:

        async def check() -> None:
            async with workspace.connect() as client:
                assert client.instructions

        asyncio.run(check())

    assert len(captured_envs) == 1
    assert "GEMINI_API_KEY" not in captured_envs[0]
    assert captured_envs[0].get("TRADINGDEV_WORKSPACE") == str(workspace.workspace)


def test_gemini_sanitizes_send_time_transport_and_redirect_parse_errors() -> None:
    client, _ = _mock_client()
    secret = "secret-redirect-parse-999"

    def bad_redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": f"http://[::1:{secret}"},
            request=request,
        )

    with pytest.raises(httpx.RequestError) as failure:
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=5,
                transport=httpx.MockTransport(bad_redirect),
            )
        )
    assert failure.value.__cause__ is None
    formatted = "".join(traceback.format_exception(failure.value))
    assert "RemoteProtocolError" in formatted
    assert "provider transport details omitted" in formatted
    assert secret not in formatted

    def timeout_transport(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timed out for {secret}", request=request)

    with pytest.raises(AssertionError, match="Gemini model exceeded") as timeout_err:
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=5,
                transport=httpx.MockTransport(timeout_transport),
            )
        )
    assert timeout_err.value.__cause__ is None
    timeout_tb = "".join(traceback.format_exception(timeout_err.value))
    assert secret not in timeout_tb
    assert "stage: model round 1" in str(timeout_err.value)
    assert "recent tool results: none" in str(timeout_err.value)


def test_gemini_bounds_stalled_transport_cleanup_after_timeout_and_success(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("tests.e2e.gemini_client._CLIENT_CLEANUP_TIMEOUT_SECONDS", 0.05)
    real_timeout = asyncio.timeout
    captured_timeout: asyncio.Timeout | None = None

    def capture_scenario_timeout(delay: float | None) -> asyncio.Timeout:
        nonlocal captured_timeout
        ctx = real_timeout(delay)
        if delay == 5.0:
            captured_timeout = ctx
        return ctx

    monkeypatch.setattr(
        "tests.e2e.gemini_client.asyncio.timeout", capture_scenario_timeout
    )

    class HangingTransport(httpx.AsyncBaseTransport):
        def __init__(self, *, mode: str) -> None:
            self._mode = mode
            self.request_entered = False
            self.request_cancelled = False

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            self.request_entered = True
            if self._mode == "hang_request":
                assert captured_timeout is not None
                captured_timeout.reschedule(asyncio.get_running_loop().time() + 0.01)
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    self.request_cancelled = True
                    raise
            if self._mode == "http_error":
                return httpx.Response(500, text="server error", request=request)
            return _gemini_response([{"text": "finished"}])

        async def aclose(self) -> None:
            await asyncio.sleep(60)

    client, _ = _mock_client()
    for mode, expected_match in (
        ("hang_request", "Gemini model exceeded.*cleanup timed out"),
        ("success", "Gemini HTTP client cleanup timed out"),
    ):
        captured_timeout = None
        transport = HangingTransport(mode=mode)
        with pytest.raises(AssertionError, match=expected_match):
            asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model="gemini-3.5-flash-lite",
                    api_key="fixture-key",
                    timeout_seconds=5.0,
                    transport=transport,
                )
            )
        assert transport.request_entered is True
        assert transport.request_cancelled is (mode == "hang_request")
    capsys.readouterr()
    error_transport = HangingTransport(mode="http_error")
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key="fixture-key",
                timeout_seconds=5.0,
                transport=error_transport,
            )
        )
    assert error_transport.request_entered is True
    assert "HTTP client cleanup timed out" in capsys.readouterr().out


def test_gemini_preserves_request_error_when_aclose_raises_and_fails_on_success(
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "secret-close-err-777"

    class FailingCloseTransport(httpx.AsyncBaseTransport):
        def __init__(self, *, mode: str) -> None:
            self._mode = mode

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if self._mode == "http_error":
                return httpx.Response(500, text=f"bad {secret}", request=request)
            if self._mode == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            return _gemini_response([{"text": "finished"}])

        async def aclose(self) -> None:
            raise RuntimeError(f"close boom {secret}")

    client, _ = _mock_client()

    capsys.readouterr()
    with pytest.raises(httpx.HTTPStatusError) as http_failure:
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=5.0,
                transport=FailingCloseTransport(mode="http_error"),
            )
        )
    assert http_failure.value.response.status_code == 500
    assert secret not in str(http_failure.value)
    out = capsys.readouterr().out
    assert "HTTP client cleanup failed: RuntimeError: close boom [REDACTED]" in out
    assert secret not in out

    with pytest.raises(
        RuntimeError,
        match=(
            r"Gemini HTTP client cleanup failed: "
            r"RuntimeError: close boom \[REDACTED\]"
        ),
    ) as close_failure:
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=5.0,
                transport=FailingCloseTransport(mode="success"),
            )
        )
    assert close_failure.value.__cause__ is None
    assert secret not in str(close_failure.value)

    capsys.readouterr()
    with pytest.raises(
        AssertionError,
        match=r"Gemini model exceeded.*HTTP client cleanup failed \(RuntimeError\)",
    ):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key=secret,
                timeout_seconds=5.0,
                transport=FailingCloseTransport(mode="timeout"),
            )
        )
    timeout_out = capsys.readouterr().out
    assert (
        "HTTP client cleanup failed: RuntimeError: close boom [REDACTED]" in timeout_out
    )
    assert secret not in timeout_out


def test_gemini_normalizes_rejected_mcp_attempts_and_preserves_wire_error() -> None:
    from tests.e2e.gemini_client import _normalized_tool_result

    assert _normalized_tool_result(
        {"structuredContent": {"items": []}}, is_error=False
    ) == {"items": []}
    assert (
        _normalized_tool_result(
            {"content": [{"type": "text", "text": "plain"}]}, is_error=False
        )
        is None
    )
    structured_failure = {"success": False, "error": "already structured"}
    assert (
        _normalized_tool_result(
            {"structuredContent": structured_failure, "isError": True}, is_error=True
        )
        == structured_failure
    )
    fallback_none_content = _normalized_tool_result(
        {"content": "not-a-list", "isError": True}, is_error=True
    )
    assert fallback_none_content == {
        "success": False,
        "error": "MCP tool rejected the request",
        "mcp_result": {"content": "not-a-list", "isError": True},
    }
    fallback_blank = _normalized_tool_result(
        {"content": [{"type": "text", "text": "   "}], "isError": True}, is_error=True
    )
    assert fallback_blank["error"] == "MCP tool rejected the request"
    list_error_payload = {
        "content": [{"type": "text", "text": '["unexpected"]'}],
        "isError": True,
    }
    normalized_list_err = _normalized_tool_result(list_error_payload, is_error=True)
    assert normalized_list_err == {
        "success": False,
        "error": '["unexpected"]',
        "mcp_result": list_error_payload,
    }
    mixed_content: list[Any] = [
        "oops",
        {"type": "image", "data": "abc"},
        {"type": "text", "text": 123},
        {"type": "text", "text": "bad arg"},
    ]
    mixed_error_payload = {"content": mixed_content, "isError": True}
    assert _normalized_tool_result(mixed_error_payload, is_error=True) == {
        "success": False,
        "error": "bad arg",
        "mcp_result": mixed_error_payload,
    }
    assert _normalized_tool_result({"content": mixed_content}, is_error=False) is None
    dict_without_false = {
        "structuredContent": {"detail": "bad request"},
        "isError": True,
    }
    assert _normalized_tool_result(dict_without_false, is_error=True) == {
        "success": False,
        "error": "MCP tool rejected the request",
        "mcp_result": dict_without_false,
    }

    secret = "secret-mcp-err-987"
    list_jobs_tool = Tool(name="list_jobs", description="List jobs", input_schema={})
    client, call_tool = _mock_client(extra_tools=[list_jobs_tool])
    call_tool.side_effect = [
        CallToolResult(
            content=[
                TextContent(type="text", text=f"Unknown argument: bad_arg ({secret})")
            ],
            is_error=True,
        ),
        CallToolResult(
            content=[],
            structured_content={"items": [{"job_id": "j1"}]},
            is_error=False,
        ),
    ]
    step = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            return _gemini_response(
                [
                    {
                        "functionCall": {
                            "id": "c1",
                            "name": "list_jobs",
                            "args": {"bad_arg": 1},
                        }
                    }
                ]
            )
        if step == 2:
            body = json.loads(request.content)
            wire = body["contents"][-1]["parts"][0]["functionResponse"]["response"]
            assert wire["isError"] is True
            assert "structuredContent" not in wire or wire["structuredContent"] is None
            assert any(
                "Unknown argument: bad_arg" in b.get("text", "")
                for b in wire["content"]
            )
            return _gemini_response(
                [{"functionCall": {"id": "c2", "name": "list_jobs", "args": {}}}]
            )
        return _gemini_response([{"text": "done"}])

    calls = asyncio.run(
        run_gemini_model(
            client,
            "Check jobs",
            model="gemini-3.5-flash-lite",
            api_key=secret,
            timeout_seconds=5.0,
            tool_names=["list_jobs"],
            transport=httpx.MockTransport(respond),
        )
    )
    assert len(calls) == 2
    # Must match test_llm_discovery.py:152 without AttributeError.
    merged: dict[str, dict[str, Any]] = {}
    for call in calls:
        merged.update({row["job_id"]: row for row in call.result.get("items", [])})
    assert merged == {"j1": {"job_id": "j1"}}
    assert calls[0].result["success"] is False
    assert "Unknown argument: bad_arg ([REDACTED])" in calls[0].result["error"]
    assert secret not in json.dumps(calls[0].result)


@pytest.mark.parametrize(
    "message",
    [
        "Requests per day exceeded; please retry in 2s",
        "Daily quota exhausted; please retry in 2s",
        "Daily quota has been exhausted; please retry in 2s",
        "Exceeded daily quota; please retry in 2s",
        "You reached your per-day token limit; please retry in 2s",
        "Daily free tier quota exceeded; please retry in 2s",
        "Exceeded your free tier daily quota; please retry in 2s",
        "RequestsPerDay exceeded; please retry in 2s",
    ],
)
def test_gemini_429_explicit_daily_quota_stops_even_with_per_minute_detail(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
) -> None:
    client, _ = _mock_client()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("tests.e2e.gemini_client.asyncio.sleep", fake_sleep)
    requests = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "message": message,
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {
                                    "quotaId": "InputTokensPerMinute-FreeTier",
                                    "description": "Input tokens per minute exceeded",
                                    "quotaValue": "250000",
                                }
                            ],
                        },
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "2s",
                        },
                    ],
                }
            },
            request=request,
        )

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=60,
                transport=httpx.MockTransport(respond),
            )
        )
    assert requests == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "message",
    [
        "See docs for daily limits; per minute quota exceeded; please retry in 2s",
        (
            "You have not reached your daily limit; "
            "per minute quota exceeded; please retry in 2s"
        ),
        (
            "You haven't reached your daily limit; "
            "per minute quota exceeded; please retry in 2s"
        ),
        (
            "Daily quota has not been exhausted; "
            "per minute quota exceeded; please retry in 2s"
        ),
        (
            "Check if you reached the daily docs page; "
            "per minute quota exceeded; please retry in 2s"
        ),
    ],
)
def test_gemini_429_incidental_daily_docs_wording_still_retries(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
) -> None:
    client, _ = _mock_client()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("tests.e2e.gemini_client.asyncio.sleep", fake_sleep)
    requests = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if requests == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "message": message,
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [
                                    {
                                        "quotaId": "InputTokensPerMinute-FreeTier",
                                        "quotaValue": "250000",
                                    }
                                ],
                            }
                        ],
                    }
                },
                request=request,
            )
        return _gemini_response([{"text": "recovered"}])

    calls = asyncio.run(
        run_gemini_model(
            client,
            "Check",
            model="gemini-3.5-flash-lite",
            api_key="test-key",
            timeout_seconds=60,
            transport=httpx.MockTransport(respond),
        )
    )
    assert calls == []
    assert requests == 2
    assert sleeps == [pytest.approx(2.5)]


def test_gemini_429_unstructured_per_day_fallback_stops_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _mock_client()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("tests.e2e.gemini_client.asyncio.sleep", fake_sleep)
    requests = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "message": "Limit is 100 per day; please retry in 2s",
                }
            },
            request=request,
        )

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=60,
                transport=httpx.MockTransport(respond),
            )
        )
    assert requests == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("parts", "expected_type"),
    [
        ([{"text": 42}], "int"),
        ([{"text": None}], "NoneType"),
        ([{"thought": True, "text": 42}], "int"),
    ],
)
def test_gemini_rejects_non_string_text_fields_before_user_reply(
    parts: list[dict[str, Any]],
    expected_type: str,
) -> None:
    client, _ = _mock_client()
    user_reply = AsyncMock(return_value="should not be called")
    with pytest.raises(
        AssertionError,
        match=rf"Gemini content part text must be a string, got {expected_type}",
    ):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key="fixture-key",
                timeout_seconds=5.0,
                user_reply=user_reply,
                transport=httpx.MockTransport(lambda _req: _gemini_response(parts)),
            )
        )
    user_reply.assert_not_awaited()


def test_gemini_preserves_opaque_thought_signature_without_text_field() -> None:
    client, _ = _mock_client()
    captured_contents: list[list[dict[str, Any]]] = []
    step = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        body = json.loads(request.content)
        captured_contents.append(body["contents"])
        if step == 1:
            return _gemini_response(
                [
                    {"thought": True, "thoughtSignature": "opaque-thought-sig"},
                    {"thoughtSignature": "opaque-sig"},
                    {"text": "ok"},
                ]
            )
        return _gemini_response([{"text": "done"}])

    user_reply = AsyncMock(side_effect=["continue", None])
    calls = asyncio.run(
        run_gemini_model(
            client,
            "Check",
            model="gemini-3.5-flash-lite",
            api_key="fixture-key",
            timeout_seconds=5.0,
            user_reply=user_reply,
            transport=httpx.MockTransport(respond),
        )
    )
    assert calls == []
    assert step == 2
    assert captured_contents[1][1] == {
        "role": "model",
        "parts": [
            {"thought": True, "thoughtSignature": "opaque-thought-sig"},
            {"thoughtSignature": "opaque-sig"},
            {"text": "ok"},
        ],
    }
    assert user_reply.await_args_list[0].args[0].text == "ok"


def test_gemini_25_prefix_boundary_does_not_match_gemini_250() -> None:
    assert gemini_thinking_config("gemini-2.5", "low") == {
        "thinkingBudget": 1024,
        "includeThoughts": True,
    }
    assert gemini_thinking_config("gemini-2.5.1-flash", "low") == {
        "thinkingBudget": 1024,
        "includeThoughts": True,
    }
    assert gemini_thinking_config("gemini-2.50-flash", "low") == {
        "thinkingLevel": "LOW",
        "includeThoughts": True,
    }
    with pytest.raises(
        ValueError,
        match=(
            "xhigh is supported only on gemini-4-neon, gemini-4-hydrogen, "
            "and gemini-helium"
        ),
    ):
        gemini_thinking_config("gemini-2.50-flash", "xhigh")


@pytest.mark.parametrize("model", ["gemini-helium", "gemini-4-helium"])
@pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high", "xhigh"])
def test_gemini_helium_accepts_minimal_through_xhigh_thinking_levels(
    model: str, effort: str
) -> None:
    assert gemini_thinking_config(model, effort) == {
        "thinkingLevel": effort.upper(),
        "includeThoughts": True,
    }


@pytest.mark.parametrize("model", ["gemini-helium", "gemini-4-helium"])
@pytest.mark.parametrize("effort", ["none", "2048"])
def test_gemini_helium_rejects_none_and_numeric_budgets(
    model: str, effort: str
) -> None:
    with pytest.raises(ValueError, match="minimal, low, medium, high, xhigh"):
        gemini_thinking_config(model, effort)


def test_gemini_429_violation_description_distinguishes_incidental_daily_wording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _mock_client()
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("tests.e2e.gemini_client.asyncio.sleep", fake_sleep)

    for quota_id in ("InputTokensPerMinute", "GenericQuota"):
        requests = 0
        sleeps.clear()

        def respond_incidental_desc(
            request: httpx.Request, qid: str = quota_id
        ) -> httpx.Response:
            nonlocal requests
            requests += 1
            if requests == 1:
                return httpx.Response(
                    429,
                    json={
                        "error": {
                            "code": 429,
                            "message": "Quota exceeded; please retry in 2s",
                            "details": [
                                {
                                    "@type": (
                                        "type.googleapis.com/google.rpc.QuotaFailure"
                                    ),
                                    "violations": [
                                        {
                                            "quotaId": qid,
                                            "description": (
                                                "Input tokens per minute exceeded; "
                                                "see docs for per day limits"
                                            ),
                                            "quotaValue": "250000",
                                        }
                                    ],
                                },
                                {
                                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                    "retryDelay": "2s",
                                },
                            ],
                        }
                    },
                    request=request,
                )
            return _gemini_response([{"text": "recovered"}])

        calls = asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key="test-key",
                timeout_seconds=60,
                transport=httpx.MockTransport(respond_incidental_desc),
            )
        )
        assert calls == []
        assert requests == 2
        assert sleeps == [pytest.approx(2.5)]

    for violation in (
        {
            "quotaId": "InputTokensPerMinute",
            "description": "Requests per day exceeded",
            "quotaValue": "250000",
        },
        {
            "quotaId": "GenericQuota",
            "description": "Quota: 20 requests per day",
            "quotaValue": "20",
        },
        {
            "quotaId": "GenericQuota",
            "description": (
                "Quota: 20 requests per day (separate from per minute limit)"
            ),
            "quotaValue": "20",
        },
    ):
        sleeps.clear()
        term_requests = 0

        def respond_terminal(
            request: httpx.Request, item: dict[str, str] = violation
        ) -> httpx.Response:
            nonlocal term_requests
            term_requests += 1
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "message": "Quota exceeded; please retry in 2s",
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [item],
                            },
                            {
                                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                "retryDelay": "2s",
                            },
                        ],
                    }
                },
                request=request,
            )

        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model="gemini-3.5-flash-lite",
                    api_key="test-key",
                    timeout_seconds=60,
                    transport=httpx.MockTransport(respond_terminal),
                )
            )
        assert term_requests == 1
        assert sleeps == []


def test_gemini_detects_non_yielding_cleanup_overrun_before_returning_success(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    now = 100.0
    monkeypatch.setattr("tests.e2e.gemini_client.time.monotonic", lambda: now)

    class SlowNonYieldingCloseTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return _gemini_response([{"text": "ok"}])

        async def aclose(self) -> None:
            nonlocal now
            now += 6.0

    client, _ = _mock_client()
    capsys.readouterr()
    with pytest.raises(AssertionError, match="Gemini HTTP client cleanup timed out"):
        asyncio.run(
            run_gemini_model(
                client,
                "Check",
                model="gemini-3.5-flash-lite",
                api_key="fixture-key",
                timeout_seconds=60.0,
                transport=SlowNonYieldingCloseTransport(),
            )
        )
    assert "HTTP client cleanup timed out" in capsys.readouterr().out

    # Cleanup finishing within its 5s grace period after model/tools finished on time
    # must succeed even when total elapsed time crosses the scenario deadline.
    now = 200.0

    class GracePeriodCloseTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal now
            now += 9.0
            return _gemini_response([{"text": "ok"}])

        async def aclose(self) -> None:
            nonlocal now
            now += 2.0

    calls = asyncio.run(
        run_gemini_model(
            client,
            "Check",
            model="gemini-3.5-flash-lite",
            api_key="fixture-key",
            timeout_seconds=10.0,
            transport=GracePeriodCloseTransport(),
        )
    )
    assert calls == []


def test_discovery_extractors_skip_rejected_attempts_and_keep_boundary_checks() -> None:
    from tests.e2e.test_llm_discovery import (
        _extract_dvol_observations,
        _extract_historical_job_records,
        _extract_market_cache_observations,
    )

    records = _extract_historical_job_records(
        [
            ToolCall(
                "get_job_status",
                {},
                {"success": False, "error": "missing job_id"},
            ),
            ToolCall(
                "list_jobs",
                {"bad_arg": 1},
                {
                    "success": False,
                    "error": "unknown arg",
                    "items": [{"job_id": "rejected-job"}],
                },
            ),
            ToolCall(
                "get_job_status",
                {},
                {"status": "done"},
            ),
            ToolCall(
                "get_job_status",
                {"job_id": "j1"},
                {"job_id": "j1", "elapsed_seconds": 10.0},
            ),
            ToolCall(
                "list_jobs",
                {},
                {"items": [{"job_id": "j2", "elapsed_seconds": None}]},
            ),
        ]
    )
    assert set(records) == {"j1", "j2"}
    with pytest.raises(AssertionError, match="History request must not execute work"):
        _extract_historical_job_records(
            [ToolCall("save_strategy", {}, {"success": False, "error": "rejected"})]
        )

    market_obs = _extract_market_cache_observations(
        [
            ToolCall(
                "inspect_dataset",
                {"bad_arg": 1},
                {
                    "success": False,
                    "error": "unknown arg",
                    "market": {"source": "wrong"},
                },
            ),
            ToolCall("list_jobs", {}, {"items": []}),
            ToolCall("inspect_dataset", {}, {"market": None}),
            ToolCall(
                "inspect_dataset",
                {"config_path": "spot.yaml"},
                {
                    "market_available": True,
                    "market": {
                        "source": "binance_vision",
                        "market_type": "spot",
                        "queries": [{"id": "q1"}],
                        "rows": 3,
                    },
                },
            ),
        ],
        settled=True,
    )
    assert market_obs == {"spot": 3}

    dvol_obs = _extract_dvol_observations(
        [
            ToolCall(
                "inspect_dataset",
                {"config_path": "empty.yaml", "bad_arg": 1},
                {
                    "success": False,
                    "error": "unknown arg",
                    "features": [{"rows": 999}],
                },
            ),
            ToolCall("list_jobs", {}, {"items": []}),
            ToolCall(
                "inspect_dataset",
                {"config_path": "other.yaml"},
                {"features": [{"rows": 1}]},
            ),
            ToolCall(
                "inspect_dataset",
                {"config_path": "short.yaml"},
                {"features": "bad"},
            ),
            ToolCall(
                "inspect_dataset",
                {"config_path": "short.yaml"},
                {"features": [{"rows": 2}]},
            ),
            ToolCall(
                "inspect_dataset",
                {"config_path": "empty.yaml"},
                {"features": []},
            ),
        ],
        ["short.yaml", "empty.yaml"],
    )
    assert dvol_obs == {"short.yaml": {"rows": 2}}


def test_gemini_suppresses_httpx_and_httpcore_logs_and_restores_state(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import logging

    secret = "secret-http-meta-log-4321"
    captured_direct: list[str] = []

    class DirectCaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_direct.append(record.getMessage())

    direct_handler = DirectCaptureHandler()
    httpx_logger = logging.getLogger("httpx")
    httpcore_logger = logging.getLogger("httpcore")
    http11_logger = logging.getLogger("httpcore.http11")
    non_http_logger = logging.getLogger("tradingdev.test_non_http")
    saved_levels = {
        logger: logger.level
        for logger in (httpx_logger, httpcore_logger, http11_logger, non_http_logger)
    }
    saved_disabled = {
        logger: logger.disabled
        for logger in (httpx_logger, httpcore_logger, http11_logger, non_http_logger)
    }
    root_logger = logging.getLogger()
    saved_root_filters = list(root_logger.filters)
    http11_logger.addHandler(direct_handler)
    try:
        for logger in saved_levels:
            logger.setLevel(logging.DEBUG)
            logger.disabled = False

        class LoggingTransport(httpx.AsyncBaseTransport):
            def __init__(self, *, fail: bool) -> None:
                self._fail = fail

            async def handle_async_request(
                self, request: httpx.Request
            ) -> httpx.Response:
                httpx_logger.info("HTTP Request: %s", secret)
                httpcore_logger.debug("send_request_headers %s", secret)
                http11_logger.debug("receive_response_headers %s", secret)
                logging.getLogger("httpcore.lazy_test").debug("lazy %s", secret)
                non_http_logger.info("non-http-visible")
                if self._fail:
                    raise httpx.ConnectError(f"boom {secret}", request=request)
                return _gemini_response([{"text": "ok"}])

            async def aclose(self) -> None:
                http11_logger.debug("aclose %s", secret)

        client, _ = _mock_client()
        with caplog.at_level(logging.DEBUG):
            calls = asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model="gemini-3.5-flash-lite",
                    api_key=secret,
                    timeout_seconds=5.0,
                    transport=LoggingTransport(fail=False),
                )
            )
            assert calls == []
            assert "non-http-visible" in caplog.text
            assert secret not in caplog.text
            assert captured_direct == []
            assert "model round 1: response received" in capsys.readouterr().out

            with pytest.raises(httpx.RequestError):
                asyncio.run(
                    run_gemini_model(
                        client,
                        "Check",
                        model="gemini-3.5-flash-lite",
                        api_key=secret,
                        timeout_seconds=5.0,
                        transport=LoggingTransport(fail=True),
                    )
                )
            assert secret not in caplog.text
            assert captured_direct == []

            for logger in saved_disabled:
                assert logger.disabled is False
            assert list(root_logger.filters) == saved_root_filters

            # After exit, dependency logging works again as originally configured.
            http11_logger.debug("post-run-record")
            assert "post-run-record" in captured_direct
            assert list(caplog.handler.filters) == []

            # Concurrent calls keep suppression active until the last call finishes,
            # preserve pre-disabled loggers, and suppress 429 response.aclose() logs.
            pre_disabled = logging.getLogger("httpcore.pre_disabled")
            pre_disabled.disabled = True
            captured_direct.clear()
            caplog.clear()
            try:
                await_results = asyncio.run(
                    _run_concurrent_gemini(client, secret, http11_logger)
                )
                assert await_results == [[], []]
                assert http11_logger.disabled is False
                assert pre_disabled.disabled is True
                assert captured_direct == []
                assert secret not in caplog.text
            finally:
                pre_disabled.disabled = False

            # 429 retry response.aclose() logs must also be suppressed.
            captured_direct.clear()
            caplog.clear()
            retry_step = 0

            class Closing429Stream(httpx.AsyncByteStream):
                async def __aiter__(self) -> Any:
                    yield b'{"error":{"code":429,"message":"Please retry in 0ms"}}'

                async def aclose(self) -> None:
                    http11_logger.debug("429-aclose %s", secret)

            class Retry429Transport(httpx.AsyncBaseTransport):
                async def handle_async_request(
                    self, request: httpx.Request
                ) -> httpx.Response:
                    nonlocal retry_step
                    retry_step += 1
                    if retry_step == 1:
                        return httpx.Response(
                            429,
                            headers={"content-type": "application/json"},
                            stream=Closing429Stream(),
                            request=request,
                        )
                    return _gemini_response([{"text": "ok"}])

            asyncio.run(
                run_gemini_model(
                    client,
                    "Check",
                    model="gemini-3.5-flash-lite",
                    api_key=secret,
                    timeout_seconds=5.0,
                    transport=Retry429Transport(),
                )
            )
            assert retry_step == 2
            assert captured_direct == []
            assert secret not in caplog.text
    finally:
        http11_logger.removeHandler(direct_handler)
        for logger, level in saved_levels.items():
            logger.setLevel(level)
        for logger, was_disabled in saved_disabled.items():
            logger.disabled = was_disabled


async def _run_concurrent_gemini(
    client: MCPClient, secret: str, http11_logger: Any
) -> list[list[ToolCall]]:
    entered_both = asyncio.Event()
    in_flight = 0

    class ConcurrentLoggingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal in_flight
            in_flight += 1
            if in_flight == 2:
                entered_both.set()
            await entered_both.wait()
            http11_logger.debug("concurrent %s", secret)
            return _gemini_response([{"text": "ok"}])

        async def aclose(self) -> None:
            http11_logger.debug("concurrent-close %s", secret)

    transport = ConcurrentLoggingTransport()
    first, second = await asyncio.gather(
        run_gemini_model(
            client,
            "One",
            model="gemini-3.5-flash-lite",
            api_key=secret,
            timeout_seconds=5.0,
            transport=transport,
        ),
        run_gemini_model(
            client,
            "Two",
            model="gemini-3.5-flash-lite",
            api_key=secret,
            timeout_seconds=5.0,
            transport=transport,
        ),
    )
    return [first, second]
