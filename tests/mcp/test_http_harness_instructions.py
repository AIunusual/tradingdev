"""The HTTP harness forwards the server's initialization instructions."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from tests.mcp.http_harness import http_plan_server

from tradingdev.mcp.prompts import SERVER_INSTRUCTIONS

if TYPE_CHECKING:
    import pytest


def test_http_client_receives_server_initialization_instructions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check() -> None:
        async with (
            http_plan_server(monkeypatch) as runtime,
            runtime.connect() as client,
        ):
            assert client.instructions == SERVER_INSTRUCTIONS
            assert "save_strategy" in client.instructions

    asyncio.run(check())
