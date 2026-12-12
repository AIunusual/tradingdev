"""The HTTP harness forwards the server's initialization instructions."""

from __future__ import annotations

import asyncio
import shutil

import pytest
from tests.mcp.http_harness import http_plan_server
from tooling.process_guard import ProcessCleanupError

from tradingdev.mcp.prompts import SERVER_INSTRUCTIONS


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


def test_http_workspace_retains_files_on_known_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = None
    failure: ProcessCleanupError | None = None

    async def check() -> None:
        nonlocal root, failure
        try:
            async with http_plan_server(monkeypatch) as runtime:
                root = runtime.root
                failure = ProcessCleanupError(
                    "injected cleanup uncertainty", retained_workspaces=[root]
                )
                raise failure
        except ProcessCleanupError as error:
            assert error is failure
            assert root is not None and root.exists()
        else:
            pytest.fail("ProcessCleanupError was not propagated")

    try:
        asyncio.run(check())
    finally:
        if root is not None and root.exists():
            shutil.rmtree(root)
