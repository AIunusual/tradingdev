"""The HTTP harness forwards the server's initialization instructions."""

from __future__ import annotations

import asyncio
import shutil
from typing import TYPE_CHECKING

import pytest
from tests.mcp import http_harness
from tests.mcp.http_harness import http_plan_server
from tooling.process_guard import ProcessCleanupError

from tradingdev.mcp.prompts import SERVER_INSTRUCTIONS

if TYPE_CHECKING:
    from pathlib import Path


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


def test_http_retain_scan_handles_cyclic_exception_contexts(tmp_path: Path) -> None:
    first = RuntimeError("first failure")
    second = RuntimeError("second failure")
    first.__context__ = second
    second.__context__ = first

    assert http_harness._retains_workspace(first, tmp_path) is False


def test_http_workspace_removes_files_on_unrelated_exception_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = None
    failure = ExceptionGroup(
        "unrelated group", [RuntimeError("unrelated test failure")]
    )

    async def check() -> None:
        nonlocal root
        async with http_plan_server(monkeypatch) as runtime:
            root = runtime.root
            raise failure

    with pytest.raises(BaseExceptionGroup) as error:
        asyncio.run(check())
    assert error.value is failure
    assert root is not None
    assert not root.exists()


def _nested_exceptions(error: BaseException) -> list[BaseException]:
    if not isinstance(error, BaseExceptionGroup):
        return [error]
    nested: list[BaseException] = []
    for child in error.exceptions:
        nested.extend(_nested_exceptions(child))
    return nested


@pytest.mark.parametrize("link", ["context", "cause"])
def test_http_retains_workspace_from_chained_error(tmp_path: Path, link: str) -> None:
    retained = ProcessCleanupError(
        "injected cleanup uncertainty", retained_workspaces=[tmp_path]
    )
    if link == "cause":
        replacement = RuntimeError("injected worker stop failure")
        try:
            raise replacement from retained
        except RuntimeError as error:
            replacement = error
    else:
        try:
            raise retained
        except ProcessCleanupError:
            try:
                raise RuntimeError("injected worker stop failure")
            except RuntimeError as error:
                replacement = error

    assert http_harness._retains_workspace(replacement, tmp_path)


def test_http_workspace_retains_cleanup_error_raised_inside_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = None
    failure: ProcessCleanupError | None = None

    async def check() -> None:
        nonlocal root, failure
        async with http_plan_server(monkeypatch) as runtime:
            root = runtime.root
            failure = ProcessCleanupError(
                "injected cleanup uncertainty", retained_workspaces=[root]
            )
            async with runtime.connect():
                raise failure

    try:
        with pytest.raises(BaseExceptionGroup) as error:
            asyncio.run(check())
        assert any(nested is failure for nested in _nested_exceptions(error.value)), (
            "Original cleanup error must remain inside the exception group"
        )
        assert root is not None and root.exists()
    finally:
        if root is not None and root.exists():
            shutil.rmtree(root)
