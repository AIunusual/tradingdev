"""Make model execution an explicit pytest choice, never an implicit expense."""

from __future__ import annotations

import math
import os
import re
from typing import TYPE_CHECKING

import pytest
from tooling.environment import EnvironmentCheckError, local_service_address
from tooling.llm_check import unsupported_codebuddy_selection

if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_CODEX_MODEL = "gpt-6.1-sol"
DEFAULT_CODEX_REASONING_EFFORT = "high"
CODEX_REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
DEFAULT_CODEBUDDY_MODEL = "default-model"
_CODEBUDDY_MODEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def codebuddy_settings(model: str | None = None) -> str:
    """Resolve the selected CodeBuddy CLI model without host model leakage."""
    if model is None:
        raw = os.environ.get("TRADINGDEV_CODEBUDDY_MODEL", DEFAULT_CODEBUDDY_MODEL)
    else:
        raw = model
    if not raw.strip():
        raise ValueError(
            "CodeBuddy --llm-model must be a CLI model ID (for example: default-model)"
        )
    resolved = raw.strip()
    if _CODEBUDDY_MODEL_PATTERN.fullmatch(resolved) is None:
        raise ValueError("CodeBuddy --llm-model must be a valid model identifier")
    return resolved


def codex_settings(
    model: str | None = None, reasoning_effort: str | None = None
) -> tuple[str, str]:
    """Resolve explicit test settings without inheriting the review/host model."""
    if model is None:
        model = os.environ.get("TRADINGDEV_LLM_MODEL", DEFAULT_CODEX_MODEL)
    if not model.strip():
        raise ValueError("Codex test model must not be empty")
    if reasoning_effort is None:
        reasoning_effort = os.environ.get(
            "TRADINGDEV_LLM_REASONING_EFFORT", DEFAULT_CODEX_REASONING_EFFORT
        )
    if reasoning_effort not in CODEX_REASONING_EFFORTS:
        raise ValueError(
            "Codex --llm-reasoning-effort must be one of "
            + ", ".join(CODEX_REASONING_EFFORTS)
        )
    return model, reasoning_effort


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("TradingDev LLM tests")
    group.addoption(
        "--llm-provider", choices=("codex", "local", "codebuddy"), default=None
    )
    group.addoption("--llm-model", default=None)
    group.addoption("--llm-base-url", default="http://localhost:11434/v1")
    group.addoption("--llm-timeout", type=float, default=600.0)
    group.addoption(
        "--llm-temperature",
        type=float,
        default=None,
        help=(
            "Local model sampling override; omitted uses the server's API defaults. "
            "Not supported by --llm-provider codebuddy"
        ),
    )
    group.addoption(
        "--llm-reasoning-effort",
        default=None,
        help=(
            "Reasoning effort; Codex uses the explicit test baseline, "
            "Local uses its server default. "
            "Not supported by --llm-provider codebuddy"
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    provider = config.getoption("llm_provider")
    effort = config.getoption("llm_reasoning_effort")
    if effort is not None:
        if provider is None:
            raise pytest.UsageError(
                "--llm-reasoning-effort requires --llm-provider codex, local, "
                "or codebuddy"
            )
        if provider == "codebuddy":
            raise pytest.UsageError(
                "--llm-reasoning-effort is not supported by --llm-provider codebuddy"
            )
        if not effort.strip():
            raise pytest.UsageError("--llm-reasoning-effort must not be empty")
    temperature = config.getoption("llm_temperature")
    if temperature is not None:
        if provider == "codebuddy":
            raise pytest.UsageError(
                "--llm-temperature is not supported by --llm-provider codebuddy"
            )
        if provider != "local":
            raise pytest.UsageError("--llm-temperature requires --llm-provider local")
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise pytest.UsageError(
                "--llm-temperature must be finite and between 0 and 2"
            )
    if provider is None:
        return
    timeout = config.getoption("llm_timeout")
    if not math.isfinite(timeout) or timeout <= 0:
        raise pytest.UsageError("--llm-timeout must be finite and positive")
    if provider == "codex":
        try:
            model, effort = codex_settings(config.getoption("llm_model"), effort)
        except ValueError as error:
            raise pytest.UsageError(str(error)) from error
        config.option.llm_model = model
        config.option.llm_reasoning_effort = effort
    if provider == "codebuddy":
        try:
            config.option.llm_model = codebuddy_settings(config.getoption("llm_model"))
        except ValueError as error:
            raise pytest.UsageError(str(error)) from error
    if provider == "local":
        if not config.getoption("llm_model"):
            raise pytest.UsageError("Local LLM tests require --llm-model")
        try:
            local_service_address(config.getoption("llm_base_url"))
        except EnvironmentCheckError as error:
            raise pytest.UsageError(str(error)) from error


_INFORMATION_ONLY_OPTIONS = (
    "collectonly",
    "showfixtures",
    "show_fixtures_per_test",
    "setupplan",
)


def _information_only(config: pytest.Config) -> bool:
    return any(
        config.getoption(option, default=False) for option in _INFORMATION_ONLY_OPTIONS
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Refuse unwired CodeBuddy scenarios before a live test calls a model."""
    if item.config.getoption("llm_provider") != "codebuddy":
        return
    if item.get_closest_marker("live_llm") is None:
        return
    if _information_only(item.config):
        return
    unsupported = unsupported_codebuddy_selection([item])
    if unsupported:
        raise pytest.UsageError(
            "CodeBuddy supports only wired scenarios; unsupported selection: "
            + ", ".join(unsupported)
        )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("llm_provider") is not None:
        return
    deselected: Sequence[pytest.Item] = [
        item for item in items if item.get_closest_marker("live_llm") is not None
    ]
    items[:] = [item for item in items if item not in deselected]
    config.hook.pytest_deselected(items=deselected)


def pytest_collection_finish(session: pytest.Session) -> None:
    """Reject an entire CodeBuddy selection after -k deselection, before setup."""
    if session.config.getoption("llm_provider") != "codebuddy":
        return
    if _information_only(session.config):
        return
    supported_live = [
        item
        for item in session.items
        if item.get_closest_marker("live_llm") is not None
    ]
    unsupported = unsupported_codebuddy_selection(supported_live)
    if unsupported:
        raise pytest.UsageError(
            "CodeBuddy supports only wired scenarios; unsupported selection: "
            + ", ".join(unsupported)
        )


def pytest_report_header(config: pytest.Config) -> str:
    provider = config.getoption("llm_provider")
    if provider == "codex":
        return (
            "LLM tests: codex (explicit opt-in); "
            f"model={config.getoption('llm_model')}, "
            f"reasoning_effort={config.getoption('llm_reasoning_effort')}"
        )
    if provider == "codebuddy":
        return (
            "LLM tests: codebuddy (explicit opt-in); "
            f"model={config.getoption('llm_model')}"
        )
    return (
        f"LLM tests: {provider} (explicit opt-in)"
        if provider
        else (
            "LLM tests excluded; use scripts/check-llm.sh codex|local or "
            "scripts/check-llm-codebuddy.sh for codebuddy"
        )
    )
