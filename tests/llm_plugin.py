"""Make model execution an explicit pytest choice, never an implicit expense."""

from __future__ import annotations

import math
import os
import re
from typing import TYPE_CHECKING

import pytest
from tooling.environment import (
    GEMINI_API_BASE_URL,
    EnvironmentCheckError,
    gemini_service_url,
    local_service_address,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_CODEX_MODEL = "gpt-6.1-sol"
DEFAULT_CODEX_REASONING_EFFORT = "high"
CODEX_REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
GEMINI_25_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")
GEMINI_4_REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh")
GEMINI_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")
_GEMINI_MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_GEMINI_4_MODEL_PATTERN = re.compile(r"^gemini-4(?:[.-]|$)", re.IGNORECASE)


def normalize_gemini_model(model: str) -> str:
    """Accept bare model IDs or 'models/<id>' while rejecting URL path traversal."""
    normalized = model.strip().removeprefix("models/")
    if not normalized or _GEMINI_MODEL_ID_PATTERN.fullmatch(normalized) is None:
        raise ValueError(
            "Gemini --llm-model must be a valid model identifier "
            "(for example: gemini-2.5-pro)"
        )
    return normalized


def validate_gemini_reasoning_effort(reasoning_effort: str) -> str:
    """Accept qualitative levels or explicit integer token budgets (-1 or >= 0)."""
    cleaned = reasoning_effort.strip().lower()
    if cleaned in GEMINI_REASONING_EFFORTS:
        return cleaned
    if re.fullmatch(r"-?\d+", cleaned):
        budget = int(cleaned)
        if budget >= -1:
            return str(budget)
    raise ValueError(
        "Gemini --llm-reasoning-effort must be one of "
        + ", ".join(GEMINI_REASONING_EFFORTS)
        + ", or an integer thinking token budget (-1 or >= 0)"
    )


def is_gemini_4_model(model_id: str) -> bool:
    """Return True for Gemini 4 model identifiers (which reject thinkingBudget)."""
    return _GEMINI_4_MODEL_PATTERN.match(model_id) is not None


def validate_gemini_model_reasoning_effort(model_id: str, reasoning_effort: str) -> str:
    """Validate reasoning effort against model-family capabilities."""
    validated = validate_gemini_reasoning_effort(reasoning_effort)
    if is_gemini_4_model(model_id):
        if validated not in GEMINI_4_REASONING_EFFORTS:
            raise ValueError(
                f"Gemini 4 model {model_id!r} does not accept thinkingBudget or "
                "'none'; --llm-reasoning-effort must be one of "
                + ", ".join(GEMINI_4_REASONING_EFFORTS)
            )
        return validated
    if model_id.lower().startswith("gemini-2.5") and validated == "xhigh":
        raise ValueError(
            f"Gemini 2.5 model {model_id!r} --llm-reasoning-effort must be one of "
            + ", ".join(GEMINI_25_REASONING_EFFORTS)
            + ", or an integer thinking token budget (-1 or >= 0)"
        )
    return validated


def gemini_settings(
    model: str | None = None, reasoning_effort: str | None = None
) -> tuple[str, str | None]:
    """Resolve Gemini model and optional reasoning effort without Codex env leakage."""
    raw_model = os.environ.get("TRADINGDEV_GEMINI_MODEL") if model is None else model
    if raw_model is None or not raw_model.strip():
        raise ValueError(
            "Gemini LLM tests require --llm-model "
            "(for example: --llm-model gemini-2.5-pro) or TRADINGDEV_GEMINI_MODEL"
        )
    resolved_model = normalize_gemini_model(raw_model)
    raw_effort = (
        os.environ.get("TRADINGDEV_GEMINI_REASONING_EFFORT")
        if reasoning_effort is None
        else reasoning_effort
    )
    if raw_effort is None:
        return resolved_model, None
    return (
        resolved_model,
        validate_gemini_model_reasoning_effort(resolved_model, raw_effort),
    )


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
        "--llm-provider", choices=("codex", "local", "gemini"), default=None
    )
    group.addoption("--llm-model", default=None)
    group.addoption("--llm-base-url", default="http://localhost:11434/v1")
    group.addoption("--gemini-base-url", default=GEMINI_API_BASE_URL)
    group.addoption("--llm-timeout", type=float, default=600.0)
    group.addoption(
        "--llm-temperature",
        type=float,
        default=None,
        help=(
            "Local/Gemini model sampling override; "
            "omitted uses the server's API defaults"
        ),
    )
    group.addoption(
        "--llm-reasoning-effort",
        default=None,
        help=(
            "Reasoning effort; Codex uses the explicit test baseline, "
            "Local and Gemini use their server defaults when omitted"
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    provider = config.getoption("llm_provider")
    effort = config.getoption("llm_reasoning_effort")
    if effort is not None:
        if provider is None:
            raise pytest.UsageError(
                "--llm-reasoning-effort requires --llm-provider codex, local, or gemini"
            )
        if not effort.strip():
            raise pytest.UsageError("--llm-reasoning-effort must not be empty")
    temperature = config.getoption("llm_temperature")
    if temperature is not None:
        if provider not in {"local", "gemini"}:
            raise pytest.UsageError(
                "--llm-temperature requires --llm-provider local or gemini"
            )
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
    if provider == "local":
        if not config.getoption("llm_model"):
            raise pytest.UsageError("Local LLM tests require --llm-model")
        try:
            local_service_address(config.getoption("llm_base_url"))
        except EnvironmentCheckError as error:
            raise pytest.UsageError(str(error)) from error
    if provider == "gemini":
        information_only = any(
            config.getoption(option, default=False)
            for option in (
                "help",
                "collectonly",
                "showfixtures",
                "show_fixtures_per_test",
                "setupplan",
            )
        )
        try:
            gemini_service_url(config.getoption("gemini_base_url"))
            raw_model = config.getoption("llm_model")
            env_model = os.environ.get("TRADINGDEV_GEMINI_MODEL")
            if (
                information_only
                and raw_model is None
                and (env_model is None or not env_model.strip())
            ):
                raw_effort = (
                    os.environ.get("TRADINGDEV_GEMINI_REASONING_EFFORT")
                    if effort is None
                    else effort
                )
                config.option.llm_reasoning_effort = (
                    None
                    if raw_effort is None
                    else validate_gemini_reasoning_effort(raw_effort)
                )
            else:
                model, resolved_effort = gemini_settings(raw_model, effort)
                config.option.llm_model = model
                config.option.llm_reasoning_effort = resolved_effort
        except (EnvironmentCheckError, ValueError) as error:
            raise pytest.UsageError(str(error)) from error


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


def pytest_report_header(config: pytest.Config) -> str:
    provider = config.getoption("llm_provider")
    if provider == "codex":
        return (
            "LLM tests: codex (explicit opt-in); "
            f"model={config.getoption('llm_model')}, "
            f"reasoning_effort={config.getoption('llm_reasoning_effort')}"
        )
    if provider == "gemini":
        return (
            "LLM tests: gemini (explicit opt-in); "
            f"model={config.getoption('llm_model')}, "
            f"reasoning_effort={config.getoption('llm_reasoning_effort')}"
        )
    return (
        f"LLM tests: {provider} (explicit opt-in)"
        if provider
        else (
            "LLM tests excluded; use scripts/check-llm.sh codex|local "
            "or scripts/check-llm-gemini.sh"
        )
    )
