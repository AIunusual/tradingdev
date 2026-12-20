"""Verify explicit model-test selection in isolated, entirely offline pytest runs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tooling import environment as tooling_environment
from tooling import llm_check
from tooling.llm_check import CODEBUDDY_SCENARIOS, unsupported_codebuddy_selection

_SUITE = """\
from pathlib import Path

import pytest


def test_offline():
    Path("offline.ran").write_text("done", encoding="utf-8")


@pytest.mark.live_llm
def test_natural_request_recovers_saved_report_version(pytestconfig):
    provider = pytestconfig.getoption("llm_provider")
    assert provider in {"codex", "local", "codebuddy"}
    Path("model.ran").write_text(provider, encoding="utf-8")
    Path("model_name.ran").write_text(
        repr(pytestconfig.getoption("llm_model")), encoding="utf-8")
    temperature = pytestconfig.getoption("llm_temperature")
    Path("temperature.ran").write_text(repr(temperature), encoding="utf-8")
    reasoning_effort = pytestconfig.getoption("llm_reasoning_effort")
    Path("reasoning_effort.ran").write_text(repr(reasoning_effort), encoding="utf-8")
"""


def _run_selection(
    root: Path,
    *arguments: str,
    overrides: dict[str, str] | None = None,
    live_name: str = "test_natural_request_recovers_saved_report_version",
    extra_live_name: str | None = None,
) -> subprocess.CompletedProcess[str]:
    (root / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    live_llm: explicit model test\n",
        encoding="utf-8",
    )
    suite = _SUITE.replace(
        "test_natural_request_recovers_saved_report_version", live_name
    )
    if extra_live_name is not None:
        suite += (
            "\n\n@pytest.mark.live_llm\n"
            f"def {extra_live_name}(pytestconfig):\n"
            "    del pytestconfig\n"
            "    Path('unwired.ran').write_text('bad', encoding='utf-8')\n"
        )
    (root / "test_selection.py").write_text(suite, encoding="utf-8")
    environment = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_ADDOPTS": "",
        "PYTEST_PLUGINS": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key in (
        "TRADINGDEV_LLM_MODEL",
        "TRADINGDEV_LLM_REASONING_EFFORT",
        "TRADINGDEV_CODEBUDDY_MODEL",
    ):
        environment.pop(key, None)
    environment.update(overrides or {})
    return subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tests.llm_plugin",
            "-p",
            "no:cacheprovider",
            "-q",
            *arguments,
            "test_selection.py",
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def test_default_run_deselects_live_models_without_skipping(tmp_path: Path) -> None:
    result = _run_selection(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed, 1 deselected" in result.stdout
    assert "skipped" not in result.stdout
    assert (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


@pytest.mark.parametrize(
    ("provider", "options"),
    [
        ("codex", []),
        ("local", ["--llm-model", "fixture-model"]),
        ("codebuddy", []),
    ],
)
def test_explicit_provider_includes_live_tests(
    tmp_path: Path, provider: str, options: list[str]
) -> None:
    result = _run_selection(tmp_path, "--llm-provider", provider, *options)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert (tmp_path / "model.ran").read_text(encoding="utf-8") == provider
    assert (tmp_path / "offline.ran").exists()
    assert (tmp_path / "temperature.ran").read_text(encoding="utf-8") == "None"
    assert (tmp_path / "reasoning_effort.ran").read_text(encoding="utf-8") == (
        "'high'" if provider == "codex" else "None"
    )
    if provider == "codex":
        assert (tmp_path / "model_name.ran").read_text() == "'gpt-6.1-sol'"
    if provider == "codebuddy":
        assert (tmp_path / "model_name.ran").read_text() == "'default-model'"


def test_direct_codebuddy_rejects_a_mixed_selection_before_any_model_call(
    tmp_path: Path,
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider",
        "codebuddy",
        extra_live_name="test_llm_authors_backtests_and_queries_results",
    )

    assert result.returncode != 0, result.stdout + result.stderr
    assert "CodeBuddy supports only wired scenarios" in result.stdout + result.stderr
    assert not (tmp_path / "model.ran").exists()
    assert not (tmp_path / "unwired.ran").exists()


def test_codebuddy_prerequisites_validate_only_live_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tooling.llm_check import _Prerequisites

    monkeypatch.setattr(
        tooling_environment, "require_strategy_runtime", lambda: "fixture-image"
    )
    observed_model: list[str | None] = []

    def require_codebuddy(model: str | None = None) -> str:
        observed_model.append(model)
        return "fixture"

    monkeypatch.setattr(tooling_environment, "require_codebuddy", require_codebuddy)
    options = {
        "collectonly": False,
        "showfixtures": False,
        "show_fixtures_per_test": False,
        "setupplan": False,
        "llm_provider": "codebuddy",
        "llm_base_url": None,
        "llm_model": "selected-model",
    }
    config = SimpleNamespace(
        getoption=lambda name, default=False: options.get(name, default)
    )
    live_name = CODEBUDDY_SCENARIOS[0]
    offline = SimpleNamespace(
        nodeid="test_selection.py::test_offline",
        originalname="test_offline",
        get_closest_marker=lambda name: None,
    )
    live = SimpleNamespace(
        nodeid=f"test_selection.py::{live_name}",
        originalname=live_name,
        get_closest_marker=lambda name: object() if name == "live_llm" else None,
    )
    session: Any = SimpleNamespace(config=config, items=[offline, live])

    _Prerequisites().pytest_collection_finish(session)

    assert observed_model == ["selected-model"]


def test_codebuddy_default_model_is_isolated_from_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRADINGDEV_CODEBUDDY_MODEL", "fast-model")

    result = _run_selection(tmp_path, "--llm-provider", "codebuddy")

    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "model_name.ran").read_text(encoding="utf-8") == (
        "'default-model'"
    )


def test_excluded_header_points_each_provider_to_its_script(tmp_path: Path) -> None:
    result = _run_selection(tmp_path, "-vv")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "LLM tests excluded; use scripts/check-llm.sh codex|local" in result.stdout
    assert "scripts/check-llm-codebuddy.sh" in result.stdout


def test_direct_codebuddy_pytest_rejects_unwired_scenario(tmp_path: Path) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider",
        "codebuddy",
        live_name="test_llm_authors_backtests_and_queries_results",
    )

    assert result.returncode == pytest.ExitCode.USAGE_ERROR, (
        result.stdout + result.stderr
    )
    assert "CodeBuddy supports only wired scenarios" in result.stdout + result.stderr
    assert not (tmp_path / "model.ran").exists()


def test_codebuddy_setup_hook_exempts_only_information_modes() -> None:
    from tests import llm_plugin

    options = {"llm_provider": "codebuddy", "collectonly": True}
    config = SimpleNamespace(
        getoption=lambda name, default=False: options.get(name, default)
    )
    item: Any = SimpleNamespace(
        config=config,
        nodeid="test_selection.py::test_unwired",
        originalname="test_unwired",
        get_closest_marker=lambda name: object() if name == "live_llm" else None,
    )

    llm_plugin.pytest_runtest_setup(item)

    options["collectonly"] = False
    with pytest.raises(pytest.UsageError, match="CodeBuddy supports only wired"):
        llm_plugin.pytest_runtest_setup(item)


def test_codebuddy_collection_finish_exempts_information_modes() -> None:
    from tests import llm_plugin

    options = {"llm_provider": "codebuddy", "collectonly": True}
    config = SimpleNamespace(
        getoption=lambda name, default=False: options.get(name, default)
    )
    live: Any = SimpleNamespace(
        nodeid="test_selection.py::test_unwired",
        originalname="test_unwired",
        get_closest_marker=lambda name: object() if name == "live_llm" else None,
    )
    session: Any = SimpleNamespace(config=config, items=[live])

    llm_plugin.pytest_collection_finish(session)

    options["collectonly"] = False
    with pytest.raises(pytest.UsageError, match="CodeBuddy supports only wired"):
        llm_plugin.pytest_collection_finish(session)


@pytest.mark.parametrize("option", ["--collect-only", "--setup-plan"])
def test_codebuddy_information_modes_allow_unwired_scenarios(
    tmp_path: Path, option: str
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider",
        "codebuddy",
        option,
        "-q",
        live_name="test_llm_authors_backtests_and_queries_results",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "CodeBuddy supports only wired scenarios" not in result.stdout + result.stderr
    )
    assert not (tmp_path / "model.ran").exists()
    assert not (tmp_path / "unwired.ran").exists()


@pytest.mark.parametrize(
    ("options", "diagnostic"),
    [
        ([], "Local LLM tests require --llm-model"),
        (
            ["--llm-model", "fixture", "--llm-base-url", "https://example.com/v1"],
            "local loopback",
        ),
        (
            [
                "--llm-model",
                "fixture",
                "--llm-base-url",
                "http://localhost.example.com/v1",
            ],
            "local loopback",
        ),
        (
            [
                "--llm-model",
                "fixture",
                "--llm-base-url",
                "http://user:secret@localhost/v1",
            ],
            "local loopback",
        ),
        (
            [
                "--llm-model",
                "fixture",
                "--llm-base-url",
                "http://localhost/v1?target=remote",
            ],
            "local loopback",
        ),
    ],
    ids=["missing-model", "remote-host", "deceptive-host", "credentials", "query"],
)
def test_invalid_local_configuration_fails_before_any_test_executes(
    tmp_path: Path, options: list[str], diagnostic: str
) -> None:
    result = _run_selection(tmp_path, "--llm-provider", "local", *options)
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert diagnostic in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


@pytest.mark.parametrize(
    "base_url",
    [
        "http://[::1/v1",
        "http://[not-ipv6]/v1",
        "http://localhost:not-a-port/v1",
        "http://localhost:65536/v1",
        "http://127.0.0.1:-1/v1",
        "http://[::1]:65536/v1",
    ],
    ids=[
        "unclosed-ipv6",
        "invalid-ipv6",
        "nonnumeric-port",
        "oversized-port",
        "negative-port",
        "ipv6-oversized-port",
    ],
)
def test_malformed_local_url_is_usage_error_before_any_test_executes(
    tmp_path: Path, base_url: str
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider=local",
        "--llm-model=fixture",
        f"--llm-base-url={base_url}",
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stderr
    assert "--llm-base-url must be a local loopback URL" in result.stderr
    assert "INTERNALERROR" not in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:11434/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:11434/v1",
        "https://localhost/v1",
        "http://[::1]/v1",
    ],
)
def test_valid_local_url_allows_selected_tests(tmp_path: Path, base_url: str) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider=local",
        "--llm-model=fixture",
        f"--llm-base-url={base_url}",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert (tmp_path / "offline.ran").exists()
    assert (tmp_path / "model.ran").read_text(encoding="utf-8") == "local"


@pytest.mark.parametrize("timeout", ["nan", "inf", "-inf", "0", "-1"])
def test_nonfinite_or_nonpositive_model_timeout_is_rejected(
    tmp_path: Path, timeout: str
) -> None:
    result = _run_selection(
        tmp_path, "--llm-provider", "codex", f"--llm-timeout={timeout}"
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "--llm-timeout must be finite and positive" in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


@pytest.mark.parametrize("temperature", [0.0, 0.7, 2.0])
def test_explicit_local_temperature_reaches_selected_tests(
    tmp_path: Path, temperature: float
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider=local",
        "--llm-model=fixture",
        f"--llm-temperature={temperature}",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert (tmp_path / "temperature.ran").read_text(encoding="utf-8") == repr(
        temperature
    )


@pytest.mark.parametrize("temperature", ["nan", "inf", "-inf", "-0.1", "2.1"])
def test_invalid_local_temperature_fails_before_any_test_executes(
    tmp_path: Path, temperature: str
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider=local",
        "--llm-model=fixture",
        f"--llm-temperature={temperature}",
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "--llm-temperature" in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


@pytest.mark.parametrize("provider", [None, "codex"])
def test_temperature_requires_explicit_local_provider(
    tmp_path: Path, provider: str | None
) -> None:
    options = [] if provider is None else [f"--llm-provider={provider}"]
    result = _run_selection(tmp_path, *options, "--llm-temperature=0.7")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "--llm-temperature" in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


def test_explicit_local_reasoning_effort_reaches_selected_tests(
    tmp_path: Path,
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider=local",
        "--llm-model=fixture",
        "--llm-reasoning-effort=low",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert (tmp_path / "reasoning_effort.ran").read_text(encoding="utf-8") == "'low'"


def test_blank_local_reasoning_effort_fails_before_any_test_executes(
    tmp_path: Path,
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider=local",
        "--llm-model=fixture",
        "--llm-reasoning-effort= ",
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "--llm-reasoning-effort" in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


def test_reasoning_effort_requires_explicit_provider(tmp_path: Path) -> None:
    result = _run_selection(tmp_path, "--llm-reasoning-effort=low")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "--llm-reasoning-effort" in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


@pytest.mark.parametrize(
    ("options", "overrides", "expected_model", "expected_effort"),
    [
        (
            [],
            {
                "TRADINGDEV_CODEX_MODEL": "old-shared-model",
                "TRADINGDEV_DOC_REVIEW_MODEL": "review-model",
            },
            "gpt-6.1-sol",
            "high",
        ),
        (
            [],
            {
                "TRADINGDEV_LLM_MODEL": "configured-model",
                "TRADINGDEV_LLM_REASONING_EFFORT": "high",
            },
            "configured-model",
            "high",
        ),
        (
            ["--llm-model=explicit-model", "--llm-reasoning-effort=medium"],
            {
                "TRADINGDEV_LLM_MODEL": "configured-model",
                "TRADINGDEV_LLM_REASONING_EFFORT": "high",
            },
            "explicit-model",
            "medium",
        ),
    ],
    ids=["isolated-baseline", "test-environment", "explicit-overrides"],
)
def test_codex_settings_reach_selected_tests(
    tmp_path: Path,
    options: list[str],
    overrides: dict[str, str],
    expected_model: str,
    expected_effort: str,
) -> None:
    result = _run_selection(
        tmp_path, "--llm-provider=codex", *options, overrides=overrides
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "model_name.ran").read_text() == repr(expected_model)
    assert (tmp_path / "reasoning_effort.ran").read_text() == repr(expected_effort)


@pytest.mark.parametrize(
    ("options", "overrides"),
    [
        (["--llm-model= "], {}),
        (["--llm-reasoning-effort=ultra"], {}),
        (["--llm-reasoning-effort=typo"], {}),
        ([], {"TRADINGDEV_LLM_MODEL": ""}),
        ([], {"TRADINGDEV_LLM_REASONING_EFFORT": ""}),
    ],
)
def test_invalid_codex_settings_fail_before_tests(
    tmp_path: Path, options: list[str], overrides: dict[str, str]
) -> None:
    result = _run_selection(
        tmp_path, "--llm-provider=codex", *options, overrides=overrides
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


def test_codebuddy_guard_accepts_wired_scenarios() -> None:
    supported = [
        SimpleNamespace(nodeid=f"tests/e2e/scenario.py::{name}", originalname=name)
        for name in CODEBUDDY_SCENARIOS
    ]
    other = SimpleNamespace(
        nodeid="tests/e2e/test_llm_workflows.py::test_workflows",
        originalname="test_workflows",
    )

    assert unsupported_codebuddy_selection(supported) == []
    assert unsupported_codebuddy_selection([*supported, other]) == [other.nodeid]


def test_codebuddy_guard_accepts_cleanup_scenario() -> None:
    cleanup = SimpleNamespace(
        nodeid=(
            "tests/e2e/test_llm_cleanup.py::"
            "test_llm_previews_then_cleans_only_authorized_drafts"
        ),
        originalname="test_llm_previews_then_cleans_only_authorized_drafts",
    )

    assert unsupported_codebuddy_selection([cleanup]) == []


def test_codebuddy_guard_accepts_only_wired_http_case() -> None:
    wired = SimpleNamespace(
        nodeid=(
            "tests/e2e/test_llm_http_delivery.py::"
            "test_remote_http_reading_and_followup[report-True]"
        ),
        originalname="test_remote_http_reading_and_followup",
    )
    other = SimpleNamespace(
        nodeid=(
            "tests/e2e/test_llm_http_delivery.py::"
            "test_remote_http_reading_and_followup[confirmation-True]"
        ),
        originalname="test_remote_http_reading_and_followup",
    )

    assert unsupported_codebuddy_selection([wired]) == []
    assert unsupported_codebuddy_selection([other]) == [other.nodeid]


def test_codebuddy_guard_accepts_only_wired_sma_case() -> None:
    wired = SimpleNamespace(
        nodeid=(
            "tests/e2e/test_llm_workflows.py::"
            "test_llm_authors_backtests_and_queries_results[sma]"
        ),
        originalname="test_llm_authors_backtests_and_queries_results",
    )
    other = SimpleNamespace(
        nodeid=(
            "tests/e2e/test_llm_workflows.py::"
            "test_llm_authors_backtests_and_queries_results[momentum]"
        ),
        originalname="test_llm_authors_backtests_and_queries_results",
    )

    assert unsupported_codebuddy_selection([wired]) == []
    assert unsupported_codebuddy_selection([other]) == [other.nodeid]


def test_codebuddy_guard_accepts_only_wired_novice_case() -> None:
    wired = SimpleNamespace(
        nodeid=(
            "tests/e2e/test_llm_novice_intake.py::"
            "test_novice_missing_input_asks_before_work[strategy_idea]"
        ),
        originalname="test_novice_missing_input_asks_before_work",
    )
    other = SimpleNamespace(
        nodeid=(
            "tests/e2e/test_llm_novice_intake.py::"
            "test_novice_missing_input_asks_before_work[instrument]"
        ),
        originalname="test_novice_missing_input_asks_before_work",
    )

    assert unsupported_codebuddy_selection([wired]) == []
    assert unsupported_codebuddy_selection([other]) == [other.nodeid]


def test_codebuddy_explicit_model_reaches_selected_tests(tmp_path: Path) -> None:
    result = _run_selection(
        tmp_path, "--llm-provider=codebuddy", "--llm-model=fast-model"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "model.ran").read_text(encoding="utf-8") == "codebuddy"
    assert (tmp_path / "model_name.ran").read_text(encoding="utf-8") == "'fast-model'"


@pytest.mark.parametrize(
    "option",
    ["--llm-temperature=0.7", "--llm-reasoning-effort=high"],
    ids=["temperature", "reasoning-effort"],
)
def test_codebuddy_rejects_unsupported_sampling_options(
    tmp_path: Path, option: str
) -> None:
    result = _run_selection(tmp_path, "--llm-provider=codebuddy", option)
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "not supported by --llm-provider codebuddy" in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


def _run_codebuddy_script(*arguments: str) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).resolve().parents[2]
    environment = {**os.environ, "PYTEST_ADDOPTS": ""}
    return subprocess.run(  # noqa: S603
        ["/bin/bash", str(root / "scripts/check-llm-codebuddy.sh"), *arguments],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def test_codebuddy_script_rejects_redundant_provider_argument() -> None:
    result = _run_codebuddy_script("codebuddy")

    assert result.returncode == 2, result.stdout + result.stderr
    assert "already selects" in result.stderr
    assert "file or directory not found" not in result.stderr


def test_codebuddy_script_forwards_model_selection_and_timeout() -> None:
    result = _run_codebuddy_script(
        "--collect-only",
        "-q",
        "--llm-model",
        "fixture-model",
        "--llm-timeout",
        "7",
        "-k",
        CODEBUDDY_SCENARIOS[0],
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "model=fixture-model" in result.stdout
    assert "1/76 tests collected" in result.stdout


def test_codebuddy_script_clears_parent_pytest_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTEST_ADDOPTS", "-n 2")
    result = _run_codebuddy_script(
        "--collect-only",
        "-q",
        "-k",
        CODEBUDDY_SCENARIOS[0],
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1/76 tests collected" in result.stdout


def test_codebuddy_script_forwards_invalid_timeout_to_argparse() -> None:
    result = _run_codebuddy_script("--collect-only", "--llm-timeout", "not-a-number")

    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "argument --llm-timeout" in result.stderr
    assert "invalid float value" in result.stderr


def test_codebuddy_require_provider_rejects_later_override() -> None:
    config = SimpleNamespace(
        getoption=lambda name: "codex" if name == "llm_provider" else None
    )

    with pytest.raises(pytest.UsageError, match="fixed to codebuddy"):
        llm_check.require_codebuddy_provider(config)


def test_codebuddy_require_provider_accepts_codebuddy() -> None:
    config = SimpleNamespace(getoption=lambda name: "codebuddy")

    llm_check.require_codebuddy_provider(config)


def test_codebuddy_main_installs_fixed_provider_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_pytest_main(arguments: list[str], plugins: list[Any] | None = None) -> int:
        captured["arguments"] = arguments
        captured["plugins"] = plugins
        return 0

    monkeypatch.setattr(tooling_environment, "require_packages", lambda name: None)
    monkeypatch.setattr(pytest, "main", fake_pytest_main)
    monkeypatch.setattr(sys, "argv", ["llm_check", "codebuddy", "--collect-only"])

    assert llm_check.main() == 0
    assert len(captured["plugins"]) == 3
    guard = captured["plugins"][-1]
    codex = SimpleNamespace(getoption=lambda name: "codex")
    with pytest.raises(pytest.UsageError, match="fixed to codebuddy"):
        next(guard.pytest_cmdline_main(codex))
    accepted = guard.pytest_cmdline_main(
        SimpleNamespace(getoption=lambda name: "codebuddy")
    )
    next(accepted)
    with pytest.raises(StopIteration):
        next(accepted)

    monkeypatch.setattr(sys, "argv", ["llm_check", "codex"])
    assert llm_check.main() == 0
    assert len(captured["plugins"]) == 2


def test_codebuddy_script_rejects_provider_override_from_response_file(
    tmp_path: Path,
) -> None:
    options = tmp_path / "options"
    options.write_text("--llm-provider=codex\n", encoding="utf-8")

    result = _run_codebuddy_script(
        "--collect-only", "-q", "-k", CODEBUDDY_SCENARIOS[0], f"@{options}"
    )

    assert result.returncode == pytest.ExitCode.USAGE_ERROR, (
        result.stdout + result.stderr
    )
    assert "fixed to codebuddy" in result.stderr
    assert "Live-test prerequisites passed" not in result.stdout


def test_codebuddy_script_collect_only_lists_all_missing_input_cases() -> None:
    result = _run_codebuddy_script(
        "--collect-only", "-q", "-k", "novice_missing_input_asks_before_work"
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "4 selected" in result.stdout
    assert "unsupported selection" not in result.stderr


def test_codebuddy_script_accepts_response_file_without_provider_override(
    tmp_path: Path,
) -> None:
    options = tmp_path / "options"
    options.write_text("--llm-timeout=9\n", encoding="utf-8")

    result = _run_codebuddy_script(
        "--collect-only", "-q", "-k", CODEBUDDY_SCENARIOS[0], f"@{options}"
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1/76 tests collected" in result.stdout
