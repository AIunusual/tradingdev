"""Verify explicit model-test selection in isolated, entirely offline pytest runs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_SUITE = """\
from pathlib import Path

import pytest


def test_offline():
    Path("offline.ran").write_text("done", encoding="utf-8")


@pytest.mark.live_llm
def test_model(pytestconfig):
    provider = pytestconfig.getoption("llm_provider")
    assert provider in {"codex", "local", "gemini"}
    Path("model.ran").write_text(provider, encoding="utf-8")
    Path("model_name.ran").write_text(
        repr(pytestconfig.getoption("llm_model")), encoding="utf-8")
    temperature = pytestconfig.getoption("llm_temperature")
    Path("temperature.ran").write_text(repr(temperature), encoding="utf-8")
    reasoning_effort = pytestconfig.getoption("llm_reasoning_effort")
    Path("reasoning_effort.ran").write_text(repr(reasoning_effort), encoding="utf-8")
"""


def _run_selection(
    root: Path, *arguments: str, overrides: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    (root / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    live_llm: explicit model test\n",
        encoding="utf-8",
    )
    (root / "test_selection.py").write_text(_SUITE, encoding="utf-8")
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
        "TRADINGDEV_GEMINI_MODEL",
        "TRADINGDEV_GEMINI_REASONING_EFFORT",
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
        ("gemini", ["--llm-model", "models/gemini-2.5-pro"]),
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
    if provider == "gemini":
        assert (tmp_path / "model_name.ran").read_text() == "'gemini-2.5-pro'"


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


def test_gemini_settings_do_not_inherit_codex_env_and_accept_overrides(
    tmp_path: Path,
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider=gemini",
        "--llm-temperature=0.4",
        overrides={
            "TRADINGDEV_LLM_MODEL": "codex-only-model",
            "TRADINGDEV_LLM_REASONING_EFFORT": "xhigh",
            "TRADINGDEV_GEMINI_MODEL": "gemini-2.5-flash",
            "TRADINGDEV_GEMINI_REASONING_EFFORT": "HIGH",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "model_name.ran").read_text() == "'gemini-2.5-flash'"
    assert (tmp_path / "reasoning_effort.ran").read_text() == "'high'"
    assert (tmp_path / "temperature.ran").read_text() == "0.4"


@pytest.mark.parametrize(
    ("model", "budget"),
    [
        ("gemini-2.5-flash", "0"),
        ("gemini-2.5-pro", "-1"),
        ("gemini-2.5-pro", "128"),
        ("gemini-2.5-pro", "32768"),
    ],
)
def test_gemini_cli_overrides_env_and_accepts_integer_thinking_budgets(
    tmp_path: Path, model: str, budget: str
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider=gemini",
        f"--llm-model={model}",
        f"--llm-reasoning-effort={budget}",
        overrides={
            "TRADINGDEV_GEMINI_MODEL": "gemini-2.5-flash",
            "TRADINGDEV_GEMINI_REASONING_EFFORT": "low",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "model_name.ran").read_text() == repr(model)
    assert (tmp_path / "reasoning_effort.ran").read_text() == repr(budget)


def test_gemini_4_named_levels_including_xhigh_reach_selected_tests(
    tmp_path: Path,
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider=gemini",
        "--llm-model=gemini-4-neon",
        "--llm-reasoning-effort=XHIGH",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "model_name.ran").read_text() == "'gemini-4-neon'"
    assert (tmp_path / "reasoning_effort.ran").read_text() == "'xhigh'"

    carbon = _run_selection(
        tmp_path,
        "--llm-provider=gemini",
        "--llm-model=gemini-4-carbon",
        "--llm-reasoning-effort=HIGH",
    )
    assert carbon.returncode == 0, carbon.stdout + carbon.stderr
    assert (tmp_path / "model_name.ran").read_text() == "'gemini-4-carbon'"
    assert (tmp_path / "reasoning_effort.ran").read_text() == "'high'"

    pro31 = _run_selection(
        tmp_path,
        "--llm-provider=gemini",
        "--llm-model=gemini-3.1-pro-preview",
        "--llm-reasoning-effort=HIGH",
    )
    assert pro31.returncode == 0, pro31.stdout + pro31.stderr
    assert (tmp_path / "model_name.ran").read_text() == "'gemini-3.1-pro-preview'"
    assert (tmp_path / "reasoning_effort.ran").read_text() == "'high'"

    flash31 = _run_selection(
        tmp_path,
        "--llm-provider=gemini",
        "--llm-model=gemini-3.1-flash-lite",
        "--llm-reasoning-effort=MINIMAL",
    )
    assert flash31.returncode == 0, flash31.stdout + flash31.stderr
    assert (tmp_path / "model_name.ran").read_text() == "'gemini-3.1-flash-lite'"
    assert (tmp_path / "reasoning_effort.ran").read_text() == "'minimal'"


def test_gemini_information_only_allows_blank_model_env_but_rejects_blank_cli_model(
    tmp_path: Path,
) -> None:
    for env_model in ("", "   ", "models/", "../traversal"):
        listed = _run_selection(
            tmp_path,
            "--llm-provider=gemini",
            "--collect-only",
            overrides={"TRADINGDEV_GEMINI_MODEL": env_model},
        )
        assert listed.returncode == 0, listed.stdout + listed.stderr
        assert "test_selection.py::test_model" in listed.stdout
        assert not (tmp_path / "offline.ran").exists()
        assert not (tmp_path / "model.ran").exists()

    for blank_cli in ("", "   "):
        rejected = _run_selection(
            tmp_path,
            "--llm-provider=gemini",
            "--collect-only",
            f"--llm-model={blank_cli}",
        )
        assert rejected.returncode == pytest.ExitCode.USAGE_ERROR
        assert "Gemini LLM tests require --llm-model" in rejected.stderr

    effort_listed = _run_selection(
        tmp_path,
        "--llm-provider=gemini",
        "--collect-only",
        "--llm-reasoning-effort=HIGH",
        overrides={"TRADINGDEV_GEMINI_MODEL": "models/"},
    )
    assert effort_listed.returncode == 0, effort_listed.stdout + effort_listed.stderr
    assert "test_selection.py::test_model" in effort_listed.stdout


@pytest.mark.parametrize(
    ("options", "overrides", "diagnostic"),
    [
        ([], {}, "Gemini LLM tests require --llm-model"),
        (["--llm-model=../traversal"], {}, "valid model identifier"),
        (
            ["--llm-model=gemini-2.5-pro", "--llm-reasoning-effort=xhigh"],
            {},
            "Gemini 2.5 Pro",
        ),
        (
            ["--llm-model=gemini-2.5-pro", "--llm-reasoning-effort=none"],
            {},
            "Gemini 2.5 Pro",
        ),
        (
            ["--llm-model=gemini-2.5-pro", "--llm-reasoning-effort=0"],
            {},
            "Gemini 2.5 Pro",
        ),
        (
            ["--llm-model=gemini-2.5-pro", "--llm-reasoning-effort=127"],
            {},
            "Gemini 2.5 Pro",
        ),
        (
            ["--llm-model=gemini-2.5-pro", "--llm-reasoning-effort=32769"],
            {},
            "Gemini 2.5 Pro",
        ),
        (
            ["--llm-model=gemini-3.1-pro-preview", "--llm-reasoning-effort=minimal"],
            {},
            "low, medium, high",
        ),
        (
            ["--llm-model=gemini-3.8-flash", "--llm-reasoning-effort=minimal"],
            {},
            "gemini-3.8-flash",
        ),
        (
            ["--llm-model=gemini-3.5-flash-lite", "--llm-reasoning-effort=xhigh"],
            {},
            "xhigh is supported only on gemini-4-neon, gemini-4-hydrogen, "
            "and gemini-helium",
        ),
        (
            [],
            {"TRADINGDEV_GEMINI_MODEL": "models/"},
            "valid model identifier",
        ),
        (
            ["--llm-model=gemini-4-neon", "--llm-reasoning-effort=minimal"],
            {},
            "Gemini 4",
        ),
        (
            ["--llm-model=gemini-4-carbon", "--llm-reasoning-effort=xhigh"],
            {},
            "Gemini 4",
        ),
        (
            ["--llm-model=gemini-4-carbon", "--llm-reasoning-effort=none"],
            {},
            "Gemini 4",
        ),
        (
            ["--llm-model=gemini-4-carbon", "--llm-reasoning-effort=2048"],
            {},
            "Gemini 4",
        ),
        (
            ["--llm-model=gemini-2.5-pro", "--llm-reasoning-effort=-2"],
            {},
            "--llm-reasoning-effort",
        ),
        (
            ["--llm-model=gemini-3.5-flash-lite", "--llm-temperature=0.4"],
            {},
            "ignores custom temperature",
        ),
        (
            ["--llm-model=gemini-helium", "--llm-temperature=0.4"],
            {},
            "ignores custom temperature",
        ),
        (
            ["--llm-model=gemini-helium", "--llm-reasoning-effort=none"],
            {},
            "Gemini Helium",
        ),
        (
            ["--llm-model=gemini-3.6-flash", "--llm-temperature=0.4"],
            {},
            "ignores custom temperature",
        ),
        (
            ["--llm-model=gemini-3.8-flash", "--llm-temperature=0.0"],
            {},
            "ignores custom temperature",
        ),
        (
            ["--llm-model=gemini-4-neon", "--llm-temperature=0.2"],
            {},
            "ignores custom temperature",
        ),
        ([], {"TRADINGDEV_GEMINI_MODEL": ""}, "Gemini LLM tests require --llm-model"),
        (
            ["--llm-model=gemini-2.5-pro"],
            {"TRADINGDEV_GEMINI_REASONING_EFFORT": ""},
            "--llm-reasoning-effort",
        ),
        (
            [
                "--llm-model=gemini-2.5-pro",
                "--gemini-base-url=http://generativelanguage.googleapis.com/v1beta",
            ],
            {},
            "--gemini-base-url",
        ),
        (
            [
                "--llm-model=gemini-2.5-pro",
                "--gemini-base-url=https://generativelanguage.googleapis.com/v1beta?key=leak",
            ],
            {},
            "--gemini-base-url",
        ),
        (
            [
                "--llm-model=gemini-2.5-pro",
                "--gemini-base-url=https://generativelanguage.googleapis.com/v1beta?",
            ],
            {},
            "--gemini-base-url",
        ),
        (
            [
                "--llm-model=gemini-2.5-pro",
                "--gemini-base-url=https://@generativelanguage.googleapis.com/v1beta",
            ],
            {},
            "--gemini-base-url",
        ),
        (
            [
                "--llm-model=gemini-3.8-flash",
                "--gemini-base-url=https://generativelanguage.googleapis.com/v1beta\x1b",
            ],
            {},
            "--gemini-base-url",
        ),
        (
            [
                "--llm-model=gemini-3.8-flash",
                "--gemini-base-url=https://☃.example/v1beta",
            ],
            {},
            "--gemini-base-url",
        ),
    ],
)
def test_invalid_gemini_settings_fail_before_tests(
    tmp_path: Path, options: list[str], overrides: dict[str, str], diagnostic: str
) -> None:
    result = _run_selection(
        tmp_path, "--llm-provider=gemini", *options, overrides=overrides
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert diagnostic in result.stderr
    assert "unrecognized arguments" not in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


@pytest.mark.parametrize("source", ["arguments", "environment"])
@pytest.mark.parametrize("flag", ["-l", "--showlocals", "-vl"])
@pytest.mark.parametrize("mode_args", [[], ["--collect-only"]])
def test_gemini_direct_pytest_rejects_showlocals_before_tests(
    tmp_path: Path, source: str, flag: str, mode_args: list[str]
) -> None:
    options = [flag]
    overrides: dict[str, str] = {}
    if source == "environment":
        overrides["PYTEST_ADDOPTS"] = flag
        options = []
    result = _run_selection(
        tmp_path,
        "--llm-provider=gemini",
        "--llm-model=gemini-3.8-flash",
        *mode_args,
        *options,
        overrides=overrides,
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, (
        result.stdout + result.stderr
    )
    assert "showlocals" in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


@pytest.mark.parametrize("effort", ["minimal", "xhigh"])
def test_gemini_helium_accepts_minimal_and_xhigh_reasoning_efforts(
    tmp_path: Path, effort: str
) -> None:
    result = _run_selection(
        tmp_path,
        "--llm-provider=gemini",
        "--llm-model=gemini-helium",
        f"--llm-reasoning-effort={effort}",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "reasoning_effort.ran").read_text(encoding="utf-8") == repr(
        effort
    )


@pytest.mark.parametrize("source", ["arguments", "environment"])
@pytest.mark.parametrize(
    "flags",
    [
        ["-n", "2"],
        ["-n", "auto"],
        ["--tx", "popen"],
        ["-f"],
        ["--looponfail"],
    ],
)
@pytest.mark.parametrize("mode_args", [[], ["--collect-only"]])
def test_gemini_direct_pytest_rejects_parallel_and_looponfail_before_tests(
    tmp_path: Path, source: str, flags: list[str], mode_args: list[str]
) -> None:
    options = flags
    overrides: dict[str, str] = {}
    if source == "environment":
        overrides["PYTEST_ADDOPTS"] = " ".join(flags)
        options = []
    result = _run_selection(
        tmp_path,
        "-p",
        "xdist.plugin",
        "-p",
        "xdist.looponfail",
        "--llm-provider=gemini",
        "--llm-model=gemini-3.8-flash",
        *mode_args,
        *options,
        overrides=overrides,
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, (
        result.stdout + result.stderr
    )
    assert "serial execution" in result.stderr
    assert not (tmp_path / "offline.ran").exists()
    assert not (tmp_path / "model.ran").exists()


@pytest.mark.parametrize("source", ["arguments", "environment"])
def test_gemini_direct_pytest_allows_n_zero(tmp_path: Path, source: str) -> None:
    options = ["-n", "0"]
    overrides: dict[str, str] = {}
    if source == "environment":
        overrides["PYTEST_ADDOPTS"] = "-n 0"
        options = []
    result = _run_selection(
        tmp_path,
        "-p",
        "xdist.plugin",
        "-p",
        "xdist.looponfail",
        "--llm-provider=gemini",
        "--llm-model=gemini-3.8-flash",
        *options,
        overrides=overrides,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
