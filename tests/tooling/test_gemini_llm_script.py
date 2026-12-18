"""Exercise scripts/check-llm-gemini.sh with offline pytest scenario fixtures."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import TYPE_CHECKING

import pytest
from tooling.llm_check import _SCENARIOS
from tooling.process_guard import run_captured

if TYPE_CHECKING:
    from collections.abc import Iterator

_REPOSITORY = Path(__file__).resolve().parents[2]
_PROGRESS = "offline gemini fixture progress before completion"
_WORKFLOW_SUITE = f"""\
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.live_llm


@pytest.fixture(autouse=True)
def record_setup():
    Path("setup.ran").touch()


def test_01_workflow(pytestconfig):
    assert pytestconfig.getoption("llm_provider") == "gemini"
    assert pytestconfig.getoption("llm_model") == "gemini-2.5-pro"
    print({_PROGRESS!r}, flush=True)
    assert sys.__stdin__.readline() == "release\\n"
    Path("completed.ran").write_text("done", encoding="utf-8")
    pytest.fail("intentional offline gemini workflow failure")


def test_02_after_failure():
    Path("second.ran").write_text("unexpected", encoding="utf-8")


def test_03_excluded():
    pytest.fail("the -k option was not forwarded")
"""


def _script_environment(tmp_path: Path) -> dict[str, str]:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "tests/e2e").mkdir(parents=True)
    shutil.copy2(
        _REPOSITORY / "scripts/check-llm-gemini.sh",
        tmp_path / "scripts/check-llm-gemini.sh",
    )
    shutil.copy2(_REPOSITORY / "tests/llm_plugin.py", tmp_path / "conftest.py")
    (tmp_path / "tooling").mkdir()
    (tmp_path / "tooling/__init__.py").touch()
    for name in (
        "environment.py",
        "gemini_llm_check.py",
        "llm_check.py",
        "process_guard.py",
    ):
        shutil.copy2(_REPOSITORY / "tooling" / name, tmp_path / "tooling" / name)
    with (tmp_path / "conftest.py").open("a", encoding="utf-8") as conftest:
        conftest.write("""
from pathlib import Path
from tooling import environment

def probe(name):
    with Path("environment.ran").open("a", encoding="utf-8") as log:
        log.write(name + "\\n")
    if os.environ.get("TRADINGDEV_TEST_ENV_FAILURE") == name:
        raise environment.EnvironmentCheckError("fixture prerequisite unavailable")
    if os.environ.get("TRADINGDEV_TEST_ENV_FAILURE") == "cleanup":
        from tooling.process_guard import ProcessCleanupError
        raise ProcessCleanupError("fixture probe cleanup unverified")
    return "fixture"

environment.require_strategy_runtime = lambda: probe("runtime")
environment.require_gemini_api = lambda _url="": probe("gemini")
""")
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    live_llm: offline gemini launcher fixture\n",
        encoding="utf-8",
    )
    (tmp_path / "tests/e2e/test_llm_workflows.py").write_text(
        _WORKFLOW_SUITE, encoding="utf-8"
    )
    for name in _SCENARIOS:
        if name == "workflows":
            continue
        (tmp_path / f"tests/e2e/test_llm_{name}.py").write_text(
            "from pathlib import Path\n"
            "import pytest\n"
            "pytestmark = pytest.mark.live_llm\n"
            f"def test_{name}_only(pytestconfig):\n"
            "    assert pytestconfig.getoption('llm_provider') == 'gemini'\n"
            f"    Path('{name}.ran').write_text('done', encoding='utf-8')\n",
            encoding="utf-8",
        )
    environment = {
        **os.environ,
        "TRADINGDEV_CHECK_PYTHON": sys.executable,
        "GEMINI_API_KEY": "offline-fixture-key",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_ADDOPTS": "",
        "PYTEST_PLUGINS": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(tmp_path),
        "TMP": str(tmp_path),
        "TEMP": str(tmp_path),
    }
    environment.pop("PYTHONUNBUFFERED", None)
    environment.pop("TRADINGDEV_GEMINI_MODEL", None)
    environment.pop("TRADINGDEV_GEMINI_REASONING_EFFORT", None)
    return environment


@pytest.fixture
def script_workspace(tmp_path: Path) -> Iterator[Path]:
    with TemporaryDirectory(dir=tmp_path) as directory:
        workspace = Path(directory)
        yield workspace
    assert not workspace.exists()


@pytest.mark.parametrize("source", ["arguments", "environment"])
@pytest.mark.parametrize("mode", ["parallel", "looponfail"])
def test_gemini_launcher_rejects_parallelism_before_setup(
    script_workspace: Path, source: str, mode: str
) -> None:
    environment = _script_environment(script_workspace)
    environment["TRADINGDEV_TEST_ENV_FAILURE"] = "runtime"
    options = (
        ["-p", "xdist.plugin", "-n", "2"]
        if mode == "parallel"
        else ["-p", "xdist.looponfail", "--looponfail"]
    )
    if source == "environment":
        environment["PYTEST_ADDOPTS"] = " ".join(options)
        options = []
    result = run_captured(
        [
            "bash",
            "scripts/check-llm-gemini.sh",
            "--llm-model",
            "gemini-2.5-pro",
            "-k",
            "cleanup_only",
            *options,
        ],
        cwd=script_workspace,
        env=environment,
        timeout=20,
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, (
        result.stdout + result.stderr
    )
    assert "requires serial execution" in result.stderr
    assert not (script_workspace / "cleanup.ran").exists()
    assert not (script_workspace / "setup.ran").exists()
    assert not (script_workspace / "environment.ran").exists()


@pytest.mark.parametrize("source", ["arguments", "environment"])
@pytest.mark.parametrize("flag", ["-l", "--showlocals", "-vl"])
def test_gemini_launcher_rejects_showlocals_before_setup(
    script_workspace: Path, source: str, flag: str
) -> None:
    environment = _script_environment(script_workspace)
    environment["TRADINGDEV_TEST_ENV_FAILURE"] = "runtime"
    options = [flag]
    if source == "environment":
        environment["PYTEST_ADDOPTS"] = flag
        options = []
    result = run_captured(
        [
            "bash",
            "scripts/check-llm-gemini.sh",
            "--llm-model",
            "gemini-3.8-flash",
            "-k",
            "cleanup_only",
            *options,
        ],
        cwd=script_workspace,
        env=environment,
        timeout=20,
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, (
        result.stdout + result.stderr
    )
    assert "showlocals" in result.stderr
    assert not (script_workspace / "cleanup.ran").exists()
    assert not (script_workspace / "setup.ran").exists()
    assert not (script_workspace / "environment.ran").exists()


def test_gemini_script_streams_progress_and_stops_at_first_failure(
    script_workspace: Path,
) -> None:
    environment = _script_environment(script_workspace)
    output: list[str] = []
    progress = Event()
    with subprocess.Popen(
        [
            "bash",
            "scripts/check-llm-gemini.sh",
            "--llm-model",
            "gemini-2.5-pro",
            "-k",
            "not excluded",
            "-p",
            "no:cacheprovider",
        ],
        cwd=script_workspace,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        assert process.stdin is not None
        assert process.stdout is not None
        stdout = process.stdout

        def read_output() -> None:
            for line in stdout:
                output.append(line)
                if _PROGRESS in line:
                    progress.set()

        reader = Thread(target=read_output, daemon=True)
        reader.start()
        try:
            assert progress.wait(timeout=20), (
                "No progress reached the stdout pipe before test completion:\n"
                + "".join(output)
            )
            assert process.poll() is None
            assert not (script_workspace / "completed.ran").exists()
            process.stdin.write("release\n")
            process.stdin.flush()
            returncode = process.wait(timeout=20)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            reader.join(timeout=5)
            assert not reader.is_alive()

    transcript = "".join(output)
    assert returncode == pytest.ExitCode.TESTS_FAILED, transcript
    assert "intentional offline gemini workflow failure" in transcript
    assert "stopping after 1 failures" in transcript
    assert (script_workspace / "completed.ran").exists()
    assert not (script_workspace / "second.ran").exists()


@pytest.mark.parametrize(
    "scenario", [name for name in _SCENARIOS if name != "workflows"]
)
def test_gemini_script_selects_every_shared_scenario(
    script_workspace: Path, scenario: str
) -> None:
    environment = _script_environment(script_workspace)
    result = subprocess.run(
        [
            "bash",
            "scripts/check-llm-gemini.sh",
            "--llm-model",
            "gemini-2.5-flash",
            "-k",
            f"test_{scenario}_only",
            "-p",
            "no:cacheprovider",
        ],
        cwd=script_workspace,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == pytest.ExitCode.OK, result.stdout
    assert "1 passed," in result.stdout
    assert (script_workspace / f"{scenario}.ran").read_text(encoding="utf-8") == "done"


@pytest.mark.parametrize("failing_probe", ["runtime", "gemini"])
def test_gemini_missing_prerequisite_stops_before_test_setup(
    script_workspace: Path, failing_probe: str
) -> None:
    environment = _script_environment(script_workspace)
    environment["TRADINGDEV_TEST_ENV_FAILURE"] = failing_probe
    result = subprocess.run(
        [
            "bash",
            "scripts/check-llm-gemini.sh",
            "--llm-model",
            "gemini-2.5-pro",
            "-k",
            "test_01_workflow",
            "-p",
            "no:cacheprovider",
        ],
        cwd=script_workspace,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "Live-test environment check failed" in result.stderr
    assert not (script_workspace / "setup.ran").exists()
    assert (script_workspace / "environment.ran").read_text().splitlines() == (
        ["runtime"] if failing_probe == "runtime" else ["runtime", "gemini"]
    )


@pytest.mark.parametrize("source", ["arguments", "environment"])
@pytest.mark.parametrize("provider", ["codex", "local"])
def test_gemini_launcher_rejects_provider_override_before_setup(
    script_workspace: Path, source: str, provider: str
) -> None:
    environment = _script_environment(script_workspace)
    options = ["--llm-provider", provider]
    if source == "environment":
        environment["PYTEST_ADDOPTS"] = f"--llm-provider={provider}"
        options = []
    result = run_captured(
        [
            "bash",
            "scripts/check-llm-gemini.sh",
            "--llm-model",
            "gemini-2.5-pro",
            "-k",
            "cleanup_only",
            *options,
        ],
        cwd=script_workspace,
        env=environment,
        timeout=20,
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, (
        result.stdout + result.stderr
    )
    assert "only supports --llm-provider gemini" in result.stderr
    assert not (script_workspace / "cleanup.ran").exists()
    assert not (script_workspace / "setup.ran").exists()
    assert not (script_workspace / "environment.ran").exists()


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        (["--collect-only"], 0),
        (["--help"], 0),
        (["--fixtures"], 0),
        (["--fixtures-per-test"], 0),
        (["--setup-plan"], 0),
        (["--llm-model", "gemini-2.5-pro", "-k", "no_matching_scenario"], 5),
    ],
)
def test_gemini_information_or_empty_selection_does_not_probe_services(
    script_workspace: Path, selection: list[str], expected: int
) -> None:
    environment = _script_environment(script_workspace)
    environment["TRADINGDEV_TEST_ENV_FAILURE"] = "runtime"
    if "--llm-model" not in selection:
        environment["TRADINGDEV_GEMINI_MODEL"] = ""
    result = subprocess.run(
        [
            "bash",
            "scripts/check-llm-gemini.sh",
            *selection,
            "-p",
            "no:cacheprovider",
        ],
        cwd=script_workspace,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == expected, result.stdout + result.stderr
    assert not (script_workspace / "environment.ran").exists()
    assert not (script_workspace / "setup.ran").exists()


def test_gemini_launcher_preserves_unverified_cleanup_exit_status(
    script_workspace: Path,
) -> None:
    environment = _script_environment(script_workspace)
    environment["TRADINGDEV_TEST_ENV_FAILURE"] = "cleanup"
    result = subprocess.run(
        [
            "bash",
            "scripts/check-llm-gemini.sh",
            "--llm-model",
            "gemini-2.5-pro",
            "-k",
            "cleanup_only",
            "-p",
            "no:cacheprovider",
        ],
        cwd=script_workspace,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 86
    assert '"code": "process_cleanup_unverified"' in result.stderr
    assert not (script_workspace / "cleanup.ran").exists()
