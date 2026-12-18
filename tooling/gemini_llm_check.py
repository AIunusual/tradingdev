"""Launch live MCP scenarios directly against the Google Gemini REST API."""

from __future__ import annotations

import os
import shlex
import sys
from typing import TYPE_CHECKING

from tooling import environment
from tooling.llm_check import _SCENARIOS

if TYPE_CHECKING:
    from collections.abc import Generator

    import pytest


def _env_provider_override() -> str | None:
    try:
        tokens = shlex.split(os.environ.get("PYTEST_ADDOPTS", ""))
    except ValueError:
        return None
    for index, token in enumerate(tokens):
        if token == "--llm-provider" and index + 1 < len(tokens):
            if tokens[index + 1] != "gemini":
                return tokens[index + 1]
        elif token.startswith("--llm-provider="):
            value = token.split("=", 1)[1]
            if value != "gemini":
                return value
    return None


class _GeminiPrerequisites:
    def pytest_collection_finish(self, session: pytest.Session) -> None:
        import pytest

        information_only = any(
            session.config.getoption(option, default=False)
            for option in (
                "collectonly",
                "showfixtures",
                "show_fixtures_per_test",
                "setupplan",
            )
        )
        if information_only or not any(
            item.get_closest_marker("live_llm") for item in session.items
        ):
            return
        if session.config.getoption("llm_provider") != "gemini":
            raise pytest.UsageError(
                "scripts/check-llm-gemini.sh only supports --llm-provider gemini; "
                "use scripts/check-llm.sh for codex or local."
            )
        from tooling.process_guard import ProcessCleanupError, report_cleanup_failure

        try:
            image = environment.require_strategy_runtime()
            environment.require_gemini_api(session.config.getoption("gemini_base_url"))
        except ProcessCleanupError as error:
            pytest.exit(
                "Live-test environment cleanup is unverified.",
                returncode=report_cleanup_failure(error),
            )
        except environment.EnvironmentCheckError as error:
            raise pytest.UsageError(
                f"Live-test environment check failed: {error}"
            ) from error
        print(
            f"Live-test prerequisites passed (gemini; strategy image {image}).",
            flush=True,
        )


def main() -> int:
    arguments = sys.argv[1:]
    try:
        environment.require_packages("pytest")
    except environment.EnvironmentCheckError as error:
        print(f"Environment check failed: {error}", file=sys.stderr)
        return 1
    import pytest

    class SerialExecution:
        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_cmdline_main(
            self, config: pytest.Config
        ) -> Generator[None, int, int]:
            if (
                config.getoption("llm_provider") != "gemini"
                or _env_provider_override() is not None
            ):
                raise pytest.UsageError(
                    "scripts/check-llm-gemini.sh only supports --llm-provider gemini; "
                    "use scripts/check-llm.sh for codex or local."
                )
            if any(
                config.getoption(option, default=False)
                for option in ("numprocesses", "tx", "looponfail")
            ):
                raise pytest.UsageError(
                    "scripts/check-llm-gemini.sh requires serial execution; remove "
                    "parallel and loop-on-failure options. "
                    "Live-test prerequisites run in this process."
                )
            if config.getoption("showlocals", default=False):
                raise pytest.UsageError(
                    "scripts/check-llm-gemini.sh disables local-variable tracebacks "
                    "(-l/--showlocals) to avoid exposing GEMINI_API_KEY in failure "
                    "output."
                )
            return (yield)

    return int(
        pytest.main(
            [
                *(f"tests/e2e/test_llm_{name}.py" for name in _SCENARIOS),
                "--llm-provider",
                "gemini",
                "-m",
                "live_llm",
                "-x",
                "-vv",
                "--capture=tee-sys",
                "--tb=short",
                "--durations=3",
                *arguments,
            ],
            plugins=[_GeminiPrerequisites(), SerialExecution()],
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
