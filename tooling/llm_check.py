"""Launch selected live scenarios after their prerequisites have been checked."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from tooling import environment

if TYPE_CHECKING:
    from collections.abc import Generator
    from typing import Any

    import pytest

_SCENARIOS = (
    "workflows",
    "cleanup",
    "execution_plans",
    "ml",
    "evaluation_series",
    "statistics",
    "automatic_walk_forward",
    "discovery",
    "novice_intake",
    "comparison",
    "plateau",
    "representatives",
    "research_proposal",
    "strategy_execution_guidance",
    "research_delivery",
    "http_delivery",
)


CODEBUDDY_SCENARIOS = (
    "test_natural_request_recovers_saved_report_version",
    "test_llm_clarifies_ambiguous_reply_then_honors_decline",
    "test_llm_previews_then_cleans_only_authorized_drafts",
    "test_remote_http_reading_and_followup[report-True]",
    "test_llm_authors_backtests_and_queries_results[sma]",
    "test_novice_missing_input_asks_before_work[strategy_idea]",
)


def _codebuddy_scenario_supported(item: Any) -> bool:
    """Accept plain scenario names or an exact parametrized node ID suffix."""
    if getattr(item, "originalname", None) in CODEBUDDY_SCENARIOS:
        return True
    nodeid = getattr(item, "nodeid", "")
    return isinstance(nodeid, str) and any(
        "[" in scenario and nodeid.endswith(f"::{scenario}")
        for scenario in CODEBUDDY_SCENARIOS
    )


def unsupported_codebuddy_selection(items: Any) -> list[str]:
    """List selected live tests that the CodeBuddy bridge cannot execute yet."""
    return sorted(
        {item.nodeid for item in items if not _codebuddy_scenario_supported(item)}
    )


def require_codebuddy_provider(config: Any) -> None:
    """Keep the launcher's provider fixed after pytest expands response files."""
    import pytest

    provider = config.getoption("llm_provider")
    if provider != "codebuddy":
        raise pytest.UsageError(
            "scripts/check-llm-codebuddy.sh is fixed to codebuddy; "
            f"got --llm-provider {provider!r}"
        )


class _Prerequisites:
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
        from tooling.process_guard import ProcessCleanupError, report_cleanup_failure

        provider = session.config.getoption("llm_provider")
        if provider == "codebuddy":
            live_items = [
                item
                for item in session.items
                if item.get_closest_marker("live_llm") is not None
            ]
            unsupported = unsupported_codebuddy_selection(live_items)
            if unsupported:
                detail = "\n".join(unsupported[:5])
                expected = ", ".join(CODEBUDDY_SCENARIOS)
                raise pytest.UsageError(
                    "--llm-provider codebuddy currently supports only "
                    f"{expected}; select one with -k. "
                    f"Unsupported selection(s):\n{detail}"
                )
        try:
            image = environment.require_strategy_runtime()
            if provider == "codex":
                environment.require_codex()
            elif provider == "local":
                environment.require_local_service(
                    session.config.getoption("llm_base_url")
                )
            elif provider == "codebuddy":
                environment.require_codebuddy(session.config.getoption("llm_model"))
            else:
                raise environment.EnvironmentCheckError("Select a live model provider.")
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
            f"Live-test prerequisites passed ({provider}; strategy image {image}).",
            flush=True,
        )


def main() -> int:
    arguments = sys.argv[1:]
    if not arguments or arguments[0] not in {"codex", "local", "codebuddy"}:
        print(
            "Usage: scripts/check-llm.sh codex|local, or "
            "scripts/check-llm-codebuddy.sh",
            file=sys.stderr,
        )
        return 2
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
            if any(
                config.getoption(option, default=False)
                for option in ("numprocesses", "tx", "looponfail")
            ):
                raise pytest.UsageError(
                    "LLM entry script requires serial execution; remove parallel "
                    "and loop-on-failure options. "
                    "Live-test prerequisites run in this process."
                )
            return (yield)

    class FixedCodeBuddyProvider:
        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_cmdline_main(
            self, config: pytest.Config
        ) -> Generator[None, int, int]:
            require_codebuddy_provider(config)
            return (yield)

    plugins: list[Any] = [_Prerequisites(), SerialExecution()]
    if arguments[0] == "codebuddy":
        plugins.append(FixedCodeBuddyProvider())

    return int(
        pytest.main(
            [
                *(f"tests/e2e/test_llm_{name}.py" for name in _SCENARIOS),
                "--llm-provider",
                arguments[0],
                "-m",
                "live_llm",
                "-x",
                "-vv",
                "--capture=tee-sys",
                "--tb=short",
                "--durations=3",
                *arguments[1:],
            ],
            plugins=plugins,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
