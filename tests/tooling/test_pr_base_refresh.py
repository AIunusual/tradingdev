"""Only independent presentation advances may refresh a checked PR candidate."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pytest
from tooling import presentations
from tooling.git import candidates, check_pr
from tooling.process_guard import ProcessCleanupError
from tooling.review_options import ReviewQuestion

if TYPE_CHECKING:
    from typing import Any

    from pytest import CaptureFixture, MonkeyPatch
    from tests.tooling.git_check_scenarios import Scenario

from tests.tooling.git_check_scenarios import (
    _assert_cleaned,
    _commit,
    _git,
    _source_state,
)
from tests.tooling.git_check_scenarios import (
    lightweight_scenario as lightweight_scenario,
)
from tests.tooling.git_check_scenarios import (
    scenario as scenario,
)


def _advance_main(
    source: Path,
    changes: dict[str, str],
    *,
    mode: str = "100644",
    parent: str | None = None,
) -> str:
    """Model another user's merge without changing the runner checkout/index."""
    previous = _git(source, "rev-parse", "refs/heads/main")
    with TemporaryDirectory(prefix="tradingdev-main-update-") as temporary:
        environment = {**os.environ, "GIT_INDEX_FILE": str(Path(temporary) / "index")}

        def git(*args: str, input_text: str | None = None) -> str:
            return subprocess.run(
                ["git", "-C", str(source), "-c", "commit.gpgSign=false", *args],
                input=input_text,
                text=True,
                capture_output=True,
                check=True,
                env=environment,
            ).stdout.strip()

        git("read-tree", previous)
        for name, content in changes.items():
            blob = git("hash-object", "-w", "--stdin", input_text=content)
            git("update-index", "--add", "--cacheinfo", mode, blob, name)
        tree = git("write-tree")
        commit = git(
            "commit-tree", tree, "-p", parent or previous, "-m", "test: advance main"
        )
        git("update-ref", "refs/heads/main", commit, previous)
        return commit


@pytest.mark.parametrize("name", sorted(presentations.PRESENTATION_PATHS))
def test_disjoint_main_deck_update_runs_only_fresh_presentation_snapshot(
    scenario: Scenario,
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
    name: str,
) -> None:
    before = _source_state(scenario.source)
    index = _git(scenario.source, "write-tree")
    verified: list[candidates.MergeCandidate] = []
    snapshots: list[str] = []

    def verify(candidate: candidates.MergeCandidate, **kwargs: Any) -> None:
        verified.append(candidate)
        _advance_main(scenario.source, {name: "new presentation"})

    def snapshot(tree: str, profile: str, *, repo: Path, timeout_seconds: int) -> None:
        assert profile == "presentations"
        assert timeout_seconds == 45
        assert _git(repo, "show", f"{tree}:{name}") == "new presentation"
        assert _git(repo, "show", f"{tree}:head.txt") == "new PR behavior"
        snapshots.append(tree)

    monkeypatch.setattr(check_pr, "verify_candidate", verify)
    monkeypatch.setattr(check_pr, "check_snapshot", snapshot)
    check_pr.check_pr(7, snapshot_timeout_seconds=45)
    output = capsys.readouterr().out
    event = json.loads(
        next(line for line in output.splitlines() if line.startswith("{"))
    )
    assert len(verified) == len(snapshots) == 1
    assert event == {
        "code": "pr_base_refreshed",
        "previous_base": scenario.request.base_sha,
        "reused_tree": verified[0].tree,
        "base": _git(scenario.source, "rev-parse", "main"),
        "head": scenario.request.head_sha,
        "tree": snapshots[0],
        "checks": ["presentations"],
    }
    assert (
        f"Base: {event['base']}\nHead: {event['head']}\nTree: {event['tree']}" in output
    )
    after = _source_state(scenario.source)
    assert (after[0], after[2:]) == (before[0], before[2:])
    assert _git(scenario.source, "write-tree") == index
    _assert_cleaned(scenario)


@pytest.mark.parametrize("selection", ["global", "scope", "question", "unrelated"])
def test_presentation_refresh_checks_explicit_review_sources(
    scenario: Scenario, monkeypatch: MonkeyPatch, selection: str
) -> None:
    slides = f"{presentations.DECK}/slides.md"
    theme = f"{presentations.DECK}/theme.css"
    _advance_main(scenario.source, {slides: "reviewed slides", theme: "reviewed theme"})
    selected = theme if selection == "unrelated" else slides
    question = ReviewQuestion(
        "Is this source consistent with the PR?", ("head.txt", selected)
    )
    reviewed: list[str] = []
    snapshots: list[str] = []

    def verify(candidate: candidates.MergeCandidate, **kwargs: Any) -> None:
        reviewed.append(
            _git(candidate.repository, "show", f"{candidate.tree}:{selected}")
        )
        _advance_main(scenario.source, {slides: "changed after review"})

    def snapshot(tree: str, profile: str, *, repo: Path, timeout_seconds: int) -> None:
        assert profile == "presentations"
        assert _git(repo, "show", f"{tree}:{slides}") == "changed after review"
        snapshots.append(_git(repo, "show", f"{tree}:{selected}"))

    monkeypatch.setattr(check_pr, "verify_candidate", verify)
    monkeypatch.setattr(check_pr, "check_snapshot", snapshot)

    def run_check() -> None:
        check_pr.check_pr(
            7,
            review_context=(selected,) if selection in {"global", "unrelated"} else (),
            review_context_for=(("general", selected),)
            if selection in {"scope", "unrelated"}
            else (),
            review_questions=(question,)
            if selection in {"question", "unrelated"}
            else (),
        )

    if selection == "unrelated":
        run_check()
        assert reviewed == snapshots == ["reviewed theme"]
    else:
        with pytest.raises(RuntimeError, match="review evidence changed") as error:
            run_check()
        assert slides in str(error.value)
        assert reviewed == ["reviewed slides"]
        assert not snapshots
    _assert_cleaned(scenario)


@pytest.mark.parametrize("lightweight_scenario", ["docs"], indirect=True)
@pytest.mark.parametrize("scoped", [False, True], ids=["global", "scope"])
def test_docs_candidate_rejects_aliased_refresh_source_before_any_snapshot(
    lightweight_scenario: Scenario, monkeypatch: MonkeyPatch, scoped: bool
) -> None:
    slides = f"{presentations.DECK}/slides.md"
    _advance_main(lightweight_scenario.source, {slides: "original slides"})
    snapshots: list[str] = []

    def snapshot(tree: str, profile: str, *, repo: Path, timeout_seconds: int) -> None:
        snapshots.append(profile)
        if profile == "docs":
            assert _git(repo, "show", f"{tree}:{slides}") == "original slides"
            _advance_main(lightweight_scenario.source, {slides: "new slides"})

    monkeypatch.setattr(candidates, "check_snapshot", snapshot)
    monkeypatch.setattr(check_pr, "check_snapshot", snapshot)
    alias = f"./{slides}"
    with pytest.raises(RuntimeError, match="canonical") as error:
        check_pr.check_pr(
            7,
            review_context=() if scoped else (alias,),
            review_context_for=(("general", alias),) if scoped else (),
        )
    assert alias in str(error.value)
    assert not snapshots
    assert not lightweight_scenario.temporary_paths


@pytest.mark.parametrize(
    "case",
    [
        "product",
        "docs",
        "config",
        "marker",
        "mode",
        "symlink",
        "overlap",
        "rewrite",
        "pr_compiler",
        "pr_deck",
    ],
)
def test_main_updates_outside_disjoint_regular_deck_files_require_recheck(
    scenario: Scenario, monkeypatch: MonkeyPatch, case: str
) -> None:
    name = "docs/talks/tradingdev-introduction/slides.md"
    if case in {"overlap", "pr_compiler", "pr_deck"}:
        pr_name = {
            "pr_compiler": "tooling/presentations.py",
            "pr_deck": "docs/talks/tradingdev-introduction/theme.css",
        }.get(case, name)
        (scenario.source / pr_name).parent.mkdir(parents=True)
        head = _commit(scenario.source, pr_name, "new presentation")
        _git(scenario.source, "update-ref", "refs/pull/7/head", head)
        monkeypatch.setattr(
            check_pr,
            "get_pull_request",
            lambda *_: replace(scenario.request, head_sha=head),
        )

    def verify(candidate: candidates.MergeCandidate, **kwargs: Any) -> None:
        changed = {
            "product": "product.py",
            "docs": "README.md",
            "config": ".vscode/tasks.json",
            "marker": "docs/.nojekyll",
        }.get(case, name)
        _advance_main(
            scenario.source,
            {changed: "" if case == "marker" else "new presentation"},
            mode="100755"
            if case == "mode"
            else "120000"
            if case == "symlink"
            else "100644",
            parent=_git(scenario.source, "rev-parse", "main^")
            if case == "rewrite"
            else None,
        )

    monkeypatch.setattr(check_pr, "verify_candidate", verify)
    monkeypatch.setattr(
        check_pr, "check_snapshot", lambda *_, **__: pytest.fail("Unsafe refresh")
    )
    with pytest.raises(RuntimeError, match="changed during checks"):
        check_pr.check_pr(7)
    _assert_cleaned(scenario)


@pytest.mark.parametrize(
    "mutation",
    ["fetch_base", "fetch_head", "candidate_tree", "base", "head", "state", "checkout"],
)
def test_presentation_refresh_rejects_further_identity_or_content_changes(
    scenario: Scenario, monkeypatch: MonkeyPatch, mutation: str
) -> None:
    name = "docs/talks/tradingdev-introduction/slides.md"
    monkeypatch.setattr(
        check_pr,
        "verify_candidate",
        lambda *_, **__: _advance_main(scenario.source, {name: "first update"}),
    )
    real_fetch = candidates.fetch_merge_candidate
    snapshots: list[str] = []

    def fetch(*args: Any, **kwargs: Any) -> candidates.MergeCandidate:
        if mutation == "fetch_base":
            _advance_main(scenario.source, {name: "second update"})
        if mutation == "fetch_head":
            _git(
                scenario.source,
                "update-ref",
                "refs/pull/7/head",
                scenario.request.base_sha,
            )
        candidate = real_fetch(*args, **kwargs)
        return (
            replace(candidate, tree=candidate.base)
            if mutation == "candidate_tree"
            else candidate
        )

    def snapshot(tree: str, *args: Any, **kwargs: Any) -> None:
        snapshots.append(tree)
        if mutation == "base":
            _advance_main(scenario.source, {name: "second update"})
        elif mutation == "head":
            _git(
                scenario.source,
                "update-ref",
                "refs/pull/7/head",
                scenario.request.base_sha,
            )
        elif mutation == "state":
            monkeypatch.setattr(
                check_pr,
                "get_pull_request",
                lambda *_: replace(scenario.request, state="closed"),
            )
        elif mutation == "checkout":
            (scenario.source / "unexpected").touch()

    monkeypatch.setattr(check_pr, "fetch_merge_candidate", fetch)
    monkeypatch.setattr(check_pr, "check_snapshot", snapshot)
    with pytest.raises(RuntimeError, match="changed during"):
        check_pr.check_pr(7)
    assert len(snapshots) == (
        0 if mutation.startswith("fetch_") or mutation == "candidate_tree" else 1
    )
    _assert_cleaned(scenario)


@pytest.mark.parametrize("failure", ["rejected", "timeout", "interrupt", "cleanup"])
def test_presentation_refresh_failure_preserves_cleanup_policy(
    scenario: Scenario, monkeypatch: MonkeyPatch, failure: str
) -> None:
    name = "docs/talks/tradingdev-introduction/slides.md"
    monkeypatch.setattr(
        check_pr,
        "verify_candidate",
        lambda *_, **__: _advance_main(scenario.source, {name: "first update"}),
    )
    error = {
        "rejected": subprocess.CalledProcessError(1, "presentation check"),
        "timeout": subprocess.TimeoutExpired("presentation check", 1),
        "interrupt": KeyboardInterrupt(),
        "cleanup": ProcessCleanupError("injected uncertainty; no check child started"),
    }[failure]

    def snapshot(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(check_pr, "check_snapshot", snapshot)
    try:
        with pytest.raises(type(error)):
            check_pr.check_pr(7)
        assert all(
            root.exists() == (failure == "cleanup") for root in scenario.temporary_paths
        )
    finally:
        # All real Git commands returned; the injected snapshot starts no child.
        for root in scenario.temporary_paths:
            if root.exists():
                shutil.rmtree(root)
    _assert_cleaned(scenario)
