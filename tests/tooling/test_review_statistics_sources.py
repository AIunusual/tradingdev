"""Review saved-run statistics with the evidence available to each tool-free batch."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.tooling.test_review_plan import (
    _behavior_requirement,
    _git,
    _payload,
    _tree,
    _write,
)
from tooling.review_evidence import ReviewError, build_evidence
from tooling.review_plan import build_review_plan
from tooling.review_scope import (
    behavior_context_for_path,
    scope_for_path,
    sections_for_scope,
    source_context_for_path,
)


def test_saved_statistics_consumers_receive_their_original_sources() -> None:
    service = "src/tradingdev/app/statistics_service.py"
    schema = "src/tradingdev/app/contracts/statistics.py"
    contract = "docs/statistics_analysis.md"
    implementation = {
        "src/tradingdev/domain/statistics/sharpe.py",
        "src/tradingdev/domain/statistics/breakeven.py",
        "src/tradingdev/domain/statistics/performance.py",
        "src/tradingdev/domain/performance/sampling.py",
        "src/tradingdev/app/trade_history_service.py",
    }
    cli = "src/tradingdev/adapters/cli/statistics.py"
    for path, owner, required in (
        (
            contract,
            "results",
            implementation
            | {
                service,
                schema,
                "src/tradingdev/app/contracts/common.py",
                "tests/e2e/test_llm_statistics.py",
            },
        ),
        (service, "results", implementation | {schema}),
        (schema, "results", {service}),
        ("tests/app/test_statistics_analysis.py", "results", {service, schema}),
        (cli, "interfaces", {service, schema}),
        ("tests/adapters/test_statistics_cli.py", "interfaces", {cli, service}),
        ("tests/e2e/test_llm_statistics.py", "interfaces", {service, schema}),
    ):
        assert scope_for_path(path) == owner
        sources = source_context_for_path(path)
        assert sources is not None and required <= set(sources.required_paths)
    for path in (service, schema, cli):
        behavior = behavior_context_for_path(path)
        assert behavior is not None and "FR-RES-009" in behavior.requirement_ids
    document = "# Statistics\n\n## Saved sources\nDetails.\n"
    assert (
        "".join(s.text for s in sections_for_scope("results", contract, document))
        == document
    )
    assert not sections_for_scope("tooling", contract, document)
    assert scope_for_path("src/tradingdev/app/statistics_extension.py") == "general"
    assert source_context_for_path("src/tradingdev/app/statistics_extension.py") is None


@pytest.mark.parametrize(
    "anchor",
    [
        "src/tradingdev/mcp/tools/runs.py",
        "tests/mcp/test_history_contracts.py",
        "src/tradingdev/domain/statistics/performance.py",
    ],
)
def test_shared_entry_receives_saved_contracts_only_in_the_feature_tree(
    tmp_path: Path, anchor: str
) -> None:
    _git(tmp_path, "init", "-q")
    service = "src/tradingdev/app/statistics_service.py"
    schema = "src/tradingdev/app/contracts/statistics.py"
    doc = "docs/statistics_analysis.md"
    requirements = "docs/requirements/results.md"
    for path in (
        "src/tradingdev/domain/statistics/periods.py",
        "src/tradingdev/domain/statistics/sharpe.py",
        "src/tradingdev/domain/performance/sampling.py",
    ):
        _write(tmp_path, path, "# Standalone math.\n")
    _write(
        tmp_path, "ARCHITECTURE.md", "# 系統架構\n\n## 績效計算與對話摘要\nMath API.\n"
    )
    _write(tmp_path, anchor, "DEFAULT = False\n")
    old = _tree(tmp_path)
    _write(tmp_path, anchor, "DEFAULT = True\n")
    original_plan = build_review_plan(build_evidence(tmp_path, old, _tree(tmp_path)))
    original_plan.verify()
    assert all(
        service not in _payload(prompt)["candidate_files"]
        for prompt in original_plan.prompts
    )

    for path in (
        service,
        schema,
        doc,
        "src/tradingdev/app/contracts/common.py",
        "src/tradingdev/mcp/tools/runs.py",
    ):
        if path != anchor:
            _write(tmp_path, path, f"# Original {Path(path).name}\n")
    shared_context = behavior_context_for_path(anchor)
    assert shared_context is not None
    _write(
        tmp_path,
        requirements,
        "# Requirements\n\n"
        + "".join(
            _behavior_requirement(
                identifier, "../statistics_analysis.md", "Saved statistics."
            )
            for identifier in sorted(shared_context.requirement_ids | {"FR-RES-009"})
        ),
    )
    base = _tree(tmp_path)
    _write(tmp_path, anchor, "DEFAULT = False\n")
    tree = _tree(tmp_path)
    plan = build_review_plan(build_evidence(tmp_path, base, tree))
    plan.verify()
    owners = [
        _payload(prompt)
        for prompt in plan.prompts
        if anchor in _payload(prompt)["assigned_paths"]
    ]
    assert owners
    for owner in owners:
        for path in (service, doc, requirements):
            assert owner["candidate_files"][path] == (tmp_path / path).read_text()
        assert owner["path_diffs"][anchor].endswith("+DEFAULT = False\n")

    (tmp_path / anchor).unlink()
    deleted = build_review_plan(build_evidence(tmp_path, base, _tree(tmp_path)))
    deleted.verify()
    assert any(
        _payload(prompt)["base_source_files"].get(service)
        == (tmp_path / service).read_text()
        for prompt in deleted.prompts
    )
    _write(tmp_path, anchor, "DEFAULT = False\n")
    (tmp_path / service).unlink()
    incomplete = _tree(tmp_path)
    _write(tmp_path, anchor, "DEFAULT = None\n")
    with pytest.raises(
        ReviewError, match="Required source context.*statistics_service"
    ):
        build_evidence(tmp_path, incomplete, _tree(tmp_path))
