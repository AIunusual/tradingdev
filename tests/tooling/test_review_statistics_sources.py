"""Review saved-run statistics with the evidence available to each tool-free batch."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from tests.tooling.test_review_plan import (
    _behavior_requirement,
    _git,
    _payload,
    _tree,
    _write,
)
from tooling import review_plan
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
        "src/tradingdev/domain/statistics/trials.py",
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
        "src/tradingdev/domain/statistics/trials.py",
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
        "src/tradingdev/mcp/server.py",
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
        if anchor == "src/tradingdev/mcp/tools/runs.py":
            assert owner["candidate_files"]["src/tradingdev/mcp/server.py"] == (
                "# Original server.py\n"
            )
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


def test_saved_statistics_review_consumers_receive_their_public_registrations(
    tmp_path: Path,
) -> None:
    _git(tmp_path, "init", "-q")
    contract = "docs/statistics_analysis.md"
    cli = "src/tradingdev/adapters/cli/statistics.py"
    registry = "pyproject.toml"
    registration = '[project.scripts]\ntradingdev-statistics = "example.cli:main"\n'
    _write(tmp_path, registry, registration)
    for anchor in (contract, cli):
        context = source_context_for_path(anchor)
        assert context is not None
        for path in context.required_paths:
            if path != registry:
                _write(tmp_path, path, "# Original support.\n")
    _write(tmp_path, "ARCHITECTURE.md", "# Architecture\n\n## 績效計算與對話摘要\n")
    _write(
        tmp_path,
        "docs/requirements/results.md",
        "# Requirements\n"
        + "".join(
            _behavior_requirement(key, "../statistics_analysis.md", "Saved statistics.")
            for key in ("FR-RES-009", "NFR-DATA-001")
        ),
    )
    server = "src/tradingdev/mcp/server.py"
    tools = "src/tradingdev/mcp/tools/runs.py"
    mcp_registration = "runs.register_statistics(mcp, service)\n"
    tool_definition = (
        "def register_statistics(mcp, service):\n"
        "    @mcp.tool()\n"
        "    def analyze_run_statistics(run_id): return service.analyze(run_id)\n"
    )
    _write(tmp_path, server, mcp_registration)
    _write(tmp_path, tools, tool_definition)
    _write(tmp_path, contract, "# Statistics\n")
    _write(tmp_path, cli, "DEFAULT = False\n")
    _write(tmp_path, "README.md", "# Guide\n")
    base = _tree(tmp_path)
    _write(
        tmp_path,
        contract,
        "# Statistics\nUse `analyze_run_statistics` or the saved-run command.\n",
    )
    _write(tmp_path, cli, "DEFAULT = True\n")
    _write(tmp_path, "README.md", "# Guide\nRun `tradingdev-statistics`.\n")
    _write(tmp_path, "tooling/unrelated.py", "VALUE = True\n")
    tree = _tree(tmp_path)
    _write(tmp_path, registry, "# Uncommitted metadata must never reach a reviewer.\n")
    _write(tmp_path, server, "# Different working tree.\n")
    plan = build_review_plan(build_evidence(tmp_path, base, tree))
    plan.verify()
    batches = [_payload(prompt) for prompt in plan.prompts]
    for anchor in (contract, cli, "README.md"):
        owners = [batch for batch in batches if anchor in batch["assigned_paths"]]
        assert owners and all(
            batch["candidate_files"].get(registry) == registration for batch in owners
        ), anchor
    results = [batch for batch in batches if contract in batch["assigned_paths"]]
    assert results and all(batch["scope"] == "results" for batch in results)
    for batch in results:
        assert batch["candidate_files"].get(tools) == tool_definition
        assert batch["candidate_files"].get(server) == mcp_registration
    audit = next(batch for batch in batches if batch["scope"] == "cross_scope")
    assert audit["candidate_files"][registry] == registration
    unrelated = next(
        b for b in batches if "tooling/unrelated.py" in b["assigned_paths"]
    )
    assert registry not in unrelated["candidate_files"]
    assert server not in unrelated["candidate_files"]
    assert server not in plan.manifest["path_owners"]
    assert registry not in plan.manifest["path_owners"]

    (tmp_path / server).unlink()
    with pytest.raises(ReviewError, match="Required source context.*mcp/server"):
        build_evidence(tmp_path, base, _tree(tmp_path))


def test_deleted_cli_guide_uses_its_own_git_registration(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    guide = "docs/old-statistics-command.md"
    registry = "pyproject.toml"
    original = '[project.scripts]\ntradingdev-statistics = "original:main"\n'
    _write(tmp_path, guide, "# Guide\nRun `tradingdev-statistics`.\n")
    _write(tmp_path, registry, original)
    base = _tree(tmp_path)
    (tmp_path / guide).unlink()
    _write(tmp_path, registry, "[project]\nname = 'next'\n")
    _write(tmp_path, "README.md", "# Helper\nRun `tradingdev-statistics-helper`.\n")
    plan = build_review_plan(build_evidence(tmp_path, base, _tree(tmp_path)))
    plan.verify()
    assert "README.md" not in plan.manifest["source_contexts"]
    for prompt in plan.prompts:
        batch = _payload(prompt)
        if guide in batch["assigned_paths"] or batch["scope"] == "cross_scope":
            assert batch["base_source_files"][registry] == original

    _write(tmp_path, guide, "# Restored\nRun `tradingdev-statistics`.\n")
    (tmp_path / registry).unlink()
    with pytest.raises(ReviewError, match="Required source context.*pyproject.toml"):
        build_evidence(tmp_path, base, _tree(tmp_path))


@pytest.mark.parametrize(
    ("diff", "needs_registration"),
    [
        # Git's Markdown diff driver can put a distant section title after @@.
        ("@@ -1 +1 @@ ## tradingdev-statistics\n-old\n+new", False),
        ("@@ -1 +1 @@\n-tradingdev-statistics --run-id old\n+new", True),
        ("@@ -1 +1 @@\n-old\n+執行\u2028`tradingdev-statistics`", True),
    ],
)
def test_cli_reference_uses_git_hunk_body_lines(
    diff: str, needs_registration: bool
) -> None:
    patch = (
        "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n" + diff
    )
    context = source_context_for_path("README.md", diff=patch)
    assert (
        bool(context and "pyproject.toml" in context.required_paths)
        == needs_registration
    )


def test_cross_scope_rejects_a_valid_registry_blob_from_the_wrong_tree(
    tmp_path: Path,
) -> None:
    _git(tmp_path, "init", "-q")
    registry = "pyproject.toml"
    guide = "# Guide\nRun `tradingdev-statistics`.\n"
    registration = '[project.scripts]\ntradingdev-statistics = "old:main"\n'
    _write(tmp_path, registry, registration)
    _write(tmp_path, "docs/old.md", guide)
    base = _tree(tmp_path)
    (tmp_path / "docs/old.md").unlink()
    _write(tmp_path, "README.md", guide)
    _write(tmp_path, registry, registration.replace("old:main", "new:main"))
    plan = build_review_plan(build_evidence(tmp_path, base, _tree(tmp_path)))
    plan.verify()

    # Simulate a packer labeling the base registration as the candidate's.
    # Its bytes, Git blob and local envelope agree; the owner received a different blob.
    manifest = plan.manifest
    index = next(
        i for i, b in enumerate(manifest["batches"]) if b["scope"] == "cross_scope"
    )
    audit = manifest["cross_scope_audit"]
    prompts = list(plan.prompts)
    content = _payload(prompts[index])
    content["candidate_files"][registry] = content["base_source_files"][registry]
    for target in (content, manifest["batches"][index], audit):
        target["candidate_file_blobs"][registry] = content["base_file_blobs"][registry]
    audit["core_hash"] = review_plan._digest(review_plan._context_core(content))
    prefix, _, _ = prompts[index].rpartition("\n\n")
    prompts[index] = prefix + "\n\n" + review_plan._json(content)
    manifest["prompt_hashes"][index] = hashlib.sha256(
        prompts[index].encode()
    ).hexdigest()
    manifest["plan_hash"] = review_plan._digest(
        {k: v for k, v in manifest.items() if k != "plan_hash"}
    )
    with pytest.raises(ReviewError, match="supporting source identity"):
        review_plan.ReviewPlan(tuple(prompts), manifest).verify()
