"""Keep original file and section evidence when coalescing review requests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.tooling.test_review_plan import _git, _payload, _tree, _write
from tooling import review_scope
from tooling.review_evidence import build_evidence
from tooling.review_plan import build_review_plan

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_joint_partitions_use_full_git_documents_for_their_selected_sections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _git(tmp_path, "init", "-q")
    paths = ("ARCHITECTURE.md", "README.md")
    support = "docs/support.md"
    _write(tmp_path, support, "# Support\n\n## Origin\nShared premise.\n")
    monkeypatch.setitem(
        review_scope._SOURCE_CONTEXTS, paths[0], review_scope.SourceContext((support,))
    )
    always_full = "docs/always_full.md"
    _write(tmp_path, always_full, "# Always full\nExplicit context.\n")
    shared = "docs/shared.md"
    background = "# Shared\n\n" + "".join(
        f"## Section {i}\n" + str(i) * 5000 + "\n\n" for i in range(4)
    )
    _write(tmp_path, shared, background)
    for path in paths:
        _write(
            tmp_path,
            path,
            "# Intro\n\n## Contract\nOriginal.\n" + "Stable supporting line.\n" * 100,
        )
    base = _tree(tmp_path)
    for path in paths:
        target = tmp_path / path
        _write(tmp_path, path, target.read_text().replace("Original.", "Revised."))
    tree = _tree(tmp_path)
    plan = build_review_plan(
        build_evidence(tmp_path, base, tree, review_context=(always_full,)),
        max_prompt_bytes=28_000,
    )
    plan.verify()
    units = plan.manifest["source_units"]
    assert len(units) == 1 and units[0]["assigned_paths"] == list(paths)
    parts = [_payload(prompt) for prompt in plan.prompts]
    owner = [part for part in parts if part["phase"] == "scope"]
    assert len(owner) > 1
    for part in owner:
        for path in paths:
            assert part["candidate_files"][path] == (tmp_path / path).read_text()
            assert "+Revised." in part["path_diffs"][path]
        assert all(s["path"] not in paths for s in part["document_sections"])
    assert (
        "".join(
            part["document_sections"][index]["text"]
            for part in owner
            for index in part["assigned_document_sections"]
            if part["document_sections"][index]["path"] == shared
        )
        == background
    )
    audits = [part for part in parts if part["phase"] == "cross_scope"]
    assert audits and all(
        part["path_diffs"] == owner[0]["path_diffs"] for part in audits
    )
    assert all(always_full not in part["document_inventory"] for part in audits)
    expected_ranges = [[1, 2], [3, 4]]
    assert all(
        part["document_inventory"][support]["candidate"] == expected_ranges
        for part in audits
    )
    manifest = plan.manifest["cross_scope_audit"]["document_inventory"][support]
    assert [[s["start_line"], s["end_line"]] for s in manifest] == expected_ranges
    assert {s["blob_oid"] for s in manifest} == {
        _git(tmp_path, "rev-parse", f"{tree}:{support}")
    }
