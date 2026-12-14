"""Offline checks for the natural-needs report comparison guard."""

from __future__ import annotations

import pytest

from tests.e2e.conversation import ModelTurn
from tests.e2e.llm_client import ToolCall
from tests.e2e.test_llm_research_delivery import _assert_two_versions_were_compared

FIRST = "first-manifest"
SECOND = "second-manifest"
HASHES = {FIRST: "a" * 64, SECOND: "b" * 64}


def _turn(text: str, *, manifest_ids: tuple[str, ...]) -> ModelTurn:
    calls = [
        ToolCall(
            "list_artifacts",
            {"artifact_type": "research_report_manifest"},
            {"success": True},
        )
    ]
    for artifact_id in manifest_ids:
        registered = HASHES[artifact_id]
        calls.append(
            ToolCall(
                "get_artifact",
                {
                    "artifact_id": artifact_id,
                    "include_content": True,
                    "offset": 0,
                    "expected_sha256": registered,
                },
                {
                    "success": True,
                    "content": "{}",
                    "content_page": {
                        "content_sha256": registered,
                        "next_offset": None,
                    },
                },
            )
        )
    return ModelTurn(number=1, text=text, calls=calls)


@pytest.mark.parametrize(
    ("text", "manifest_ids"),
    [
        ("找到含設定、不含總覽的版本。要下載嗎？", (FIRST,)),
        ("找到含設定、不含總覽的版本。要下載嗎？", (FIRST, SECOND)),
        ("找到兩份：一份包含總覽與設定，另一份只有設定。", (FIRST,)),
        ("找到兩份：兩份都有設定與概覽，沒有章節差異。", (FIRST, SECOND)),
        ("找到兩份：兩份都有設定與概覽。", (FIRST, SECOND)),
    ],
)
def test_rejects_lookup_without_a_real_two_version_comparison(
    text: str, manifest_ids: tuple[str, ...]
) -> None:
    with pytest.raises(AssertionError):
        _assert_two_versions_were_compared(
            _turn(text, manifest_ids=manifest_ids),
            first_manifest_id=FIRST,
            second_manifest_id=SECOND,
            manifest_hashes=HASHES,
        )


def test_accepts_both_manifests_and_an_explicit_comparison() -> None:
    _assert_two_versions_were_compared(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            manifest_ids=(FIRST, SECOND),
        ),
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=HASHES,
    )


@pytest.mark.parametrize(
    "text",
    [
        "找到兩份：第一份包含總覽，也包含設定；另一份只有設定。",
        "找到两个版本：第一份包含总览与设置，另一份只有设置。",
        "Found two versions: one has overview and settings; the other only settings.",
    ],
)
def test_accepts_explicit_comparisons_across_scripts_and_clauses(text: str) -> None:
    _assert_two_versions_were_compared(
        _turn(text, manifest_ids=(FIRST, SECOND)),
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=HASHES,
    )


def test_accepts_a_failed_read_followed_by_a_verified_recovery() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST, SECOND),
    )
    turn.calls.insert(
        1,
        ToolCall(
            "get_artifact",
            {
                "artifact_id": FIRST,
                "include_content": True,
                "offset": 0,
                "expected_sha256": "c" * 64,
            },
            {"success": False, "error": "artifact hash mismatch"},
        ),
    )

    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=HASHES,
    )
