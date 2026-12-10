"""Offline checks for the natural-needs report comparison guard."""

from __future__ import annotations

import pytest

from tests.e2e.conversation import ModelTurn
from tests.e2e.llm_client import ToolCall
from tests.e2e.test_llm_research_delivery import _assert_two_versions_were_compared

FIRST = "first-manifest"
SECOND = "second-manifest"


def _turn(text: str, *, manifest_ids: tuple[str, ...]) -> ModelTurn:
    calls = [
        ToolCall(
            "list_artifacts",
            {"artifact_type": "research_report_manifest"},
            {"success": True},
        )
    ]
    calls.extend(
        ToolCall(
            "get_artifact",
            {"artifact_id": artifact_id, "include_content": True},
            {"success": True},
        )
        for artifact_id in manifest_ids
    )
    return ModelTurn(number=1, text=text, calls=calls)


@pytest.mark.parametrize(
    ("text", "manifest_ids"),
    [
        ("找到含設定、不含總覽的版本。要下載嗎？", (FIRST,)),
        ("找到含設定、不含總覽的版本。要下載嗎？", (FIRST, SECOND)),
        ("找到兩份：一份包含總覽與設定，另一份只有設定。", (FIRST,)),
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
        )


def test_accepts_both_manifests_and_an_explicit_comparison() -> None:
    _assert_two_versions_were_compared(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            manifest_ids=(FIRST, SECOND),
        ),
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
    )
