"""Offline checks for the natural-needs report comparison guard."""

from __future__ import annotations

import pytest

from tests.e2e.conversation import ModelTurn
from tests.e2e.llm_client import ToolCall
from tests.e2e.test_llm_research_delivery import _assert_two_versions_were_compared

FIRST = "first-manifest"
SECOND = "second-manifest"
FIRST_HTML = "first-html"
SECOND_HTML = "second-html"
MANIFEST_HASHES = {FIRST: "a" * 64, SECOND: "b" * 64}
HTML_HASHES = {FIRST_HTML: "c" * 64, SECOND_HTML: "d" * 64}
HASHES = {**MANIFEST_HASHES, **HTML_HASHES}


def _page(
    artifact_id: str,
    *,
    offset: int = 0,
    next_offset: int | None = None,
    expected: str | None = None,
) -> ToolCall:
    registered = HASHES[artifact_id]
    return ToolCall(
        "get_artifact",
        {
            "artifact_id": artifact_id,
            "include_content": True,
            "offset": offset,
            "expected_sha256": registered if expected is None else expected,
        },
        {
            "success": True,
            "content": "{}",
            "content_page": {
                "content_sha256": registered,
                "next_offset": next_offset,
            },
        },
    )


def _turn(
    text: str,
    *,
    manifest_ids: tuple[str, ...] = (),
    html_ids: tuple[str, ...] = (),
    extra_pages: tuple[ToolCall, ...] = (),
) -> ModelTurn:
    calls = [
        ToolCall(
            "list_artifacts",
            {"artifact_type": "research_report_manifest"},
            {"success": True},
        )
    ]
    calls.extend(_page(artifact_id) for artifact_id in manifest_ids)
    calls.extend(_page(artifact_id) for artifact_id in html_ids)
    calls.extend(extra_pages)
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
            manifest_hashes=MANIFEST_HASHES,
        )


def test_accepts_both_manifests_and_an_explicit_comparison() -> None:
    _assert_two_versions_were_compared(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            manifest_ids=(FIRST, SECOND),
        ),
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=MANIFEST_HASHES,
    )


def test_rejects_lookup_without_evidence_for_the_first_version() -> None:
    with pytest.raises(AssertionError):
        _assert_two_versions_were_compared(
            _turn(
                "找到兩份：一份包含總覽與設定，另一份只有設定。",
                manifest_ids=(SECOND,),
            ),
            first_manifest_id=FIRST,
            second_manifest_id=SECOND,
            manifest_hashes=MANIFEST_HASHES,
        )


def _assert_html_evidence(turn: ModelTurn) -> None:
    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=MANIFEST_HASHES,
        first_html_id=FIRST_HTML,
        second_html_id=SECOND_HTML,
        html_hashes=HTML_HASHES,
    )


def test_accepts_complete_hash_verified_html_reads_for_both_versions() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            html_ids=(FIRST_HTML, SECOND_HTML),
        )
    )


def test_accepts_mixed_manifest_and_html_evidence() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            manifest_ids=(FIRST,),
            html_ids=(SECOND_HTML,),
        )
    )


def test_rejects_partial_html_read_for_one_version() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        html_ids=(SECOND_HTML,),
        extra_pages=(_page(FIRST_HTML, offset=0, next_offset=1),),
    )

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)


def test_rejects_html_read_without_its_registered_hash() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        html_ids=(FIRST_HTML, SECOND_HTML),
    )
    turn.calls[1].arguments["expected_sha256"] = "e" * 64

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)


def test_rejects_html_read_whose_page_hash_differs_from_registered() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        html_ids=(FIRST_HTML, SECOND_HTML),
    )
    turn.calls[1].result["content_page"]["content_sha256"] = "e" * 64

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)


def test_rejects_html_evidence_for_only_one_version() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        extra_pages=(
            _page(FIRST_HTML, offset=0, next_offset=1),
            _page(FIRST_HTML, offset=1),
        ),
    )

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)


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
        manifest_hashes=MANIFEST_HASHES,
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
        manifest_hashes=MANIFEST_HASHES,
    )
