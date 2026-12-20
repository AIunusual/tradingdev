"""Offline checks for the natural-needs report comparison guard."""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

from tests.e2e.conversation import (
    ModelTurn,
    SignedUrlLogFilter,
    download_signed_url,
)
from tests.e2e.llm_client import ToolCall
from tests.e2e.test_llm_research_delivery import (
    _assert_two_versions_were_compared,
    _negates_section,
    _successful_result,
    _version_references,
)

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


def test_negation_check_needs_at_least_one_section_alias() -> None:
    assert _negates_section("不含總覽", set()) is False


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


def test_accepts_comma_separated_version_descriptions_with_scoped_negation() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：第一份包含總覽與設定，另一份只有設定、不含概覽。",
            manifest_ids=(FIRST, SECOND),
        )
    )


@pytest.mark.parametrize(
    "text",
    [
        "版本 A 不含總覽、只有設定，版本 B 包含總覽與設定。",
        "版本一只有設定，版本二包含總覽與設定。",
    ],
)
def test_accepts_labelled_version_descriptions_with_scoped_negation(text: str) -> None:
    _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_rejects_a_limited_claim_that_still_includes_overview() -> None:
    with pytest.raises(AssertionError):
        _assert_html_evidence(
            _turn(
                "找到兩份：一份包含總覽與設定，另一份只有總覽與設定。",
                manifest_ids=(FIRST, SECOND),
            )
        )


def test_failed_guard_diagnostic_redacts_a_signed_reply_link() -> None:
    signed = "https://example.invalid/report?token=SECRET&expires=1"
    turn = _turn(f"不符：{signed}", manifest_ids=(FIRST, SECOND))

    with pytest.raises(AssertionError) as error:
        _assert_html_evidence(turn)

    message = str(error.value)
    assert signed not in message
    assert "[redacted]" in message


def test_accepts_mixed_manifest_and_html_evidence() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            manifest_ids=(FIRST,),
            html_ids=(SECOND_HTML,),
        )
    )


def test_accepts_verified_manifests_despite_an_unverified_html_preview() -> None:
    preview = _page(FIRST_HTML, offset=0, next_offset=None)
    preview.arguments.pop("expected_sha256")
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST, SECOND),
        extra_pages=(preview,),
    )

    _assert_html_evidence(turn)


def test_accepts_manifests_despite_an_unverified_preview_continuation() -> None:
    preview = _page(FIRST_HTML, offset=0, next_offset=1)
    preview.arguments.pop("expected_sha256")
    continuation = _page(FIRST_HTML, offset=1, next_offset=None)
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST, SECOND),
        extra_pages=(preview, continuation),
    )

    _assert_html_evidence(turn)


def test_accepts_verified_manifests_despite_noncontiguous_html_pages() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST, SECOND),
        extra_pages=(
            _page(FIRST_HTML, offset=0, next_offset=1),
            _page(FIRST_HTML, offset=2, next_offset=None),
        ),
    )

    _assert_html_evidence(turn)


def test_rejects_an_unverified_preview_without_verified_manifests() -> None:
    preview = _page(FIRST_HTML, offset=0, next_offset=None)
    preview.arguments.pop("expected_sha256")
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(SECOND,),
        extra_pages=(preview,),
    )

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)

    preview.arguments["expected_sha256"] = HASHES[FIRST_HTML]
    _assert_html_evidence(turn)


def test_rejects_hashless_html_read_when_other_version_is_verified() -> None:
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST,),
        html_ids=(SECOND_HTML,),
    )
    preview = next(
        call
        for call in turn.calls
        if call.name == "get_artifact"
        and call.arguments.get("artifact_id") == SECOND_HTML
    )
    preview.arguments.pop("expected_sha256")

    with pytest.raises(AssertionError):
        _assert_html_evidence(turn)

    preview.arguments["expected_sha256"] = HASHES[SECOND_HTML]
    _assert_html_evidence(turn)


def test_accepts_verified_html_reads_despite_an_unverified_preview() -> None:
    preview = _page(FIRST_HTML, offset=0, next_offset=None)
    preview.arguments.pop("expected_sha256")
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        html_ids=(FIRST_HTML, SECOND_HTML),
        extra_pages=(preview,),
    )

    _assert_html_evidence(turn)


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


def test_accepts_live_section_comparison_with_titles_and_omission() -> None:
    text = """找到 2 個已保存的報告版本，兩者都包含「設定」（settings）章節。

| 項目 | 版本 B | 版本 A |
| --- | --- | --- |
| **包含章節** | `overview` + `settings` (2 個章節) | `settings` (1 個章節) |
| **省略章節** | research, metrics | overview, research, metrics |

### 差異摘要

- **版本 B**：包含 **2 個章節** — 除了「設定與資料覆蓋」外，還多了
  「參數與結果比較總覽」（overview）。內容較完整。
- **版本 A**：只包含 **1 個章節** — 僅「設定與資料覆蓋」，沒有 overview。內容較精簡。

你想下載哪一份？

- **選 B（完整）**：2 個章節（overview and settings）
- **選 A（精簡）**：1 個章節（settings only）
"""
    sections = ToolCall(
        "get_report_sections",
        {},
        {
            "success": True,
            "sections": [
                {"id": "overview", "title": "參數與結果比較總覽"},
                {"id": "settings", "title": "設定與資料覆蓋"},
            ],
        },
    )
    _assert_html_evidence(
        _turn(
            text,
            manifest_ids=(FIRST, SECOND),
            extra_pages=(sections,),
        )
    )


def test_accepts_section_titles_supplied_by_the_tool() -> None:
    sections = ToolCall(
        "get_report_sections",
        {},
        {
            "success": True,
            "sections": [
                {"id": "overview", "title": "Result map"},
                {"id": "settings", "title": "Saved rules"},
            ],
        },
    )
    _assert_html_evidence(
        _turn(
            "找到兩份：一份有 Result map 與 Saved rules，另一份只有 Saved rules。",
            manifest_ids=(FIRST, SECOND),
            extra_pages=(sections,),
        )
    )


def test_ignores_malformed_and_unrelated_section_metadata() -> None:
    sections = ToolCall(
        "get_report_sections",
        {},
        {
            "success": True,
            "sections": ["ignored", {"id": "research", "title": "Rules"}],
        },
    )
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份只有設定。",
            manifest_ids=(FIRST, SECOND),
            extra_pages=(sections,),
        )
    )


def test_accepts_negation_with_spacing_and_without_an_exclusive_phrase() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定。另一份有設定但沒 有總覽。",
            manifest_ids=(FIRST, SECOND),
        )
    )


def test_accepts_a_one_section_count_as_limited_version_evidence() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：一份包含總覽與設定，另一份是 1 個章節（settings）。",
            manifest_ids=(FIRST, SECOND),
        )
    )


def test_accepts_a_comparison_split_by_a_markdown_soft_break() -> None:
    text = "找到兩份：第一份包含總覽與\n設定；另一份只有設定。"
    _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_rejects_a_comparison_only_present_inside_a_fenced_code_block() -> None:
    text = "找到了。\n\n```\n一份包含總覽與設定，另一份只有設定。\n```"

    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_rejects_a_negation_that_only_excludes_research() -> None:
    text = "找到兩份：第一份包含總覽與設定；第二份包含總覽與設定，不含研究。"

    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_accepts_full_version_that_excludes_an_unrequired_section() -> None:
    _assert_html_evidence(
        _turn(
            "第一份包含總覽與設定，不含研究；另一份只有設定。",
            manifest_ids=(FIRST, SECOND),
        )
    )


@pytest.mark.parametrize(
    "text",
    [
        "第一份包含總覽與設定；另一份包含設定與研究，共 11 個章節。",
        "找到兩份：一份包含總覽與設定，另一份是 11 個章節（settings）。",
        "第一份包含總覽與設定；另一份沒有設定，也沒有總覽。",
        "第一份包含總覽與設定；另一份沒有總覽與設定。",
        "第一份包含總覽與設定；另一份沒有總覽或設定。",
        "第一份包含總覽與設定；另一份只有設定與研究。",
        "第一份包含總覽與設定；另一份只有設定與績效分析。",
        "第一份包含總覽、設定與研究；另一份只有設定。",
        "第一份包含總覽與設定；另一份不只設定。",
        "第一份包含總覽與設定；另一份不僅設定。",
        "第一份包含總覽與設定；另一份不僅僅設定。",
        "第一份包含總覽與設定；第二份不是只有設定。",
        "第一份包含總覽與設定；第二份並非只有設定。",
        "第一份包含總覽與設定；第一版只有設定。",
        "Found two versions: one has overview and settings; "
        "the other not only settings.",
    ],
)
def test_rejects_incorrect_settings_only_claims(text: str) -> None:
    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_accepts_full_version_with_purpose_mention_of_research() -> None:
    _assert_html_evidence(
        _turn(
            "第一份包含總覽與設定，適合研究；另一份只有設定。",
            manifest_ids=(FIRST, SECOND),
        )
    )


def test_accepts_settings_only_claim_that_excludes_research() -> None:
    _assert_html_evidence(
        _turn(
            "第一份包含總覽與設定；另一份只有設定，不含研究。",
            manifest_ids=(FIRST, SECOND),
        )
    )


def test_accepts_settings_only_claim_mentioning_html_delivery() -> None:
    _assert_html_evidence(
        _turn(
            "第一份包含總覽與設定；另一份只有設定，可下載 HTML 報告。",
            manifest_ids=(FIRST, SECOND),
        )
    )


@pytest.mark.parametrize(
    "text",
    [
        "第一份包含總覽與設定，而第二份只有設定。",
        "第一份包含總覽與設定，但第二份只有設定。",
    ],
)
def test_accepts_conjunction_before_the_next_version_label(text: str) -> None:
    _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


@pytest.mark.parametrize(
    "text",
    [
        "第一份包含總覽與設定；第一份只有設定。",
        "版本 A 包含總覽與設定，版本 A 只有設定。",
    ],
)
def test_rejects_incompatible_claims_for_the_same_version(text: str) -> None:
    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_rejects_comparison_hidden_in_an_html_block() -> None:
    comparison = "一份包含總覽與設定，另一份只有設定。"
    hidden = _turn(
        f"<div hidden>\n\n{comparison}\n\n</div>", manifest_ids=(FIRST, SECOND)
    )
    visible = _turn(f"<div>\n\n{comparison}\n\n</div>", manifest_ids=(FIRST, SECOND))

    with pytest.raises(AssertionError):
        _assert_html_evidence(hidden)
    _assert_html_evidence(visible)


@pytest.mark.parametrize(
    "text",
    [
        "找到兩份：第一份包含總覽與設定；第二份包含總覽與設定，總覽不含研究。",
        "找到兩份：第一份包含總覽與設定；第二份包含總覽與設定，總覽沒有研究。",
    ],
)
def test_rejects_negation_of_a_section_inside_overview(text: str) -> None:
    with pytest.raises(AssertionError):
        _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


def test_accepts_overview_negated_at_the_end_of_a_clause() -> None:
    _assert_html_evidence(
        _turn(
            "找到兩份：第一份包含總覽與設定；另一份有設定但總覽沒有。",
            manifest_ids=(FIRST, SECOND),
        )
    )


@pytest.mark.parametrize(
    "text",
    [
        "找到兩份：第一份包含總覽與設定\n\n另一份只有設定。",
        "找到兩份：\n- 第一份包含總覽與設定\n- 另一份只有設定。",
    ],
)
def test_accepts_separate_rendered_paragraphs_and_bullets(text: str) -> None:
    _assert_html_evidence(_turn(text, manifest_ids=(FIRST, SECOND)))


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


def test_accepts_a_one_section_count_without_treating_one_as_a_version() -> None:
    _assert_two_versions_were_compared(
        _turn(
            "One has overview and settings; the other has one section: settings.",
            manifest_ids=(FIRST, SECOND),
        ),
        first_manifest_id=FIRST,
        second_manifest_id=SECOND,
        manifest_hashes=MANIFEST_HASHES,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("第1份", {"第1"}),
        ("第一版", {"第1"}),
        ("第十份", {"第10"}),
        ("第十一版", {"第11"}),
        ("第二十份", {"第20"}),
        ("第二十一版", {"第21"}),
        ("第十十份", {"第十十"}),
    ],
)
def test_normalizes_ordinal_version_references(text: str, expected: set[str]) -> None:
    assert _version_references(text) == expected


def test_accepts_distinct_ordinal_version_references() -> None:
    _assert_html_evidence(
        _turn(
            "第一份包含總覽與設定；第二份只有設定。",
            manifest_ids=(FIRST, SECOND),
        )
    )


def test_ignores_text_only_tool_errors_before_verified_evidence() -> None:
    text_only_download = ToolCall(
        "get_artifact_download",
        {"artifact_id": FIRST},
        None,
    )
    text_only_manifest = ToolCall(
        "get_artifact",
        {"artifact_id": FIRST, "include_content": True, "offset": -1},
        None,
    )
    text_only_sections = ToolCall("get_report_sections", {}, None)
    turn = _turn(
        "找到兩份：一份包含總覽與設定，另一份只有設定。",
        manifest_ids=(FIRST, SECOND),
        extra_pages=(text_only_manifest, text_only_sections),
    )

    _assert_html_evidence(turn)
    assert _successful_result(text_only_download) is None


def test_signed_download_logging_filter_hides_the_signed_url(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signed = "https://example.invalid/report?token=SECRET&expires=1"
    requested: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=b"ok")

    transport = httpx.MockTransport(respond)
    real_client = httpx.AsyncClient

    def client() -> httpx.AsyncClient:
        return real_client(transport=transport)

    monkeypatch.setattr("tests.e2e.conversation.httpx.AsyncClient", client)

    async def check() -> None:
        async with real_client(transport=transport) as direct:
            with caplog.at_level(logging.INFO, logger="httpx"):
                await direct.get(signed)
        with caplog.at_level(logging.INFO, logger="httpx"):
            response = await download_signed_url(signed)
        assert response.status_code == 200

    asyncio.run(check())
    messages = [record.getMessage() for record in caplog.records]
    assert sum(signed in message for message in messages) == 1
    assert requested == [signed, signed]
    assert not any(
        getattr(item, "_url", None) == signed
        for item in logging.getLogger("httpx").filters
    )
    record = logging.LogRecord(
        "httpx", logging.INFO, __file__, 1, "%s %s", ("only-one",), None
    )
    assert SignedUrlLogFilter(signed).filter(record) is True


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
