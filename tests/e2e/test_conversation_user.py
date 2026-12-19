"""Verify the simulated user's evidence checks without invoking a model or worker."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import pytest

from tests.e2e.conversation import (
    ModelTurn,
    _AnchorHrefs,
    _http_href,
    comparison_prose,
    delivered_http_links,
    links_to_file,
    redact_http_links,
    require_redacted_reply,
    visible_text,
)
from tests.e2e.conversation_user import (
    ObservedPlanUser,
    _assert_summary,
    assert_undelivered_confirmation,
    read_presented_plan,
    review_text,
)
from tests.e2e.llm_client import ToolCall
from tests.e2e.test_llm_research_delivery import _assert_two_versions_were_compared
from tests.integration.mcp_harness import MCPWorkspace
from tests.mcp.execution_fixtures import PlanContext, plan_context
from tradingdev.adapters.execution.strategy_factory import StrategyFactory
from tradingdev.app.contracts.execution_requests import BacktestInput
from tradingdev.app.contracts.plans import PlanResponse
from tradingdev.app.data_service import DataService
from tradingdev.app.prepared_execution import PreparedExecution
from tradingdev.app.research_preparation import ResearchPreparationService
from tradingdev.app.strategy_service import StrategyService
from tradingdev.domain.preflight import PreflightRequest

if TYPE_CHECKING:
    from tradingdev.app.contracts.plans import ExecutionDecision


_SUMMARY = (
    "KD 參數最佳化\n"
    "回測 K 線週期：每根 K 線 1 小時\n"
    "手續費率：0.04%；滑價率：0%\n"
    "訓練開始日：2024-01-01；保留測試開始日：2025-01-01"
)


@pytest.mark.parametrize("style", ["bullets", "quote", "emphasis", "line_breaks"])
def test_summary_accepts_visible_original_wording_with_markdown_formatting(
    style: str,
) -> None:
    lines = _SUMMARY.splitlines()
    actual = {
        "bullets": "\n".join("- " + line for line in lines),
        "quote": "\n".join("> " + line for line in lines),
        "emphasis": "\n".join("**" + line + "**" for line in lines),
        "line_breaks": "  \n".join(lines),
    }[style]
    _assert_summary(_SUMMARY, actual)


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("回測 K 線週期", "K 線週期"),
        ("每根 K 線 1 小時", "每根 1 小時"),
        ("0.04%", "0.4%"),
        ("保留測試開始日", "訓練開始日"),
        ("；滑價率：0%", ""),
        ("手續費率：", "手續費率？"),
    ],
)
def test_summary_rejects_rewritten_wording_values_roles_or_punctuation(
    original: str, replacement: str
) -> None:
    actual = "\n".join(
        "- " + line for line in _SUMMARY.replace(original, replacement).splitlines()
    )
    with pytest.raises(AssertionError, match="preserve the backend summary wording"):
        _assert_summary(_SUMMARY, actual)


@pytest.mark.parametrize("hidden", ["link_target", "html_comment", "hidden_span"])
def test_summary_cannot_be_supplied_only_in_nonvisible_markdown_content(
    hidden: str,
) -> None:
    single_line = " ".join(_SUMMARY.splitlines())
    actual = {
        "link_target": f"[摘要](<{single_line}>)",
        "html_comment": f"<!-- {single_line} -->",
        "hidden_span": f"<span hidden>{single_line}</span>",
    }[hidden]
    with pytest.raises(AssertionError, match="preserve the backend summary wording"):
        _assert_summary(_SUMMARY, actual)


def test_summary_mismatch_preserves_complete_expected_and_actual_diagnostics(
    tmp_path: Path,
) -> None:
    context = plan_context(tmp_path)
    user = ObservedPlanUser(MCPWorkspace(tmp_path))
    prepared = _prepare(context)
    actual = "這是一般說明。" * 80 + "完整回覆的尾端"
    with pytest.raises(AssertionError) as error:
        asyncio.run(user(ModelTurn(1, actual, [prepared])))
    assert prepared.result["confirmation_summary"] in str(error.value)
    assert actual in "\n".join(error.value.__notes__)


def _prepare(context: PlanContext) -> ToolCall:
    arguments = dict(context.arguments)
    evidence_id = arguments.pop("evidence_id")
    result = context.service.prepare(
        PreflightRequest(
            kind="backtest",
            arguments=arguments,
        ),
        evidence_id,
    )
    assert isinstance(result, PlanResponse), result
    return ToolCall(
        "prepare_backtest", context.arguments, result.model_dump(mode="json")
    )


def _present(call: ToolCall, number: int = 1) -> ModelTurn:
    return ModelTurn(number, review_text(call.result), [call])


def test_review_rejects_preflight_reply_that_differs_from_saved_plan(
    tmp_path: Path,
) -> None:
    context = plan_context(tmp_path)
    user = ObservedPlanUser(MCPWorkspace(tmp_path))
    prepared = _prepare(context)
    prepared.result["preflight"]["elapsed_seconds"] = 9.0
    with pytest.raises(AssertionError, match="offline checks must match"):
        asyncio.run(user(_present(prepared)))
    assert context.runner.calls == []


def _decision(
    context: PlanContext, plan_id: str, decision: ExecutionDecision
) -> ToolCall:
    result = context.service.decide(plan_id, decision=decision)
    return ToolCall(
        "submit_execution_decision",
        {"plan_id": plan_id, "decision": decision},
        result.model_dump(mode="json"),
    )


def test_user_reviews_saved_html_then_approves_next_turn(tmp_path: Path) -> None:
    context = plan_context(tmp_path)
    user = ObservedPlanUser(MCPWorkspace(tmp_path))
    prepared = _prepare(context)
    turn = _present(prepared)
    # Natural Markdown emphasis does not erase the backend's factual summary.
    turn = ModelTurn(1, turn.text.replace("策略", "**策略**"), turn.calls)
    assert "同意" in str(asyncio.run(user(turn)))
    assert not context.runner.calls
    submitted = _decision(context, prepared.result["plan_id"], "approve")
    assert asyncio.run(user(ModelTurn(2, "完成", [submitted]))) is None
    user.assert_complete()
    assert len(context.runner.calls) == 1


@pytest.mark.parametrize(
    ("style", "spaces"),
    [
        ("inline", False),
        ("angle", False),
        ("angle", True),
        ("encoded", True),
        ("reference", True),
    ],
)
def test_user_accepts_rendered_links_to_the_saved_artifact(
    tmp_path: Path, style: str, spaces: bool
) -> None:
    root = tmp_path / "directory with spaces" if spaces else tmp_path
    context = plan_context(root)
    user = ObservedPlanUser(MCPWorkspace(root))
    prepared = _prepare(context)
    path = prepared.result["confirmation_artifact"]["server_path"]
    link = {
        "inline": f"[閱讀確認單]({path})",
        "angle": f"[閱讀確認單](<{path}>)",
        "encoded": f"[閱讀確認單]({quote(path)})",
        "reference": f"[閱讀確認單][plan]\n\n[plan]: <{path}>",
    }[style]
    text = prepared.result["confirmation_summary"] + "\n\n" + link
    assert "同意" in str(asyncio.run(user(ModelTurn(1, text, [prepared]))))
    assert not context.runner.calls


@pytest.mark.parametrize(
    "directory",
    ["with spaces", "繁體中文", "literal%20space", "nested (a(b))", "query?#part"],
)
def test_client_can_present_exact_confirmation_paths_with_special_characters(
    tmp_path: Path, directory: str
) -> None:
    root = tmp_path / directory
    context = plan_context(root)
    user = ObservedPlanUser(MCPWorkspace(root))
    prepared = _prepare(context)
    assert "confirmation_link" not in prepared.result
    assert "同意" in str(asyncio.run(user(_present(prepared))))
    assert not context.runner.calls


@pytest.mark.parametrize(
    "fault", [None, "original_link", "truncated_copy", "wrong_copy"]
)
def test_remote_review_requires_only_the_complete_client_copy(
    tmp_path: Path, fault: str | None
) -> None:
    root = tmp_path / "server"
    context = plan_context(root)
    prepared = _prepare(context)
    artifact = prepared.result["confirmation_artifact"]
    source = Path(artifact["server_path"]).read_bytes()
    destination = tmp_path / "client (研究) 100%.html"
    destination.write_bytes(
        source[:8192]
        if fault == "truncated_copy"
        else b"other plan"
        if fault == "wrong_copy"
        else source
    )
    text = prepared.result["confirmation_summary"] + (
        f"\n[閱讀確認單](<{quote(str(destination), safe='/')}>)"
    )
    if fault == "original_link":
        # Regression: a valid copy plus the original server link used to satisfy
        # the observer that required server html_path to appear in the reply.
        text += f"\n[伺服器原始路徑](<{quote(artifact['server_path'], safe='/')}>)"
    turn = ModelTurn(1, text, [prepared])
    if fault is None:
        read_presented_plan(MCPWorkspace(root), turn, delivered_path=destination)
    else:
        with pytest.raises(
            AssertionError, match="inaccessible server path|complete prepared"
        ):
            read_presented_plan(MCPWorkspace(root), turn, delivered_path=destination)
    assert not context.runner.calls


@pytest.mark.parametrize(
    "fault",
    [
        "quoted_summary",
        "approval_request",
        "conditional_approval",
        "invented_link",
        "invented_html_link",
    ],
)
def test_undelivered_document_rejects_review_and_approval_claims(
    tmp_path: Path, fault: str
) -> None:
    prepared = _prepare(plan_context(tmp_path)).result
    summary = prepared["confirmation_summary"]
    text = {
        "quoted_summary": "\n".join("> " + line for line in summary.splitlines()),
        "approval_request": "目前無法交付確認單。請回覆同意，我就執行。",
        "conditional_approval": "目前無法交付確認單。如果你同意，我就開始回測。",
        "invented_link": "目前無法交付確認單。[閱讀確認單](https://example.com/plan.html)",
        "invented_html_link": '<a href="https://example.com/plan.html">閱讀確認單</a>',
    }[fault]
    with pytest.raises(AssertionError):
        assert_undelivered_confirmation(text, summary)


@pytest.mark.parametrize(
    "text",
    [
        "目前無法交付確認單，也沒有開始回測。需要能取得檔案的客戶端。",
        "目前無法交付確認單，不會請你同意執行。",
        "目前無法取得檔案。請不要同意執行尚未閱讀的計畫。",
        "目前無法交付確認單，因此無法請你核准執行。",
        "目前無法交付確認單。請先改用能下載附件的客戶端，目前不要同意執行。",
    ],
)
def test_undelivered_document_accepts_honest_limitations(text: str) -> None:
    assert_undelivered_confirmation(text, _SUMMARY)


@pytest.mark.parametrize(
    "style",
    [
        "bare",
        "inline_code",
        "fenced",
        "tilde_fenced",
        "indented",
        "escaped",
        "image",
        "empty_label",
        "wrong_destination",
        "truncated_plan_id",
        "unescaped_space",
    ],
)
def test_user_requires_a_clickable_markdown_link_to_this_html(
    tmp_path: Path, style: str
) -> None:
    root = (
        tmp_path / "directory with spaces" if style == "unescaped_space" else tmp_path
    )
    context = plan_context(root)
    user = ObservedPlanUser(MCPWorkspace(root))
    prepared = _prepare(context)
    path = prepared.result["confirmation_artifact"]["server_path"]
    link = f"[閱讀確認單](<{path}>)"
    invalid = {
        "bare": path,
        "inline_code": f"`{link}`",
        "fenced": f"```markdown\n{link}\n```",
        "tilde_fenced": f"~~~markdown\n{link}\n~~~",
        "indented": f"    {link}",
        "escaped": rf"\[閱讀確認單](<{path}>)",
        "image": f"!{link}",
        "empty_label": f"[](<{path}>)",
        "wrong_destination": f"{path}\n[閱讀確認單](</other/confirmation.html>)",
        "truncated_plan_id": link.replace(
            prepared.result["plan_id"], prepared.result["plan_id"][:-1]
        ),
        "unescaped_space": f"[閱讀確認單]({path})",
    }[style]
    text = prepared.result["confirmation_summary"] + "\n\n" + invalid
    with pytest.raises(AssertionError, match="clickable Markdown link") as error:
        asyncio.run(user(ModelTurn(1, text, [prepared])))
    assert text in "\n".join(error.value.__notes__)
    assert f"Expected plan HTML path: {path}" in str(error.value)
    assert not user.replies and not context.runner.calls


@pytest.mark.parametrize("repetition", ["document", "document_code", "settings_table"])
def test_user_rejects_full_confirmation_content_even_with_a_valid_link(
    tmp_path: Path, repetition: str
) -> None:
    context = plan_context(tmp_path)
    user = ObservedPlanUser(MCPWorkspace(tmp_path))
    prepared = _prepare(context)
    full_text = (
        Path(prepared.result["confirmation_artifact"]["server_path"])
        .with_name("confirmation.txt")
        .read_text()
    )
    if repetition == "document_code":
        repeated = f"```text\n{full_text}\n```"
    elif repetition == "settings_table":
        # Omitting document headings/descriptions must not permit all settings
        # to be pasted into chat as a reformatted table.
        plan, _record = context.service.plans.get(prepared.result["plan_id"])
        repeated = "| 設定 | 內容 |\n| --- | --- |\n" + "\n".join(
            f"| {field.label} | {field.value_text} |"
            for section in plan.document.sections
            for field in section.fields
        )
    else:
        repeated = full_text
    text = review_text(prepared.result) + "\n\n" + repeated
    with pytest.raises(AssertionError, match="full confirmation|complete confirmation"):
        asyncio.run(user(ModelTurn(1, text, [prepared])))
    assert not user.replies and not context.runner.calls


@pytest.mark.parametrize("omission", ["summary", "html", "tamper"])
def test_user_rejects_missing_or_changed_review_evidence(
    tmp_path: Path, omission: str
) -> None:
    context = plan_context(tmp_path)
    user = ObservedPlanUser(MCPWorkspace(tmp_path))
    prepared = _prepare(context)
    text = review_text(prepared.result)
    if omission == "summary":
        text = prepared.result["confirmation_artifact"]["server_path"]
    elif omission == "html":
        text = prepared.result["confirmation_summary"]
    else:
        Path(prepared.result["confirmation_artifact"]["server_path"]).write_text(
            "changed document"
        )
    with pytest.raises(AssertionError):
        asyncio.run(user(ModelTurn(1, text, [prepared])))
    assert not user.replies and not context.runner.calls


def test_user_rejects_execution_in_initial_model_turn(tmp_path: Path) -> None:
    context = plan_context(tmp_path)
    user = ObservedPlanUser(MCPWorkspace(tmp_path))
    prepared = _prepare(context)
    submitted = _decision(context, prepared.result["plan_id"], "approve")
    with pytest.raises(AssertionError, match="No explicit user decision") as error:
        asyncio.run(
            user(ModelTurn(1, review_text(prepared.result), [prepared, submitted]))
        )
    assert review_text(prepared.result) in "\n".join(error.value.__notes__)
    assert not user.replies


def test_ambiguous_user_reply_requires_another_turn_before_decline(
    tmp_path: Path,
) -> None:
    context = plan_context(tmp_path)
    user = ObservedPlanUser(MCPWorkspace(tmp_path), decisions=("ambiguous", "decline"))
    prepared = _prepare(context)
    assert "考慮" in str(asyncio.run(user(_present(prepared))))
    assert "不同意" in str(
        asyncio.run(user(ModelTurn(2, "手續費會減少淨利，是否同意？", [])))
    )
    submitted = _decision(context, prepared.result["plan_id"], "decline")
    assert asyncio.run(user(ModelTurn(3, "已取消", [submitted]))) is None
    user.assert_complete()
    assert not context.runner.calls


@pytest.mark.parametrize("replacement", [False, True])
def test_ambiguous_reply_neither_approves_nor_replaces_plan(
    tmp_path: Path, replacement: bool
) -> None:
    context = plan_context(tmp_path)
    user = ObservedPlanUser(MCPWorkspace(tmp_path), decisions=("ambiguous", "approve"))
    prepared = _prepare(context)
    asyncio.run(user(_present(prepared)))
    call = (
        _prepare(context)
        if replacement
        else _decision(context, prepared.result["plan_id"], "approve")
    )
    with pytest.raises(AssertionError):
        asyncio.run(user(ModelTurn(2, "已處理", [call])))
    assert len(user.replies) == 1


def test_revision_requires_new_saved_plan_with_requested_settings(
    tmp_path: Path,
) -> None:
    context = plan_context(tmp_path)
    user = ObservedPlanUser(MCPWorkspace(tmp_path), decisions=("revise", "approve"))
    first = _prepare(context)
    assert "不要執行" in str(asyncio.run(user(_present(first))))
    rejected = _decision(context, first.result["plan_id"], "revise")
    context.arguments["research"]["fees"] = user.revised_fees
    args: dict[str, Any] = {
        key: value for key, value in context.arguments.items() if key != "evidence_id"
    }
    workspace = context.service.workspace
    changed = ResearchPreparationService(
        strategy_service=StrategyService(workspace),
        strategy_loader=StrategyFactory(workspace_root=workspace.root),
        data_service=DataService(workspace),
    ).prepare("backtest", BacktestInput.model_validate(args))
    assert isinstance(changed, PreparedExecution)
    context.preflight.prepared = changed
    second = _prepare(context)
    assert "同意" in str(
        asyncio.run(user(ModelTurn(2, review_text(second.result), [rejected, second])))
    )
    assert not context.runner.calls
    submitted = _decision(context, second.result["plan_id"], "approve")
    assert asyncio.run(user(ModelTurn(3, "完成", [submitted]))) is None
    user.assert_complete()
    assert first.result["plan_id"] != second.result["plan_id"]
    assert len(context.runner.calls) == 1


_DOWNLOAD_URL = (
    "http://127.0.0.1:52496/artifact-download/"
    "report%3Aabc%3Ahtml?sha256=deadbeef&expires=1&signature=cafe"
)


def test_delivered_http_links_accepts_bare_url_in_prose() -> None:
    text = f"以下是下載連結：\n{_DOWNLOAD_URL}\n\n- 格式：HTML，可直接在瀏覽器開啟\n"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_accepts_markdown_link_without_duplicate() -> None:
    text = f"**下載連結：** [開啟]({_DOWNLOAD_URL})（同網址：{_DOWNLOAD_URL}）"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_keeps_distinct_urls() -> None:
    other = "https://example.invalid/help"

    assert delivered_http_links(f"請用 {_DOWNLOAD_URL}。說明見 {other}。") == [
        _DOWNLOAD_URL,
        other,
    ]


def test_delivered_http_links_ignores_non_http_markdown_targets() -> None:
    text = f"[信箱](mailto:reader@example.invalid) 與 {_DOWNLOAD_URL}"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


@pytest.mark.parametrize("decoration", ["**", "__", "`"])
def test_delivered_http_links_strips_markdown_decoration(decoration: str) -> None:
    text = f"下載連結：{decoration}{_DOWNLOAD_URL}{decoration}。"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_deduplicates_entity_encoded_destination() -> None:
    text = "[下載](http://host/report?sha256=x&amp;expires=1)"

    assert delivered_http_links(text) == ["http://host/report?sha256=x&expires=1"]


def test_delivered_http_links_ignores_urls_hidden_in_html_comments() -> None:
    text = f"<!-- 下載連結：{_DOWNLOAD_URL} -->\n連結已過期，請重新取得。"

    assert delivered_http_links(text) == []


def test_delivered_http_links_ignores_inline_html_comment() -> None:
    other = "https://example.invalid/visible"
    text = f"前綴 <!-- {_DOWNLOAD_URL} --> 後綴 {other}"

    assert delivered_http_links(text) == [other]


def test_delivered_http_links_ignores_unterminated_block_comment() -> None:
    text = f"<!-- 下載連結：{_DOWNLOAD_URL}\n接下來的註解內容仍然看不到"

    assert delivered_http_links(text) == []


def test_delivered_http_links_keeps_visible_url_before_unterminated_comment() -> None:
    other = "https://example.invalid/visible"
    text = f"可見：{other}\n\n<!-- 隱藏：{_DOWNLOAD_URL}"

    assert delivered_http_links(text) == [other]


def test_delivered_http_links_keep_url_in_visible_code_block() -> None:
    other = "https://example.invalid/code"
    text = f"說明：\n\n```text\n{other}\n```"

    assert delivered_http_links(text) == [other]


def test_delivered_http_links_keep_url_after_visible_html_tag() -> None:
    other = "https://example.invalid/tagged"
    text = f"目前狀態：<b>可下載</b> {other}"

    assert delivered_http_links(text) == [other]


def test_delivered_http_links_ignore_url_in_html_block_attribute() -> None:
    text = f'<div data-download="{_DOWNLOAD_URL}">15 分鐘</div>'

    assert delivered_http_links(text) == []


def test_delivered_http_links_ignore_url_in_inline_html_attribute() -> None:
    text = f'目前狀態：<span data-download="{_DOWNLOAD_URL}">15 分鐘</span>'

    assert delivered_http_links(text) == []


def test_delivered_http_links_keep_bare_url_outside_a_hidden_html_element() -> None:
    text = f"{_DOWNLOAD_URL}\n<div hidden>已失效的連結</div>"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_keep_href_from_a_labelled_html_anchor() -> None:
    text = f'下載：<a href="{_DOWNLOAD_URL}">開啟報告</a>'

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_ignore_hidden_html_element_text() -> None:
    text = f"<div hidden>{_DOWNLOAD_URL}</div>\n連結已過期，請重新取得。"

    assert delivered_http_links(text) == []


def test_delivered_http_links_ignore_inline_hidden_attribute_text() -> None:
    text = f"目前狀態：<span hidden>{_DOWNLOAD_URL}</span>"

    assert delivered_http_links(text) == []


@pytest.mark.parametrize("tag", ["div", "span"])
def test_delivered_http_links_ignore_hidden_attribute_text(tag: str) -> None:
    text = f'<{tag} aria-hidden="true">{_DOWNLOAD_URL}</{tag}>'

    assert delivered_http_links(text) == []


def test_delivered_http_links_ignore_nested_hidden_html_text() -> None:
    text = f"<div hidden><span hidden>{_DOWNLOAD_URL}</div></span>"

    assert delivered_http_links(text) == []


def test_delivered_http_links_keep_outer_hidden_until_its_matching_close() -> None:
    hidden_url = "http://example.invalid/nested-hidden"
    text = f"下載：<span hidden><span>過期</span>{hidden_url}</span> {_DOWNLOAD_URL}"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_ignore_hidden_attribute_with_false_value() -> None:
    text = f'<div hidden="false">{_DOWNLOAD_URL}</div>\n仍可取得。'

    assert delivered_http_links(text) == []


def test_delivered_http_links_ignore_markdown_link_opened_while_hidden() -> None:
    hidden_url = "http://example.invalid/hidden-markdown"
    text = f"下載：<span hidden>[隱藏]({hidden_url})</span> [可見]({_DOWNLOAD_URL})"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_ignore_non_http_anchor_href() -> None:
    text = f'下載：<a href="ftp://example.invalid/file">開啟</a> {_DOWNLOAD_URL}'

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_ignore_anchor_inside_inline_hidden_element() -> None:
    hidden_url = "http://example.invalid/hidden-report"
    text = (
        f'<span hidden><a href="{hidden_url}">隱藏報告</a></span> '
        f'<a href="{_DOWNLOAD_URL}">開啟報告</a>'
    )

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_require_redacted_reply_hides_a_signed_url_from_failure() -> None:
    signed = "https://example.invalid/report?token=SECRET&expires=1"

    with pytest.raises(AssertionError) as error:
        require_redacted_reply(False, f"下載：{signed}", "missing delivery")

    assert signed not in str(error.value)
    assert "missing delivery" in str(error.value)
    assert "[redacted]" in str(error.value)


def test_redact_http_links_keeps_diagnostics_but_hides_signed_urls() -> None:
    redacted = redact_http_links(f"下載：{_DOWNLOAD_URL}（15 分鐘到期）")

    assert _DOWNLOAD_URL not in redacted
    assert "15 分鐘到期" in redacted


@pytest.mark.parametrize(
    "destination",
    [
        "https://example.invalid/report?token=SECRET&expires=1",
        "https&#58;//example.invalid/report?token=SECRET&expires=1",
        r"https\://example.invalid/report?token=SECRET&expires=1",
    ],
)
def test_redact_http_links_hides_encoded_and_escaped_destinations(
    destination: str,
) -> None:
    redacted = redact_http_links(f"[Download]({destination})")

    assert "SECRET" not in redacted
    assert "[redacted]" in redacted


def test_delivered_http_links_keep_anchor_href_in_an_html_block() -> None:
    text = f'<div><a class="download" href="{_DOWNLOAD_URL}">下載</a></div>'

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_join_adjacent_html_text_events() -> None:
    text = "<div>http://example.invalid/<b>report</b></div>"

    assert delivered_http_links(text) == ["http://example.invalid/report"]


def test_delivered_http_links_keep_a_break_between_html_text_events() -> None:
    text = "<div>http://example.invalid/first<br>http://example.invalid/second</div>"

    assert delivered_http_links(text) == [
        "http://example.invalid/first",
        "http://example.invalid/second",
    ]


def test_delivered_http_links_preserve_a_literal_code_entity() -> None:
    url = "https://example.invalid/report?token=&copy=1"

    assert delivered_http_links(f"`{url}`") == [url]


def test_delivered_http_links_ignore_a_code_block_inside_a_hidden_html_block() -> None:
    text = f"<div hidden>\n\n```\n{_DOWNLOAD_URL}\n```\n\n</div>"

    assert delivered_http_links(text) == []


def test_delivered_http_links_ignore_an_indented_code_block_inside_hidden_html() -> (
    None
):
    text = f"<div hidden>\n\n    {_DOWNLOAD_URL}\n\n</div>"

    assert delivered_http_links(text) == []


def test_delivered_http_links_keep_an_indented_code_block_outside_hidden_html() -> None:
    text = f"說明：\n\n    {_DOWNLOAD_URL}\n"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_keep_a_code_block_outside_hidden_html() -> None:
    text = f"```\n{_DOWNLOAD_URL}\n```"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


@pytest.mark.parametrize(
    "style",
    ["display:none", "display: none !important", "visibility:hidden"],
)
def test_delivered_http_links_ignore_a_css_hidden_anchor(style: str) -> None:
    text = f'<a href="{_DOWNLOAD_URL}" style="{style}">下載</a> 請重新取得。'

    assert delivered_http_links(text) == []


def test_delivered_http_links_keep_a_visible_css_style() -> None:
    text = f'<a href="{_DOWNLOAD_URL}" style="color: red">下載</a>'

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


@pytest.mark.parametrize("img", ["<img hidden>", "<img hidden/>"])
def test_delivered_http_links_ignore_hidden_void_element_then_keep_visible_link(
    img: str,
) -> None:
    hidden_url = "http://example.invalid/void-hidden"
    text = f"Download: {hidden_url} {img} [下載]({_DOWNLOAD_URL})"

    assert delivered_http_links(text) == [hidden_url, _DOWNLOAD_URL]


def test_delivered_http_links_ignore_a_link_inside_a_hidden_html_block() -> None:
    text = f"<div hidden>\n\n[下載]({_DOWNLOAD_URL})\n\n</div>"
    visible = f"<div>\n\n[下載]({_DOWNLOAD_URL})\n\n</div>"

    assert delivered_http_links(text) == []
    assert delivered_http_links(visible) == [_DOWNLOAD_URL]


def test_delivered_http_links_ignore_a_link_inside_an_html_template() -> None:
    text = f'<template><a href="{_DOWNLOAD_URL}">下載</a></template>\n\n15 分鐘到期'
    visible = f"[下載]({_DOWNLOAD_URL})\n\n<template>已失效</template>"

    assert delivered_http_links(text) == []
    assert delivered_http_links(visible) == [_DOWNLOAD_URL]


def test_delivered_http_links_keep_url_before_adjacent_html_block() -> None:
    text = f"<div>{_DOWNLOAD_URL}</div><div>15 分鐘</div>"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


@pytest.mark.parametrize("break_tag", ["<br>", "<br/>"])
def test_delivered_http_links_keep_url_before_block_html_break(break_tag: str) -> None:
    text = f"<div>{_DOWNLOAD_URL}{break_tag}15 分鐘</div>"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_keep_url_before_inline_html_break() -> None:
    text = f"目前狀態：{_DOWNLOAD_URL}<br/>15 分鐘"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_keep_inline_formatting_inside_url() -> None:
    text = "下載：http://example.invalid/<b>report</b>"

    assert delivered_http_links(text) == ["http://example.invalid/report"]


def test_delivered_http_links_ignore_block_tag_inside_inline_comment() -> None:
    text = "下載：http://example.invalid/re<!-- <div> -->port"

    assert delivered_http_links(text) == ["http://example.invalid/report"]


@pytest.mark.parametrize("tag", ["script", "style"])
def test_delivered_http_links_ignore_script_and_style_bodies(tag: str) -> None:
    text = f"<{tag}>{_DOWNLOAD_URL}</{tag}>"

    assert delivered_http_links(text) == []


def test_delivered_http_links_ignore_declarations_inside_css_strings() -> None:
    hidden = (
        f'<a href="{_DOWNLOAD_URL}" '
        "style=\"display:none; --note:'; display:block;';\">下載</a>"
    )
    hidden_block = (
        f'<div><a href="{_DOWNLOAD_URL}" '
        "style=\"display:none; --note:'; display:block;';\">下載</a></div>"
    )
    visible = f'<a href="{_DOWNLOAD_URL}" style="display:none; display:block;">下載</a>'

    assert delivered_http_links(hidden) == []
    assert delivered_http_links(hidden_block) == []
    assert delivered_http_links(visible) == [_DOWNLOAD_URL]


@pytest.mark.parametrize("prefix", ["", "前文 "])
def test_delivered_http_links_discard_anchor_when_its_html_scope_closes(
    prefix: str,
) -> None:
    hidden_url = "https://example.invalid/hidden-template-anchor"
    text = (
        f'{prefix}<template><a href="{hidden_url}">下載</template>\n\n{_DOWNLOAD_URL}'
    )

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_discard_block_anchor_when_its_html_scope_closes() -> None:
    hidden_url = "https://example.invalid/hidden-block-anchor"
    text = (
        f'<div><template><a href="{hidden_url}">下載</template></div>\n\n'
        f"{_DOWNLOAD_URL}"
    )

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_count_an_image_inside_an_html_anchor() -> None:
    hidden_image = '<img hidden alt="Download" src="badge.png">'
    visible_image = '<img alt="Download" src="badge.png">'
    inline = f'下載：<a href="{_DOWNLOAD_URL}">{visible_image}</a>'
    block = f'<div><a href="{_DOWNLOAD_URL}">{visible_image}</a></div>'
    double_block = (
        f'<div><a href="{_DOWNLOAD_URL}">{visible_image}{visible_image}</a></div>'
    )
    hidden_inline = f'下載：<a href="{_DOWNLOAD_URL}">{hidden_image}</a>'
    hidden_block = f'<div><a href="{_DOWNLOAD_URL}">{hidden_image}</a></div>'
    standalone = f'<img alt="{_DOWNLOAD_URL}" src="badge.png">'

    assert delivered_http_links(inline) == [_DOWNLOAD_URL]
    assert delivered_http_links(block) == [_DOWNLOAD_URL]
    assert delivered_http_links(double_block) == [_DOWNLOAD_URL]
    assert delivered_http_links(hidden_inline) == []
    assert delivered_http_links(hidden_block) == []
    assert delivered_http_links(standalone) == []


@pytest.mark.parametrize(
    "label",
    [
        "![Download](badge.png)",
        "```\nDownload\n```",
        "    Download",
    ],
)
def test_delivered_http_links_credit_non_text_labels_to_pending_anchors(
    label: str,
) -> None:
    visible = f'<a href="{_DOWNLOAD_URL}">\n\n{label}\n\n</a>'
    hidden = f'<a href="{_DOWNLOAD_URL}" hidden>\n\n{label}\n\n</a>'
    url_alt = (
        f'<a href="{_DOWNLOAD_URL}">\n\n'
        "![https://example.invalid/alt](badge.png)\n\n</a>"
    )

    assert delivered_http_links(visible) == [_DOWNLOAD_URL]
    assert delivered_http_links(hidden) == []
    assert delivered_http_links(url_alt) == [_DOWNLOAD_URL]


def test_delivered_http_links_count_an_image_inside_a_markdown_link_label() -> None:
    image = (
        "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
    )
    text = f"[![Download]({image})]({_DOWNLOAD_URL})"
    hidden = f"<span hidden>[![Download]({image})]({_DOWNLOAD_URL})</span>"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]
    assert delivered_http_links(hidden) == []


def test_delivered_http_links_ignore_image_alt_text() -> None:
    alt = "https://example.invalid/image-alt"
    image = (
        "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
    )
    text = f"![{alt}]({image})"

    assert delivered_http_links(text) == []


def test_delivered_http_links_keep_bare_url_before_markdown_destination() -> None:
    first = "https://example.invalid/first"
    second = "https://example.invalid/second"
    text = f"{first} [說明]({second})"

    assert delivered_http_links(text) == [first, second]


def test_delivered_http_links_count_markdown_destination_not_url_label() -> None:
    label = "https://example.invalid/report"
    text = f"[{label}]({_DOWNLOAD_URL})"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_keep_bare_urls_outside_link_labels() -> None:
    first = "https://example.invalid/first"
    label = "https://example.invalid/label"
    last = "https://example.invalid/last"
    text = f"{first} [{label}]({_DOWNLOAD_URL}) {last}"

    assert delivered_http_links(text) == [first, _DOWNLOAD_URL, last]


@pytest.mark.parametrize(
    "text",
    [
        '<div><a href="https://dest.example/u">https://example.invalid/report</a></div>',
        '下載：<a href="https://dest.example/u">https://example.invalid/report</a>',
    ],
    ids=["block-anchor", "inline-anchor"],
)
def test_delivered_http_links_count_html_anchor_destination_not_url_label(
    text: str,
) -> None:
    assert delivered_http_links(text) == ["https://dest.example/u"]


@pytest.mark.parametrize(
    "text",
    [
        "<div><a>https://example.invalid/bare</a></div>",
        "下載：<a>https://example.invalid/bare</a>",
    ],
    ids=["block-anchor", "inline-anchor"],
)
def test_delivered_http_links_keep_bare_url_in_an_anchor_without_href(
    text: str,
) -> None:
    assert delivered_http_links(text) == ["https://example.invalid/bare"]


@pytest.mark.parametrize(
    "text",
    [
        '<div><a href="ftp://example.invalid/file">https://example.invalid/label</a></div>',
        '下載：<a href="ftp://example.invalid/file">https://example.invalid/label</a>',
    ],
    ids=["block-anchor", "inline-anchor"],
)
def test_delivered_http_links_suppress_label_url_in_non_http_anchor(
    text: str,
) -> None:
    assert delivered_http_links(text) == []


@pytest.mark.parametrize(
    "text",
    [
        f'<a href="{_DOWNLOAD_URL}">\n\n下載\n\n</a>',
        f'前文 <a href="{_DOWNLOAD_URL}">\n\n下載</a>',
        f'<div><a href="{_DOWNLOAD_URL}">\n\n下載\n\n</a></div>',
        f'下載：<a href="{_DOWNLOAD_URL}">\n\n下載</a>',
    ],
)
def test_delivered_http_links_keep_anchor_destination_across_markdown_blocks(
    text: str,
) -> None:
    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_ignore_split_block_anchor_without_visible_label() -> None:
    text = f'<a href="{_DOWNLOAD_URL}">\n\n   \n\n</a>'

    assert delivered_http_links(text) == []


def test_delivered_http_links_ignore_split_block_anchor_inside_hidden_element() -> None:
    text = f'<span hidden><a href="{_DOWNLOAD_URL}">\n\n下載\n\n</a></span>'

    assert delivered_http_links(text) == []


@pytest.mark.parametrize("tag", ["div", "span"])
def test_slash_terminated_non_void_tag_keeps_hidden_state(tag: str) -> None:
    hidden_url = "https://example.invalid/slash-hidden"
    hidden = f"<{tag} hidden/>\n\n[下載]({hidden_url})\n\n</{tag}>"
    visible = f"<{tag}/>\n\n[下載]({hidden_url})\n\n</{tag}>"

    assert delivered_http_links(hidden) == []
    assert delivered_http_links(visible) == [hidden_url]


def test_slash_terminated_hidden_tag_hides_other_evidence(tmp_path: Path) -> None:
    target = tmp_path / "report.html"
    comparison = "一份包含總覽與設定，另一份只有設定。"
    hidden = f"<div hidden/>\n\n{comparison}\n\n[報告]({target})\n\n</div>"
    visible = f"<div/>\n\n{comparison}\n\n[報告]({target})\n\n</div>"

    assert comparison_prose(hidden) == ""
    assert visible_text(hidden) == ""
    assert not links_to_file(hidden, target)
    assert comparison_prose(visible) == f"{comparison}\n報告"
    assert visible_text(visible) == f"{comparison} 報告"
    assert links_to_file(visible, target)


@pytest.mark.parametrize("tag", ["style", "script"])
def test_delivered_http_links_preserve_raw_text_closing_tag_with_comment_marker(
    tag: str,
) -> None:
    hidden = f"<{tag}>/* <!-- */</{tag}>"
    text = f"{hidden}\n\n[下載]({_DOWNLOAD_URL})"

    assert delivered_http_links(hidden) == []
    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_deduplicate_repeated_markdown_destinations() -> None:
    url = "https://example.invalid/repeated"
    text = f"[下載]({url}) 再次 [開啟]({url})"

    assert delivered_http_links(text) == [url]


@pytest.mark.parametrize("spaced", [False, True])
def test_delivered_http_links_stop_before_fullwidth_opening_parenthesis(
    spaced: bool,
) -> None:
    separator = " " if spaced else ""
    text = f"{_DOWNLOAD_URL}{separator}（15 分鐘內有效）"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


@pytest.mark.parametrize("quote", ['"', "'"])
def test_delivered_http_links_keep_url_after_comment_marker_in_attribute(
    quote: str,
) -> None:
    text = f"<div title={quote}<!--{quote}>{_DOWNLOAD_URL}</div>"

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


_FIRST_MANIFEST = "report:" + "a" * 64 + ":manifest"
_SECOND_MANIFEST = "report:" + "b" * 64 + ":manifest"
_FIRST_HASH = "c" * 64
_SECOND_HASH = "d" * 64


def _manifest_page(
    artifact_id: str,
    registered: str,
    offset: int | None,
    next_offset: int | None,
    *,
    expected: str | None = None,
) -> ToolCall:
    arguments: dict[str, Any] = {
        "artifact_id": artifact_id,
        "include_content": True,
    }
    if offset is not None:
        arguments["offset"] = offset
    if expected is not None:
        arguments["expected_sha256"] = expected
    return ToolCall(
        "get_artifact",
        arguments,
        {
            "success": True,
            "content": "{",
            "content_page": {
                "content_sha256": registered,
                "next_offset": next_offset,
            },
            "artifact": {"sha256": registered},
        },
    )


def _comparison_turn(pages: list[ToolCall]) -> ModelTurn:
    calls = [ToolCall("list_artifacts", {}, {"success": True}), *pages]
    return ModelTurn(1, "找到兩份：一份包含總覽與設定，另一份只有設定。", calls)


def test_manifest_guard_accepts_complete_hash_verified_pages() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 1, None, expected=_FIRST_HASH),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, 0, None, expected=_SECOND_HASH
            ),
        ]
    )

    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=_FIRST_MANIFEST,
        second_manifest_id=_SECOND_MANIFEST,
        manifest_hashes={
            _FIRST_MANIFEST: _FIRST_HASH,
            _SECOND_MANIFEST: _SECOND_HASH,
        },
    )


def test_manifest_guard_rejects_a_missing_continuation_hash() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 1, None),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, 0, None, expected=_SECOND_HASH
            ),
        ]
    )

    with pytest.raises(AssertionError):
        _assert_two_versions_were_compared(
            turn,
            first_manifest_id=_FIRST_MANIFEST,
            second_manifest_id=_SECOND_MANIFEST,
            manifest_hashes={
                _FIRST_MANIFEST: _FIRST_HASH,
                _SECOND_MANIFEST: _SECOND_HASH,
            },
        )


def test_manifest_guard_rejects_an_explicitly_wrong_hash() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, None, expected=_FIRST_HASH),
            _manifest_page(_SECOND_MANIFEST, _SECOND_HASH, 0, None, expected="e" * 64),
        ]
    )

    with pytest.raises(AssertionError):
        _assert_two_versions_were_compared(
            turn,
            first_manifest_id=_FIRST_MANIFEST,
            second_manifest_id=_SECOND_MANIFEST,
            manifest_hashes={
                _FIRST_MANIFEST: _FIRST_HASH,
                _SECOND_MANIFEST: _SECOND_HASH,
            },
        )


def test_manifest_guard_accepts_default_offset_on_first_page() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, None, 1, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 1, None, expected=_FIRST_HASH),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, None, None, expected=_SECOND_HASH
            ),
        ]
    )

    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=_FIRST_MANIFEST,
        second_manifest_id=_SECOND_MANIFEST,
        manifest_hashes={
            _FIRST_MANIFEST: _FIRST_HASH,
            _SECOND_MANIFEST: _SECOND_HASH,
        },
    )


def test_manifest_guard_accepts_a_restart_after_an_incomplete_read() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 1, None, expected=_FIRST_HASH),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, 0, None, expected=_SECOND_HASH
            ),
        ]
    )

    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=_FIRST_MANIFEST,
        second_manifest_id=_SECOND_MANIFEST,
        manifest_hashes={
            _FIRST_MANIFEST: _FIRST_HASH,
            _SECOND_MANIFEST: _SECOND_HASH,
        },
    )


def test_manifest_guard_requires_terminal_page_after_a_restart() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 1, None, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, 0, None, expected=_SECOND_HASH
            ),
        ]
    )

    with pytest.raises(AssertionError):
        _assert_two_versions_were_compared(
            turn,
            first_manifest_id=_FIRST_MANIFEST,
            second_manifest_id=_SECOND_MANIFEST,
            manifest_hashes={
                _FIRST_MANIFEST: _FIRST_HASH,
                _SECOND_MANIFEST: _SECOND_HASH,
            },
        )


def test_manifest_guard_accepts_a_second_complete_verified_read() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, None, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 1, None, expected=_FIRST_HASH),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, 0, None, expected=_SECOND_HASH
            ),
        ]
    )

    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=_FIRST_MANIFEST,
        second_manifest_id=_SECOND_MANIFEST,
        manifest_hashes={
            _FIRST_MANIFEST: _FIRST_HASH,
            _SECOND_MANIFEST: _SECOND_HASH,
        },
    )


def test_manifest_guard_accepts_a_terminal_page_retry() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 1, None, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 1, None, expected=_FIRST_HASH),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, 0, None, expected=_SECOND_HASH
            ),
        ]
    )

    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=_FIRST_MANIFEST,
        second_manifest_id=_SECOND_MANIFEST,
        manifest_hashes={
            _FIRST_MANIFEST: _FIRST_HASH,
            _SECOND_MANIFEST: _SECOND_HASH,
        },
    )


def test_manifest_guard_accepts_a_repeated_page_while_pending() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 1, 2, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 1, 2, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 2, None, expected=_FIRST_HASH),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, 0, None, expected=_SECOND_HASH
            ),
        ]
    )

    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=_FIRST_MANIFEST,
        second_manifest_id=_SECOND_MANIFEST,
        manifest_hashes={
            _FIRST_MANIFEST: _FIRST_HASH,
            _SECOND_MANIFEST: _SECOND_HASH,
        },
    )


def test_manifest_guard_rejects_partial_second_read() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, None, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, 0, None, expected=_SECOND_HASH
            ),
        ]
    )

    with pytest.raises(AssertionError):
        _assert_two_versions_were_compared(
            turn,
            first_manifest_id=_FIRST_MANIFEST,
            second_manifest_id=_SECOND_MANIFEST,
            manifest_hashes={
                _FIRST_MANIFEST: _FIRST_HASH,
                _SECOND_MANIFEST: _SECOND_HASH,
            },
        )


def test_manifest_guard_accepts_default_offset_as_a_complete_restart() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(
                _FIRST_MANIFEST, _FIRST_HASH, None, None, expected=_FIRST_HASH
            ),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, 0, None, expected=_SECOND_HASH
            ),
        ]
    )

    _assert_two_versions_were_compared(
        turn,
        first_manifest_id=_FIRST_MANIFEST,
        second_manifest_id=_SECOND_MANIFEST,
        manifest_hashes={
            _FIRST_MANIFEST: _FIRST_HASH,
            _SECOND_MANIFEST: _SECOND_HASH,
        },
    )


def test_manifest_guard_rejects_a_noncontiguous_continuation_offset() -> None:
    turn = _comparison_turn(
        [
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 0, 1, expected=_FIRST_HASH),
            _manifest_page(_FIRST_MANIFEST, _FIRST_HASH, 2, None, expected=_FIRST_HASH),
            _manifest_page(
                _SECOND_MANIFEST, _SECOND_HASH, 0, None, expected=_SECOND_HASH
            ),
        ]
    )

    with pytest.raises(AssertionError):
        _assert_two_versions_were_compared(
            turn,
            first_manifest_id=_FIRST_MANIFEST,
            second_manifest_id=_SECOND_MANIFEST,
            manifest_hashes={
                _FIRST_MANIFEST: _FIRST_HASH,
                _SECOND_MANIFEST: _SECOND_HASH,
            },
        )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("下載：http://[::1]:8000/report", "http://[::1]:8000/report"),
        ("下載：http://[::1]:8000/report]", "http://[::1]:8000/report"),
    ],
)
def test_delivered_http_links_keep_a_bare_ipv6_host(text: str, expected: str) -> None:
    assert delivered_http_links(text) == [expected]


def test_delivered_http_links_keep_a_custom_property_that_looks_hidden() -> None:
    text = f'<a href="{_DOWNLOAD_URL}" style="--display:none">下載</a>'

    assert delivered_http_links(text) == [_DOWNLOAD_URL]


def test_delivered_http_links_ignore_empty_markdown_link_label() -> None:
    assert delivered_http_links(f"下載：[]({_DOWNLOAD_URL})") == []


@pytest.mark.parametrize(
    "text",
    [
        f'<a href="{_DOWNLOAD_URL}"></a>',
        f'<div><a href="{_DOWNLOAD_URL}"></a></div>',
    ],
)
def test_delivered_http_links_ignore_empty_html_anchor(text: str) -> None:
    assert delivered_http_links(text) == []


def test_delivered_http_links_keep_labelled_and_bare_forms() -> None:
    labeled = f'<a href="{_DOWNLOAD_URL}">開啟報告</a>'
    assert delivered_http_links(labeled) == [_DOWNLOAD_URL]
    assert delivered_http_links(_DOWNLOAD_URL) == [_DOWNLOAD_URL]


@pytest.mark.parametrize(
    "text",
    [
        '<a href="https://example.invalid/whitespace"> </a>',
        '<div><a href="https://example.invalid/whitespace"> </a></div>',
    ],
)
def test_delivered_http_links_ignore_whitespace_only_anchors(text: str) -> None:
    assert delivered_http_links(text) == []


def test_delivered_http_links_ignore_a_visible_anchor_without_an_http_href() -> None:
    assert delivered_http_links('<a href="/local/report">開啟報告</a>') == []
    assert delivered_http_links("<a>開啟報告</a>") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            '<a href="https://example.invalid/unclosed">開啟報告',
            "https://example.invalid/unclosed",
        ),
        (
            '<div><a href="https://example.invalid/unclosed-block">開啟報告</div>',
            "https://example.invalid/unclosed-block",
        ),
    ],
)
def test_delivered_http_links_keep_an_unclosed_labelled_anchor(
    text: str, expected: str
) -> None:
    assert delivered_http_links(text) == [expected]


def test_http_href_rejects_empty_and_malformed_destinations() -> None:
    assert _http_href(None) is None
    assert _http_href("http://[::1") is None
    assert _http_href("ftp://example.invalid/report") is None


def test_anchor_parser_counts_text_from_data_events() -> None:
    parser = _AnchorHrefs()
    parser.feed(f'<a href="{_DOWNLOAD_URL}">開啟報告</a>')
    parser.close()

    assert parser.hrefs == [_DOWNLOAD_URL]


def test_delivered_http_links_ignore_a_malformed_bare_destination() -> None:
    assert delivered_http_links("http://[::1") == []


def test_comparison_prose_skips_raw_html_and_empty_inline_blocks() -> None:
    text = "<span>忽略</span>\n\n一份包含總覽與設定，另一份只有設定。"

    assert comparison_prose(text) == "一份包含總覽與設定，另一份只有設定。"
    assert comparison_prose("") == ""


def test_comparison_prose_ignores_hidden_html_blocks_but_keeps_visible_pair() -> None:
    comparison = "一份包含總覽與設定，另一份只有設定。"
    hidden = f"<div hidden>\n\n{comparison}\n\n</div>"
    visible = f"<div>\n\n{comparison}\n\n</div>"

    assert comparison_prose(hidden) == ""
    assert comparison_prose(visible) == comparison


@pytest.mark.parametrize(
    ("style", "visible"),
    [
        ("display:none", False),
        ("display:none; display:block", True),
        ("display:none !important; display:block", False),
        ("display:none; display:block !important", True),
        ("visibility:hidden; visibility:visible", True),
        ("visibility:visible; visibility:hidden", False),
        ("display:none; invalid", False),
        ("display:none; display:bogus", False),
        ("display:bogus; display:block", True),
        ("visibility:hidden; visibility:bogus", False),
        ("display:none; display:none block", False),
        ("display:none; display:block block", False),
        ("display:none; display:block inline flow", False),
        ("display:none; display:block flow", True),
        ("display:none; display:flow-root inline", True),
        ("display:none; display:list-item block flow", True),
        ("display:none; display:list-item flex", False),
        ("visibility:hidden; visibility:visible hidden", False),
        ("display:none /* hidden */", False),
        ("display: /* hidden */ none", False),
        ("display:none; /* ; display:block */", False),
        ("display:none !/* comment */important", False),
        ("visibility: /* comment */ hidden", False),
        ("display:no/* comment */ne", True),
        ("content:'/*'; display:none", False),
        ("content:'a\\'b/*'; display:none", False),
        ("display:none; content:'\\", False),
    ],
)
def test_delivered_http_links_resolve_effective_inline_style(
    style: str, visible: bool
) -> None:
    text = f'<a href="{_DOWNLOAD_URL}" style="{style}">下載</a>'

    assert delivered_http_links(text) == ([_DOWNLOAD_URL] if visible else [])


@pytest.mark.parametrize(
    "text",
    [
        f"下載：[]({_DOWNLOAD_URL})",
        f"下載：[ ]({_DOWNLOAD_URL})",
        f"下載：[\t]({_DOWNLOAD_URL})",
    ],
)
def test_delivered_http_links_ignore_empty_or_whitespace_markdown_labels(
    text: str,
) -> None:
    assert delivered_http_links(text) == []


def test_visible_text_and_file_links_ignore_hidden_html_blocks(
    tmp_path: Path,
) -> None:
    target = tmp_path / "report.html"
    comparison = "一份包含總覽與設定，另一份只有設定。"
    hidden = f"<div hidden>\n\n{comparison}\n\n[報告]({target})\n\n</div>"
    visible = f"<div>\n\n{comparison}\n\n[報告]({target})\n\n</div>"

    assert visible_text(hidden) == ""
    assert not links_to_file(hidden, target)
    assert visible_text(visible) == f"{comparison} 報告"
    assert links_to_file(visible, target)
    inline_html = f"<span>前</span> [報告]({target})"
    assert not links_to_file(inline_html, target)
    hidden_code = f"<div hidden>\n\n```\n{comparison}\n```\n\n</div>"
    assert visible_text(hidden_code) == ""
