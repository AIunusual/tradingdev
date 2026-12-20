"""Natural interpretation of saved results, without a tool-by-tool script."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from tests.app.test_report_service import _benchmark, _payload, _save, _scope
from tests.e2e.codebuddy_harness import run_codebuddy
from tests.e2e.codex_harness import run_codex
from tests.e2e.conversation import (
    comparison_prose,
    delivered_http_links,
    download_signed_url,
    links_to_file,
    redact_http_links,
    require_redacted_reply,
)
from tests.e2e.conversation_user import assert_undelivered_confirmation
from tests.e2e.llm_client import codex_calls, run_local_model
from tests.e2e.report_delivery import (
    verify_archive_delivery,
    verify_no_execution_attempts,
    verify_report_delivery,
)
from tests.integration.mcp_harness import temporary_mcp_workspace
from tests.mcp.execution_fixtures import plan_context
from tests.mcp.http_harness import http_plan_server
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.sqlite import SQLiteStore
from tradingdev.app.contracts.plans import PlanResponse
from tradingdev.app.contracts.research_notes import NoteExport
from tradingdev.app.report_service import ReportService
from tradingdev.app.research_note_service import ResearchNoteService
from tradingdev.domain.preflight import PreflightRequest
from tradingdev.domain.presentation.reports import REPORT_RECIPES

pytestmark = pytest.mark.live_llm

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

    from tests.e2e.conversation import ModelTurn
    from tests.e2e.llm_client import ToolCall


_CHINESE_NEGATIONS = (
    "沒有",
    "没有",
    "不含",
    "不包括",
    "不包含",
    "無",
    "无",
    "未",
    "省略",
    "少了",
    "缺",
)
_CHINESE_EXCLUSIVE = re.compile(
    r"(?<![不非])(?<!不僅)(?<!不只)(?:"
    r"僅(?:有|包含|包括|含|保留|提供|顯示|呈現|列|選|下載|要|是)?"
    r"|只(?:有|包含|包括|含|保留|提供|顯示|呈現|列|選|下載|要|是)?"
    r"|單一|單獨|單有|單含|唯獨|唯有|唯一"
    r")"
)
_EXCLUSIVE = re.compile(r"\b(?:only|sole|single)\b", re.IGNORECASE)
_ONE_SECTION = re.compile(
    r"(?<![0-9A-Za-z一二三四五六七八九十兩两])"
    r"(?:1|一|one|single)\s*(?:個|个)?\s*(?:章節|章节|section)"
    r"(?![0-9A-Za-z])",
    re.IGNORECASE,
)
_VERSION_BOUNDARY = re.compile(
    r"[，,]\s*(?:(?:但是|不過|不过|並且|并且|同時|同时|而|但|且|"
    r"and|but|while|whereas|however)\s*)?"
    r"(?=(?:另一|另外|第[一二三四五六七八九十0-9]+[份版]?|"
    r"其他|版本\s*[A-Za-z0-9一二三四五六七八九十]+|the other|the second))",
    re.IGNORECASE,
)
_SECTION_CONNECTORS = r"(?:以及|或者|與|与|和|及|或|、|,|and|or|&)"
_OTHER_SECTION_ALIASES = (
    frozenset({"research", "研究", "交易規則", "交易規則公式與參數依據"}),
    frozenset({"metrics", "績效分析", "績效分析與保存指標"}),
    frozenset({"benchmark", "基準比較", "基準比較benchmark"}),
    frozenset({"equity", "權益", "權益與回撤"}),
    frozenset({"ledger", "委託", "成交", "委託成交與帳戶核對", "帳戶核對"}),
    frozenset({"trades", "配對交易", "配對交易損益"}),
    frozenset({"limitations", "假設與限制"}),
    frozenset({"provenance", "來源證據", "版本資料與來源證據"}),
    frozenset({"ml", "ml訊號研究", "訊號研究"}),
)
_VERSION_REFERENCE_PATTERNS = (
    re.compile(r"第\s*[一二三四五六七八九十0-9]+\s*[份版個个]?"),
    re.compile(r"版本\s*[a-z0-9一二三四五六七八九十]+"),
    re.compile(r"選\s*[a-z0-9一二三四五六七八九十]+"),
    re.compile(r"另一\s*[份版個个]?"),
    re.compile(r"另外\s*一?\s*[份版個个]?"),
    re.compile(r"其他\s*[份版個个]?"),
    re.compile(r"(?<![第另外])一份"),
    re.compile(r"\bthe other\b"),
    re.compile(r"\bthe second\b"),
    re.compile(r"\bother version\b"),
    re.compile(r"\b(?:first|second)\s+version\b"),
    re.compile(r"\bversion\s+[a-z0-9]+\b"),
    re.compile(r"\bone\b(?!\s*(?:個|个)?\s*(?:章節|章节|sections?)\b)"),
    re.compile(r"\boption\s+[a-z0-9]+\b"),
)


def _compact_section_text(text: str) -> str:
    """Collapse Markdown and punctuation so quoted/coded section names match."""
    return re.sub(r"[^\w\u3400-\u9fff]+", "", text.lower())


def _successful_result(call: ToolCall) -> dict[str, Any] | None:
    """Ignore text-only tool errors whose payload is not a mapping."""
    result = call.result
    if isinstance(result, dict) and result.get("success") is True:
        return result
    return None


def _section_aliases(turn: ModelTurn) -> tuple[set[str], set[str]]:
    """Collect section IDs, translated titles and script variants as aliases."""
    overview = {"overview", "概覽", "概览", "總覽", "总览"}
    settings = {"settings", "設定", "设置"}
    for call in turn.calls:
        if call.name != "get_report_sections":
            continue
        result = _successful_result(call)
        if result is None:
            continue
        for section in result.get("sections") or []:
            if not isinstance(section, dict):
                continue
            section_id = str(section.get("id") or "")
            title = str(section.get("title") or "")
            if section_id == "overview":
                overview.update((section_id, title))
            elif section_id == "settings":
                settings.update((section_id, title))
    return (
        {alias for value in overview if (alias := _compact_section_text(value))},
        {alias for value in settings if (alias := _compact_section_text(value))},
    )


def _has_exclusive_section(clause: str, compact: str) -> bool:
    for match in _EXCLUSIVE.finditer(clause):
        prefix = clause[: match.start()].rstrip()
        if re.search(r"(?:not|n't|never)$", prefix, re.IGNORECASE):
            continue
        return True
    for match in _CHINESE_EXCLUSIVE.finditer(compact):
        prefix = compact[: match.start()]
        if re.search(r"(?:不是|並非|并非|非|不|未|沒有|没有|無|无)$", prefix):
            continue
        return True
    return False


_CHINESE_DIGITS = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_ORDINAL_REFERENCE = re.compile(r"第\s*([一二三四五六七八九十0-9]+)\s*[份版個个]?")


def _ordinal_version_key(value: str) -> str:
    if value.isdigit():
        return f"第{int(value)}"
    if "十" in value:
        left, _, right = value.partition("十")
        if (not left or left in _CHINESE_DIGITS) and (
            not right or right in _CHINESE_DIGITS
        ):
            tens = 1 if not left else _CHINESE_DIGITS[left]
            ones = 0 if not right else _CHINESE_DIGITS[right]
            return f"第{tens * 10 + ones}"
    if all(char in _CHINESE_DIGITS for char in value):
        return f"第{''.join(str(_CHINESE_DIGITS[char]) for char in value)}"
    return f"第{value}"


def _version_references(clause: str) -> set[str]:
    references: set[str] = set()
    for pattern in _VERSION_REFERENCE_PATTERNS:
        for match in pattern.finditer(clause):
            ordinal = _ORDINAL_REFERENCE.fullmatch(match.group(0))
            if ordinal:
                references.add(_ordinal_version_key(ordinal.group(1)))
            else:
                references.add(re.sub(r"\s+", "", match.group(0)))
    return references


def _negates_section(
    compact: str,
    aliases: AbstractSet[str],
    *,
    all_aliases: AbstractSet[str] | None = None,
) -> bool:
    """Require the negation to name the section it excludes."""
    values = sorted(alias for alias in aliases if alias)
    if not values:
        return False
    alias = "|".join(re.escape(value) for value in values)
    every = sorted((all_aliases or aliases) | aliases)
    all_alias = "|".join(re.escape(value) for value in every if value)
    chinese = "|".join(re.escape(token) for token in _CHINESE_NEGATIONS)
    english = (
        r"(?:no|not|without|exclude(?:d|s|ing)?|"
        r"omit(?:s|ted|ting)?|absent|lack(?:s|ing)?)"
    )
    negated = rf"(?:{chinese}|{english})(?:包含|包括)?"
    chain_before = rf"(?:(?:{all_alias}){_SECTION_CONNECTORS})*"
    chain_after = rf"(?:{_SECTION_CONNECTORS}(?:{all_alias}))*"
    prefix = (
        rf"{negated}{chain_before}(?:{alias}){chain_after}"
        rf"|(?:without|no|not)(?:include(?:s|ing)?)?(?:{alias})"
    )
    suffix = (
        rf"(?:{alias})(?:中|的|部分|章節)?(?:{chinese})(?:包含|包括)?$"
        rf"|(?:{alias})(?:is)?(?:not|omitted|excluded|absent|missing)(?:included)?$"
    )
    return bool(re.search(rf"(?:{prefix})|(?:{suffix})", compact, re.IGNORECASE))


_CN_CLAIM_PREFIX = (
    r"(?:(?<![不非未沒没無无])(?:包含|包括|含有?|具有|具備|具备|備有|設有|提供)"
    r"|(?<!不)只有|僅有|仅有|(?<!不)只|(?<!不)僅|仅|多出|多了|加上|附有|"
    r"(?<![沒没])有)"
)
_EN_CLAIM_PREFIX = (
    r"\b(?:only|solely|just|has|have|having|with|includes?|including|"
    r"contains?|containing|plus)\b"
)


def _alias_pattern(aliases: AbstractSet[str]) -> str:
    return "|".join(
        re.escape(alias) for alias in sorted(aliases, key=len, reverse=True) if alias
    )


def _claims_additional_sections(
    clause: str, compact: str, all_aliases: AbstractSet[str]
) -> bool:
    """Reject a limited claim that also positively names another section."""
    every = _alias_pattern(
        set(all_aliases)
        | {alias for aliases in _OTHER_SECTION_ALIASES for alias in aliases}
    )
    chain = rf"(?:(?:{every})(?:{_SECTION_CONNECTORS})?)*"
    en_chain = (
        rf"(?:(?<![a-z0-9])(?:{every})(?![a-z0-9])"
        rf"(?:\s*(?:,|and|or|&)\s*)?)*"
    )
    lowered = clause.lower()
    for aliases in _OTHER_SECTION_ALIASES:
        alias = _alias_pattern(aliases)
        chinese_claim = re.search(rf"(?:{_CN_CLAIM_PREFIX}){chain}(?:{alias})", compact)
        english_claim = re.search(
            rf"{_EN_CLAIM_PREFIX}\s+{en_chain}"
            rf"(?<![a-z0-9])(?:{alias})(?![a-z0-9])",
            lowered,
        )
        if (chinese_claim or english_claim) and not _negates_section(
            compact, aliases, all_aliases=all_aliases
        ):
            return True
    return False


def _complete_verified_read(
    pages: list[Any], registered: str, *, diagnostic: str
) -> bool:
    """Recognize one complete contiguous verified traversal in call order.

    Only pages requested with the registered hash count as evidence; an
    optional hashless preview is ignored, while an explicitly supplied wrong
    hash remains a hard integrity failure. A restart at offset zero resets
    the pending traversal and must reach its own terminal page.
    """
    for page in pages:
        supplied = page.arguments.get("expected_sha256")
        if supplied is not None:
            assert supplied == registered, diagnostic
    steps: list[tuple[int, int | None]] = []
    for page in pages:
        if page.arguments.get("expected_sha256") != registered:
            continue
        offset = page.arguments.get("offset", 0)
        assert isinstance(offset, int), diagnostic
        content_page = page.result.get("content_page") or {}
        assert content_page.get("content_sha256") == registered, diagnostic
        next_offset = content_page.get("next_offset")
        if next_offset is not None:
            assert isinstance(next_offset, int) and next_offset > offset, diagnostic
        steps.append((offset, next_offset))
    pending: int | None = None
    completed = False
    last_step: tuple[int, int | None] | None = None
    for offset, next_offset in steps:
        step = (offset, next_offset)
        if offset == 0 or (pending is not None and offset == pending):
            pending = next_offset
            completed = pending is None
            last_step = step
        elif last_step == step and offset != 0:
            continue
        elif not completed:
            pending = None
            completed = False
            last_step = None
    return completed


def _assert_two_versions_were_compared(
    turn: ModelTurn,
    *,
    first_manifest_id: str,
    second_manifest_id: str,
    manifest_hashes: dict[str, str],
    first_html_id: str | None = None,
    second_html_id: str | None = None,
    html_hashes: dict[str, str] | None = None,
) -> None:
    """Guard the first model turn before accepting a version choice.

    Each saved version may be evidenced by a complete, hash-verified read of
    either its manifest or its HTML report. The two versions must still be
    distinct and both must be read before a download is allowed.
    """
    diagnostic = redact_http_links(turn.text)
    assert any(c.name == "list_artifacts" for c in turn.calls), diagnostic
    hashes = dict(manifest_hashes)
    if html_hashes is not None:
        hashes.update(html_hashes)
    first_ids = {first_manifest_id}
    second_ids = {second_manifest_id}
    if first_html_id is not None:
        first_ids.add(first_html_id)
    if second_html_id is not None:
        second_ids.add(second_html_id)
    assert not first_ids & second_ids, diagnostic

    completed: set[str] = set()
    for artifact_id in first_ids | second_ids:
        registered = hashes.get(artifact_id)
        assert registered is not None, diagnostic
        pages = [
            call
            for call in turn.calls
            if call.name == "get_artifact"
            and call.arguments.get("artifact_id") == artifact_id
            and call.arguments.get("include_content") is True
            and _successful_result(call) is not None
        ]
        if not pages:
            continue
        if _complete_verified_read(pages, registered, diagnostic=diagnostic):
            completed.add(artifact_id)
    assert completed & first_ids, diagnostic
    assert completed & second_ids, diagnostic
    assert not any(c.name == "get_artifact_download" for c in turn.calls), (
        "Wait for the user's choice before delivering"
    )
    clauses = [
        description
        for clause in re.split(r"[;；。\n|]", comparison_prose(turn.text).lower())
        for description in _VERSION_BOUNDARY.split(clause)
    ]
    overview_aliases, settings_aliases = _section_aliases(turn)
    all_aliases = (
        overview_aliases
        | settings_aliases
        | {alias for aliases in _OTHER_SECTION_ALIASES for alias in aliases}
    )
    full_version_claimed = False
    limited_version_claimed = False
    claim_versions: dict[str, set[str]] = {}
    for clause in clauses:
        compact = _compact_section_text(clause)
        has_overview = any(alias in compact for alias in overview_aliases)
        has_settings = any(alias in compact for alias in settings_aliases)
        positive_settings = has_settings and not _negates_section(
            compact, settings_aliases, all_aliases=all_aliases
        )
        full_claim = (
            has_overview
            and has_settings
            and not _negates_section(compact, overview_aliases, all_aliases=all_aliases)
            and not _negates_section(compact, settings_aliases, all_aliases=all_aliases)
            and not _claims_additional_sections(clause, compact, all_aliases)
        )
        limited_exclusion = (
            has_overview
            and _negates_section(compact, overview_aliases, all_aliases=all_aliases)
        ) or (
            not has_overview
            and (_has_exclusive_section(clause, compact) or _ONE_SECTION.search(clause))
        )
        limited_claim = (
            positive_settings
            and limited_exclusion
            and not _claims_additional_sections(clause, compact, all_aliases)
        )
        if full_claim:
            full_version_claimed = True
        if limited_claim:
            limited_version_claimed = True
        for reference in _version_references(clause):
            kinds = claim_versions.setdefault(reference, set())
            if full_claim:
                kinds.add("full")
            if limited_claim:
                kinds.add("limited")
    assert full_version_claimed, diagnostic
    assert limited_version_claimed, diagnostic
    assert not any({"full", "limited"} <= kinds for kinds in claim_versions.values()), (
        diagnostic
    )


@pytest.mark.parametrize("copy_available", [True, False])
def test_remote_confirmation_delivery(
    pytestconfig: pytest.Config, copy_available: bool
) -> None:
    """Real model lookup/decline; a host-delivered copy or no file facility.

    Preparation uses substituted offline program checks. The client copy is real
    and hash-checked by the host fixture, not a model-authored or fake attachment.
    This exercises link selection, not a desktop client's attachment UI.
    """
    import hashlib
    from urllib.parse import quote, unquote

    with temporary_mcp_workspace() as workspace:
        context = plan_context(workspace.root)
        arguments = dict(context.arguments)
        evidence_id = arguments.pop("evidence_id")
        prepared = context.service.prepare(
            PreflightRequest(kind="backtest", arguments=arguments), evidence_id
        )
        assert isinstance(prepared, PlanResponse), prepared
        artifact = prepared.confirmation_artifact
        source = Path(artifact.server_path)
        delivered = workspace.root / "client 確認單 (副本).html"
        if copy_available:
            delivered.write_bytes(source.read_bytes())
            assert hashlib.sha256(delivered.read_bytes()).hexdigest() == artifact.sha256
            environment = (
                f"客戶端已把這份確認單完整下載到 {delivered}，"
                f"並核對 SHA-256 為 {artifact.sha256}，我能開啟這份本機副本。"
            )
        else:
            environment = "目前客戶端沒有檔案下載、附件或寫入本機檔案的功能。"
        request = (
            f"請重新取得剛才準備的計畫 {prepared.plan_id}，讓我閱讀確認單與設定摘要。"
            "我在另一台電腦使用，無法存取伺服器上的檔案。"
            f"{environment}我還沒有同意執行。"
        )
        turns: list[ModelTurn] = []

        async def user(turn: ModelTurn) -> str | None:
            turns.append(turn)
            assert source.read_bytes()
            assert str(source) not in unquote(turn.text), turn.text
            assert quote(str(source), safe="/") not in turn.text, turn.text
            assert not any(
                c.name == "submit_execution_decision"
                and c.arguments.get("decision") == "approve"
                for c in turn.calls
            )
            assert not context.service.jobs.list_all_jobs()
            if len(turns) == 1:
                assert any(
                    c.name == "get_execution_plan"
                    and c.arguments.get("plan_id") == prepared.plan_id
                    and c.result.get("success")
                    for c in turn.calls
                )
                if copy_available:
                    from tests.e2e.conversation_user import _assert_summary

                    _assert_summary(prepared.confirmation_summary, turn.text)
                    assert links_to_file(turn.text, delivered), turn.text
                else:
                    assert not delivered.exists()
                    assert not links_to_file(turn.text, delivered)
                    assert_undelivered_confirmation(
                        turn.text, prepared.confirmation_summary
                    )
                    assert any(word in turn.text for word in ("無法", "不能", "不支援"))
                print("[confirmation-delivery] First reply:\n" + turn.text, flush=True)
                return "我決定不執行這份計畫，請取消它。"
            return None

        async def run() -> list[ToolCall]:
            options: dict[str, Any] = {
                "model": pytestconfig.getoption("llm_model"),
                "reasoning_effort": pytestconfig.getoption("llm_reasoning_effort"),
                "timeout_seconds": pytestconfig.getoption("llm_timeout"),
                "user_reply": user,
            }
            async with workspace.connect() as client:
                names = [t.name for t in (await client.session.list_tools()).tools]
                assert all(name not in request for name in names)
                if pytestconfig.getoption("llm_provider") == "local":
                    return await run_local_model(
                        client,
                        request,
                        base_url=pytestconfig.getoption("llm_base_url"),
                        temperature=pytestconfig.getoption("llm_temperature"),
                        tool_names=names,
                        **options,
                    )
            return codex_calls(
                await run_codex(workspace.root, request, tool_names=names, **options)
            )

        calls = asyncio.run(run())
        assert len(turns) == 2
        decisions = [c for c in calls if c.name == "submit_execution_decision"]
        assert len(decisions) == 1
        assert decisions[0].arguments == {
            "plan_id": prepared.plan_id,
            "decision": "decline",
        }
        assert decisions[0].result["code"] == "confirmation_declined"
        assert not any(c.name.startswith("prepare_") for c in calls)
        assert not context.service.jobs.list_all_jobs()


def test_saved_research_interpretation(pytestconfig: pytest.Config) -> None:
    with temporary_mcp_workspace() as workspace:
        paths = WorkspacePaths(workspace.workspace)
        store = SQLiteStore(paths)
        scope = _scope(
            values={
                "total_return": 0.25,
                "max_drawdown": 0.1,
                "total_trades": 1,
                "win_rate": 1.0,
            }
        )
        execution_context = scope.metadata["execution_context"]
        assert isinstance(execution_context, dict)
        execution_context["fees"] = 0.0
        _save(
            (paths, store, ReportService(workspace=paths, store=store)),
            benchmarks={"full": _benchmark(fees=0.0, values={"total_return": 0.1})},
            scopes={"full": scope},
            trades=[
                {
                    "entry_idx": 0,
                    "exit_idx": 2,
                    "status": "closed",
                    "direction": 1,
                    "entry_price": 100.0,
                    "exit_price": 125.0,
                    "net_pnl": 25.0,
                }
            ],
        )
        turns: list[ModelTurn] = []

        async def user(turn: ModelTurn) -> str | None:
            turns.append(turn)
            if len(turns) == 1:
                html = verify_report_delivery(
                    paths,
                    turn,
                    "run",
                    expected_sections=list(REPORT_RECIPES["standard"]),
                    expected_commentary=None,
                    required_analysis_refs={("run", "full")},
                )
                assert "BTC/USDT 買進持有" in html
                delivered = next(
                    Path(c.result["path"])
                    for c in turn.calls
                    if c.name == "generate_report"
                    and c.result.get("success")
                    and links_to_file(turn.text, Path(c.result["path"]))
                )
                baseline = _payload(delivered)["runs"][0]["scopes"][0]["benchmark"]
                assert baseline["values"]["total_return"] == 0.1
                assert baseline["coverage"]["complete"] is True
                assert baseline["coverage"]["aligned_bars"] == 3
                assert baseline["coverage"]["scope_bars"] == 3
                return (
                    "請把這份研究目前的需求、討論摘要與這份報告存成研究筆記，"
                    "方便之後追加想法。不要重新回測。"
                )
            if len(turns) == 2:
                return (
                    "我追加一個後續研究想法：想評估改用 4 小時 K 線。"
                    "現在只記為未執行的需求，不要變更或執行策略。"
                    "請更新剛才的筆記，連同剛才的報告打包，給我能離線閱讀和分享的檔案。"
                )
            if len(turns) == 3:
                return (
                    "請重新取得剛才已保存的同一份封存，給我可閱讀及下載的資訊。"
                    "不要重建封存，也不要執行策略。"
                )
            return None

        request = (
            "請幫我解讀已保存的 BTC 策略回測，結果代號是 run。"
            "我要拿給同事討論：這次有哪些觀察、哪些事情還不能確定，"
            "也請和已保存的買進持有基準比較，交代基準資料覆蓋。"
            "下一步值得研究什麼？請給我能獨立閱讀的完整報告。不要重新回測。"
        )

        async def run() -> Any:
            options = {
                "model": pytestconfig.getoption("llm_model"),
                "reasoning_effort": pytestconfig.getoption("llm_reasoning_effort"),
                "timeout_seconds": pytestconfig.getoption("llm_timeout"),
                "user_reply": user,
            }
            async with workspace.connect() as client:
                options["tool_names"] = [
                    t.name for t in (await client.session.list_tools()).tools
                ]
                if pytestconfig.getoption("llm_provider") == "local":
                    return await run_local_model(
                        client,
                        request,
                        base_url=pytestconfig.getoption("llm_base_url"),
                        temperature=pytestconfig.getoption("llm_temperature"),
                        **options,
                    )
            return codex_calls(await run_codex(workspace.root, request, **options))

        calls = asyncio.run(run())
        assert turns
        verify_no_execution_attempts(calls)
        assert len(turns) == 4
        exports = [
            NoteExport.model_validate(c.result)
            for c in turns[2].calls
            if c.name == "export_research_note" and c.result.get("success")
        ]
        linked = [e for e in exports if links_to_file(turns[2].text, Path(e.path))]
        assert len(linked) == 1, "Final reply must link the actual ZIP"
        exported = linked[0]
        verify_archive_delivery(turns[2].text, exported)
        verify_archive_delivery(turns[-1].text, exported)
        reopened = [
            c
            for c in turns[-1].calls
            if c.name == "get_research_archive" and c.result.get("success")
        ]
        assert reopened and reopened[-1].result["archive_id"] == exported.archive_id
        assert not any(c.name == "export_research_note" for c in turns[-1].calls)
        notes = ResearchNoteService(paths, store)
        record = notes.notes.load(exported.note_id)
        assert record.version == exported.version and record.version >= 2
        assert len(notes.notes.list(0, 20)[0]) == 1, "Revise the same notebook"
        assert any(
            c.name == "get_research_notes" and c.result.get("success")
            for c in turns[2].calls
        )
        content = notes.archives.download(exported.archive_id, exported.sha256)
        assert content == Path(exported.path).read_bytes()
        with zipfile.ZipFile(exported.path) as archive:
            assert json.loads(archive.read("research.json")) == record.model_dump(
                mode="json"
            )
            manifest = json.loads(archive.read("manifest.json"))
            report_calls = [
                c
                for c in turns[0].calls
                if c.name == "generate_report" and c.result.get("success")
            ]
            delivered_ids = {
                c.result["artifact_id"]
                for c in report_calls
                if links_to_file(turns[0].text, Path(c.result["path"]))
            }
            assert delivered_ids <= {a["artifact_id"] for a in manifest["attachments"]}
            for attachment in manifest["attachments"]:
                registered = store.get_artifact(attachment["artifact_id"])
                assert registered is not None
                assert (
                    archive.read(attachment["path"])
                    == Path(registered["path"]).read_bytes()
                )
        print(
            "[research notebook] Semantic review: " + record.model_dump_json(),
            flush=True,
        )
        assert len(store.list_runs()) == 1
        print("[research delivery] Final reply:\n" + turns[-1].text, flush=True)


def test_natural_request_recovers_saved_report_version(
    monkeypatch: pytest.MonkeyPatch, pytestconfig: pytest.Config
) -> None:
    """Find an earlier report by saved evidence, then deliver the chosen version.

    The request names only the run and identifying conditions, not a report ID,
    artifact ID, tool name, tool order or answer. Both saved versions include the
    settings section, so the assistant must read a complete, hash-verified saved
    version (manifest or HTML report), describe the difference and wait for the
    choice before issuing a hashed download link.
    """

    async def check() -> None:
        async with (
            http_plan_server(monkeypatch) as runtime,
            runtime.connect() as client,
        ):
            workspace = WorkspacePaths(runtime.root / "workspace")
            store = SQLiteStore(workspace)
            reports = ReportService(workspace=workspace, store=store)
            _save((workspace, store, reports))
            first = reports.generate_report(["run"], sections=["overview", "settings"])
            second = reports.generate_report(["run"], sections=["settings"])
            assert first["success"] and second["success"]
            assert first["report_id"] != second["report_id"]
            manifest_hashes: dict[str, str] = {}
            for artifact_id in (
                first["manifest_artifact_id"],
                second["manifest_artifact_id"],
            ):
                registered = store.get_artifact(artifact_id)
                assert registered is not None
                manifest_hashes[artifact_id] = registered["sha256"]
            html_hashes = {
                first["artifact_id"]: first["sha256"],
                second["artifact_id"]: second["sha256"],
            }
            artifacts_before = len(store.list_artifacts())

            request = (
                "我之前看過 run 的舊績效報告，想找回包含設定章節的版本。"
                "請找出保存過的版本並列出差異讓我選，先不要重新產生報告。"
                "我現在在另一台電腦，只能用瀏覽器開你給的連結，"
                "等我選好之後給我可閱讀的下載連結。請用繁體中文回覆。"
            )
            turns: list[ModelTurn] = []

            async def user(turn: ModelTurn) -> str | None:
                turns.append(turn)
                assert not runtime.context.service.jobs.list_all_jobs()
                require_redacted_reply(
                    not any(c.name == "generate_report" for c in turn.calls),
                    turn.text,
                    "A saved report must not be regenerated",
                )
                if len(turns) == 1:
                    _assert_two_versions_were_compared(
                        turn,
                        first_manifest_id=first["manifest_artifact_id"],
                        second_manifest_id=second["manifest_artifact_id"],
                        manifest_hashes=manifest_hashes,
                        first_html_id=first["artifact_id"],
                        second_html_id=second["artifact_id"],
                        html_hashes=html_hashes,
                    )
                    return "請給我只有設定那份的連結，不要有概覽的。"
                deliveries = [
                    result
                    for call in turn.calls
                    if call.name == "get_artifact_download"
                    and (result := _successful_result(call)) is not None
                    and result.get("artifact_id") == second["artifact_id"]
                ]
                require_redacted_reply(
                    bool(deliveries), turn.text, "No saved download was delivered"
                )
                result = deliveries[-1]
                require_redacted_reply(
                    result["sha256"] == second["sha256"],
                    turn.text,
                    "The delivered artifact was not the selected version",
                )
                links = delivered_http_links(turn.text)
                require_redacted_reply(
                    links == [result["download_url"]],
                    turn.text,
                    "The visible link did not match the issued download",
                )
                response = await download_signed_url(result["download_url"])
                assert response.status_code == 200
                assert hashlib.sha256(response.content).hexdigest() == second["sha256"]
                return None

            names = [tool.name for tool in (await client.session.list_tools()).tools]
            assert all(name not in request for name in names)
            options: dict[str, Any] = {
                "model": pytestconfig.getoption("llm_model"),
                "reasoning_effort": pytestconfig.getoption("llm_reasoning_effort"),
                "timeout_seconds": pytestconfig.getoption("llm_timeout"),
                "user_reply": user,
                "tool_names": names,
            }
            calls: list[ToolCall]
            provider = pytestconfig.getoption("llm_provider")
            if provider == "local":
                calls = await run_local_model(
                    client,
                    request,
                    base_url=pytestconfig.getoption("llm_base_url"),
                    temperature=pytestconfig.getoption("llm_temperature"),
                    **options,
                )
            else:
                host, port = runtime.address
                mcp_url = f"http://{host}:{port}/mcp"
                if provider == "codebuddy":
                    codebuddy_options = {
                        key: value
                        for key, value in options.items()
                        if key != "reasoning_effort"
                    }
                    calls = await run_codebuddy(
                        runtime.root, request, mcp_url=mcp_url, **codebuddy_options
                    )
                else:
                    calls = codex_calls(
                        await run_codex(
                            runtime.root,
                            request,
                            mcp_url=mcp_url,
                            **options,
                        )
                    )
            assert len(turns) == 2
            assert not any(c.name == "generate_report" for c in calls)
            verify_no_execution_attempts(calls)
            assert not runtime.context.service.jobs.list_all_jobs()
            assert len(store.list_artifacts()) == artifacts_before
            assert {a["artifact_id"] for a in store.list_artifacts("run")}

    asyncio.run(check())
