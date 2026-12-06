"""Offline HTML and text views of bounded synthetic confirmation cases."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from tradingdev.adapters.presentation.html import escape, render_html_document
from tradingdev.domain.confirmation_cases import (
    CASE_BEHAVIOR_LABELS,
    CASE_DISCLAIMER,
    CASE_KNOWN_RULES,
    CaseBar,
    CaseEvidence,
    CaseFill,
    SyntheticCase,
)

MAX_CASE_HTML_BYTES = 256 * 1024
MAX_CASE_TEXT_BYTES = 64 * 1024
MAX_CASE_JSON_BYTES = 256 * 1024

_DIRECTION_TEXT = {1: "多", -1: "空", 0: "空手"}
_FILL_REASON_TEXT = {
    "signal": "依訊號成交",
    "terminal_liquidation": "期末平倉",
    "engine": "依引擎規則成交",
}


@dataclass(frozen=True)
class CaseDocuments:
    """One evidence object rendered into every deliverable format."""

    json_text: str
    html: str
    text: str


def render_case_documents(evidence: CaseEvidence) -> CaseDocuments:
    """Render the same bounded evidence; reject output beyond its capacity."""
    documents = CaseDocuments(
        json_text=evidence.model_dump_json(),
        html=render_case_html(evidence),
        text=render_case_text(evidence),
    )
    for name, payload, limit in (
        ("json", documents.json_text, MAX_CASE_JSON_BYTES),
        ("html", documents.html, MAX_CASE_HTML_BYTES),
        ("text", documents.text, MAX_CASE_TEXT_BYTES),
    ):
        if len(payload.encode("utf-8")) > limit:
            raise ValueError(f"Synthetic case {name} exceeds its size limit")
    return documents


def _percentage(value: float) -> str:
    number = format(Decimal(str(value)) * 100, "f")
    return (number.rstrip("0").rstrip(".") if "." in number else number) + "%"


def _price(value: float) -> str:
    return format(Decimal(str(value)), "f")


def _fill_text(fill: CaseFill) -> str:
    side = "買入" if fill.side == "buy" else "賣出"
    return (
        f"{side} {_price(fill.price)}（{_FILL_REASON_TEXT[fill.reason]}；"
        f"手續費 {_price(fill.fees)}；滑價成本 {_price(fill.slippage_cost)}）"
    )


def _outcome_text(bar: CaseBar) -> str:
    if bar.rejection is not None:
        return f"拒絕（{bar.rejection.reason}）；未成交，不是買入或賣出"
    if bar.fills:
        return " ／ ".join(_fill_text(fill) for fill in bar.fills)
    return "—"


def _indicator_text(bar: CaseBar) -> str:
    if not bar.indicators:
        return "—"
    return " ".join(
        f"{name}={'—' if value is None else _price(value)}"
        for name, value in bar.indicators.items()
    )


def _header(evidence: CaseEvidence) -> list[str]:
    binding = evidence.binding
    fixture = binding.fixture
    execution = binding.execution
    lines = [
        CASE_DISCLAIMER,
        "",
        f"策略：{binding.strategy_id}"
        + (f"（修訂版本 {binding.revision_id}）" if binding.revision_id else ""),
    ]
    if fixture is not None:
        lines.append(
            f"測資：{fixture.fixture_id}，{fixture.rows} 根 {fixture.timeframe} K 棒，"
            f"起 {fixture.start}（UTC）"
        )
    lines.append(
        "設定："
        + (
            "訊號模式（訊號代表目標持倉）"
            if execution.mode == "signal"
            else "固定金額模式"
        )
        + f"，手續費 {_percentage(execution.fees)}"
        + f"，滑價 {_percentage(execution.slippage)}"
        + (
            f"，初始資金 {_price(execution.init_cash)}"
            if execution.init_cash is not None
            else ""
        )
        + (
            f"，單次投入金額 {_price(execution.position_size)}"
            if execution.position_size is not None
            else ""
        )
        + (
            f"，停損 {_percentage(execution.stop_loss)}"
            if execution.stop_loss is not None
            else ""
        )
        + (
            f"，停利 {_percentage(execution.take_profit)}"
            if execution.take_profit is not None
            else ""
        )
    )
    lines.append(f"案例算法版本：{evidence.binding.algorithm_version}")
    if evidence.stale:
        lines.append(
            "此案例由較舊的案例算法產生，只能作為歷史示意閱讀，"
            "不代表目前版本的成交規則。"
        )
    return lines


def _case_text(case: SyntheticCase) -> list[str]:
    lines = [
        "",
        f"{case.case_id}：{case.label}",
        "編號 | 時間 (UTC) | 開 | 高 | 低 | 收 | 指標 | 訊號 | 目標持倉 "
        "| 收盤後持倉 | 成交或拒絕",
    ]
    for offset, bar in enumerate(case.bars):
        lines.append(
            " | ".join(
                (
                    str(case.window_start_index + offset + 1),
                    bar.timestamp,
                    _price(bar.open),
                    _price(bar.high),
                    _price(bar.low),
                    _price(bar.close),
                    _indicator_text(bar),
                    _DIRECTION_TEXT[bar.signal],
                    _DIRECTION_TEXT[bar.target_position],
                    _DIRECTION_TEXT[bar.position_after],
                    _outcome_text(bar),
                )
            )
        )
    lines.append(
        "已顯示：" + "、".join(CASE_BEHAVIOR_LABELS[item] for item in case.behaviors)
    )
    lines.append(
        "未觸發："
        + ("、".join(CASE_BEHAVIOR_LABELS[item] for item in case.untriggered) or "無")
    )
    return lines


def render_case_text(evidence: CaseEvidence) -> str:
    """Keep every bounded row readable without HTML or a network connection."""
    lines = _header(evidence)
    if evidence.unavailable is not None:
        lines.extend(
            [
                "",
                f"目前不提供案例：{evidence.unavailable.message}",
                "",
                "已知執行規則（文字說明，不是此策略的成交證據）：",
                *(f"- {rule}" for rule in evidence.unavailable.known_rules),
            ]
        )
        return "\n".join(lines) + "\n"
    for case in evidence.cases:
        lines.extend(_case_text(case))
    lines.extend(
        [
            "",
            "閱讀限制：案例使用固定合成測資與同一套執行規則，只說明訊號、目標持倉與成交時機；"
            "不是歷史回測，也不是績效證據。未觀看案例不影響確認。",
        ]
    )
    return "\n".join(lines) + "\n"


def _bar_row(offset: int, bar: CaseBar) -> str:
    signal = _DIRECTION_TEXT[bar.signal]
    target = _DIRECTION_TEXT[bar.target_position]
    position = _DIRECTION_TEXT[bar.position_after]
    if bar.rejection is not None:
        outcome = (
            f"<span class='reject'>拒絕（{escape(bar.rejection.reason)}）</span>"
            "<br><small>未成交，不是買入或賣出</small>"
        )
    elif bar.fills:
        parts = []
        for fill in bar.fills:
            side = "買入" if fill.side == "buy" else "賣出"
            parts.append(
                f"<strong>{side} {_price(fill.price)}</strong>"
                f"<br><small>{escape(_FILL_REASON_TEXT[fill.reason])}；"
                f"手續費 {_price(fill.fees)}；"
                f"滑價成本 {_price(fill.slippage_cost)}</small>"
            )
        outcome = "<br>".join(parts)
    else:
        outcome = "—"
    return (
        "<tr>"
        f"<td>{offset}</td><td>{escape(bar.timestamp)}</td>"
        f"<td>{_price(bar.open)}</td><td>{_price(bar.high)}</td>"
        f"<td>{_price(bar.low)}</td><td>{_price(bar.close)}</td>"
        f"<td>{escape(_indicator_text(bar))}</td>"
        f"<td>{signal}</td><td>{target}</td><td>{position}</td>"
        f"<td>{outcome}</td></tr>"
    )


def _case_chart(case: SyntheticCase) -> str:
    """Draw the saved OHLC and execution markers as one inline offline SVG."""
    bars = case.bars
    if not bars:
        return ""
    width, height = 640, 220
    left, right, top, bottom = 8, 8, 28, 36
    plot_height = height - top - bottom
    values = [float(bar.high) for bar in bars] + [float(bar.low) for bar in bars]
    values += [
        float(fill.price) for bar in bars for fill in bar.fills if fill.price > 0
    ]
    low, high = min(values), max(values)
    span = high - low or 1.0
    step = (width - left - right) / len(bars)
    body_width = max(2.0, min(8.0, step * 0.5))

    def y(value: float) -> float:
        return top + (high - value) / span * plot_height

    parts = [
        f"<svg viewBox='0 0 {width} {height}' class='case-chart' "
        f"role='img' aria-label='{escape(case.case_id)} K 棒示意圖'>",
        f"<line x1='{left}' y1='{top:.1f}' x2='{width - right}' "
        f"y2='{top:.1f}' stroke='#888' stroke-width='0.5'/>",
        f"<line x1='{left}' y1='{top + plot_height / 2:.1f}' "
        f"x2='{width - right}' y2='{top + plot_height / 2:.1f}' "
        "stroke='#888' stroke-width='0.5'/>",
        f"<line x1='{left}' y1='{top + plot_height:.1f}' "
        f"x2='{width - right}' y2='{top + plot_height:.1f}' "
        "stroke='#888' stroke-width='0.5'/>",
    ]
    for index, bar in enumerate(bars):
        x = left + index * step + step / 2
        color = "#c0392b" if bar.close >= bar.open else "#1e8449"
        bar_number = case.window_start_index + index + 1
        parts.append(
            f"<line x1='{x:.1f}' y1='{y(bar.high):.1f}' "
            f"x2='{x:.1f}' y2='{y(bar.low):.1f}' "
            f"stroke='{color}' stroke-width='1'/>"
        )
        candle_top = y(max(bar.open, bar.close))
        candle_height = max(1.0, abs(y(bar.open) - y(bar.close)))
        parts.append(
            f"<rect x='{x - body_width / 2:.1f}' y='{candle_top:.1f}' "
            f"width='{body_width:.1f}' height='{candle_height:.1f}' "
            f"fill='{color}' stroke='{color}' stroke-width='0.5'/>"
        )
        if bar.signal != 0:
            parts.append(
                f"<g data-kind='signal' data-bar='{bar_number}'>"
                f"<text x='{x:.1f}' y='{top - 6}' fill='#2c3e50' "
                f"font-size='10' text-anchor='middle'>訊號</text></g>"
            )
        if bar.fills or bar.rejection is not None:
            marker = "拒絕" if bar.rejection is not None else "成交"
            fill_color = "#6c3483" if bar.rejection is not None else "#1a5276"
            parts.append(
                f"<g data-kind='fill' data-bar='{bar_number}'>"
                f"<text x='{x:.1f}' y='{height - bottom + 16}' "
                f"fill='{fill_color}' font-size='10' "
                f"text-anchor='middle'>{marker}</text></g>"
            )
    parts.append(
        f"<text x='{left}' y='{height - 4}' fill='#444' font-size='10'>"
        f"第 {case.window_start_index + 1}–"
        f"{case.window_start_index + len(bars)} 根；紅漲綠跌；"
        "訊號在該根收盤判定，成交在同一套引擎的實際價格與時機。</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def _case_section(case: SyntheticCase) -> str:
    rows = "".join(
        _bar_row(case.window_start_index + offset + 1, bar)
        for offset, bar in enumerate(case.bars)
    )
    behaviors = "、".join(CASE_BEHAVIOR_LABELS[item] for item in case.behaviors)
    untriggered = (
        "、".join(CASE_BEHAVIOR_LABELS[item] for item in case.untriggered) or "無"
    )
    return (
        f"<section><h2>{escape(case.case_id)}：{escape(case.label)}</h2>"
        + _case_chart(case)
        + "<table><thead><tr><th>#</th><th>時間 (UTC)</th><th>開</th><th>高</th>"
        "<th>低</th><th>收</th><th>指標</th><th>訊號</th><th>目標持倉</th>"
        "<th>收盤後持倉</th>"
        f"<th>成交或拒絕</th></tr></thead><tbody>{rows}</tbody></table>"
        f"<p><strong>已顯示：</strong>{escape(behaviors)}</p>"
        f"<p><strong>未觸發：</strong>{escape(untriggered)}</p></section>"
    )


def render_case_html(evidence: CaseEvidence) -> str:
    """Render one self-contained offline page; scripts stay disabled."""
    binding = evidence.binding
    fixture = binding.fixture
    execution = binding.execution
    body = (
        "<header><span class='badge'>合成 K 棒案例</span>"
        "<h1>假設示意，非歷史回測、非績效證據</h1>"
        f"<p class='warn'>{escape(CASE_DISCLAIMER)}"
        "本頁使用固定合成資料與同一套執行規則，只說明訊號、目標持倉與成交時機；"
        "未觀看本頁不影響確認。</p></header>"
        "<section><h2>案例身分</h2><table><tbody>"
        f"<tr><th>策略</th><td>{escape(binding.strategy_id)}</td></tr>"
        "<tr><th>策略修訂版本</th><td>"
        f"{escape(binding.revision_id or '未保存')}</td></tr>"
        + (
            f"<tr><th>合成測資</th><td>{escape(fixture.fixture_id)}；"
            f"{fixture.rows} 根 {escape(fixture.timeframe)} K 棒；"
            f"起 {escape(fixture.start)}（UTC）</td></tr>"
            if fixture is not None
            else "<tr><th>合成測資</th><td>未使用（案例不可用）</td></tr>"
        )
        + "<tr><th>計算方式</th><td>"
        + (
            "訊號模式（訊號代表目標持倉）"
            if execution.mode == "signal"
            else "固定金額模式"
        )
        + "</td></tr>"
        f"<tr><th>手續費率</th><td>{_percentage(execution.fees)}</td></tr>"
        f"<tr><th>滑價率</th><td>{_percentage(execution.slippage)}</td></tr>"
        + (
            f"<tr><th>初始資金</th><td>{_price(execution.init_cash)}</td></tr>"
            if execution.init_cash is not None
            else ""
        )
        + (
            f"<tr><th>單次投入金額</th><td>{_price(execution.position_size)}</td></tr>"
            if execution.position_size is not None
            else ""
        )
        + (
            f"<tr><th>停損</th><td>{_percentage(execution.stop_loss)}</td></tr>"
            if execution.stop_loss is not None
            else ""
        )
        + (
            f"<tr><th>停利</th><td>{_percentage(execution.take_profit)}</td></tr>"
            if execution.take_profit is not None
            else ""
        )
        + "<tr><th>執行政策版本</th><td>"
        + f"{escape(execution.execution_policy_version)}</td></tr>"
        + "<tr><th>案例算法版本</th><td>"
        + f"{escape(binding.algorithm_version)}</td></tr>"
        "</tbody></table>"
        + (
            "<p class='warn'>此案例由較舊的案例算法產生，只能作為歷史示意閱讀，"
            "不代表目前版本的成交規則。</p>"
            if evidence.stale
            else ""
        )
        + "</section>"
    )
    if evidence.unavailable is not None:
        rules = "".join(
            f"<li>{escape(rule)}</li>" for rule in evidence.unavailable.known_rules
        )
        body += (
            "<section><h2>目前不提供案例</h2>"
            f"<p>{escape(evidence.unavailable.message)}</p>"
            "<h3>已知執行規則（文字說明，不是此策略的成交證據）</h3>"
            f"<ul>{rules}</ul></section>"
        )
    else:
        body += "".join(_case_section(case) for case in evidence.cases)
        body += (
            "<section><h2>閱讀限制</h2>"
            "<p>案例使用固定合成測資與同一套執行規則，只說明訊號、目標持倉與成交時機；"
            "不是歷史回測，也不是績效證據。未觀看案例不影響確認，"
            "查看案例不會批准計畫、取得歷史行情或啟動正式回測。</p>"
            "<p>訊號欄是策略在第 N 根收盤時的判斷；成交欄是同一套規則在第 N+1 根"
            "開盤（或引擎規則價格）的實際計算結果。拒單只標示拒絕，不會畫成買入。</p>"
            "</section>"
        )
    return render_html_document(title="TradingDev · 合成 K 棒案例", body=body)


__all__ = [
    "CASE_KNOWN_RULES",
    "CaseDocuments",
    "MAX_CASE_HTML_BYTES",
    "MAX_CASE_JSON_BYTES",
    "MAX_CASE_TEXT_BYTES",
    "render_case_documents",
    "render_case_html",
    "render_case_text",
]
