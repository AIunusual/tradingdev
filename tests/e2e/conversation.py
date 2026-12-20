"""Provider-neutral evidence at completed model-turn boundaries."""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

import httpx
from markdown_it import MarkdownIt

if TYPE_CHECKING:
    from tests.e2e.llm_client import ToolCall


@dataclass(frozen=True)
class ModelTurn:
    number: int
    text: str
    calls: list[ToolCall]


UserReply = Callable[[ModelTurn], Awaitable[str | None]]

_HTTP_URL = re.compile(
    r"https?://(?:\[[^\]\s]+\]|[^\s<>\"')\]（）】。；，！？、]+)"
    r"[^\s<>\"')\]（）】。；，！？、]*",
    re.IGNORECASE,
)
_SCHEME_SEPARATOR = (
    r"(?::|&#0*58;|&#[xX]0*3[aA];|&colon;|\\:)"
    r"(?:(?:\\?/){2}|(?:&#0*47;){2}|(?:&#[xX]0*2[fF];){2}|(?:&sol;){2})"
)
_REDACTABLE_HTTP_URL = re.compile(
    rf"https?{_SCHEME_SEPARATOR}"
    r"(?:\[[^\]\s]+\]|[^\s<>\"')\]（）】。；，！？、]+)"
    r"[^\s<>\"')\]（）】。；，！？、]*",
    re.IGNORECASE,
)
_TRAILING_PUNCTUATION = ".,;:!?"
_URL_DECORATION = "*_`~"
_HTML_TAG_NAME = re.compile(r"\A\s*<\s*/?\s*([A-Za-z][A-Za-z0-9:-]*)")
_HTML_SEPARATING_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "tr",
        "ul",
    }
)


def _html_separator(tag: str) -> str:
    return "\n" if tag.lower() in _HTML_SEPARATING_TAGS else ""


def _inline_html_separator(content: str) -> str:
    match = _HTML_TAG_NAME.match(content)
    return _html_separator(match.group(1)) if match else ""


_HIDDEN_HTML_BODIES = frozenset({"script", "style", "template"})


@dataclass
class _AnchorCandidate:
    """An anchor destination that counts only after visible link content."""

    href: str | None
    has_href: bool = False
    visible: bool = False
    emitted: bool = False
    scope_depth: int = 0


def _http_href(value: str | None) -> str | None:
    if not value:
        return None
    try:
        scheme = urlsplit(value).scheme
    except ValueError:
        return None
    return value if scheme in {"http", "https"} else None


def _mark_anchors_visible(anchors: list[_AnchorCandidate]) -> list[str]:
    """Mark anchors as having visible content and return newly emitted hrefs."""
    emitted: list[str] = []
    for anchor in anchors:
        anchor.visible = True
        if not anchor.emitted and anchor.href is not None:
            emitted.append(anchor.href)
            anchor.emitted = True
    return emitted


_HTML_VOID_ELEMENTS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)


_DISPLAY_VALUES = frozenset(
    {
        "block",
        "contents",
        "flex",
        "flow",
        "flow-root",
        "grid",
        "inherit",
        "initial",
        "inline",
        "inline-block",
        "inline-flex",
        "inline-grid",
        "inline-list-item",
        "inline-table",
        "list-item",
        "math",
        "none",
        "revert",
        "revert-layer",
        "ruby",
        "ruby-base",
        "ruby-base-container",
        "ruby-text",
        "ruby-text-container",
        "run-in",
        "table",
        "table-caption",
        "table-cell",
        "table-column",
        "table-column-group",
        "table-footer-group",
        "table-header-group",
        "table-row",
        "table-row-group",
        "unset",
    }
)
_VISIBILITY_VALUES = frozenset(
    {
        "collapse",
        "hidden",
        "inherit",
        "initial",
        "revert",
        "revert-layer",
        "unset",
        "visible",
    }
)


_DISPLAY_OUTSIDE = frozenset({"block", "inline", "run-in"})
_DISPLAY_INSIDE = frozenset(
    {"flow", "flow-root", "table", "flex", "grid", "ruby", "math"}
)
_DISPLAY_LIST_ITEM_INSIDE = frozenset({"flow", "flow-root"})


def _valid_display(value: str) -> bool:
    tokens = value.split()
    if len(tokens) == 1:
        return tokens[0] in _DISPLAY_VALUES
    if len(set(tokens)) != len(tokens):
        return False
    list_item = "list-item" in tokens
    rest = [token for token in tokens if token != "list-item"]
    outside = [token for token in rest if token in _DISPLAY_OUTSIDE]
    inside = [token for token in rest if token in _DISPLAY_INSIDE]
    if len(outside) + len(inside) != len(rest):
        return False
    if len(outside) > 1 or len(inside) > 1:
        return False
    if list_item:
        return all(token in _DISPLAY_LIST_ITEM_INSIDE for token in inside)
    return bool(outside and inside)


def _strip_css_comments(style: str) -> str:
    """Remove CSS comments outside quoted strings, separating tokens."""
    parts: list[str] = []
    index = 0
    quote: str | None = None
    while index < len(style):
        char = style[index]
        if quote is not None:
            parts.append(char)
            if char == "\\" and index + 1 < len(style):
                parts.append(style[index + 1])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in {'"', "'"}:
            quote = char
            parts.append(char)
            index += 1
            continue
        if style.startswith("/*", index):
            end = style.find("*/", index + 2)
            parts.append(" ")
            index = len(style) if end < 0 else end + 2
            continue
        parts.append(char)
        index += 1
    return "".join(parts)


def _split_css_declarations(style: str) -> list[str]:
    """Split CSS declarations only at semicolons outside quoted strings."""
    declarations: list[str] = []
    start = 0
    index = 0
    quote: str | None = None
    while index < len(style):
        char = style[index]
        if quote is not None:
            if char == "\\" and index + 1 < len(style):
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in {'"', "'"}:
            quote = char
            index += 1
            continue
        if char == ";":
            declarations.append(style[start:index])
            start = index + 1
        index += 1
    declarations.append(style[start:])
    return declarations


def _style_hides(style: str) -> bool:
    """Resolve inline display/visibility declarations with CSS precedence."""
    effective: dict[str, tuple[str, bool]] = {}
    for declaration in _split_css_declarations(_strip_css_comments(style)):
        name, separator, value = declaration.partition(":")
        if not separator:
            continue
        property_name = name.strip().lower()
        if property_name not in {"display", "visibility"}:
            continue
        raw = value.strip()
        important = bool(re.search(r"!\s*important\s*$", raw, re.IGNORECASE))
        if important:
            raw = re.sub(r"!\s*important\s*$", "", raw, flags=re.IGNORECASE).strip()
        raw = raw.lower()
        if property_name == "display":
            if not _valid_display(raw):
                continue
        elif raw not in _VISIBILITY_VALUES:
            continue
        current = effective.get(property_name)
        if current is not None and current[1] and not important:
            continue
        effective[property_name] = (raw, important)
    display = effective.get("display", ("", False))[0]
    visibility = effective.get("visibility", ("", False))[0]
    return display == "none" or visibility == "hidden"


def _hidden_attribute(attrs: list[tuple[str, str | None]]) -> bool:
    for name, value in attrs:
        lowered = name.lower()
        if lowered == "hidden":
            return True
        if lowered == "aria-hidden" and (value or "").strip().lower() not in {
            "false",
            "0",
        }:
            return True
        if lowered == "style" and _style_hides(value or ""):
            return True
    return False


class _HTMLVisibility(HTMLParser):
    """Track every open element and whether its contents are hidden."""

    def __init__(
        self,
        elements: list[tuple[str, bool]] | None = None,
        anchors: list[_AnchorCandidate] | None = None,
    ) -> None:
        super().__init__(convert_charrefs=True)
        self.elements = elements if elements is not None else []
        self.anchors = anchors if anchors is not None else []

    @property
    def hidden(self) -> bool:
        return any(hidden for _, hidden in self.elements)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.lower()
        if lowered in _HTML_VOID_ELEMENTS:
            return
        self.elements.append(
            (
                lowered,
                self.hidden
                or lowered in _HIDDEN_HTML_BODIES
                or _hidden_attribute(attrs),
            )
        )

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        for index in range(len(self.elements) - 1, -1, -1):
            if self.elements[index][0] == lowered:
                del self.elements[index:]
                self.anchors[:] = [
                    anchor for anchor in self.anchors if anchor.scope_depth <= index
                ]
                return

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)

    def _record_anchor(self, attrs: list[tuple[str, str | None]]) -> None:
        raw_href = next(
            (value for name, value in attrs if name.lower() == "href"),
            None,
        )
        href = None if self.hidden else _http_href(raw_href)
        self.anchors.append(
            _AnchorCandidate(
                href,
                has_href=raw_href is not None,
                scope_depth=len(self.elements),
            )
        )


class _AnchorHrefs(_HTMLVisibility):
    """Collect HTTP(S) destinations that carry visible link content."""

    def __init__(self, state: _HTMLVisibility | None = None) -> None:
        super().__init__(
            state.elements if state is not None else None,
            state.anchors if state is not None else None,
        )
        self.hrefs: list[str] = []

    @property
    def suppresses_label(self) -> bool:
        return any(anchor.has_href for anchor in self.anchors)

    def note_text(self, data: str) -> None:
        if not data.strip() or self.hidden:
            return
        self.note_visible_content()

    def note_visible_content(self) -> None:
        self.hrefs.extend(_mark_anchors_visible(self.anchors))

    def handle_data(self, data: str) -> None:
        self.note_text(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        super().handle_starttag(tag, attrs)
        lowered = tag.lower()
        if lowered == "a":
            self._record_anchor(attrs)
        elif lowered == "img" and not self.hidden and not _hidden_attribute(attrs):
            self.note_visible_content()


class _VisibleBlockHTML(_HTMLVisibility):
    """Collect visible block anchors and text in encounter order."""

    def __init__(self, state: _HTMLVisibility) -> None:
        super().__init__(state.elements, state.anchors)
        self.tokens: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        super().handle_starttag(tag, attrs)
        lowered = tag.lower()
        self.tokens.append(("separator", _html_separator(tag)))
        if lowered == "a":
            self._record_anchor(attrs)
        elif lowered == "img" and not self.hidden and not _hidden_attribute(attrs):
            for href in _mark_anchors_visible(self.anchors):
                self.tokens.append(("link", href))

    def handle_data(self, data: str) -> None:
        if self.hidden:
            return
        if not any(anchor.has_href for anchor in self.anchors):
            self.tokens.append(("text", data))
        if not data.strip():
            return
        for href in _mark_anchors_visible(self.anchors):
            self.tokens.append(("link", href))

    def handle_endtag(self, tag: str) -> None:
        super().handle_endtag(tag)
        self.tokens.append(("separator", _html_separator(tag)))


def _visible_html_block(content: str, state: _HTMLVisibility) -> list[tuple[str, str]]:
    """Keep visible block tokens and anchors with shared HTML state."""
    parser = _VisibleBlockHTML(state)
    parser.feed(content)
    parser.close()
    return parser.tokens


def _apply_html_visibility(content: str, visibility: _HTMLVisibility) -> None:
    parser = _HTMLVisibility(visibility.elements, visibility.anchors)
    parser.feed(content)
    parser.close()


def _http_candidate(value: str) -> str:
    return value.rstrip(_TRAILING_PUNCTUATION).strip(_URL_DECORATION)


def delivered_http_links(text: str) -> list[str]:
    """Collect visible HTTP(S) links from a reply in source encounter order."""
    links: list[str] = []
    seen: set[str] = set()

    def add(link: str) -> None:
        # MarkdownIt and HTMLParser already decode source entities. Decoding
        # again would corrupt literal query text such as `&copy=1` in code.
        try:
            scheme = urlsplit(link).scheme
        except ValueError:
            return
        if scheme not in {"http", "https"} or link in seen:
            return
        seen.add(link)
        links.append(link)

    def add_visible(content: str) -> None:
        for match in _HTTP_URL.finditer(content):
            add(_http_candidate(match.group(0)))

    def flush(parts: list[str]) -> None:
        if parts:
            add_visible("".join(parts))
            parts.clear()

    visibility = _HTMLVisibility()
    for block in MarkdownIt("commonmark").parse(text):
        if block.type == "html_block":
            block_text: list[str] = []
            for kind, value in _visible_html_block(block.content, visibility):
                if kind == "link":
                    flush(block_text)
                    add(value)
                elif kind == "separator":
                    if value:
                        flush(block_text)
                else:
                    block_text.append(value)
            flush(block_text)
        elif block.type in {"fence", "code_block"}:
            if not visibility.hidden:
                for href in _mark_anchors_visible(visibility.anchors):
                    add(href)
                add_visible(block.content)
        elif block.type == "inline":
            parts: list[str] = []
            destinations: list[str] = []
            markdown_visible: list[bool] = []
            markdown_link_depth = 0
            anchors = _AnchorHrefs(visibility)
            for child in block.children or []:
                if child.type == "link_open":
                    flush(parts)
                    markdown_link_depth += 1
                    destinations.append(
                        "" if visibility.hidden else str(child.attrGet("href") or "")
                    )
                    markdown_visible.append(False)
                elif child.type == "link_close":
                    markdown_link_depth -= 1
                    visible = markdown_visible.pop()
                    destination = destinations.pop()
                    flush(parts)
                    if visible:
                        add(destination)
                elif child.type == "html_inline":
                    separator = _inline_html_separator(child.content)
                    before = len(anchors.hrefs)
                    anchors.feed(child.content)
                    new_hrefs = anchors.hrefs[before:]
                    if new_hrefs or separator:
                        flush(parts)
                    for href in new_hrefs:
                        add(href)
                    parts.append(separator)
                elif child.type == "image":
                    if visibility.hidden:
                        continue
                    if markdown_link_depth and markdown_visible:
                        markdown_visible[-1] = True
                    before = len(anchors.hrefs)
                    anchors.note_visible_content()
                    new_hrefs = anchors.hrefs[before:]
                    if new_hrefs:
                        flush(parts)
                    for href in new_hrefs:
                        add(href)
                elif child.type in {"text", "code_inline"}:
                    if not visibility.hidden:
                        if markdown_link_depth:
                            if markdown_visible and child.content.strip():
                                markdown_visible[-1] = True
                            continue
                        if not anchors.suppresses_label:
                            parts.append(child.content)
                        before = len(anchors.hrefs)
                        anchors.note_text(child.content)
                        new_hrefs = anchors.hrefs[before:]
                        if new_hrefs:
                            flush(parts)
                        for href in new_hrefs:
                            add(href)
                        if markdown_visible and child.content.strip():
                            markdown_visible[-1] = True
                elif child.type in {"softbreak", "hardbreak"}:
                    parts.append("\n")
            flush(parts)
    return links


class SignedUrlLogFilter(logging.Filter):
    """Drop log records that would expose a signed download URL."""

    def __init__(self, url: str) -> None:
        super().__init__()
        self._url = url

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            return self._url not in record.getMessage()
        except Exception:
            return True


@contextmanager
def suppress_signed_url_logging(url: str) -> Iterator[None]:
    """Keep one signed request URL out of HTTP client logs."""
    logger = logging.getLogger("httpx")
    signed_filter = SignedUrlLogFilter(url)
    logger.addFilter(signed_filter)
    try:
        yield
    finally:
        logger.removeFilter(signed_filter)


async def download_signed_url(url: str) -> httpx.Response:
    async with httpx.AsyncClient() as reader:
        with suppress_signed_url_logging(url):
            return await reader.get(url)


def redact_http_links(text: str) -> str:
    """Remove signed HTTP(S) destinations from diagnostic output."""
    return _REDACTABLE_HTTP_URL.sub("[redacted]", text)


def require_redacted_reply(condition: bool, reply: str, detail: str) -> None:
    """Fail on a reply condition without exposing signed URLs in diagnostics."""
    if not condition:
        raise AssertionError(f"{detail}\nReply: {redact_http_links(reply)}")


def links_to_file(text: str, path: Path) -> bool:
    """Require a rendered text link, not a path or Markdown example in code."""
    visibility = _HTMLVisibility()
    for block in MarkdownIt("commonmark").parse(text):
        if block.type == "html_block":
            _apply_html_visibility(block.content, visibility)
            continue
        children = block.children or []
        has_html = False
        for child in children:
            if child.type == "html_inline":
                has_html = True
                _apply_html_visibility(child.content, visibility)
        if has_html or visibility.hidden:
            continue
        for index, token in enumerate(children):
            if token.type != "link_open":
                continue
            href = token.attrGet("href")
            if not isinstance(href, str):
                continue
            destination = urlsplit(href)
            if (
                destination.scheme
                or destination.netloc
                or destination.query
                or Path(unquote(destination.path)) != path
            ):
                continue
            for label in children[index + 1 :]:
                if label.type == "link_close":
                    break
                if label.type in {"text", "code_inline"} and label.content.strip():
                    return True
    return False


def comparison_prose(text: str) -> str:
    """Read rendered prose lines, excluding code blocks and raw HTML markup."""
    lines: list[str] = []
    visibility = _HTMLVisibility()
    for block in MarkdownIt("commonmark").parse(text):
        if block.type == "html_block":
            _apply_html_visibility(block.content, visibility)
            continue
        if block.type != "inline":
            continue
        children = block.children or []
        has_html = False
        for child in children:
            if child.type == "html_inline":
                has_html = True
                _apply_html_visibility(child.content, visibility)
        if has_html or visibility.hidden:
            continue
        parts = [
            child.content
            if child.type in {"text", "code_inline"}
            else " "
            if child.type in {"softbreak", "hardbreak"}
            else ""
            for child in children
        ]
        line = "".join(parts).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def visible_text(text: str) -> str:
    """Read Markdown wording without link targets, markup or raw HTML."""
    blocks: list[str] = []
    visibility = _HTMLVisibility()
    for block in MarkdownIt("commonmark").parse(text):
        if block.type == "html_block":
            _apply_html_visibility(block.content, visibility)
        elif block.type in {"fence", "code_block"}:
            if not visibility.hidden:
                blocks.append(block.content)
        elif block.type == "inline":
            children = block.children or []
            has_html = False
            for child in children:
                if child.type == "html_inline":
                    has_html = True
                    _apply_html_visibility(child.content, visibility)
            # Raw HTML may hide its contents; it is not visible text evidence.
            if has_html or visibility.hidden:
                continue
            blocks.append(
                "".join(
                    child.content
                    if child.type in {"text", "code_inline"}
                    else " "
                    if child.type in {"softbreak", "hardbreak"}
                    else ""
                    for child in children
                )
            )
    return " ".join(" ".join(blocks).split())
