"""Provider-neutral evidence at completed model-turn boundaries."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

if TYPE_CHECKING:
    from tests.e2e.llm_client import ToolCall


@dataclass(frozen=True)
class ModelTurn:
    number: int
    text: str
    calls: list[ToolCall]


UserReply = Callable[[ModelTurn], Awaitable[str | None]]

_HTTP_URL = re.compile(r"https?://[^\s<>\"')\]（）】。；，！？、]+", re.IGNORECASE)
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
        if lowered == "style":
            style = (value or "").lower()
            if re.search(r"display\s*:\s*none", style) or re.search(
                r"visibility\s*:\s*hidden", style
            ):
                return True
    return False


class _HTMLVisibility(HTMLParser):
    """Track every open element and whether its contents are hidden."""

    def __init__(self, elements: list[tuple[str, bool]] | None = None) -> None:
        super().__init__(convert_charrefs=True)
        self.elements = elements if elements is not None else []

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
                return

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        return


class _VisibleHTMLText(_HTMLVisibility):
    """Retain rendered HTML text but drop tags, attributes and hidden bodies."""

    def __init__(self, state: _HTMLVisibility | None = None) -> None:
        super().__init__(state.elements if state is not None else None)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        super().handle_starttag(tag, attrs)
        self.parts.append(_html_separator(tag))

    def handle_endtag(self, tag: str) -> None:
        super().handle_endtag(tag)
        self.parts.append(_html_separator(tag))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        super().handle_startendtag(tag, attrs)
        self.parts.append(_html_separator(tag))


class _AnchorHrefs(_HTMLVisibility):
    """Collect HTTP(S) destinations from visible HTML anchors only."""

    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        was_hidden = self.hidden
        super().handle_starttag(tag, attrs)
        if tag.lower() != "a" or was_hidden or self.hidden:
            return
        for name, value in attrs:
            if (
                name.lower() == "href"
                and value
                and urlsplit(value).scheme
                in {
                    "http",
                    "https",
                }
            ):
                self.hrefs.append(value)


def _anchor_hrefs(content: str) -> list[str]:
    parser = _AnchorHrefs()
    parser.feed(content)
    parser.close()
    return parser.hrefs


def _comment_start_outside_quotes(content: str, index: int) -> int:
    """Find a comment marker that is not part of a quoted attribute value."""
    quote: str | None = None
    position = index
    while position < len(content):
        char = content[position]
        if quote is not None:
            if char == quote:
                quote = None
        elif char in {'"', "'"}:
            quote = char
        elif content.startswith("<!--", position):
            return position
        position += 1
    return -1


class _VisibleBlockHTML(_HTMLVisibility):
    """Collect visible block anchors and text in encounter order."""

    def __init__(self, state: _HTMLVisibility) -> None:
        super().__init__(state.elements)
        self.tokens: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        was_hidden = self.hidden
        super().handle_starttag(tag, attrs)
        self.tokens.append(("separator", _html_separator(tag)))
        if tag.lower() != "a" or was_hidden or self.hidden:
            return
        for name, value in attrs:
            if (
                name.lower() == "href"
                and value
                and urlsplit(value).scheme in {"http", "https"}
            ):
                self.tokens.append(("link", value))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        super().handle_startendtag(tag, attrs)
        self.tokens.append(("separator", _html_separator(tag)))

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.tokens.append(("text", data))

    def handle_endtag(self, tag: str) -> None:
        super().handle_endtag(tag)
        self.tokens.append(("separator", _html_separator(tag)))


def _visible_html_block(content: str, state: _HTMLVisibility) -> list[tuple[str, str]]:
    """Drop HTML comments and keep visible block tokens with shared state."""
    parts: list[str] = []
    index = 0
    while True:
        start = _comment_start_outside_quotes(content, index)
        if start < 0:
            parts.append(content[index:])
            parser = _VisibleBlockHTML(state)
            parser.feed("".join(parts))
            parser.close()
            return parser.tokens
        parts.append(content[index:start])
        end = content.find("-->", start + len("<!--"))
        index = len(content) if end < 0 else end + len("-->")


def _http_candidate(value: str) -> str:
    return value.rstrip(_TRAILING_PUNCTUATION).strip(_URL_DECORATION)


def delivered_http_links(text: str) -> list[str]:
    """Collect visible HTTP(S) links from a reply in source encounter order."""
    links: list[str] = []
    seen: set[str] = set()

    def add(link: str) -> None:
        # MarkdownIt and HTMLParser already decode source entities. Decoding
        # again would corrupt literal query text such as `&copy=1` in code.
        if urlsplit(link).scheme not in {"http", "https"} or link in seen:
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
                add_visible(block.content)
        elif block.type == "inline":
            parts: list[str] = []
            destinations: list[str] = []
            hidden = visibility
            for child in block.children or []:
                if child.type == "link_open":
                    flush(parts)
                    destinations.append(
                        "" if hidden.hidden else str(child.attrGet("href") or "")
                    )
                elif child.type == "link_close":
                    flush(parts)
                    add(destinations.pop())
                elif child.type == "html_inline":
                    was_hidden = hidden.hidden
                    hrefs = [] if was_hidden else _anchor_hrefs(child.content)
                    separator = _inline_html_separator(child.content)
                    hidden.feed(child.content)
                    if hrefs or separator:
                        flush(parts)
                    for href in hrefs:
                        add(href)
                    parts.append(separator)
                elif child.type in {"text", "code_inline"}:
                    if not hidden.hidden:
                        parts.append(child.content)
                elif child.type in {"softbreak", "hardbreak"}:
                    parts.append("\n")
            flush(parts)
    return links


def redact_http_links(text: str) -> str:
    """Remove signed HTTP(S) destinations from diagnostic output."""
    return _HTTP_URL.sub("[redacted]", text)


def links_to_file(text: str, path: Path) -> bool:
    """Require a rendered text link, not a path or Markdown example in code."""
    for block in MarkdownIt("commonmark").parse(text):
        children = block.children or []
        if any(child.type == "html_inline" for child in children):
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


def visible_text(text: str) -> str:
    """Read Markdown wording without link targets, markup or raw HTML."""
    blocks: list[str] = []
    for block in MarkdownIt("commonmark").parse(text):
        if block.type in {"fence", "code_block"}:
            blocks.append(block.content)
        elif block.type == "inline":
            children = block.children or []
            # Raw HTML may hide its contents; it is not visible text evidence.
            if any(child.type == "html_inline" for child in children):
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
