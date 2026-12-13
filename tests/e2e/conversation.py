"""Provider-neutral evidence at completed model-turn boundaries."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from html import unescape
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

_HTTP_URL = re.compile(r"https?://[^\s<>\"')\]）】。；，！？、]+", re.IGNORECASE)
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


class _VisibleHTMLText(HTMLParser):
    """Retain rendered HTML text but drop tags and their attribute values."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.parts.append(_html_separator(tag))

    def handle_endtag(self, tag: str) -> None:
        self.parts.append(_html_separator(tag))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.parts.append(_html_separator(tag))


def _visible_html_text(content: str) -> str:
    parser = _VisibleHTMLText()
    parser.feed(content)
    parser.close()
    return "".join(parser.parts)


def _visible_html_block(content: str) -> str:
    """Drop HTML comment bodies, including a comment with no closing marker."""
    parts: list[str] = []
    index = 0
    while True:
        start = content.find("<!--", index)
        if start < 0:
            parts.append(content[index:])
            return _visible_html_text("".join(parts))
        parts.append(content[index:start])
        end = content.find("-->", start + len("<!--"))
        index = len(content) if end < 0 else end + len("-->")


def _visible_source(text: str) -> str:
    """Rebuild the source that Markdown renders, without hidden comment bodies."""
    blocks: list[str] = []
    for token in MarkdownIt("commonmark").parse(text):
        if token.type == "html_block":
            blocks.append(_visible_html_block(token.content))
        elif token.type in {"fence", "code_block"}:
            blocks.append(token.content)
        elif token.type == "inline":
            parts: list[str] = []
            for child in token.children or []:
                if child.type == "html_inline":
                    parts.append(_inline_html_separator(child.content))
                elif child.type in {"text", "code_inline", "image"}:
                    parts.append(child.content)
                elif child.type in {"softbreak", "hardbreak"}:
                    parts.append("\n")
            blocks.append("".join(parts))
    return "\n".join(blocks)


def delivered_http_links(text: str) -> list[str]:
    """Collect visible HTTP(S) links from a reply in reply order."""
    links: list[str] = []
    for block in MarkdownIt("commonmark").parse(text):
        for token in block.children or []:
            if token.type != "link_open":
                continue
            href = str(token.attrGet("href"))
            if urlsplit(href).scheme in {"http", "https"}:
                links.append(href)
    decoded_links = {unescape(link) for link in links}
    for match in _HTTP_URL.finditer(_visible_source(text)):
        candidate = match.group(0).rstrip(_TRAILING_PUNCTUATION).strip(_URL_DECORATION)
        if candidate in links or unescape(candidate) in decoded_links:
            continue
        links.append(candidate)
    return links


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
