"""Provider-neutral evidence at completed model-turn boundaries."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from html import unescape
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
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TRAILING_PUNCTUATION = ".,;:!?"
_URL_DECORATION = "*_`~"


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
    visible = _HTML_COMMENT.sub(" ", text)
    for match in _HTTP_URL.finditer(visible):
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
