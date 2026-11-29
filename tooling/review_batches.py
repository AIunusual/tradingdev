"""Local evidence for completed, tool-free documentation review batches."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import FileLock, Timeout

from tooling.git import receipts
from tooling.process_guard import run_captured
from tooling.review_evidence import ReviewError

if TYPE_CHECKING:
    from collections.abc import Iterator


def reviewer_fingerprint(command: list[str], schema: object) -> str:
    binary = Path(command[0]).resolve(strict=True)
    with binary.open("rb") as stream:
        executable = hashlib.file_digest(stream, "sha256").hexdigest()
    # A launcher can stay unchanged while its installed CLI is upgraded.
    version = run_captured(
        [str(binary), "--version"], cwd=Path.cwd(), env=dict(os.environ), timeout=15
    )
    version.check_returncode()
    if not version.stdout.strip():
        raise ValueError("Cannot identify the Codex CLI version.")
    settings = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("CODEX_", "OPENAI_", "AZURE_OPENAI_"))
        and k not in {"CODEX_TOOL_CALL_ID", "CODEX_SESSION_ID", "CODEX_THREAD_ID"}
    }
    policy = (Path(__file__).resolve().parents[1] / "AGENTS.md").read_bytes()
    identity = [
        sys.version,
        str(binary),
        executable,
        version.stdout.strip(),
        command,
        schema,
        settings,
        receipts.controller_fingerprint(),
        hashlib.sha256(policy).hexdigest(),
    ]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


@dataclass
class BatchHistory:
    path: Path | None
    previous: dict[str, object] = field(default_factory=dict)

    def matches(self, reviewer: str) -> dict[str, str]:
        entries = self.previous.get("passed")
        if (
            self.previous.get("version") != 1
            or self.previous.get("reviewer") != reviewer
            or not isinstance(entries, dict)
            or not all(
                isinstance(k, str)
                and re.fullmatch(r"[0-9a-f]{64}", k)
                and isinstance(v, str)
                and re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", v)
                for k, v in entries.items()
            )
        ):
            return {}
        return entries.copy()

    def save(self, reviewer: str, passed: dict[str, str]) -> None:
        if self.path is not None:
            receipts.write_record(
                self.path, {"version": 1, "reviewer": reviewer, "passed": passed}
            )


@contextmanager
def batch_attempt(series: str | None, owner: Path) -> Iterator[BatchHistory]:
    if series is None:
        yield BatchHistory(None)
        return
    filename = hashlib.sha256(series.encode()).hexdigest() + ".json"
    path = receipts.receipt_directory(owner) / "review-batches" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(path.with_suffix(".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout as error:
        raise ReviewError(
            "Another documentation review owns this review series."
        ) from error
    try:
        previous = receipts.read_receipt(path) or {}
        # An interrupted attempt leaves no reusable proof.
        receipts.write_record(path, {})
        yield BatchHistory(path, previous)
    finally:
        lock.release()
