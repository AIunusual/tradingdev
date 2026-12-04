"""Review documentation against immutable Git trees using an isolated Codex run."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

from tooling.codex_binary import resolve_codex_binary
from tooling.environment import EnvironmentCheckError, require_codex
from tooling.process_guard import (
    ProcessCleanupError,
    process_descendants,
    process_identity,
    process_workspace,
    report_cleanup_failure,
    terminate_tree,
)
from tooling.review_batches import BatchHistory, batch_attempt, reviewer_fingerprint
from tooling.review_evidence import (
    MAX_EVIDENCE_BYTES as MAX_EVIDENCE_BYTES,
)
from tooling.review_evidence import (
    ReviewError as ReviewError,
)
from tooling.review_evidence import (
    build_evidence as build_evidence,
)
from tooling.review_options import (
    ReviewQuestion,
    add_review_arguments,
    load_review_json,
    validate_review_options,
)
from tooling.review_plan import (
    MAX_PROMPT_BYTES,
    MAX_TOTAL_PROMPT_BYTES,
    ReviewPlan,
    build_review_plan,
)
from tooling.review_scope import SCOPES

# Codex transport ceiling; context policy imposes smaller independent byte budgets.
MAX_PROMPT_CHARS = 1_024_000
MAX_PARALLEL_REVIEWS = 8
# Per-channel output limits in Unicode characters, not model token budgets.
MAX_DIAGNOSTIC_CHARS = 4000
DEFAULT_REVIEW_MODEL = "gpt-6-luna"
DEFAULT_REVIEW_REASONING_EFFORT = "high"
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "kind": {
                        "enum": ["regression", "pre_existing", "missing_evidence"],
                        "type": "string",
                    },
                    "explanation": {"type": "string"},
                    "citation": {
                        "anyOf": [
                            {"type": "null"},
                            {
                                "type": "object",
                                "properties": {
                                    key: {"type": "string"}
                                    for key in ("quote", "change_path", "hunk")
                                },
                                "required": ["quote", "change_path", "hunk"],
                                "additionalProperties": False,
                            },
                        ]
                    },
                },
                "required": ["file", "kind", "explanation", "citation"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["findings"],
    "additionalProperties": False,
}
BASELINE_QUESTION_SCHEMA = {
    **SCHEMA,
    "properties": {
        **SCHEMA["properties"],
        "delegated_question_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["findings", "delegated_question_ids"],
}


class _DocumentationFindingsError(ReviewError):
    """A validated verdict with actionable findings."""


class _ReviewCancelledError(ReviewError):
    """A batch stopped normally after cancellation by the review coordinator."""


def _clip_diagnostic(value: str) -> str:
    marker = " [truncated]"
    if len(value) <= MAX_DIAGNOSTIC_CHARS:
        return value
    return value[: MAX_DIAGNOSTIC_CHARS - len(marker)] + marker


@dataclass
class _EventDiagnostics:
    failures: str = ""
    invalid: bool = False
    tool_attempt: bool = False


def _inspect_events(path: Path) -> _EventDiagnostics:
    """Inspect all events, retaining only bounded, recognized error fields."""
    result = _EventDiagnostics()
    with path.open("rb") as stream:
        for line in stream:
            try:
                event = json.loads(line.decode("utf-8"))
            except ValueError, RecursionError:
                result.invalid = True
                continue
            if not isinstance(event, dict):
                result.invalid = True
                continue
            kind = event.get("type")
            if not isinstance(kind, str) or not kind:
                result.invalid = True
                continue
            if kind in ("error", "turn.failed"):
                details = [str(kind)]
                error = event.get("error")
                if isinstance(error, str):
                    details.append(
                        json.dumps(_clip_diagnostic(error), ensure_ascii=False)
                    )
                for source in (event, error):
                    if isinstance(source, dict):
                        for field in ("code", "message"):
                            value = source.get(field)
                            if isinstance(value, str) and value:
                                details.append(
                                    f"{field}="
                                    + json.dumps(
                                        _clip_diagnostic(value), ensure_ascii=False
                                    )
                                )
                result.failures = _clip_diagnostic(
                    "; ".join(filter(None, (result.failures, " ".join(details))))
                )
            item = event.get("item")
            if isinstance(item, dict):
                item_kind = item.get("type")
                if not isinstance(item_kind, str) or not item_kind:
                    result.invalid = True
                elif item_kind in (
                    "command_execution",
                    "file_change",
                    "mcp_tool_call",
                    "web_search",
                ):
                    result.tool_attempt = True
    return result


def _stderr_diagnostic(path: Path) -> str:
    """Read a bounded tail; a UTF-8 character occupies at most four bytes."""
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - 4 * MAX_DIAGNOSTIC_CHARS))
        tail = stream.read().decode("utf-8", errors="replace").strip()
    if size > 4 * MAX_DIAGNOSTIC_CHARS or len(tail) > MAX_DIAGNOSTIC_CHARS:
        marker = "[truncated] "
        return marker + tail[-(MAX_DIAGNOSTIC_CHARS - len(marker)) :]
    return tail


def reviewer_settings() -> tuple[str, str]:
    """Keep evidence review independent of product tests and user CLI defaults."""
    model = os.environ.get("TRADINGDEV_DOC_REVIEW_MODEL", DEFAULT_REVIEW_MODEL)
    effort = os.environ.get(
        "TRADINGDEV_DOC_REVIEW_REASONING_EFFORT", DEFAULT_REVIEW_REASONING_EFFORT
    )
    if not model.strip():
        raise ReviewError("TRADINGDEV_DOC_REVIEW_MODEL must not be empty.")
    if effort not in {"none", "low", "medium", "high", "xhigh", "max"}:
        raise ReviewError(
            "TRADINGDEV_DOC_REVIEW_REASONING_EFFORT must be "
            "none, low, medium, high, xhigh or max."
        )
    return model, effort


def _command(root: Path) -> list[str]:
    model, effort = reviewer_settings()
    command = [
        resolve_codex_binary(),
        "exec",
        "--ignore-user-config",
        "--model",
        model,
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--json",
        "--color",
        "never",
        "--cd",
        str(root),
        "--output-schema",
        str(root / "schema.json"),
        "--output-last-message",
        str(root / "verdict.json"),
    ]
    config: dict[str, Any] = {
        "model_reasoning_effort": effort,
        "features.shell_tool": False,
        "features.sleep_tool": False,
        "features.shell_snapshot": False,
        "web_search": "disabled",
        "history.persistence": "none",
        "log_dir": str(root / "logs"),
        "sqlite_home": str(root / "state"),
    }
    for key, value in config.items():
        command.extend(["-c", f"{key}={json.dumps(value)}"])
    return [*command, "-"]


def _run(
    root: Path,
    prompt: str,
    timeout_seconds: float,
    *,
    deadline: float | None = None,
    cancelled: Event | None = None,
) -> None:
    deadline = deadline if deadline is not None else time.monotonic() + timeout_seconds
    command = _command(root)
    if time.monotonic() >= deadline:
        raise ReviewError("Codex documentation review timed out before batch start.")
    if cancelled is not None and cancelled.is_set():
        raise _ReviewCancelledError("Codex documentation review cancelled.")
    with (
        (root / "events.jsonl").open("w", encoding="utf-8") as events,
        (root / "stderr.log").open("w", encoding="utf-8") as stderr,
    ):
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=events,
            stderr=stderr,
            text=True,
            cwd=root,
            start_new_session=True,
            env={**os.environ, "XDG_CACHE_HOME": str(root / "cache")},
        )
        identity = process_identity(process.pid)
        descendants = set()
        pending_input: str | None = prompt
        try:
            while True:
                if cancelled is not None and cancelled.is_set():
                    raise _ReviewCancelledError("Codex documentation review cancelled.")
                descendants.update(process_descendants(identity))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ReviewError(
                        "Codex documentation review timed out after "
                        f"{timeout_seconds:g}s."
                    )
                try:
                    process.communicate(
                        input=pending_input, timeout=min(0.2, remaining)
                    )
                    break
                except subprocess.TimeoutExpired:
                    pending_input = None
        finally:
            try:
                terminate_tree(identity, descendants)
            except ProcessCleanupError as error:
                try:
                    process.communicate(timeout=5)
                except (OSError, subprocess.SubprocessError) as reap_error:
                    error.add_note(f"Reviewer communication also failed: {reap_error}")
                raise
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired as error:
                raise ProcessCleanupError(
                    "Reviewer did not finish communication after process cleanup."
                ) from error
    diagnostics = _inspect_events(root / "events.jsonl")
    if process.returncode:
        parts = []
        if stderr_text := _stderr_diagnostic(root / "stderr.log"):
            parts.append(f"stderr: {stderr_text}")
        if diagnostics.failures:
            parts.append(f"events: {diagnostics.failures}")
        if not parts:
            parts.append("No stderr or recognizable error event was provided.")
        if diagnostics.invalid:
            parts.append("Codex emitted an invalid JSON event.")
        raise ReviewError(
            f"Codex documentation review exited {process.returncode}: "
            + "; ".join(parts)
        )
    if diagnostics.failures:
        raise ReviewError(f"Codex reported a failed review: {diagnostics.failures}")
    if diagnostics.invalid:
        raise ReviewError("Codex emitted an invalid JSON event.")
    if diagnostics.tool_attempt:
        raise ReviewError(
            "Documentation reviewer attempted a tool call; "
            "evidence-only review required."
        )


def _cited_change(finding: dict[str, Any], batch: dict[str, Any], repo: Path) -> str:
    citation = finding["citation"]
    if not isinstance(citation, dict) or set(citation) != {
        "quote",
        "change_path",
        "hunk",
    }:
        raise ReviewError("Codex returned a malformed documentation citation.")
    if any(
        not isinstance(v, str) or not v.strip() or "\n" in v for v in citation.values()
    ):
        raise ReviewError("Codex returned a malformed documentation citation.")
    path, quote = finding["file"], citation["quote"]
    change_path, hunk = citation["change_path"], citation["hunk"]
    diff = batch["path_diffs"].get(change_path, "")
    headers = re.findall(r"^(@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@)", diff, re.MULTILINE)
    headers.extend(
        re.findall(
            r"^(?:old|new|new file|deleted file) mode [0-7]+$", diff, re.MULTILINE
        )
    )
    if hunk not in headers:
        raise ReviewError(
            f"Missing cited Git change in this batch: {change_path} {hunk}"
        )
    originals = [
        batch["candidate_files"].get(path, ""),
        batch["base_source_files"].get(path, ""),
        *(
            section["text"]
            for section in batch["document_sections"]
            if section["path"] == path
        ),
    ]
    # Diff context and edit lines are originals; headers and inventories are not.
    in_hunk = False
    for line in batch["path_diffs"].get(path, "").split("\n"):
        if line.startswith("@@ "):
            in_hunk = True
        elif in_hunk and line.startswith((" ", "+", "-")):
            originals.append(line[1:])
    if not any(quote in text for text in originals):
        raise ReviewError(f"Missing quoted passage in this batch: {path}: {quote}")
    if finding["kind"] == "pre_existing" and path in batch["changed_paths"]:
        for version in ("base_tree", "candidate_tree"):
            blob = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "cat-file",
                    "blob",
                    f"{batch[version]}:{path}",
                ],
                capture_output=True,
                check=False,
            )
            if blob.returncode or quote.encode() not in blob.stdout:
                raise ReviewError(
                    f"Pre-existing passage is unverified in {version}: {path}: {quote}"
                )
    return f'{path}: "{quote}" [{change_path} {hunk}] {finding["explanation"]}'


def _validate_verdict(
    raw: str,
    allowed_questions: frozenset[str] = frozenset(),
    *,
    batch: dict[str, Any] | None = None,
    repo: Path | None = None,
) -> frozenset[str]:
    verdict = load_review_json(raw, duplicate_error=ReviewError)
    fields = (
        {"findings", "delegated_question_ids"} if allowed_questions else {"findings"}
    )
    if not isinstance(verdict, dict) or set(verdict) != fields:
        raise ReviewError("Codex returned a malformed documentation verdict.")
    findings = verdict["findings"]
    if not isinstance(findings, list):
        raise ReviewError("Codex returned a malformed documentation verdict.")
    blockers = []
    advisories: list[str] = []
    for finding in findings:
        if (
            not isinstance(finding, dict)
            or set(finding) != {"kind", "file", "explanation", "citation"}
            or not all(
                isinstance(finding[k], str) and finding[k].strip()
                for k in ("kind", "file", "explanation")
            )
        ):
            raise ReviewError("Codex returned a malformed documentation finding.")
        kind = finding["kind"]
        if kind == "missing_evidence" and finding["citation"] is None:
            blockers.append(
                f"Missing evidence {finding['file']}: {finding['explanation']}"
            )
        elif (
            kind in {"regression", "pre_existing"}
            and batch is not None
            and repo is not None
        ):
            detail = _cited_change(finding, batch, repo)
            (blockers if kind == "regression" else advisories).append(detail)
        else:
            raise ReviewError("Codex returned a malformed documentation finding.")
    delegated = verdict.get("delegated_question_ids", [])
    if (
        not isinstance(delegated, list)
        or any(
            not isinstance(question, str) or question not in allowed_questions
            for question in delegated
        )
        or len(delegated) != len(set(delegated))
    ):
        raise ReviewError("Codex returned malformed documentation question referrals.")
    for advice in advisories:
        assert batch is not None  # A suggestion always has a validated citation.
        print(
            f"Pre-existing suggestion (batch {batch['batch']['index']}): {advice}",
            flush=True,
        )
    if blockers:
        raise _DocumentationFindingsError(
            "Documentation needs updates:\n"
            + "\n".join(f"- {item}" for item in blockers)
        )
    return frozenset(delegated)


def prepare_review(
    base: str,
    tree: str,
    *,
    repo: Path | None = None,
    max_evidence_bytes: int = MAX_EVIDENCE_BYTES,
    review_scopes: tuple[str, ...] | None = None,
    review_context: tuple[str, ...] = (),
    review_context_for: tuple[tuple[str, str], ...] = (),
    review_questions: tuple[ReviewQuestion, ...] = (),
    max_prompt_bytes: int | None = None,
    max_total_prompt_bytes: int | None = None,
) -> ReviewPlan:
    """Inspect immutable evidence and coverage without starting models or tests."""
    try:
        validate_review_options(
            review_scopes=review_scopes,
            review_context=review_context,
            review_context_for=review_context_for,
            review_questions=review_questions,
            max_prompt_bytes=max_prompt_bytes,
            max_total_prompt_bytes=max_total_prompt_bytes,
        )
    except RuntimeError as exc:
        raise ReviewError(str(exc)) from exc
    if (
        isinstance(max_evidence_bytes, bool)
        or not isinstance(max_evidence_bytes, int)
        or max_evidence_bytes <= 0
    ):
        raise ReviewError("Review evidence budget must be a positive integer.")
    evidence = build_evidence(
        repo or Path.cwd(),
        base,
        tree,
        review_context=review_context,
        review_context_for=review_context_for,
        review_questions=review_questions,
    )
    return build_review_plan(
        evidence,
        review_questions=review_questions,
        max_evidence_bytes=max_evidence_bytes,
        review_scopes=review_scopes,
        max_prompt_bytes=MAX_PROMPT_BYTES
        if max_prompt_bytes is None
        else max_prompt_bytes,
        max_total_prompt_bytes=(
            MAX_TOTAL_PROMPT_BYTES
            if max_total_prompt_bytes is None
            else max_total_prompt_bytes
        ),
        max_prompt_chars=MAX_PROMPT_CHARS,
    )


def build_review_prompts(evidence: str) -> list[str]:
    """Return bounded default prompts from the same validated planner as the CLI."""
    return list(
        build_review_plan(
            evidence,
            max_prompt_bytes=MAX_PROMPT_BYTES,
            max_total_prompt_bytes=MAX_TOTAL_PROMPT_BYTES,
            max_prompt_chars=MAX_PROMPT_CHARS,
        ).prompts
    )


def review(
    base: str,
    tree: str,
    *,
    repo: Path | None = None,
    timeout_seconds: float = 180,
    max_evidence_bytes: int = MAX_EVIDENCE_BYTES,
    review_scopes: tuple[str, ...] | None = None,
    review_context: tuple[str, ...] = (),
    review_context_for: tuple[tuple[str, str], ...] = (),
    review_questions: tuple[ReviewQuestion, ...] = (),
    max_prompt_bytes: int | None = None,
    max_total_prompt_bytes: int | None = None,
    review_series: str | None = None,
    receipt_repo: Path | None = None,
) -> None:
    """Reject incomplete reviews; propagate ProcessCleanupError to retain evidence."""
    if (
        isinstance(timeout_seconds, bool)
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ReviewError("Review timeout must be finite and positive.")
    with batch_attempt(review_series, receipt_repo or repo or Path.cwd()) as history:
        plan = prepare_review(
            base,
            tree,
            repo=repo,
            max_evidence_bytes=max_evidence_bytes,
            review_scopes=review_scopes,
            review_context=review_context,
            review_context_for=review_context_for,
            review_questions=review_questions,
            max_prompt_bytes=max_prompt_bytes,
            max_total_prompt_bytes=max_total_prompt_bytes,
        )
        _review_plan(plan, timeout_seconds, history, repo or Path.cwd())


def _review_plan(
    plan: ReviewPlan, timeout_seconds: float, history: BatchHistory, repo: Path
) -> None:
    plan.verify()
    model, effort = reviewer_settings()
    try:
        require_codex()
    except EnvironmentCheckError as prerequisite_error:
        raise ReviewError(
            f"Documentation review environment is unavailable: {prerequisite_error}"
        ) from prerequisite_error
    print(
        f"Documentation reviewer: model={model}, reasoning_effort={effort}", flush=True
    )
    prompts = plan.prompts
    print(
        f"Documentation review plan {plan.manifest['plan_hash']}: "
        f"{len(plan.manifest['path_owners'])} assigned paths; "
        f"scopes={','.join(plan.manifest['selected_scopes'])}; "
        f"{plan.manifest['evidence_utf8_bytes']} selected evidence bytes "
        f"({plan.manifest['source_pool_utf8_bytes']} local source-pool bytes); "
        f"{len(prompts)} batch(es); "
        f"{plan.manifest['total_prompt_utf8_bytes']} total prompt bytes; "
        f"largest {max(len(p.encode('utf-8')) for p in prompts)} bytes / "
        f"{max(map(len, prompts))} characters. These are not token counts.",
        flush=True,
    )

    questions = plan.review_question_ids
    baseline_schema = BASELINE_QUESTION_SCHEMA if questions else SCHEMA

    def identify_reviewer() -> str:
        schemas = [baseline_schema, SCHEMA] if questions else SCHEMA
        return reviewer_fingerprint(_command(Path("/review-workspace")), schemas)

    reviewer = None
    if history.path is not None:
        try:
            reviewer = identify_reviewer()
        except ProcessCleanupError:
            raise
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(
                f"Cannot reuse documentation review evidence: {type(exc).__name__}.",
                flush=True,
            )
    previous = history.matches(reviewer) if reviewer is not None else {}
    keys = plan.scope_keys() if reviewer is not None else [None] * len(prompts)
    passed: dict[str, str] = {}
    pending: list[int] = []
    for index, key in enumerate(keys):
        if key is not None and key in previous:
            passed[key] = previous[key]
            scope = plan.manifest["batches"][index]["scope"]
            print(
                f"Reused batch {index + 1}/{len(prompts)} "
                f"({scope}) from tree {passed[key]}.",
                flush=True,
            )
        else:
            pending.append(index)
    print(
        f"Submitting {len(pending)}/{len(prompts)} batches, "
        f"{sum(len(prompts[i].encode()) for i in pending)} prompt bytes.",
        flush=True,
    )
    deadline = time.monotonic() + timeout_seconds
    cancelled = Event()

    def run_batch(index: int) -> frozenset[str]:
        if time.monotonic() >= deadline:
            raise ReviewError(
                "Codex documentation review timed out before batch start."
            )
        with process_workspace(
            prefix="tradingdev-doc-review-", label="Documentation review"
        ) as root:
            dedicated = plan.manifest["batches"][index]["phase"] == "question"
            schema = SCHEMA if dedicated else baseline_schema
            (root / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
            _run(
                root,
                prompts[index],
                timeout_seconds,
                deadline=deadline,
                cancelled=cancelled,
            )
            return _validate_verdict(
                (root / "verdict.json").read_text(encoding="utf-8"),
                frozenset() if dedicated else questions,
                batch=plan.batch_content(index),
                repo=repo,
            )

    try:
        errors: list[str] = []
        passed_questions: set[str] = set()
        completed_verdicts = True
        cleanup_failures: list[ProcessCleanupError] = []
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_REVIEWS) as executor:
            futures: dict[int, Future[frozenset[str]]] = {}
            try:
                for i in pending:
                    futures[i + 1] = executor.submit(run_batch, i)
                for index, future in futures.items():
                    batch = plan.manifest["batches"][index - 1]
                    label = f"Batch {index}/{len(prompts)}"
                    if batch["phase"] == "question":
                        label += f" (question {batch['question_id']})"
                    try:
                        delegated = future.result()
                        key = keys[index - 1]
                        if batch["phase"] == "question":
                            passed_questions.add(batch["question_id"])
                        elif delegated:
                            # A referral cannot issue an independent scope receipt.
                            identifiers = ", ".join(sorted(delegated))
                            print(
                                f"{label} delegated questions: {identifiers}.",
                                flush=True,
                            )
                        elif key is not None:
                            passed[key] = plan.manifest["candidate_tree"]
                    except _DocumentationFindingsError as exc:
                        errors.append(f"{label}: {exc}")
                    except ProcessCleanupError as exc:
                        cleanup_failures.append(exc)
                        errors.append(f"{label}: {exc}")
                    except ReviewError as exc:
                        completed_verdicts = False
                        errors.append(f"{label}: {exc}")
                    except (
                        OSError,
                        ValueError,
                        RuntimeError,
                        subprocess.SubprocessError,
                    ) as exc:
                        completed_verdicts = False
                        errors.append(
                            f"{label}: Documentation review could not complete: {exc}"
                        )
            except BaseException as interrupted:
                cancelled.set()
                for future in futures.values():
                    future.cancel()
                executor.shutdown(wait=True, cancel_futures=True)
                # Joining alone hides failures held by the running futures.
                # Preserve the interrupt and report any cleanup/execution error.
                cleanup_errors: list[str] = []
                interrupted_cleanups: list[ProcessCleanupError] = []
                for index, future in futures.items():
                    if future.cancelled():
                        continue
                    error = future.exception()
                    if (
                        error is not None
                        and error is not interrupted
                        and not isinstance(error, _ReviewCancelledError)
                    ):
                        detail = (
                            f"Batch {index}/{len(prompts)}: "
                            f"{type(error).__name__}: {error}"
                        )
                        interrupted.add_note(detail)
                        if isinstance(error, ProcessCleanupError):
                            cleanup_errors.append(detail)
                            interrupted_cleanups.append(error)
                if cleanup_errors:
                    raise ProcessCleanupError(
                        f"{type(interrupted).__name__}: {interrupted}; "
                        "documentation review cleanup unverified:\n"
                        + "\n".join(cleanup_errors),
                        retained_workspaces=(
                            root
                            for failure in interrupted_cleanups
                            for root in failure.retained_workspaces
                        ),
                        interrupted=True,
                    ) from interrupted
                raise
        if cleanup_failures:
            raise ProcessCleanupError(
                "Documentation review cleanup unverified:\n" + "\n".join(errors),
                retained_workspaces=(
                    root
                    for failure in cleanup_failures
                    for root in failure.retained_workspaces
                ),
                interrupted=any(failure.interrupted for failure in cleanup_failures),
            )
        plan.verify()
        if not errors and passed_questions != questions:
            raise ReviewError(
                "A required review question lacks an executed passing verdict."
            )
        if completed_verdicts and reviewer is not None:
            if identify_reviewer() != reviewer:
                raise ReviewError("Documentation reviewer changed during this attempt.")
            history.save(reviewer, passed)
        if errors:
            raise ReviewError("Documentation review failed:\n" + "\n".join(errors))
    except ProcessCleanupError:
        raise
    except ReviewError:
        raise
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise ReviewError(f"Documentation review could not complete: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base")
    parser.add_argument("--tree")
    parser.add_argument("--list-scopes", action="store_true")
    parser.add_argument("--review-series", help=argparse.SUPPRESS)
    parser.add_argument("--receipt-repo", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Print coverage and context sizes; no model, tests or passing receipt",
    )
    parser.add_argument("--timeout-seconds", type=float, default=180)
    parser.add_argument(
        "--max-evidence-bytes",
        type=int,
        default=MAX_EVIDENCE_BYTES,
        help="Limit unique delivered documentation evidence in UTF-8 bytes",
    )
    add_review_arguments(parser)
    args = parser.parse_args()
    if args.list_scopes:
        print(json.dumps(SCOPES, ensure_ascii=False, indent=2))
        return 0
    if args.base is None or args.tree is None:
        parser.error("--base and --tree are required unless --list-scopes is used")
    options = {
        "review_scopes": None
        if args.review_scopes is None
        else tuple(args.review_scopes),
        "review_context": tuple(args.review_context),
        "review_context_for": tuple(args.review_context_for),
        "review_questions": tuple(args.review_question),
        "max_prompt_bytes": args.max_prompt_bytes,
        "max_total_prompt_bytes": args.max_total_prompt_bytes,
    }
    try:
        if args.plan_only:
            plan = prepare_review(
                args.base,
                args.tree,
                repo=args.repo,
                max_evidence_bytes=args.max_evidence_bytes,
                **options,
            )
            print(json.dumps(plan.manifest, ensure_ascii=False, indent=2))
            return 0
        review(
            args.base,
            args.tree,
            repo=args.repo,
            timeout_seconds=args.timeout_seconds,
            review_series=args.review_series,
            receipt_repo=args.receipt_repo,
            max_evidence_bytes=args.max_evidence_bytes,
            **options,
        )
    except ProcessCleanupError as exc:
        return report_cleanup_failure(exc)
    except ReviewError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print("Documentation review passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
