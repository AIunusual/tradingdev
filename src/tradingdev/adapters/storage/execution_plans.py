"""Persist immutable confirmation content and serialize approval transitions."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from filelock import FileLock

from tradingdev.domain.confirmation_cases import CaseEvidence
from tradingdev.domain.execution_plan import ExecutionPlan

if TYPE_CHECKING:
    from collections.abc import Generator

    from tradingdev.adapters.storage.filesystem import WorkspacePaths
    from tradingdev.adapters.storage.sqlite import SQLiteStore
    from tradingdev.domain.execution_plan import PlanState

MAX_CASE_EVIDENCE_BYTES = 512 * 1024
_CASE_FILES = (
    ("confirmation_cases", "cases.json"),
    ("confirmation_cases_html", "cases.html"),
    ("confirmation_cases_text", "cases.txt"),
)


@dataclass(frozen=True)
class CaseFiles:
    """Rendered case deliverables and the availability they advertise."""

    json_text: str
    html: str
    text: str
    available: bool
    case_count: int
    reason: str | None
    message: str


class ExecutionPlanStore:
    """Keep approval state separate from the content the user reviewed."""

    def __init__(self, workspace: WorkspacePaths, store: SQLiteStore) -> None:
        self.workspace = workspace
        self.store = store
        with store.connection() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS execution_plans (
                plan_id TEXT PRIMARY KEY, payload TEXT NOT NULL,
                state TEXT NOT NULL, confirmation_token TEXT,
                job_id TEXT, error TEXT, html_hash TEXT NOT NULL,
                text_hash TEXT NOT NULL)"""
            )

    def directory(self, plan_id: str) -> Path:
        if re.fullmatch(r"[0-9a-f]{32}", plan_id) is None:
            raise ValueError("Invalid execution plan ID")
        path = self.workspace.root
        for part in ("execution_plans", plan_id):
            path = path / part
            if path.is_symlink() or not path.resolve().is_relative_to(
                self.workspace.root
            ):
                raise ValueError("Execution plan path leaves workspace")
        return path

    def publish(
        self,
        plan: ExecutionPlan,
        text: str,
        html: str,
        cases: CaseFiles | None = None,
    ) -> None:
        plan.verify()
        directory = self.directory(plan.plan_id)
        directory.mkdir(parents=True, exist_ok=False)
        try:
            html_path = directory / "confirmation.html"
            html_path.write_text(html, encoding="utf-8")
            (directory / "confirmation.txt").write_text(text, encoding="utf-8")
            html_hash = hashlib.sha256(html.encode()).hexdigest()
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            case_rows = self._write_cases(plan, directory, cases)
            with self.store.connection() as conn:
                conn.execute(
                    "INSERT INTO execution_plans "
                    "(plan_id,payload,state,html_hash,text_hash) VALUES (?,?,?,?,?)",
                    (
                        plan.plan_id,
                        plan.model_dump_json(),
                        "ready",
                        html_hash,
                        text_hash,
                    ),
                )
                conn.execute(
                    "INSERT INTO artifacts "
                    "(artifact_id,run_id,artifact_type,path,sha256,metadata,"
                    "created_at) "
                    "VALUES (?,NULL,?,?,?,?,?)",
                    (
                        f"{plan.plan_id}:confirmation_html",
                        "execution_confirmation",
                        str(html_path),
                        html_hash,
                        json.dumps(
                            {"plan_id": plan.plan_id, "plan_hash": plan.plan_hash}
                        ),
                        plan.created_at.isoformat(),
                    ),
                )
                for row in case_rows:
                    conn.execute(
                        "INSERT INTO artifacts "
                        "(artifact_id,run_id,artifact_type,path,sha256,metadata,"
                        "created_at) "
                        "VALUES (?,NULL,?,?,?,?,?)",
                        row,
                    )
        except BaseException:
            shutil.rmtree(directory)
            raise

    def _write_cases(
        self, plan: ExecutionPlan, directory: Path, cases: CaseFiles | None
    ) -> list[tuple[Any, ...]]:
        """Write bounded case files with exclusive create; never overwrite."""
        if cases is None:
            return []
        payloads = (
            (cases.json_text, "cases.json"),
            (cases.html, "cases.html"),
            (cases.text, "cases.txt"),
        )
        metadata = json.dumps(
            {
                "plan_id": plan.plan_id,
                "plan_hash": plan.plan_hash,
                "available": cases.available,
                "case_count": cases.case_count,
                "reason": cases.reason,
                "message": cases.message,
            }
        )
        rows: list[tuple[Any, ...]] = []
        for (artifact_type, name), (content, expected_name) in zip(
            _CASE_FILES, payloads, strict=True
        ):
            assert name == expected_name
            path = directory / name
            with path.open("xb") as handle:
                handle.write(content.encode("utf-8"))
            rows.append(
                (
                    f"{plan.plan_id}:{artifact_type}",
                    artifact_type,
                    str(path),
                    hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    metadata,
                    plan.created_at.isoformat(),
                )
            )
        return rows

    def case_artifact_rows(self, plan_id: str) -> dict[str, dict[str, Any]] | None:
        """Return registered case deliverables without reading their content."""
        rows: dict[str, dict[str, Any]] = {}
        for artifact_type, _name in _CASE_FILES:
            row = self.store.get_artifact(f"{plan_id}:{artifact_type}")
            if row is not None:
                rows[artifact_type] = row
        if not rows:
            return None
        if len(rows) != len(_CASE_FILES):
            raise ValueError("Saved synthetic case registration is incomplete")
        return rows

    def get_cases(
        self, plan_id: str
    ) -> tuple[CaseEvidence, dict[str, dict[str, Any]]] | None:
        """Read saved cases only when every file still matches its registration."""
        plan, _record = self.get(plan_id)
        directory = self.directory(plan_id)
        rows: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        for artifact_type, name in _CASE_FILES:
            row = self.store.get_artifact(f"{plan_id}:{artifact_type}")
            if row is None:
                missing.append(artifact_type)
                continue
            path = directory / name
            if (
                Path(str(row["path"])) != path
                or path.is_symlink()
                or not path.is_file()
            ):
                raise ValueError("Saved synthetic case differs from its registration")
            with path.open("rb") as handle:
                content = handle.read(MAX_CASE_EVIDENCE_BYTES + 1)
            if len(content) > MAX_CASE_EVIDENCE_BYTES:
                raise ValueError("Saved synthetic case exceeds its size limit")
            if hashlib.sha256(content).hexdigest() != row["sha256"]:
                raise ValueError("Saved synthetic case has changed")
            if artifact_type == "confirmation_cases":
                metadata = row.get("metadata")
                if isinstance(metadata, str):
                    metadata = json.loads(metadata)
                if not isinstance(metadata, dict):
                    raise ValueError("Saved synthetic case metadata is not an object")
            rows[artifact_type] = row
        if not rows:
            return None
        if missing:
            raise ValueError("Saved synthetic case registration is incomplete")
        evidence = CaseEvidence.model_validate_json(
            (directory / "cases.json").read_text(encoding="utf-8")
        )
        evidence.verify_for_manifest(plan.manifest.manifest_hash)
        return evidence, rows

    def get(self, plan_id: str) -> tuple[ExecutionPlan, dict[str, Any]]:
        directory = self.directory(plan_id)
        with self.store.connection() as conn:
            row = conn.execute(
                "SELECT * FROM execution_plans WHERE plan_id=?", (plan_id,)
            ).fetchone()
        if row is None:
            raise LookupError("Execution plan was not found")
        record = dict(row)
        plan = ExecutionPlan.model_validate_json(record["payload"])
        if plan.plan_id != plan_id:
            raise ValueError("Execution plan identity mismatch")
        for name, hash_key in (
            ("confirmation.html", "html_hash"),
            ("confirmation.txt", "text_hash"),
        ):
            path = directory / name
            if (
                path.is_symlink()
                or hashlib.sha256(path.read_bytes()).hexdigest() != record[hash_key]
            ):
                raise ValueError("Saved confirmation document has changed")
        return plan, record

    @contextmanager
    def lock(self, plan_id: str) -> Generator[None]:
        directory = self.directory(plan_id)
        if not directory.is_dir():
            raise LookupError("Execution plan was not found")
        # Retain the lock inode while other processes may have opened it.
        with FileLock(directory / ".approval.lock", timeout=15):
            yield

    def transition(
        self,
        plan_id: str,
        expected: PlanState,
        state: PlanState,
        *,
        token: str | None = None,
        job_id: str | None = None,
        error: str | None = None,
    ) -> None:
        """Call under lock; compare state again before committing the transition."""
        with self.store.connection() as conn:
            changed = conn.execute(
                "UPDATE execution_plans SET state=?,confirmation_token=?,"
                "job_id=?,error=? "
                "WHERE plan_id=? AND state=?",
                (state, token, job_id, error, plan_id, expected),
            ).rowcount
        if changed != 1:
            raise ValueError("Execution plan state changed; inspect the plan again")
