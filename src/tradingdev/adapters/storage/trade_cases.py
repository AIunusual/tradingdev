"""Immutable saved trade-case artifacts, separate from metric observations."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from tradingdev.adapters.storage.filesystem import now_iso, sha256_file
from tradingdev.domain.performance.trade_cases import TradeCaseArtifacts

if TYPE_CHECKING:
    from tradingdev.adapters.storage.filesystem import WorkspacePaths
    from tradingdev.adapters.storage.sqlite import SQLiteStore

_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


class TradeCaseArtifactError(ValueError):
    """A missing, foreign or corrupted saved trade-case artifact."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class TradeCaseStore:
    """Publish one case file per run; read only registered, verified bytes."""

    def __init__(self, workspace: WorkspacePaths, store: SQLiteStore) -> None:
        self._workspace = workspace
        self._store = store

    def path(self, run_id: str) -> Path:
        """Resolve the run's case file without leaving the workspace."""
        if not _RUN_ID.fullmatch(run_id):
            raise TradeCaseArtifactError(
                "trade_case_artifact_invalid", "Invalid run ID"
            )
        path = self._workspace.root
        for part in ("runs", run_id, "trade_cases.json"):
            path /= part
            if path.is_symlink() or not path.resolve().is_relative_to(
                self._workspace.root
            ):
                raise TradeCaseArtifactError(
                    "trade_case_artifact_invalid", "Case path leaves workspace"
                )
        return path

    @staticmethod
    def _encode(artifacts: TradeCaseArtifacts) -> bytes:
        return (
            json.dumps(
                artifacts.model_dump(mode="json"),
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")

    def publish(self, artifacts: TradeCaseArtifacts) -> Path:
        """Create the case file once and register exactly those bytes.

        The caller runs this inside the run's publication guard. A failure here
        leaves no registered reference, and an existing file is never replaced.
        """
        artifacts = TradeCaseArtifacts.model_validate_json(artifacts.model_dump_json())
        run_id = artifacts.run_id
        run = self._store.get_run(run_id)
        if run is None or run.get("manifest_hash") != artifacts.manifest_hash:
            raise TradeCaseArtifactError(
                "trade_case_artifact_invalid",
                "Case evidence identity differs from its run",
            )
        content = self._encode(artifacts)
        path = self.path(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        created = False
        try:
            with NamedTemporaryFile(
                prefix=".trade_cases-", dir=path.parent, delete=False
            ) as stream:
                temporary = Path(stream.name)
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
                created = True
            except FileExistsError:
                if path.read_bytes() != content:
                    raise TradeCaseArtifactError(
                        "trade_case_artifact_invalid",
                        "Existing case artifact has different content",
                    ) from None
            digest = hashlib.sha256(content).hexdigest()
            record = (
                f"{run_id}:trade_cases",
                run_id,
                "trade_cases",
                str(path),
                digest,
            )
            with self._store.connection() as connection:
                existing = connection.execute(
                    "select run_id, artifact_type, path, sha256 from artifacts "
                    "where artifact_id = ?",
                    (record[0],),
                ).fetchone()
                if existing is not None and tuple(existing) != record[1:]:
                    raise TradeCaseArtifactError(
                        "trade_case_artifact_invalid",
                        "Existing case artifact identity differs",
                    )
                connection.execute(
                    "insert into artifacts (artifact_id, run_id, artifact_type, "
                    "path, sha256, metadata, created_at) "
                    "values (?, ?, ?, ?, ?, ?, ?) on conflict(artifact_id) do nothing",
                    (
                        *record,
                        json.dumps(
                            {
                                "schema_version": artifacts.schema_version,
                                "manifest_hash": artifacts.manifest_hash,
                                "scope_count": len(artifacts.scopes),
                            },
                            sort_keys=True,
                        ),
                        now_iso(),
                    ),
                )
        except BaseException:
            if created:
                path.unlink(missing_ok=True)
            raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return path

    def load(self, run_id: str) -> TradeCaseArtifacts:
        """Read the saved case evidence, or state that this run never had any."""
        artifact = self._store.get_artifact(f"{run_id}:trade_cases")
        if artifact is None:
            raise TradeCaseArtifactError(
                "trade_case_artifact_unavailable",
                f"Run has no saved trade-case artifact: {run_id}",
            )
        try:
            run = self._store.get_run(run_id)
            path = self.path(run_id)
            if (
                run is None
                or artifact.get("run_id") != run_id
                or artifact.get("artifact_type") != "trade_cases"
                or artifact.get("path") != str(path)
            ):
                raise ValueError("Artifact does not belong to the requested run")
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != artifact.get("sha256"):
                raise ValueError("Artifact SHA-256 does not match stored metadata")
            artifacts = TradeCaseArtifacts.model_validate_json(content)
            if artifacts.run_id != run_id or artifacts.manifest_hash != run.get(
                "manifest_hash"
            ):
                raise ValueError("Case evidence identity differs from the run")
            return artifacts
        except (OSError, ValueError) as exc:
            raise TradeCaseArtifactError(
                "trade_case_artifact_invalid",
                f"Cannot read valid case artifact: {exc}",
            ) from exc

    def registered(self, run_id: str) -> bool:
        """Report whether a run registered case evidence, without reading it."""
        return self._store.get_artifact(f"{run_id}:trade_cases") is not None

    def verify_registered(self, run_id: str) -> None:
        """A retry may reuse a run only while its registered bytes are intact."""
        for artifact in self._store.list_artifacts(run_id):
            try:
                if sha256_file(Path(artifact["path"])) != artifact.get("sha256"):
                    raise ValueError("SHA-256 differs from the registered artifact")
            except (OSError, TypeError, ValueError) as exc:
                raise TradeCaseArtifactError(
                    "trade_case_artifact_invalid",
                    "Existing artifact is missing or corrupt: "
                    f"{artifact['artifact_id']}",
                ) from exc


__all__ = ["TradeCaseArtifactError", "TradeCaseStore"]
