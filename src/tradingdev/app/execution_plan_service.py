"""Prepare reviewable research plans and apply decisions relayed by clients."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tradingdev.adapters.execution.process_runner import ProcessRunner, WorkerHandle
from tradingdev.adapters.presentation.confirmation import (
    render_confirmation_html,
    render_confirmation_summary,
    render_confirmation_text,
)
from tradingdev.adapters.presentation.confirmation_cases import render_case_documents
from tradingdev.adapters.storage.execution_plans import CaseFiles, ExecutionPlanStore
from tradingdev.adapters.storage.submitted_research import SubmittedResearchStore
from tradingdev.app.contracts.plans import (
    CaseArtifact,
    CaseResponse,
    CaseSummary,
    CaseWindow,
    ConfirmationArtifact,
    ExecutionDecision,
    PlanRejected,
    PlanResponse,
    PlanStarted,
)
from tradingdev.app.execution_submission import (
    ExecutionSubmissionService,
)
from tradingdev.app.job_config import bind_strategy_revision
from tradingdev.app.job_store import JobStore
from tradingdev.app.preflight_service import PreflightError, PreflightService
from tradingdev.app.prepared_execution import PreparedComparison, PreparedExecution
from tradingdev.app.research_evidence_service import ResearchEvidenceService
from tradingdev.app.strategy_service import StrategyService
from tradingdev.domain.approved_research import ApprovedResearch
from tradingdev.domain.comparison import ComparisonManifest
from tradingdev.domain.confirmation_cases import (
    CASE_DISCLAIMER,
    CaseAvailability,
    CaseEvidence,
    comparison_case_availability,
    unavailable_case_evidence,
)
from tradingdev.domain.execution_plan import ExecutionPlan
from tradingdev.domain.preflight import ComparisonPreflightReceipt, PreflightReceipt
from tradingdev.domain.presentation.comparison_confirmation import (
    build_comparison_confirmation,
)
from tradingdev.domain.presentation.confirmation import (
    build_confirmation_document,
)
from tradingdev.domain.presentation.confirmation_contract import (
    ConfirmationPresentationError,
)
from tradingdev.domain.presentation.research_confirmation import (
    enrich_research_confirmation,
)
from tradingdev.domain.research_evidence import (
    ParameterBindingTarget,
    ResearchEvidenceBindingError,
)

if TYPE_CHECKING:
    from tradingdev.adapters.storage.filesystem import WorkspacePaths
    from tradingdev.domain.execution import ExecutionManifest
    from tradingdev.domain.preflight import PreflightRequest


class PlanOperationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ConfirmationChallenge:
    """Internal reservation binding a submission to one immutable plan."""

    plan: ExecutionPlan
    token: str


class ExecutionPlanService:
    """Share preparation and immutable content across client adapters."""

    def __init__(
        self,
        workspace: WorkspacePaths,
        *,
        job_store: JobStore | None = None,
        preflight: PreflightService | None = None,
        process_runner: ProcessRunner | None = None,
    ) -> None:
        self.workspace = workspace
        self.jobs = job_store or JobStore(workspace=workspace)
        self.plans = ExecutionPlanStore(workspace, self.jobs.store)
        self.preflight = preflight or PreflightService(workspace)
        self.evidence = ResearchEvidenceService(workspace)
        self.submission = ExecutionSubmissionService(
            self.jobs, process_runner or ProcessRunner(workspace=workspace)
        )
        self.strategies = StrategyService(workspace, store=self.jobs.store)

    def prepare(
        self, request: PreflightRequest, evidence_id: str
    ) -> PlanResponse | PlanRejected:
        """Return a ready document after bounded program checks, without market data."""
        try:
            record = self.evidence.load(evidence_id)
        except (OSError, ValueError) as exc:
            return PlanRejected(
                success=False, code="research_evidence_invalid", error=str(exc)
            )
        try:
            checked = self.preflight.prepare(request)
            plan_id = uuid4().hex
            manifest = checked.prepared.manifest
            research_evidence = ApprovedResearch.create(record, manifest)
            SubmittedResearchStore.validate_publication_size(
                manifest, research_evidence
            )
            presentation = research_evidence.research.record.draft.presentation
            case_files: CaseFiles | None = None
            if isinstance(manifest, ComparisonManifest):
                if not isinstance(checked.receipt, ComparisonPreflightReceipt):
                    raise ValueError(
                        "Comparison requires every candidate's program receipt"
                    )
                document = build_comparison_confirmation(
                    manifest, presentation, checked.receipt, plan_id=plan_id
                )
            else:
                if not isinstance(checked.receipt, PreflightReceipt):
                    raise ValueError("Single execution requires its program receipt")
                availability, case_files = self._case_documents(manifest, checked.cases)
                document = build_confirmation_document(
                    manifest,
                    presentation,
                    checked.receipt,
                    plan_id=plan_id,
                    cases=availability,
                )
            document = enrich_research_confirmation(
                document, research_evidence.research
            )
            created = datetime.now(UTC)
            payload = {
                "schema_version": 3,
                "plan_id": plan_id,
                "manifest": manifest.model_dump(mode="json"),
                "original_config_path": str(checked.prepared.original_config_path),
                "preflight": checked.receipt.model_dump(mode="json"),
                "research_evidence": research_evidence.model_dump(mode="json"),
                "document": document.model_dump(mode="json"),
                "created_at": created.isoformat().replace("+00:00", "Z"),
                "expires_at": (created + timedelta(hours=1))
                .isoformat()
                .replace("+00:00", "Z"),
            }
            plan = ExecutionPlan.model_validate(
                {**payload, "plan_hash": ExecutionPlan.digest(payload)}
            )
            text = render_confirmation_text(document)
            self.plans.publish(
                plan, text, render_confirmation_html(document), case_files
            )
            return self.get(plan.plan_id)
        except ResearchEvidenceBindingError as exc:
            return PlanRejected(
                success=False,
                code="research_evidence_binding_invalid",
                error=str(exc),
                required_parameter_paths=exc.required_parameter_paths,
                required_parameter_bindings=[
                    ParameterBindingTarget.model_validate(target)
                    for target in exc.required_parameter_bindings
                ],
            )
        except ConfirmationPresentationError as exc:
            return PlanRejected(
                success=False,
                code="invalid_confirmation_presentation",
                error=str(exc),
                required_parameter_paths=exc.required_parameter_paths,
            )
        except PreflightError as exc:
            return PlanRejected(
                success=False,
                code=exc.code,
                error=str(exc),
                execution_guidance=exc.execution_guidance,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            return PlanRejected(
                success=False, code="plan_preparation_failed", error=str(exc)
            )

    def get(self, plan_id: str) -> PlanResponse | PlanRejected:
        try:
            plan, record = self.plans.get(plan_id)
            return self._response(plan, record)
        except (LookupError, OSError, ValueError, sqlite3.Error) as exc:
            return self._rejected(exc)

    def begin_confirmation(self, plan_id: str) -> ConfirmationChallenge | PlanStarted:
        """Reserve a submission after the client relays the user's approval."""
        with self.plans.lock(plan_id):
            plan, record = self.plans.get(plan_id)
            if record["state"] == "submitted":
                return self._started(plan, record["job_id"])
            if record["state"] == "submitting":
                job = self._bound_job(plan)
                if job is None or WorkerHandle.from_job(job) is None:
                    raise PlanOperationError(
                        "submission_incomplete",
                        "尚無完整的工作啟動紀錄；請查詢計畫與工作狀態，"
                        "不會再次啟動工作。",
                    )
                return self._record_submission(plan)
            if record["state"] != "ready":
                raise PlanOperationError(
                    "plan_not_ready",
                    "此計畫正在等待確認、已取消或執行失敗，請查看計畫狀態。",
                )
            self._verify_ready(plan)
            token = uuid4().hex
            self.plans.transition(
                plan_id, "ready", "awaiting_confirmation", token=token
            )
            return ConfirmationChallenge(plan, token)

    def decide(
        self, plan_id: str, *, decision: ExecutionDecision
    ) -> PlanStarted | PlanRejected:
        """Apply the client's report of the user's explicit conversation decision.

        The caller must collect that decision after presenting the saved HTML.
        This service validates the plan, not the human origin of the decision.
        """
        if decision not in {"approve", "decline", "revise"}:
            return PlanRejected(
                success=False,
                code="invalid_execution_decision",
                error="不支援的確認決策。",
            )
        if decision != "approve":
            cancelled = self.cancel(plan_id)
            if isinstance(cancelled, PlanRejected):
                return cancelled
            return PlanRejected(
                success=False,
                code="confirmation_adjustment_requested"
                if decision == "revise"
                else "confirmation_declined",
                error=(
                    "使用者要求修改設定，原計畫已取消，正式回測未啟動。"
                    "請收集修改內容，重新準備、檢查程式並等待使用者確認新計畫。"
                    if decision == "revise"
                    else "使用者未同意，計畫已取消，正式回測未啟動。"
                ),
            )
        try:
            challenge = self.begin_confirmation(plan_id)
            if isinstance(challenge, PlanStarted):
                return challenge
            return self.finish_confirmation(challenge, accepted=True)
        except (LookupError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            return self._rejected(exc)

    def finish_confirmation(
        self, challenge: ConfirmationChallenge, *, accepted: bool
    ) -> PlanStarted | PlanRejected:
        """Complete one reservation, checking it still names the same ready plan."""
        plan_id = challenge.plan.plan_id
        try:
            with self.plans.lock(plan_id):
                plan, record = self.plans.get(plan_id)
                if (
                    record["state"] != "awaiting_confirmation"
                    or record["confirmation_token"] != challenge.token
                    or plan.plan_hash != challenge.plan.plan_hash
                ):
                    raise PlanOperationError(
                        "confirmation_stale", "確認已失效，未啟動新的工作。"
                    )
                if not accepted:
                    self.plans.transition(plan_id, "awaiting_confirmation", "cancelled")
                    return PlanRejected(
                        success=False,
                        code="confirmation_declined",
                        error="使用者未同意，正式回測未啟動。",
                    )
                try:
                    self._verify_ready(plan)
                except (OSError, ValueError, RuntimeError) as exc:
                    self.plans.transition(
                        plan_id, "awaiting_confirmation", "failed", error=str(exc)
                    )
                    raise
                self.plans.transition(plan_id, "awaiting_confirmation", "submitting")
                try:
                    if isinstance(plan.manifest, ComparisonManifest):
                        if not isinstance(plan.preflight, ComparisonPreflightReceipt):
                            raise ValueError("Comparison requires candidate receipts")
                        prepared = PreparedComparison(
                            plan.manifest,
                            Path(plan.original_config_path),
                            {
                                checked.candidate_id: tuple(
                                    checked.receipt.synthetic_fixture_rows
                                )
                                for checked in plan.preflight.candidates
                            },
                            research_evidence=plan.research_evidence,
                        )
                        self.submission.submit(prepared, job_id=plan_id)
                    else:
                        self.submission.submit(
                            PreparedExecution(
                                plan.manifest,
                                Path(plan.original_config_path),
                                research_evidence=plan.research_evidence,
                            ),
                            job_id=plan_id,
                        )
                except BaseException as exc:
                    self.plans.transition(
                        plan_id, "submitting", "failed", error=str(exc)
                    )
                    raise
                return self._record_submission(plan)
        except (LookupError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            return self._rejected(exc)

    def abandon_confirmation(self, challenge: ConfirmationChallenge) -> None:
        """Release an unused reservation without authorizing execution."""
        with self.plans.lock(challenge.plan.plan_id):
            _plan, record = self.plans.get(challenge.plan.plan_id)
            if (
                record["state"] == "awaiting_confirmation"
                and record["confirmation_token"] == challenge.token
            ):
                self.plans.transition(
                    challenge.plan.plan_id, "awaiting_confirmation", "ready"
                )

    def cancel(self, plan_id: str) -> PlanResponse | PlanRejected:
        try:
            with self.plans.lock(plan_id):
                plan, record = self.plans.get(plan_id)
                if record["state"] in {"ready", "awaiting_confirmation"}:
                    self.plans.transition(plan_id, record["state"], "cancelled")
                elif record["state"] != "cancelled":
                    raise PlanOperationError(
                        "plan_not_cancellable", "已啟動的工作請使用取消工作功能。"
                    )
            return self.get(plan_id)
        except (LookupError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            return self._rejected(exc)

    def _verify_ready(self, plan: ExecutionPlan) -> None:
        plan.verify()
        plan.research_evidence.verify_current_policy(plan.manifest)
        if datetime.now(UTC) >= plan.expires_at:
            raise PlanOperationError(
                "plan_expired", "計畫已過期，請重新準備與檢查程式。"
            )
        manifests = (
            [candidate.manifest for candidate in plan.manifest.candidates]
            if isinstance(plan.manifest, ComparisonManifest)
            else [plan.manifest]
        )
        for manifest in manifests:
            config = manifest.config_for_execution()
            strategy = config["strategy"]
            selected = self.strategies.resolve_executable(
                strategy["id"], strategy.get("revision_id")
            )
            bind_strategy_revision(config, selected)

    def get_cases(self, plan_id: str) -> CaseResponse | PlanRejected:
        """Read saved synthetic cases without changing plan state or approval."""
        try:
            plan, record = self.plans.get(plan_id)
            loaded = self.plans.get_cases(plan_id)
        except (LookupError, OSError, ValueError, sqlite3.Error) as exc:
            return self._rejected(exc)
        if loaded is None:
            if isinstance(plan.manifest, ComparisonManifest):
                availability = comparison_case_availability()
                return CaseResponse(
                    plan_id=plan.plan_id,
                    manifest_hash=plan.manifest.manifest_hash,
                    status=record["state"],
                    available=False,
                    reason=availability.reason,
                    message=availability.message,
                    disclaimer=CASE_DISCLAIMER,
                )
            return CaseResponse(
                plan_id=plan.plan_id,
                manifest_hash=plan.manifest.manifest_hash,
                status=record["state"],
                available=False,
                reason="cases_not_saved",
                message="此計畫沒有保存的合成案例；仍可閱讀確認單並繼續確認。",
                disclaimer=CASE_DISCLAIMER,
            )
        evidence, rows = loaded
        availability = evidence.availability
        return CaseResponse(
            plan_id=plan.plan_id,
            manifest_hash=plan.manifest.manifest_hash,
            status=record["state"],
            available=availability.available,
            reason=availability.reason,
            message=availability.message,
            algorithm_version=evidence.binding.algorithm_version,
            stale=evidence.stale,
            disclaimer=evidence.disclaimer,
            case_count=availability.case_count,
            cases=[
                CaseWindow(
                    case_id=case.case_id,
                    label=case.label,
                    window_start_index=case.window_start_index,
                    bar_count=len(case.bars),
                    behaviors=list(case.behaviors),
                    untriggered=list(case.untriggered),
                )
                for case in evidence.cases
            ],
            artifacts=self._case_artifacts(rows),
        )

    @staticmethod
    def _case_documents(
        manifest: ExecutionManifest, cases: CaseEvidence | None
    ) -> tuple[CaseAvailability, CaseFiles]:
        """Render bounded cases, degrading to an explicit reason instead of failing."""
        evidence = (
            cases
            if cases is not None
            else unavailable_case_evidence(
                manifest,
                code="synthetic_signals_unavailable",
                message=(
                    "這次準備沒有回傳合成訊號，因此不提供案例；"
                    "仍可閱讀設定與程式檢查結果並繼續確認。"
                ),
            )
        )
        try:
            documents = render_case_documents(evidence)
        except (OSError, ValueError) as exc:
            evidence = unavailable_case_evidence(
                manifest,
                code="case_render_failed",
                message=(
                    "合成案例無法產生交付內容，因此不提供；仍可閱讀設定與程式檢查結果"
                    f"並繼續確認。原因：{exc}"
                ),
            )
            documents = render_case_documents(evidence)
        availability = evidence.availability
        return availability, CaseFiles(
            json_text=documents.json_text,
            html=documents.html,
            text=documents.text,
            available=availability.available,
            case_count=availability.case_count,
            reason=availability.reason,
            message=availability.message,
        )

    def _case_summary(self, plan_id: str) -> CaseSummary | None:
        """Summarize optional case state without changing the plan result.

        Case integrity is reported inside the summary so cancellation, lookup
        and a relayed decision keep their authoritative plan response. The
        dedicated get_cases path still rejects damaged evidence.
        """
        try:
            rows = self.plans.case_artifact_rows(plan_id)
            if rows is None:
                return None
            metadata = rows["confirmation_cases"].get("metadata")
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            if not isinstance(metadata, dict):
                raise ValueError("Saved synthetic case metadata is not an object")
            return CaseSummary(
                available=bool(metadata.get("available")),
                reason=metadata.get("reason"),
                message=str(metadata.get("message") or ""),
                case_count=int(metadata.get("case_count") or 0),
                artifacts=self._case_artifacts(rows),
            )
        except (LookupError, OSError, ValueError, TypeError, sqlite3.Error) as exc:
            return CaseSummary(
                available=False,
                reason="case_integrity_failed",
                message=f"合成案例資料無法讀取：{exc}"[:600],
            )

    @staticmethod
    def _case_artifacts(rows: dict[str, dict[str, Any]]) -> list[CaseArtifact]:
        mime_types = {
            "confirmation_cases": "application/json",
            "confirmation_cases_html": "text/html",
            "confirmation_cases_text": "text/plain",
        }
        return [
            CaseArtifact(
                artifact_id=str(rows[kind]["artifact_id"]),
                sha256=str(rows[kind]["sha256"]),
                server_path=str(rows[kind]["path"]),
                mime_type=mime_types[kind],
            )
            for kind in mime_types
            if kind in rows
        ]

    def _response(self, plan: ExecutionPlan, record: dict[str, Any]) -> PlanResponse:
        job_id = record.get("job_id")
        if job_id is None and record["state"] in {"submitting", "failed"}:
            job = self._bound_job(plan)
            if job is not None:
                job_id = plan.plan_id
        html_path = str(self.plans.directory(plan.plan_id) / "confirmation.html")
        config = (
            plan.manifest.common_config()
            if isinstance(plan.manifest, ComparisonManifest)
            else plan.manifest.config_copy()
        )
        return PlanResponse(
            plan_id=plan.plan_id,
            status=record["state"],
            manifest_hash=plan.manifest.manifest_hash,
            expires_at=plan.expires_at.isoformat(),
            confirmation_summary=render_confirmation_summary(
                plan.document, mode=config["backtest"]["mode"]
            ),
            confirmation_artifact=ConfirmationArtifact(
                artifact_id=f"{plan.plan_id}:confirmation_html",
                sha256=record["html_hash"],
                server_path=html_path,
            ),
            preflight=plan.preflight,
            cases=self._case_summary(plan.plan_id),
            job_id=job_id,
            error=record.get("error"),
        )

    def _bound_job(self, plan: ExecutionPlan) -> dict[str, Any] | None:
        """Recover only the deterministic job with this plan's exact manifest."""
        job = self.jobs.get_job(plan.plan_id)
        if job is not None:
            self.jobs.load_manifest(plan.plan_id).verify(
                expected_hash=plan.manifest.manifest_hash
            )
        return job

    def _record_submission(self, plan: ExecutionPlan) -> PlanStarted:
        """A failed final status write must not hide an already launched job."""
        started = self._started(plan, plan.plan_id)
        try:
            self.plans.transition(
                plan.plan_id, "submitting", "submitted", job_id=plan.plan_id
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            return started.model_copy(
                update={
                    "message": (
                        "工作已提交，但確認計畫的最終狀態尚未寫入。"
                        f"請以回傳的工作識別查詢進度；重試不會重複執行。原因：{exc}"
                    )
                }
            )
        return started

    def _started(self, plan: ExecutionPlan, job_id: str) -> PlanStarted:
        manifest = self.jobs.load_manifest(job_id)
        manifest.verify(expected_hash=plan.manifest.manifest_hash)
        return PlanStarted(
            plan_id=plan.plan_id,
            job_id=job_id,
            manifest_hash=manifest.manifest_hash,
            message="已依使用者確認的設定提交工作；可查詢工作狀態。",
        )

    @staticmethod
    def _rejected(exc: Exception) -> PlanRejected:
        return PlanRejected(
            success=False,
            code=exc.code
            if isinstance(exc, PlanOperationError)
            else "execution_plan_invalid",
            error=str(exc),
        )
