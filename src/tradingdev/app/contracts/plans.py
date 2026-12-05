"""Public review plans and conversation-mediated execution decisions."""

from typing import Literal

from pydantic import Field

from tradingdev.app.contracts.common import ContractModel, ErrorResponse
from tradingdev.domain.execution_plan import PlanState
from tradingdev.domain.preflight import ProgramReceipt
from tradingdev.domain.research_evidence import ParameterBindingTarget  # noqa: TC001
from tradingdev.domain.strategies.capabilities import (
    StrategyExecutionGuidance,  # noqa: TC001 — Pydantic resolves the nested schema.
)

type ExecutionDecision = Literal["approve", "decline", "revise"]


class ConfirmationArtifact(ContractModel):
    """Immutable document identity; storage location is not a delivery link."""

    artifact_id: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    server_path: str = Field(
        description="Server-local HTML path; requires confirmed client file access."
    )
    mime_type: Literal["text/html"] = "text/html"


class CaseArtifact(ContractModel):
    """One bounded synthetic-case deliverable for offline reading."""

    artifact_id: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    server_path: str = Field(
        description="Server-local path; requires confirmed client file access."
    )
    mime_type: Literal["text/html", "text/plain", "application/json"]


class CaseSummary(ContractModel):
    """Availability and deliverables of optional synthetic cases, never approval."""

    available: bool
    reason: str | None = None
    message: str
    case_count: int = Field(default=0, ge=0)
    artifacts: list[CaseArtifact] = Field(default_factory=list)


class PlanResponse(ContractModel):
    success: Literal[True] = True
    plan_id: str
    status: PlanState
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    expires_at: str
    confirmation_summary: str
    confirmation_artifact: ConfirmationArtifact
    preflight: ProgramReceipt
    cases: CaseSummary | None = None
    job_id: str | None = None
    error: str | None = None


class PlanRejected(ErrorResponse):
    required_parameter_paths: list[str] | None = None
    required_parameter_bindings: list[ParameterBindingTarget] | None = None
    execution_guidance: StrategyExecutionGuidance | None = None
    next_tool: Literal["prepare_walk_forward"] | None = None


class PlanStarted(ContractModel):
    success: Literal[True] = True
    plan_id: str
    job_id: str
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    message: str


class CaseWindow(ContractModel):
    """One saved case window; rows stay in the offline deliverable."""

    case_id: str
    label: str
    window_start_index: int = Field(ge=0)
    bar_count: int = Field(ge=1)
    behaviors: list[str]
    untriggered: list[str]


class CaseResponse(ContractModel):
    """Read-only optional case view; it never changes the plan's state."""

    success: Literal[True] = True
    plan_id: str
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: PlanState
    available: bool
    reason: str | None = None
    message: str
    algorithm_version: str | None = None
    stale: bool = False
    disclaimer: str
    case_count: int = Field(default=0, ge=0)
    cases: list[CaseWindow] = Field(default_factory=list)
    artifacts: list[CaseArtifact] = Field(default_factory=list)
