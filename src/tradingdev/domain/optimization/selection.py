"""References from a ranked scope to its run's saved training search."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from tradingdev.domain.performance.artifacts import ArtifactModel, OptimizationSelection


class SelectionEvidenceReference(ArtifactModel):
    run_id: str
    manifest_hash: str
    performance_sha256: str
    source: Literal["trial_ledger", "verified_historical_bundle"]


class AvailableSelectionEvidence(ArtifactModel):
    status: Literal["available"] = "available"
    scope_role: Literal["selected_test", "selected_train", "other_train"]
    reference: SelectionEvidenceReference
    summary: OptimizationSelection

    @staticmethod
    def role_for(
        scope: str, summary: OptimizationSelection
    ) -> Literal["selected_test", "selected_train", "other_train"]:
        if scope == summary.test_scope:
            return "selected_test"
        if scope == summary.selected_train_scope:
            return "selected_train"
        return "other_train"


class UnavailableSelectionEvidence(ArtifactModel):
    status: Literal["unavailable"] = "unavailable"
    reason: str


class SearchPopulation(ArtifactModel):
    """The verified trials that participated in one selection and their coverage.

    This is evidence, not a correlation estimate. ``raw_attempted`` counts
    recorded grid positions, ``available_trials`` those with a finite saved
    Sharpe, and ``comparable_trials`` those whose aligned return series could
    enter an independent-trial estimate. ``excluded_trials`` keeps the reason
    and count for every trial that exists but is not comparable; nothing is
    dropped silently. ``grid_digest`` binds the ordered parameter axes,
    objective, direction and selected scope.

    ``available_trials`` and ``comparable_trials`` are ``None`` when the
    service refused before evaluating any trial (non-Sharpe objective,
    non-maximizing direction or over the trial bound). In that state
    ``excluded_trials["not_evaluated"]`` accounts for every trial; ``None`` is
    not a measured zero, because the saved run can still hold usable Sharpes
    and aligned returns.

    ``coverage`` names what the population does *not* cover: a single recorded
    grid. Manual searches across runs, unrecorded trials and partial searches
    are outside it.
    """

    kind: Literal["single_complete_grid"] = "single_complete_grid"
    run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    selected_train_scope: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    direction: Literal["maximize", "minimize"]
    planned: int = Field(gt=0)
    raw_attempted: int = Field(gt=0)
    completed: int = Field(gt=0)
    objective_available: int = Field(gt=0)
    objective_unavailable: int = Field(ge=0)
    trial_scopes: int = Field(ge=0)
    available_trials: int | None = Field(default=None, ge=0)
    comparable_trials: int | None = Field(default=None, ge=0)
    excluded_trials: dict[str, int] = Field(default_factory=dict)
    parameter_axes: dict[str, int] = Field(default_factory=dict)
    grid_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    coverage: Literal["single_complete_grid_only"] = "single_complete_grid_only"

    @model_validator(mode="after")
    def consistent_counts(self) -> Self:
        """Counts must partition the trial scopes without inventing any."""
        if (
            self.available_trials is not None
            and self.available_trials > self.trial_scopes
        ):
            raise ValueError("Available trials exceed trial scopes")
        if self.comparable_trials is not None:
            if self.available_trials is None:
                raise ValueError("Comparable trials need an available count")
            if self.comparable_trials > self.available_trials:
                raise ValueError("Comparable trials exceed available trials")
            accounted = self.trial_scopes - self.comparable_trials
        else:
            accounted = self.trial_scopes
        if any(count < 1 for count in self.excluded_trials.values()):
            raise ValueError("Excluded trial counts must be positive")
        if any(levels < 1 for levels in self.parameter_axes.values()):
            raise ValueError("Parameter axes need at least one level")
        if sum(self.excluded_trials.values()) != accounted:
            raise ValueError("Excluded trials do not account for every trial")
        return self


type SelectionEvidence = Annotated[
    AvailableSelectionEvidence | UnavailableSelectionEvidence,
    Field(discriminator="status"),
]
