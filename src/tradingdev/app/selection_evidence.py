"""Read immutable training-search evidence from published optimization runs."""

from typing import TYPE_CHECKING

from tradingdev.adapters.storage.execution_manifests import ExecutionManifestStore
from tradingdev.adapters.storage.performance import (
    PerformanceArtifactError,
    PerformanceStore,
)
from tradingdev.app.contracts.common import DEFAULT_PAGE_LIMIT
from tradingdev.app.contracts.optimization import (
    SelectionEvidencePage,
    SelectionMetric,
    SelectionTrial,
)
from tradingdev.app.pagination import paginate
from tradingdev.domain.optimization.grid_search import finite_metric_value
from tradingdev.domain.optimization.selection import (
    AvailableSelectionEvidence,
    SelectionEvidenceReference,
    UnavailableSelectionEvidence,
)
from tradingdev.domain.performance.artifacts import PerformanceArtifacts
from tradingdev.domain.research_scope import (
    verify_optimization_selection,
    verify_research_scopes,
)

if TYPE_CHECKING:
    from tradingdev.adapters.storage.filesystem import WorkspacePaths
    from tradingdev.adapters.storage.sqlite import SQLiteStore
    from tradingdev.domain.execution import ExecutionManifest
    from tradingdev.domain.optimization.selection import SelectionEvidence
    from tradingdev.domain.performance.artifacts import (
        OptimizationSelection,
        PerformanceBundle,
    )


_MISSING_OBJECTIVES = "Historical search is missing recorded trial objectives"


def _reference(
    manifest: ExecutionManifest, bundle: PerformanceBundle, digest: str
) -> SelectionEvidenceReference:
    return SelectionEvidenceReference(
        run_id=bundle.run_id,
        manifest_hash=manifest.manifest_hash,
        performance_sha256=digest,
        source="trial_ledger"
        if bundle.optimization_selection is not None
        else "verified_historical_bundle",
    )


def describe_verified_selection(
    manifest: ExecutionManifest,
    bundle: PerformanceBundle,
    digest: str,
    scope: str,
    summary: OptimizationSelection | None,
) -> SelectionEvidence | None:
    """Describe the scope's role using the selection verified for these bytes."""
    if summary is None:
        if manifest.optimization is not None:
            return UnavailableSelectionEvidence(reason=_MISSING_OBJECTIVES)
        if bundle.selected_train_scope is not None:
            return UnavailableSelectionEvidence(
                reason="No verified optimization manifest for these scopes"
            )
        return None
    return AvailableSelectionEvidence(
        scope_role=AvailableSelectionEvidence.role_for(scope, summary),
        reference=_reference(manifest, bundle, digest),
        summary=summary,
    )


class PublishedSelectionEvidence:
    """Project one archived search into a ranking summary or a page of values."""

    def __init__(self, workspace: WorkspacePaths, store: SQLiteStore) -> None:
        self._store = store
        self._manifests = ExecutionManifestStore(workspace)
        self._performance = PerformanceStore(workspace, store)

    def describe(
        self,
        manifest: ExecutionManifest,
        bundle: PerformanceBundle,
        digest: str,
        scope: str,
    ) -> SelectionEvidence | None:
        try:
            summary = (
                self._verified_summary(manifest, bundle)
                if manifest.optimization is not None
                else None
            )
        except PerformanceArtifactError as exc:
            return UnavailableSelectionEvidence(reason=str(exc))
        return describe_verified_selection(manifest, bundle, digest, scope, summary)

    def page(
        self,
        run_id: str,
        performance_sha256: str,
        *,
        offset: int = 0,
        limit: int = DEFAULT_PAGE_LIMIT,
    ) -> SelectionEvidencePage:
        run = self._store.get_run(run_id)
        if run is None or not run.get("manifest_hash"):
            raise PerformanceArtifactError(
                "selection_evidence_unavailable",
                f"No published manifest-bound search for {run_id}",
            )
        bundle, digest = self._performance.load_with_hash(run_id)
        if digest != performance_sha256:
            raise PerformanceArtifactError(
                "selection_evidence_mismatch",
                "Performance SHA-256 differs from the ranking reference",
            )
        try:
            manifest = self._manifests.load(run_id, expected_hash=run["manifest_hash"])
        except ValueError as exc:
            raise PerformanceArtifactError(
                "selection_evidence_invalid", str(exc)
            ) from exc
        job = self._store.get_job(str(run["job_id"]))
        if job is not None and job.get("status") != "done":
            raise PerformanceArtifactError(
                "selection_evidence_unavailable",
                f"Optimization job status is {job.get('status')}",
            )
        summary = self._verified_summary(manifest, bundle)
        if summary is None:
            raise PerformanceArtifactError(
                "selection_evidence_unavailable", _MISSING_OBJECTIVES
            )
        metric_ids = tuple(dict.fromkeys((summary.objective, "sharpe_ratio")))

        def project(index: int) -> SelectionTrial:
            scope_id = f"trial/{index}/train"
            scope = bundle.scopes[scope_id]
            unavailable = scope.metadata.get("unavailable")
            metrics = {}
            for name in metric_ids:
                recorded = scope.values.get(name)
                value = finite_metric_value(recorded)
                reason = (
                    unavailable.get(name) if isinstance(unavailable, dict) else None
                )
                if value is not None:
                    reason = None
                elif name not in scope.values:
                    reason = "metric_not_recorded"
                elif recorded is not None:
                    reason = "metric_outside_numeric_range"
                elif not isinstance(reason, str) or not reason:
                    reason = "reason_not_recorded"
                metrics[name] = SelectionMetric(value=value, reason=reason)
            settings = scope.metadata.get("settings")
            providers = scope.metadata.get("providers")
            fallbacks = scope.metadata.get("calculation_fallbacks")
            return SelectionTrial(
                trial_index=index,
                scope=scope_id,
                parameters=scope.parameters,
                metrics=metrics,
                calculation_settings=settings if isinstance(settings, dict) else None,
                provider_versions=providers if isinstance(providers, dict) else None,
                calculation_fallbacks={
                    name: fallbacks[name] for name in metric_ids if name in fallbacks
                }
                if isinstance(fallbacks, dict)
                else None,
            )

        context = bundle.scopes[summary.selected_train_scope].metadata[
            "execution_context"
        ]
        assert isinstance(context, dict)
        return SelectionEvidencePage(
            reference=_reference(manifest, bundle, digest),
            summary=summary,
            training_execution_context=context,
            definitions={
                name: bundle.definitions[name]
                for name in metric_ids
                if name in bundle.definitions
            },
            trials=paginate(
                range(summary.completed), project=project, offset=offset, limit=limit
            ),
        )

    def _verified_summary(
        self, manifest: ExecutionManifest, bundle: PerformanceBundle
    ) -> OptimizationSelection | None:
        search = manifest.optimization
        if search is None:
            raise PerformanceArtifactError(
                "selection_evidence_unavailable", "Run has no optimization manifest"
            )
        if bundle.manifest_hash != manifest.manifest_hash:
            raise PerformanceArtifactError(
                "selection_evidence_invalid", "Performance and manifest hashes differ"
            )
        try:
            if bundle.optimization_selection is None:
                observations = self._performance.load_observations(bundle.run_id)
                PerformanceArtifacts(performance=bundle, observations=observations)
                return verify_research_scopes(manifest, bundle, observations)
            return verify_optimization_selection(manifest, bundle)
        except (TypeError, ValueError) as exc:
            raise PerformanceArtifactError(
                "selection_evidence_invalid",
                f"Search cannot be verified: {exc}",
            ) from exc
