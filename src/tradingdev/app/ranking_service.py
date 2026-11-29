"""Rank saved backtest scopes by the metrics their run already recorded.

Ranking reads; it never recomputes. The values come from the performance bundle the
user's own development run saved, the direction and unit come from the metric
catalogue, and the trading conditions come from the execution manifest that was
published with that run. A run whose numbers or conditions cannot be read is
reported as skipped with the reason, never re-run and never zero-filled.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from tradingdev.adapters.storage.execution_manifests import ExecutionManifestStore
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.adapters.storage.performance import (
    PerformanceArtifactError,
    PerformanceStore,
)
from tradingdev.adapters.storage.sqlite import get_sqlite_store
from tradingdev.app.representative_service import (
    RepresentativeService,
    RepresentativeSourceError,
)
from tradingdev.app.rolling_trace_summary import query_metadata
from tradingdev.app.selection_evidence import PublishedSelectionEvidence
from tradingdev.domain.backtest.schemas import BacktestConfig
from tradingdev.domain.execution import ManifestError
from tradingdev.domain.optimization.selection import UnavailableSelectionEvidence
from tradingdev.domain.performance.artifacts import MetricDefinitionSnapshot
from tradingdev.domain.performance.catalog import METRIC_CATALOG
from tradingdev.domain.ranking import Candidate, MetricDefinition, rank_candidates
from tradingdev.domain.representatives import (
    RepresentativeBinding,
    RepresentativeRecord,
    RepresentativeRef,
    RepresentativeSelections,
)
from tradingdev.domain.run_candidates import (
    RunCandidate,
    build_run_candidate,
    to_ranking_candidate,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tradingdev.adapters.storage.sqlite import SQLiteStore
    from tradingdev.app.ml_service import MLService
    from tradingdev.domain.ml.report import SignalRanking
    from tradingdev.domain.optimization.selection import SelectionEvidence


def _run_details(candidate: RunCandidate) -> dict[str, Any]:
    result = {
        "run_id": candidate.run_id,
        "scope": candidate.scope,
        "strategy_id": candidate.strategy_id,
        "revision_id": candidate.revision_id,
        "parameters": dict(candidate.parameters),
        "metadata": dict(candidate.metadata),
        "conditions": asdict(candidate.conditions),
        "metric_source": candidate.metric_source,
        "selection_evidence": candidate.selection_evidence.model_dump(mode="json")
        if candidate.selection_evidence is not None
        else None,
    }
    if candidate.representative is not None:
        result["representative"] = candidate.representative.model_dump(mode="json")
    return result


class _MetricDefinitionMismatchError(ValueError):
    """A saved value cannot be compared under the current metric definition."""


def _check_definition(
    run_id: str, scope: str, name: str, recorded: MetricDefinitionSnapshot
) -> None:
    current = MetricDefinitionSnapshot.model_validate(
        asdict(METRIC_CATALOG[name])
    ).model_dump()
    original = recorded.model_dump()
    differences = [key for key, value in current.items() if original.get(key) != value]
    if differences:
        raise _MetricDefinitionMismatchError(
            f"{run_id} {scope}: recorded metric definition differs "
            f"from the current catalog: {', '.join(differences)}"
        )


_RUN_PREFIX = "run."

MAX_SIGNAL_SELECTION = 50


class RankingSelectionError(ValueError):
    """An explicit candidate selection cannot be ranked.

    ``code`` is stable enough for a caller to translate into its own public
    error contract; the message stays safe to show to a client.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _split_metric(metric: str) -> tuple[str, str]:
    """Return the caller's explicit source and nonempty catalogue ID."""
    if isinstance(metric, str):
        source, _, name = metric.partition(".")
        if source in {"signal", "run"} and name:
            return source, name
    raise ValueError(
        "metric must be 'signal.<metric>' or 'run.<metric>'; got "
        f"{metric!r}. Use signal.<metric> with filters for saved signal "
        "evaluations (ids, directions and units in "
        "get_ml_contract.ranking.sources), or run.<metric> with runs for saved "
        "backtest scopes (ids in get_metric_catalog, prefixed with run.)."
    )


def _duplicate_error(message: str) -> dict[str, Any]:
    """Refuse a selection that names the same measurement twice.

    Ranking the same scope twice would return two identical rows, which reads as
    a comparison of two candidates. ``compare_runs`` already refuses this, and the
    two surfaces must agree on what a duplicate is.
    """
    return {"success": False, "code": "duplicate_selections", "error": message}


def resolve_metric(metric: str) -> MetricDefinition:
    """Resolve a source-qualified backtest metric id to its direction and unit.

    Signal evaluations and saved backtests have separate metric catalogues.
    """
    if not metric.startswith(_RUN_PREFIX):
        raise ValueError(
            f"backtest ranking needs a 'run.' metric id, not {metric!r}; "
            "use rank_candidates with a signal.<metric> for recorded evaluations"
        )
    name = metric[len(_RUN_PREFIX) :]
    definition = METRIC_CATALOG.get(name)
    if definition is None:
        raise ValueError(f"unknown backtest metric: {name}")
    if definition.optimization_direction is None:
        raise ValueError(
            f"metric '{name}' has no optimisation direction and cannot rank candidates"
        )
    return MetricDefinition(
        name=metric,
        direction=definition.optimization_direction,
        unit=definition.unit,
    )


class RankingService:
    """Order saved backtest scopes without recomputing anything."""

    def __init__(
        self,
        *,
        workspace: WorkspacePaths | None = None,
        store: SQLiteStore | None = None,
        ml_service: MLService | None = None,
    ) -> None:
        self._workspace = workspace or WorkspacePaths()
        self._workspace.ensure()
        self._store = store or get_sqlite_store(self._workspace)
        self._performance = PerformanceStore(self._workspace, self._store)
        self._selection = PublishedSelectionEvidence(self._workspace, self._store)
        self._representatives = RepresentativeService(self._workspace, self._store)
        self._ml = ml_service

    def rank_candidates(
        self,
        metric: str,
        *,
        runs: Sequence[tuple[str, str | None]] | None = None,
        representatives: Sequence[RepresentativeRef] | None = None,
        dataset_id: str | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
        horizon: int | None = None,
        feature_set: str | None = None,
        family: str | None = None,
        offset: int = 0,
        limit: int = 20,
        allow_mixed: bool = False,
        allow_parameter_axes: bool = False,
        require_verified_baseline: bool = False,
    ) -> dict[str, Any]:
        """Rank one source, chosen by the metric id's prefix.

        ``signal.`` reads recorded evaluations and selects them with filters;
        ``run.`` reads saved scopes selected by run/scope pairs or by explicit
        representative versions. The two metric sources
        cannot share a table because they do not share a metric definition, so
        arguments belonging to the other source are refused rather than ignored:
        a half-filled table would look like a ranking of two things.

        Both sources page with ``offset``/``limit``. A backtest selection is named
        explicitly and is usually small, so its page is normally the whole list.
        """
        source, name = _split_metric(metric)
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100")
        filters = (dataset_id, symbol, timeframe, horizon, feature_set, family)
        if source == "signal":
            if runs is not None or representatives is not None:
                raise ValueError(
                    "signal ranking selects recorded evaluations with filters, "
                    "not run selections"
                )
            if self._ml is None:
                raise RuntimeError(
                    "signal ranking requires an ML service; construct RankingService "
                    "with ml_service="
                )
            result = self._ml.rank_signal_candidates(
                name,
                dataset_id=dataset_id,
                symbol=symbol,
                timeframe=timeframe,
                horizon=horizon,
                feature_set=feature_set,
                family=family,
                offset=offset,
                limit=limit,
                allow_mixed=allow_mixed,
                allow_parameter_axes=allow_parameter_axes,
                require_verified_baseline=require_verified_baseline,
            )
            result["metric"] = metric
            return result
        if (
            any(value is not None for value in filters)
            or allow_parameter_axes
            or allow_mixed
            or require_verified_baseline
        ):
            raise ValueError(
                "backtest ranking selects saved scopes with runs, not signal filters"
            )
        if runs is not None and representatives is not None:
            raise ValueError(
                "Use either explicit runs or representative versions, not both"
            )
        if not runs and representatives is None:
            raise ValueError("backtest ranking requires at least one run selection")
        result = self.rank_run_scopes(
            metric, runs or (), representatives=representatives
        )
        if result.get("success") is False:
            return result
        ranked = result["ranked"]
        skipped = result["skipped"]
        total = max(len(ranked), len(skipped))
        if offset > total:
            raise ValueError(f"offset exceeds ranked row count ({total})")
        end = min(offset + limit, total)
        return {
            "success": True,
            "metric": result["metric"],
            "direction": result["direction"],
            "source": "run",
            "n_candidates": len(ranked) + len(skipped),
            "n_ranked": len(ranked),
            "n_skipped": len(skipped),
            "offset": offset,
            "limit": limit,
            "next_offset": end if end < total else None,
            "ranked": [{**row, "source": "run"} for row in ranked[offset:end]],
            "skipped": [{**row, "source": "run"} for row in skipped[offset:end]],
            "caveats": result["caveats"],
        }

    def rank_signal_entries(
        self,
        entry_ids: Sequence[str],
        metric: str,
        *,
        allow_parameter_axes: bool = False,
        allow_mixed: bool = False,
        require_verified_baseline: bool = False,
    ) -> SignalRanking:
        """Rank one explicitly selected, complete set of saved signal entries.

        This is the report-facing entry point. The selection is loaded and
        ranked in one service call, so the returned rows and their evidence
        come from the same read. Pages belong to the MCP surface only.
        """
        if self._ml is None:
            raise RuntimeError(
                "signal ranking requires an ML service; construct RankingService "
                "with ml_service="
            )
        return self._ml.rank_signal_entries(
            entry_ids,
            metric,
            allow_parameter_axes=allow_parameter_axes,
            allow_mixed=allow_mixed,
            require_verified_baseline=require_verified_baseline,
        )

    def rank_run_scopes(
        self,
        metric: str,
        selections: Sequence[tuple[str, str | None]] = (),
        *,
        representatives: Sequence[RepresentativeRef] | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Rank run/scope pairs or pinned representative versions by one stored metric.

        Each pair is one candidate, so several parameter sets of a single run can be
        compared side by side. A null scope selects that run's default. A pair whose
        run, bundle, manifest or trading conditions cannot be read is skipped with
        that reason; the rest are ranked.
        """
        definition = resolve_metric(metric)
        if representatives is not None and selections:
            raise ValueError(
                "Use either unsaved runs or representative versions, not both"
            )
        refs = (
            TypeAdapter(RepresentativeSelections).validate_python(representatives)
            if representatives is not None
            else []
        )
        if len({(r.representative_id, r.version) for r in refs}) != len(refs):
            return _duplicate_error("duplicate representative version selection")
        requested: set[tuple[str, str | None]] = set()
        for run_id, scope in selections:
            if (run_id, scope) in requested:
                return _duplicate_error(
                    f"duplicate selection: {run_id} scope {scope or 'default'}"
                )
            requested.add((run_id, scope))
        candidates = []
        skipped: list[dict[str, Any]] = []
        resolved_pairs: list[tuple[str, str]] = []
        for run_id, scope in selections:
            try:
                candidate = self._load_candidate(run_id, scope, metric)
            except ValueError as exc:
                skipped.append(
                    {
                        "candidate_id": f"run:{run_id}#{scope or 'default'}",
                        "reason": str(exc),
                    }
                )
                continue
            candidates.append(candidate)
            resolved_pairs.append((candidate.payload.run_id, candidate.payload.scope))

        for ref in refs:
            record = None
            source_available = False
            evidence = None
            try:
                resolved = self._representatives.resolve(
                    ref.representative_id, ref.version
                )
                record = resolved.record
                source_available = True
                resolved_pairs.append((record.snapshot.run_id, record.snapshot.scope))
                evidence = resolved.selection_evidence
                selected = record.snapshot.performance
                name = metric[len(_RUN_PREFIX) :]
                if name in selected.values:
                    _check_definition(
                        record.snapshot.run_id,
                        record.snapshot.scope,
                        name,
                        record.snapshot.definitions[name],
                    )
                payload = self._representative_candidate(record, evidence)
                candidates.append(
                    to_ranking_candidate(
                        payload, selected.model_dump(mode="json")["values"]
                    )
                )
            except (ValueError, OSError, sqlite3.Error) as exc:
                if isinstance(exc, RepresentativeSourceError):
                    record = exc.record
                    evidence = record.snapshot.selection_evidence
                    if (
                        evidence is None
                        and record.snapshot.manifest.optimization is not None
                    ):
                        evidence = UnavailableSelectionEvidence(
                            reason="Search evidence was not recorded in this version"
                        )
                details: dict[str, Any] = (
                    _run_details(self._representative_candidate(record, evidence))
                    if record is not None
                    else {"representative": ref.model_dump(mode="json")}
                )
                if isinstance(exc, _MetricDefinitionMismatchError):
                    details["metric_unavailable_reason"] = str(exc)
                skipped.append(
                    {
                        "candidate_id": (
                            f"representative:{ref.representative_id}@{ref.version}"
                        ),
                        **details,
                        "source_available": source_available,
                        "reason": str(exc),
                    }
                )

        # An omitted scope is resolved by the run itself, so (alpha, None) and
        # (alpha, "full") can be the same measurement while looking different.
        # The check runs on resolved pairs, not on what the caller typed.
        seen_resolved: set[tuple[str, str]] = set()
        for pair in resolved_pairs:
            if pair in seen_resolved:
                return _duplicate_error(
                    f"duplicate selection: {pair[0]} scope {pair[1]} was selected twice"
                )
            seen_resolved.add(pair)

        result = rank_candidates(candidates, definition, top_k=top_k)
        return {
            "success": True,
            "metric": result.metric,
            "direction": result.direction,
            "unit": definition.unit,
            "ranked_total": result.ranked_total,
            "ranked": [
                {
                    "rank": item.rank,
                    "tied": item.tied,
                    "value": item.value,
                    **_run_details(item.candidate.payload),
                }
                for item in result.ranked
            ],
            "skipped": [
                {
                    "candidate_id": item.candidate.candidate_id,
                    "run_id": item.candidate.payload.run_id,
                    "scope": item.candidate.payload.scope,
                    "reason": item.reason,
                    **self._skipped_representative(item.candidate.payload, metric),
                }
                for item in result.skipped
            ]
            + skipped,
            "caveats": [
                *result.caveats,
                "Ranking is conditional on each scope's saved metadata, including "
                "provider versions, settings and observation periods; it does not "
                "establish a controlled comparison. Conditions describe the run's "
                "submitted period, not each scope's observed period.",
                *(
                    [
                        "Representative selection records inclusion in comparison, not "
                        "verified holdout status or evidence of strategy validity. "
                        "Newer or higher-scoring experiments never replace "
                        "a selected version."
                    ]
                    if refs
                    else []
                ),
            ],
        }

    @staticmethod
    def _representative_candidate(
        record: RepresentativeRecord, evidence: SelectionEvidence | None = None
    ) -> RunCandidate:
        snapshot = record.snapshot
        backtest = BacktestConfig.model_validate(snapshot.manifest.config["backtest"])
        return build_run_candidate(
            run_id=snapshot.run_id,
            scope=snapshot.scope,
            strategy_id=snapshot.strategy_id,
            revision_id=snapshot.revision_id or "",
            parameters=snapshot.effective_parameters,
            metadata=snapshot.performance.metadata,
            symbol=backtest.symbol,
            timeframe=backtest.timeframe,
            start_date=backtest.start_date.isoformat(),
            end_date=backtest.end_date.isoformat(),
            fees=backtest.fees,
            slippage=backtest.slippage,
            metric_source="bundle",
            selection_evidence=evidence,
            representative=RepresentativeBinding.from_record(record),
        )

    @staticmethod
    def _skipped_representative(candidate: RunCandidate, metric: str) -> dict[str, Any]:
        if candidate.representative is None:
            return {}
        unavailable = candidate.metadata.get("unavailable")
        reason = (
            unavailable.get(metric[len(_RUN_PREFIX) :])
            if isinstance(unavailable, dict)
            else None
        )
        return {
            **_run_details(candidate),
            "source_available": True,
            "metric_unavailable_reason": reason
            if isinstance(reason, str) and reason
            else "reason_not_recorded",
        }

    def _load_candidate(
        self, run_id: str, scope: str | None, metric: str
    ) -> Candidate[RunCandidate]:
        """Build one candidate from stored values; raise ValueError with the reason."""
        run = self._store.get_run(run_id)
        job = self._store.get_job(run_id if run is None else str(run["job_id"]))
        if (
            job is not None
            and job.get("job_type") == "optimization"
            and (run is None or job.get("status") != "done")
        ):
            raise ValueError(
                f"{run_id}: optimization status {job.get('status')}; "
                "no completed ranking candidate. Inspect get_optimization_trials."
            )
        if run is None:
            raise ValueError(f"unknown run: {run_id}")
        try:
            bundle, digest = self._performance.load_with_hash(run_id)
        except PerformanceArtifactError as exc:
            raise ValueError(f"{run_id} {scope or 'default'}: {exc}") from exc
        resolved_scope = bundle.default_scope if scope is None else scope
        selected = bundle.scopes.get(resolved_scope)
        if selected is None:
            raise ValueError(
                f"{run_id} {scope or 'default'}: Unknown metric scope: {resolved_scope}"
            )
        if selected.kind == "fold_summary":
            raise ValueError(
                f"{run_id} {resolved_scope}: fold summary cannot be "
                "ranked; select a fold scope"
            )
        name = metric[len(_RUN_PREFIX) :]
        if name in selected.values:
            _check_definition(run_id, resolved_scope, name, bundle.definitions[name])
        manifest_hash = run.get("manifest_hash")
        if not manifest_hash:
            raise ValueError(f"{run_id}: no execution manifest recorded")
        try:
            manifest = ExecutionManifestStore(self._workspace).load(
                run_id, expected_hash=manifest_hash
            )
        except ManifestError as exc:
            raise ValueError(f"{run_id}: {exc}") from exc
        backtest_section = manifest.config.get("backtest")
        strategy_section = manifest.config.get("strategy")
        if not isinstance(backtest_section, dict) or not isinstance(
            strategy_section, dict
        ):
            raise ValueError(
                f"{run_id}: execution manifest lacks backtest or strategy settings"
            )
        try:
            backtest = BacktestConfig.model_validate(backtest_section)
        except ValueError as exc:
            raise ValueError(
                f"{run_id}: execution manifest has no usable backtest conditions"
            ) from exc
        candidate = build_run_candidate(
            run_id=run_id,
            scope=resolved_scope,
            strategy_id=str(run["strategy_id"]),
            revision_id=str(run.get("revision_id") or ""),
            parameters=selected.parameters,
            metadata=query_metadata(
                selected.metadata, run_id=run_id, scope_id=resolved_scope
            ),
            symbol=backtest.symbol,
            timeframe=backtest.timeframe,
            start_date=backtest.start_date.isoformat(),
            end_date=backtest.end_date.isoformat(),
            fees=backtest.fees,
            slippage=backtest.slippage,
            metric_source="bundle",
            selection_evidence=self._selection.describe(
                manifest, bundle, digest, resolved_scope
            ),
        )
        return to_ranking_candidate(
            candidate, selected.model_dump(mode="json")["values"]
        )
