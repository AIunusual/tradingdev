"""Application orchestration for ML discovery, datasets, models and evaluations."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import pandas as pd

from tradingdev.adapters.storage.evaluation_series import EvaluationSeriesStore
from tradingdev.adapters.storage.filesystem import (
    WorkspacePaths,
    now_iso,
)
from tradingdev.adapters.storage.ml_datasets import MLDatasetStore
from tradingdev.app.data_service import DataService
from tradingdev.app.ml_surface import (
    compare_market_evidence,
    dataset_context,
    validate_dataset_context,
)
from tradingdev.app.ml_training import MLTrainingService
from tradingdev.app.ranking_service import MAX_SIGNAL_SELECTION, RankingSelectionError
from tradingdev.domain.data.cache import DataIdentity
from tradingdev.domain.data.crawlers.registry import describe_sources
from tradingdev.domain.data.schemas import DataConfig, MarketDataRequest
from tradingdev.domain.ml.calendar import (
    CalendarMode,
    MissingPolicy,
    align_frames,
)
from tradingdev.domain.ml.evaluation import (
    forward_returns,
    quantile_strata,
    signal_metrics_with_series,
    simulate_strategy_returns,
    strata_statistics,
)
from tradingdev.domain.ml.evaluation.artifacts import strata_records
from tradingdev.domain.ml.evaluation.catalog import (
    SIGNAL_METRIC_CATALOG,
    definition_snapshot,
    report_visibility,
    summarize_signal_metrics,
)
from tradingdev.domain.ml.evaluation.performance import (
    periods_per_year,
    return_metrics,
)
from tradingdev.domain.ml.evaluation.series import build_bundle, build_signal_series
from tradingdev.domain.ml.feature_cache import (
    FeatureCacheIdentity,
    data_fingerprint,
    feature_code_fingerprint,
)
from tradingdev.domain.ml.features.registry import (
    FeatureSet,
    feature_set_names,
    get_feature_set,
)
from tradingdev.domain.ml.leaderboard import (
    METHOD_FAMILIES,
    LeaderboardEntry,
    MethodIdentity,
    ProducerSource,
    build_entry_id,
    comparability_error,
    family_counts,
    parameter_axes,
    rank_entries,
    rankable_metrics,
    resolve_method,
    signal_fingerprint,
    surface_caveats,
)
from tradingdev.domain.ml.market_evidence import (
    OHLCV_COLUMNS,
    RAW_MARKET_VERSION,
    raw_market_series,
)
from tradingdev.domain.ml.models.registry import (
    RegisteredModelKind,
    get_model_kind,
    list_model_kinds,
)
from tradingdev.domain.ml.preprocessing import (
    ClipOutliers,
    DropnaRows,
    Fillna,
    MinMaxNorm,
    RobustZScoreNorm,
    ZScoreNorm,
)
from tradingdev.domain.ml.registry import (
    FeatureCacheStore,
    LeaderboardStore,
    ModelArtifactStore,
)
from tradingdev.domain.ml.report import (
    ML_SAMPLE_PROVENANCE_NOTE,
    RankedSignal,
    SignalRanking,
    SkippedSignal,
    source_hash,
)
from tradingdev.domain.ml.rolling_gen import (
    get_rolling_scheme,
    rolling_scheme_names,
)
from tradingdev.domain.ml.rules import ThresholdRule
from tradingdev.domain.ml.validation import (
    get_validation_scheme,
    validation_scheme_names,
)
from tradingdev.domain.performance.sampling import bar_duration_ns
from tradingdev.domain.representatives import (
    MAX_REPRESENTATIVE_BYTES,
    MAX_REPRESENTATIVE_SELECTIONS,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tradingdev.domain.ml.calendar import PanelAlignment
    from tradingdev.domain.ml.market_evidence import RawMarketSeries

_EnumT = TypeVar("_EnumT", bound=Enum)


@dataclass(frozen=True)
class LabelledFrame:
    """One symbol's labelled rows, and whether its features were recomputed."""

    frame: pd.DataFrame
    dropped_rows: int
    features_from_cache: bool
    raw_market: RawMarketSeries


_PROCESSOR_TYPES = [
    cls.__name__
    for cls in (
        ZScoreNorm,
        RobustZScoreNorm,
        MinMaxNorm,
        ClipOutliers,
        Fillna,
        DropnaRows,
    )
]


# Filesystem IDs must match literal shapes to prevent path traversal.
_MODEL_ID = re.compile(r"^[0-9a-f]{16}$")
# Keep exact missing-date counts, but cap the response listing.
_MAX_REPORTED_DATES = 50

_ML_GUIDANCE = {
    "datasets": (
        "Datasets use cached market bars; acquire missing data with ensure_data. "
        "Features and labels are computed separately per symbol before calendar "
        "alignment. Labels are sign(close[t+horizon]/close[t]-1); warm-up and "
        "unlabelled tail rows are dropped and reported. Identical request, data "
        "and feature implementation share an immutable dataset ID."
    ),
    "panels": (
        "intersection keeps dates all symbols traded; union includes every date "
        "and applies missing_policy: drop, forward_fill or error. Forward fill "
        "carries prior observations for at most max_staleness dates (None means "
        "unbounded). Inspect coverage, dropped dates and forward-filled counts. "
        "Forward-filled panels cannot use purged validation; use intersection "
        "or missing_policy=drop."
    ),
    "training": (
        "Model parameters override the selected kind's declared defaults; unknown "
        "names are rejected. Artifact identity binds parameters, ordered features "
        "and model bytes. Native feature-importance scales differ by framework. "
        "The saved artifact is fitted on all dataset rows; in_sample_accuracy "
        "does not measure out-of-sample performance."
    ),
    "validation": (
        "Each fold fits a separate model after purging overlapping label intervals "
        "and applying embargo. Symbols on one date stay in one fold; "
        "min_train_bars counts distinct dates while fold counts describe rows. "
        "Fold scores estimate the training procedure, not out-of-sample "
        "predictions of the saved all-row artifact. purged_kfold can train on "
        "later dates and is retrospective, not a past-only deployment simulation."
    ),
    "rolling_schemes": (
        "Declarative rolling retraining geometry for bundled ML strategies, off "
        "by default and meant for expert use. Enabling a strategy's rolling_gen "
        "block replaces its classic retrainer for that run; leaving it off keeps "
        "the classic loop untouched. roll_sd slides a fixed-length training "
        "window, roll_ex keeps the first bar and expands. A training window "
        "always ends strictly before the bar it scores. Unset step, window_size, "
        "min_train_bars and predict_lookback follow the strategy's own "
        "retrain_interval and lookback."
    ),
    "evaluation": (
        "With model_id, evaluate_signal loads the verified model and dataset by ID "
        "and evaluates every saved row internally, independent of predict previews. "
        "Row order, realised returns and horizon come from that dataset. Window "
        "must be at least 2, quantiles 2..10, with enough finite observations. "
        "Both Pearson and Spearman IC families, hit rate, turnover and prediction "
        "strata are reported; ties can produce fewer strata than requested. "
        "A metric that comes out NaN or Inf is recorded as null rather than "
        "dropped, so a failed run keeps its place in the parameter grid. "
        "Annualised simulated metrics require verified continuous crypto "
        "holding intervals; other calendars remain unavailable. "
        "Training-data evaluation remains in-sample. "
        "producer_source records the actual signal entry point: backend model or "
        "rule execution, caller-supplied arrays, or unknown historical origin. "
        "A caller model label is not evidence that the model produced its signal. "
        "Panel-trained models may be evaluated on a separate compatible "
        "single-symbol dataset; panel datasets themselves are refused."
    ),
    "evaluation_series": (
        "Saved pointwise series are discovered with get_evaluation_series_page. "
        "The discovery page reports max_page_size, max_export_rows and "
        "max_export_bytes; pass an artifact_id to the same tool to page rows "
        "with bounded offset/limit. export_evaluation_series returns all rows "
        "only below both export bounds and fails explicitly above them; use "
        "row paging instead. The ledger/ranked and skipped rows carry the "
        "current series_artifact_id."
    ),
    "evaluation_series_rows": (
        "source_row is the original dataset coordinate; signal series keep the "
        "0..row_count-1 order and UTC ISO timestamps. Each IC keeps its own "
        "availability_reason so one family's failure does not erase the other. "
        "Fold rows carry the actual fold prediction, the dataset symbol when "
        "one was saved, and inclusive first/last train/eval row and time "
        "endpoints; these are bounds, not complete membership. Manifest "
        "settings bind candidate identity and effective parameters, and "
        "training_status is derived from producer_source: caller arrays stay "
        "unknown even when they name a model; a backend artifact with no saved "
        "training_dataset_id, including legacy models, stays unknown; "
        "no_fitting is reserved for backend rules."
    ),
    "evaluation_series_recovery": (
        "Discovery pages are summary lookups; row paging and export verify "
        "published bytes against the manifest on first read or when a "
        "manifest/Parquet signature changes. An unchanged (mtime_ns, size, "
        "inode) signature reuses one bounded verified snapshot without "
        "rereading bytes; each read receives a detached copy and the cache "
        "evicts least-recently-used artifacts. An artifact directory "
        "without manifest.json is skipped, but a present unreadable or "
        "schema-invalid manifest, or a mismatched directory ID, fails the "
        "whole discovery page. Publication is not rolled "
        "back if a later leaderboard write or final model save fails, so a "
        "failed evaluation can still leave a discoverable artifact. After a "
        "failed train_model, page unfiltered summaries with "
        "get_evaluation_series_page, match kind fold_validation and dataset_id, "
        "then pass that artifact_id to row paging or export_evaluation_series. "
        "Cleanup is not transactional; publication, protection and pruning "
        "share a lock with a 30-second default timeout. protect requires the "
        "artifact to exist and has no removal API; reports protect cited "
        "artifacts before publication and do not roll those markers back if "
        "publication later fails, and successful fold validation protects its "
        "own series."
    ),
    "simulated_returns": (
        "Position thresholds use earlier signals only; positions open after "
        "warm-up on a non-overlapping horizon-bar grid. Returns exclude costs "
        "and are holding-interval outcomes, not mark-to-market bar returns. "
        "Quantile strata describe the entire sample and do not drive positions."
    ),
    "rules": (
        "evaluate_signal without model_id builds a rule signal from one saved "
        "feature column: +1 where the column is above (or below) the threshold, "
        "-1 otherwise. These are signal values, not executed positions. The "
        "shared simulation waits for n_quantiles prior observations and both "
        "signal values, then uses the non-overlapping horizon grid. A late "
        "first switch can leave every simulated return zero; this is not an "
        "always-invested rule backtest. A rule has no fitting step, but its "
        "selection history is not verified: choosing the threshold after "
        "viewing these data is in-sample selection. Labels, realised outcomes "
        "and row bookkeeping are forbidden; constant signals are unsupported. "
        "Sweeping the threshold stores one candidate per level, each with its "
        "level in parameters; parameter_axes covers only horizon, window and "
        "n_quantiles, so a rule sweep is not reported as a parameter surface."
    ),
    "ranking": (
        "Use rank_candidates with metric='signal.<name>' for saved signal "
        "evaluations selected by dataset_id, symbol, timeframe, horizon, "
        "feature_set and family, or metric='run.<name>' with "
        "runs=[{run_id, scope}] for saved backtest scopes; a null scope selects "
        "that run's default. Bare, empty and unknown prefixes are refused. "
        "get_ml_contract.ranking.sources lists signal ids with direction, unit "
        "and full definition text in description from the signal catalog; "
        "get_metric_catalog "
        "is the source of "
        "truth for run ids, directions and units - prefix a run id with run. "
        "instead of copying the catalog here. Direction decides order; never "
        "assume higher is better. signal.sharpe is a cost-free simulated book "
        "over holding intervals, not the cost-bearing backtest "
        "run.sharpe_ratio; never read one as the other. One call ranks one "
        "source: signal filters and run selections are exclusive. A response "
        "states its source and full totals; follow next_offset, keep caveats, "
        "skipped reasons and conditions, and read get_run_metrics for a saved "
        "scope's definition and evidence. A duplicate selection is refused and "
        "an aggregate fold summary is skipped. Stored values are never "
        "recomputed. Signal rows report method_family, saved settings and "
        "training_dataset_id (empty when unknown): when producer_source is "
        "backend_model, equality with dataset_id means the model scored its "
        "training data; a caller array with a model label is only a claim, and "
        "inequality proves nothing. "
        "allow_mixed and allow_parameter_axes are signal-only opt-ins and do "
        "not establish comparability. market_comparison reports raw_baseline "
        "and evaluation_rows separately with verified, mismatch or unknown "
        "and reasons; require_verified_baseline=True requires a verified "
        "raw_baseline even with allow_mixed=True, while evaluation_rows may "
        "differ because allow_mixed only relaxes ranking context. A verified "
        "baseline confirms saved input identity and alignment, not holdout "
        "or causal evidence. A winner is not a profit guarantee."
    ),
    "representatives": (
        "For an explicit user choice, create_strategy_representative saves one "
        "actual run/scope per research group and strategy. Parameters, revision, "
        "source and effective settings are verified from original artifacts, "
        "never supplied as labels. get_strategy_representatives(group_id=...) "
        "pages current choices; an ID reads current or explicit historical version. "
        "revise_strategy_representative requires that ID, expected_version and "
        "an explicit replacement run/scope, preserving old versions. A conflict "
        "requires rereading and a new explicit user choice; never silently retry. "
        "Mentioning latest or highest score does not authorize reselection. "
        "For a representative ranking, take only the requested saved ID/version "
        "pairs, even when newer or higher-scoring runs exist. Pass them in "
        "representatives with run.<metric>. The source is reverified; lost or "
        "changed artifacts keep the historical snapshot with an unavailable reason "
        "and cannot rank. Snapshots contain metrics/definitions, not raw observations "
        "or recomputation inputs. No execution or automatic publication occurs. "
        "A fold summary is not a tradable path; choose an original scalar scope. "
        "Selection proves neither holdout nor strategy validity. Before removing "
        "run sources, page get_strategy_representatives(run_id=...) through all "
        "historical references. Source removal leaves explicit unavailability; "
        "draft cleanup protects generated revisions referenced by every version."
    ),
    "reports": (
        "After inspecting saved signal candidates with rank_candidates, discover "
        "report sections with get_report_sections and select their entry IDs "
        "with generate_report. To keep the score used for ranking, pass the "
        "bare signal name as ml_ranking_metric (signal.rank_ic_mean becomes "
        "rank_ic_mean). "
        "ML reports snapshot the selected evidence without rerunning predictions "
        "or training. Keep unavailable candidates and comparison caveats; "
        "including runs does not prove a model-to-run relationship. "
        "generate_report applies the signal ranking options through "
        "ml_allow_parameter_axes, ml_allow_mixed and ml_require_verified_baseline, "
        "and freezes market_comparison in the report. "
        f"{ML_SAMPLE_PROVENANCE_NOTE}"
    ),
}


def _ranking_discovery() -> dict[str, Any]:
    """Describe the one ranking tool from the catalogs that define its metrics.

    Signal ids come from the formal signal catalog, so a new directed metric
    becomes discoverable without editing this menu. Backtest ids stay in the
    performance catalog: copying them here would create a second list that can
    drift, and would put two different Sharpe definitions in one field.
    """
    definitions = (SIGNAL_METRIC_CATALOG[name] for name in rankable_metrics())
    return {
        "tool": "rank_candidates",
        "representatives": {
            "create_tool": "create_strategy_representative",
            "read_tool": "get_strategy_representatives",
            "revise_tool": "revise_strategy_representative",
            "ranking_argument": "representatives",
            "max_selection": MAX_REPRESENTATIVE_SELECTIONS,
            "max_snapshot_bytes": MAX_REPRESENTATIVE_BYTES,
            "scope": "research_group_and_strategy",
        },
        "sources": [
            {
                "source": "signal",
                "metric_prefix": "signal.",
                "candidate_selection": (
                    "Filter saved signal evaluations with dataset_id, symbol, "
                    "timeframe, horizon, feature_set and family."
                ),
                "definition_entry": (
                    "this menu's signal metrics[].description, generated from "
                    "the signal metric catalog"
                ),
                "metrics": [
                    {
                        "id": f"signal.{definition.id}",
                        "direction": definition.optimization_direction,
                        "unit": definition.unit,
                        "description": definition.description,
                    }
                    for definition in definitions
                ],
                "metric_catalog_tool": None,
            },
            {
                "source": "run",
                "metric_prefix": "run.",
                "candidate_selection": (
                    "Pass runs=[{run_id, scope}] for saved backtest scopes; "
                    "a null scope selects that run's default. Alternatively use "
                    "explicit representatives=[{representative_id, version}] "
                    "from get_strategy_representatives."
                ),
                "definition_entry": "get_metric_catalog(mode=None)",
                "metrics": None,
                "metric_catalog_tool": "get_metric_catalog",
            },
        ],
    }


class MLService:
    """ML research over immutable datasets and disposable feature caches.

    Recording replaces only the same candidate and measurement context.
    """

    def __init__(
        self,
        workspace: WorkspacePaths | None = None,
        *,
        data_service: DataService | None = None,
        feature_cache: FeatureCacheStore | None = None,
        feature_code_fingerprint: str | None = None,
    ) -> None:
        self._workspace = workspace or WorkspacePaths()
        self._data_service = data_service or DataService(self._workspace)
        self._feature_cache = feature_cache or FeatureCacheStore(
            self._workspace.ml_feature_cache
        )
        # Allow explicit feature-version identity; otherwise derive it from source.
        self._injected_code_fingerprint = feature_code_fingerprint
        self._series_store: EvaluationSeriesStore | None = None

    @property
    def workspace(self) -> WorkspacePaths:
        """The workspace this service reads; shared, not copied, by ranking."""
        return self._workspace

    @property
    def series_store(self) -> EvaluationSeriesStore:
        """The store holding immutable pointwise evaluation artifacts."""
        if self._series_store is None:
            self._series_store = EvaluationSeriesStore(
                self._workspace.ml_evaluation_series
            )
        return self._series_store

    def _code_fingerprint(self) -> str:
        """The fingerprint of the code that would build these features."""
        if self._injected_code_fingerprint is None:
            self._injected_code_fingerprint = feature_code_fingerprint()
        return self._injected_code_fingerprint

    def get_contract(self) -> dict[str, Any]:
        """Assemble the full enumerable ML menu for LLM-driven selection."""
        feature_sets = [
            self._feature_set_summary(get_feature_set(name))
            for name in sorted(feature_set_names())
        ]
        model_kinds = [
            self._model_kind_summary(get_model_kind(name))
            for name in list_model_kinds()
        ]
        # Discovery and training share the scheme registry.
        validation_schemes = [
            {"name": scheme.name, "description": scheme.description}
            for scheme in (
                get_validation_scheme(name) for name in validation_scheme_names()
            )
        ]
        # Listed from the same registry a strategy resolves, so the menu and the
        # executable geometry cannot drift apart.
        rolling_schemes = [
            {
                "name": scheme.name,
                "description": scheme.description,
                "rtype": scheme.rtype.value,
                "default_step": scheme.step,
            }
            for scheme in (get_rolling_scheme(name) for name in rolling_scheme_names())
        ]
        return {
            "success": True,
            "schema_version": 1,
            "feature_sets": feature_sets,
            "model_kinds": model_kinds,
            "validation_schemes": validation_schemes,
            "rolling_schemes": rolling_schemes,
            "processor_types": _PROCESSOR_TYPES,
            "ic_methods": ["pearson", "spearman"],
            "n_quantiles_range": [2, 10],
            "calendar_modes": [mode.value for mode in CalendarMode],
            "missing_policies": [policy.value for policy in MissingPolicy],
            "ranking": _ranking_discovery(),
            "method_families": list(METHOD_FAMILIES),
            "evaluation_series_limits": {
                "default_page_size": 50,
                "max_page_size": EvaluationSeriesStore.MAX_PAGE_SIZE,
                "max_export_rows": EvaluationSeriesStore.MAX_EXPORT_ROWS,
                "max_export_bytes": EvaluationSeriesStore.MAX_EXPORT_BYTES,
                "overflow_read": (
                    "get_evaluation_series_page(artifact_id, offset, limit)"
                ),
            },
            "guidance": dict(_ML_GUIDANCE),
        }

    def evaluate_signal(
        self,
        signal: list[float],
        forward_returns: list[float],
        *,
        horizon: int | None = None,
        window: int = 60,
        n_quantiles: int = 5,
        record: bool = False,
        model_id: str | None = None,
        dataset_id: str | None = None,
        method_family: str | None = None,
        method_name: str | None = None,
        method_parameters: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Evaluate one asset's chronological predictions against forward returns.

        Inputs must be equal-length finite arrays sufficient for the IC window
        and quantile count. A supplied dataset ID verifies every saved return,
        row order and horizon, even without recording; omission of the horizon
        adopts the saved value, or one bar without a dataset. Recording requires
        a dataset ID. ``model_id`` is a caller label, not proof of signal origin.

        A signal need not come from a model. ``method_family`` says which kind
        of method built it, so a hand-set rule is ranked beside fitted models
        without being mistaken for one; ``method_name`` and
        ``method_parameters`` record its declared settings, not proof of origin. A
        rule without a name, or a model with a non-model family, is refused
        rather than recorded under a label that misdescribes it.

        Returns an evaluation payload; invalid inputs raise ``ValueError``.
        """
        return self._evaluate_signal(
            signal,
            forward_returns,
            producer_source=ProducerSource.CALLER_ARRAY,
            horizon=horizon,
            window=window,
            n_quantiles=n_quantiles,
            record=record,
            model_id=model_id,
            dataset_id=dataset_id,
            method_family=method_family,
            method_name=method_name,
            method_parameters=method_parameters,
        )

    def _evaluate_signal(
        self,
        signal: list[float],
        forward_returns: list[float],
        *,
        producer_source: ProducerSource,
        horizon: int | None = None,
        window: int = 60,
        n_quantiles: int = 5,
        record: bool = False,
        model_id: str | None = None,
        dataset_id: str | None = None,
        method_family: str | None = None,
        method_name: str | None = None,
        method_parameters: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Score a signal with provenance established by its execution entry point."""
        identity = resolve_method(
            model_id=model_id,
            method_family=method_family,
            method_name=method_name,
            method_parameters=method_parameters,
        )
        if len(signal) != len(forward_returns):
            raise ValueError(
                "signal and forward_returns must have equal length "
                f"(got {len(signal)} vs {len(forward_returns)})"
            )
        aligned = self._align_length(signal, forward_returns)
        if len(aligned) != len(signal):
            raise ValueError(
                "signal and forward_returns must contain only finite values"
            )
        if len(aligned) < max(window, n_quantiles):
            raise ValueError(
                f"not enough finite observations after alignment "
                f"({len(aligned)}); need at least {max(window, n_quantiles)}"
            )
        if window < 2:
            raise ValueError("window must be at least 2")
        if not 2 <= n_quantiles <= 10:
            raise ValueError("n_quantiles must be between 2 and 10")

        manifest: dict[str, Any] | None = None
        annual_periods: float | None = None
        if record or dataset_id is not None:
            horizon, manifest, annual_periods = self._recording_horizon(
                dataset_id,
                horizon,
                forward_returns=forward_returns,
                n_observations=int(len(aligned)),
            )
        elif horizon is None:
            horizon = 1
        if horizon < 1:
            raise ValueError("horizon must be at least 1")

        pred = pd.Series(signal, dtype=float)
        fwd = pd.Series(forward_returns, dtype=float)

        raw_metrics, pearson_ic, spearman_ic = signal_metrics_with_series(
            pred, fwd, window=window
        )
        metrics = {key: self._finite(value) for key, value in raw_metrics.items()}

        strata_df = quantile_strata(pred, fwd, n_bins=n_quantiles)
        strata = [record.model_dump() for record in strata_records(strata_df)]
        strata_stats = strata_statistics(strata_df)

        simulated = simulate_strategy_returns(
            pred, fwd, n_quantiles=n_quantiles, horizon=horizon
        )
        simulated_summary = {
            "long_short_mean": self._finite(simulated.long_short_mean),
            "long_only_mean": self._finite(simulated.long_only_mean),
            "long_short_cumulative": self._finite(simulated.long_short_cumulative),
            "long_only_cumulative": self._finite(simulated.long_only_cumulative),
            "quantile_means": [
                self._finite(value) for value in list(simulated.quantile_means)
            ],
        }

        # The book is long/short, and its benchmark is holding the same asset
        # over the same holding intervals, so alpha/beta describe the signal's
        # exposure rather than an unrelated index.
        # Off-grid zeros are placeholders, not additional holding intervals.
        # Keep cash returns on the grid and align the benchmark to that grid.
        decisions = pred.index[::horizon]
        performance = return_metrics(
            simulated.long_short.loc[decisions],
            fwd.loc[decisions],
            periods_per_year=annual_periods,
        )
        metrics.update(performance.as_metrics())

        evaluation_id = self._evaluation_id(
            signal, forward_returns, horizon, window, n_quantiles
        )
        # Hash every signal, modelled or not: a re-run can only be checked
        # against the recorded candidate if the recorded row carries this value.
        fingerprint = signal_fingerprint(signal)
        payload: dict[str, Any] = {
            "success": True,
            "evaluation_id": evaluation_id,
            "signal_fingerprint": fingerprint,
            "producer_source": producer_source.value,
            "n_observations": int(len(aligned)),
            "horizon": horizon,
            "window": window,
            "n_bins": n_quantiles,
            "ic_methods": ["pearson", "spearman"],
            "metrics": metrics,
            "strata": strata,
            "strata_monotonicity": self._finite(
                strata_stats.get("strata_monotonicity")
            ),
            "long_short_spread": self._finite(strata_stats.get("long_short_spread")),
            "simulated": simulated_summary,
        }
        if record:
            recorded = self._record_evaluation(
                {
                    **metrics,
                    "strata_monotonicity": payload["strata_monotonicity"],
                    "long_short_spread": payload["long_short_spread"],
                },
                signal=signal,
                forward_returns=forward_returns,
                pearson_ic=pearson_ic,
                spearman_ic=spearman_ic,
                evaluation_id=evaluation_id,
                fingerprint=fingerprint,
                manifest=manifest,
                n_observations=int(len(aligned)),
                horizon=horizon,
                window=window,
                n_quantiles=n_quantiles,
                model_id=model_id,
                dataset_id=dataset_id,
                identity=identity,
                producer_source=producer_source,
            )
            payload["recorded"] = recorded
            payload["series_artifact_id"] = recorded["series_artifact_id"]
        return payload

    def _recording_horizon(
        self,
        dataset_id: str | None,
        horizon: int | None,
        *,
        n_observations: int,
        forward_returns: list[float],
    ) -> tuple[int, dict[str, Any], float | None]:
        """Verify evaluation rows and resolve their horizon and annualisation."""
        if not dataset_id:
            raise ValueError(
                "recording an evaluation requires dataset_id, so the record "
                "knows what it was measured on"
            )
        frame, manifest = self._load_dataset(dataset_id)
        if manifest.get("kind") == "panel":
            raise ValueError(
                "evaluate_signal requires a single-symbol dataset; predict on "
                "a separately built single-symbol dataset to evaluate a panel model"
            )
        dataset_horizon = int(manifest["horizon"])
        dates = pd.to_datetime(frame["timestamp"], utc=True)
        if not dates.is_monotonic_increasing or not dates.is_unique:
            raise ValueError("evaluation requires strictly chronological dataset rows")
        if "label_end" not in frame.columns:
            raise ValueError(
                "dataset has no label intervals; rebuild it for evaluation"
            )
        entries = frame.iloc[::dataset_horizon]
        starts = pd.to_datetime(entries["timestamp"], utc=True).reset_index(drop=True)
        ends = pd.to_datetime(entries["label_end"], utc=True).reset_index(drop=True)
        if (ends.shift(1).iloc[1:] > starts.iloc[1:]).any():
            raise ValueError("dataset holding intervals overlap on the simulation grid")
        rows = int(manifest["rows"])
        if n_observations != rows:
            raise ValueError(
                f"signal covers {n_observations} observations but "
                f"{dataset_id} has {rows} rows; the record would not describe "
                "this dataset"
            )
        if not np.array_equal(
            np.asarray(forward_returns, dtype=float),
            frame["forward_return"].to_numpy(dtype=float),
        ):
            raise ValueError(
                "forward_returns do not match the stored dataset in row order"
            )
        if horizon is not None and horizon != dataset_horizon:
            raise ValueError(
                f"horizon {horizon} does not match the dataset's horizon "
                f"{dataset_horizon}; omit it to adopt the dataset's, or record "
                "against the dataset the signal was computed on"
            )
        annual_periods = self._dataset_periods_per_year(entries, manifest)
        return dataset_horizon, manifest, annual_periods

    @staticmethod
    def _dataset_periods_per_year(
        intervals: pd.DataFrame, manifest: dict[str, Any]
    ) -> float | None:
        """Annualise only verified continuous intervals in a known crypto market."""
        source = next(
            (
                item
                for item in describe_sources()
                if item["source"] == manifest.get("source")
            ),
            None,
        )
        if source is None or set(source["asset_classes"]) != {"crypto"}:
            return None
        timeframe = str(manifest["timeframe"])
        horizon = int(manifest["horizon"])
        duration = bar_duration_ns(timeframe)
        if duration is None:
            return None
        starts = pd.to_datetime(intervals["timestamp"], utc=True).reset_index(drop=True)
        ends = pd.to_datetime(intervals["label_end"], utc=True).reset_index(drop=True)
        expected = pd.Timedelta(duration * horizon, unit="ns")
        if not (ends - starts).eq(expected).all():
            return None
        if (
            not ends.iloc[:-1]
            .reset_index(drop=True)
            .equals(starts.iloc[1:].reset_index(drop=True))
        ):
            return None
        return periods_per_year(timeframe, horizon)

    def _record_evaluation(
        self,
        metrics: dict[str, Any],
        *,
        signal: list[float],
        forward_returns: list[float],
        pearson_ic: pd.Series[float] | Sequence[float] | None,
        spearman_ic: pd.Series[float] | Sequence[float] | None,
        evaluation_id: str,
        fingerprint: str,
        manifest: dict[str, Any] | None,
        n_observations: int,
        horizon: int,
        window: int,
        n_quantiles: int,
        model_id: str | None,
        dataset_id: str | None,
        identity: MethodIdentity,
        producer_source: ProducerSource,
    ) -> dict[str, Any]:
        """Store one evaluation so it can be ranked against its peers."""
        if not dataset_id:
            raise ValueError(
                "recording an evaluation requires dataset_id, so the record "
                "knows what it was measured on"
            )
        if manifest is None:
            raise ValueError(
                "recording an evaluation requires the dataset manifest it was "
                "measured against"
            )
        if model_id is not None and not _MODEL_ID.match(model_id):
            raise ValueError(f"malformed model_id: {model_id}")

        context = dataset_context(manifest, window=window, n_quantiles=n_quantiles)
        # Every measured metric is stored, including the ones that failed. A
        # NaN or Inf becomes an explicit None so the candidate keeps its
        # coordinates on the parameter grid: dropping the key would let a later
        # surface read 10 and 30 as adjacent after 20 failed. Non-numeric values
        # are not metrics at all and are still dropped.
        stored_metrics: dict[str, float | None] = {}
        for key, value in metrics.items():
            if value is None:
                stored_metrics[key] = None
            elif isinstance(value, (int, float)):
                number = float(value)
                stored_metrics[key] = number if math.isfinite(number) else None
        label, parameters, training_dataset_id = self._candidate_identity(
            model_id, fingerprint, identity
        )
        entry_id = build_entry_id(
            model_id=model_id or "",
            dataset_id=dataset_id,
            context=context,
            # Named methods use family/name/settings; anonymous signals
            # need the fingerprint to distinguish candidates.
            signal_fingerprint="" if (model_id or identity.name) else fingerprint,
            method_name=identity.name,
            method_family=identity.family,
            method_parameters=identity.parameters,
            producer_source=producer_source,
        )
        if producer_source == ProducerSource.BACKEND_RULE:
            training_status = "no_fitting"
        elif producer_source == ProducerSource.BACKEND_MODEL and training_dataset_id:
            training_status = "fitted"
        else:
            training_status = "unknown"
        frame, _ = self._load_dataset(dataset_id)
        series_frame = build_signal_series(
            signal,
            forward_returns,
            frame["timestamp"].tolist(),
            window=window,
            pearson_ic=pearson_ic,
            spearman_ic=spearman_ic,
        )
        bundle = build_bundle(
            series_frame,
            kind="signal_evaluation",
            evaluation_id=evaluation_id,
            dataset_id=dataset_id,
            dataset_hash=str(manifest["content_hash"]),
            settings={
                "horizon": horizon,
                "window": window,
                "n_quantiles": n_quantiles,
                "ic_methods": ["pearson", "spearman"],
                "candidate": {
                    "model_id": model_id or "",
                    "method_name": identity.name,
                    "parameters": dict(parameters),
                },
            },
            method_family=identity.family,
            producer_source=producer_source.value,
            signal_fingerprint=fingerprint,
            entry_id=entry_id,
            training_dataset_id=training_dataset_id,
            training_status=training_status,  # type: ignore[arg-type]
            created_at=now_iso(),
        )
        store = self.series_store
        with store.lock:
            artifact_id = store.save(bundle)
            entry = LeaderboardEntry(
                entry_id=entry_id,
                label=label,
                context=context,
                metrics=stored_metrics,
                n_observations=n_observations,
                model_id=model_id or "",
                dataset_id=dataset_id,
                parameters=parameters,
                signal_fingerprint=fingerprint,
                method_family=identity.family,
                method_name=identity.name,
                training_dataset_id=training_dataset_id,
                producer_source=producer_source,
                series_artifact_id=artifact_id,
            )
            leaderboard = LeaderboardStore(self._workspace.ml_leaderboard)
            replaced = leaderboard.record(entry)
            candidates = len(leaderboard.entries())
        return {
            "entry_id": entry.entry_id,
            "replaced": replaced,
            "context": context.describe(),
            "n_candidates": candidates,
            "signal_fingerprint": fingerprint,
            "method_family": identity.family,
            "method_name": identity.name,
            "training_dataset_id": training_dataset_id,
            "producer_source": producer_source.value,
            "series_artifact_id": artifact_id,
        }

    def _candidate_identity(
        self, model_id: str | None, fingerprint: str, identity: MethodIdentity
    ) -> tuple[str, dict[str, Any], str]:
        """A readable name, its settings, and the dataset the model was trained on.

        The parameters are copied from the artifact at record time, so a row keeps
        the settings it was recorded with. A candidate without a model has no
        artifact to read, so its declared name and settings are used instead of a
        bare hash: an unnamed signal keeps the hash in its label, which is all that
        distinguishes it.

        The training dataset comes from the artifact as well. A missing artifact, or
        one whose metadata cannot be read as a valid record — unreadable JSON, an
        unsupported schema version, or an identity or hash mismatch — yields an
        empty id: the row then says the training data is unknown rather than
        implying the evaluation dataset trained the model. Any other storage error
        propagates, so the recording fails instead of losing that silently.
        """
        if not model_id:
            label = identity.name or (
                f"ad-hoc signal ({fingerprint[:8]})" if fingerprint else "ad-hoc signal"
            )
            return label, dict(identity.parameters), ""
        try:
            artifact = ModelArtifactStore(self._workspace.models).load(model_id)
        except FileNotFoundError, ValueError:
            return model_id, {}, ""
        return (
            f"{artifact.model_name} ({artifact.framework})",
            dict(artifact.parameters),
            artifact.training_dataset_id,
        )

    def _assemble_signal_ranking(
        self,
        entries: Sequence[LeaderboardEntry],
        metric: str,
        *,
        allow_parameter_axes: bool,
        allow_mixed: bool,
        require_complete_definitions: bool = False,
        manifest: dict[str, Any] | None = None,
        require_verified_baseline: bool = False,
    ) -> SignalRanking:
        """Build one complete ranking and bind it to the exact entries read.

        Both the MCP leaderboard and an explicitly selected report call this
        once. No caller receives a page of rows and a different set of evidence.
        """
        ordered = tuple(entries)
        if len({entry.entry_id for entry in ordered}) != len(ordered):
            raise ValueError("Signal candidates must have unique entry IDs")
        mismatch = comparability_error(
            ordered, allow_parameter_axes=allow_parameter_axes
        )
        if mismatch and not allow_mixed:
            raise ValueError(mismatch)
        comparison = compare_market_evidence(
            ordered,
            MLDatasetStore(self._workspace.ml_datasets),
            require_verified_baseline=require_verified_baseline,
            manifest=manifest,
        )
        result = rank_entries(ordered, metric)
        measured = {key for entry in ordered for key in entry.metrics}
        known = measured.intersection(SIGNAL_METRIC_CATALOG)
        if require_complete_definitions and known != measured:
            unknown = ", ".join(sorted(measured - known))
            raise RankingSelectionError(
                "signal_store_invalid", f"Unknown saved signal metrics: {unknown}"
            )
        metric_ids = sorted(known)
        axes = parameter_axes(ordered)
        caveats = list(result.caveats)
        caveats.extend(
            surface_caveats(axes, incompatible_contexts=mismatch is not None)
        )
        contexts = sorted({entry.context.describe() for entry in ordered})
        return SignalRanking(
            metric=result.metric,
            direction=result.direction,
            ranked=tuple(
                RankedSignal(
                    rank=item.rank, entry=item.entry, value=item.value, tied=item.tied
                )
                for item in result.ranked
            ),
            skipped=tuple(
                SkippedSignal(entry=item.entry, reason=item.reason)
                for item in result.skipped
            ),
            caveats=tuple(caveats),
            parameter_axes=axes,
            definitions={key: definition_snapshot(key) for key in metric_ids},
            visible_metrics=tuple(key for key in metric_ids if report_visibility(key)),
            hidden_metrics=tuple(
                key for key in metric_ids if not report_visibility(key)
            ),
            context=contexts[0] if len(contexts) == 1 else "mixed",
            families=family_counts(ordered),
            entries=ordered,
            source_sha256=source_hash(ordered),
            market_comparison=comparison,
        )

    def rank_signal_entries(
        self,
        entry_ids: Sequence[str],
        metric: str,
        *,
        allow_parameter_axes: bool = False,
        allow_mixed: bool = False,
        require_verified_baseline: bool = False,
    ) -> SignalRanking:
        """Load one explicit, bounded selection and rank the whole set once."""
        if (
            not isinstance(entry_ids, (list, tuple))
            or not 1 <= len(entry_ids) <= MAX_SIGNAL_SELECTION
            or any(not isinstance(key, str) or not key.strip() for key in entry_ids)
            or len(set(entry_ids)) != len(entry_ids)
        ):
            raise RankingSelectionError(
                "invalid_signal_selection",
                f"Provide one to {MAX_SIGNAL_SELECTION} distinct saved ML entry IDs",
            )
        stored = LeaderboardStore(self._workspace.ml_leaderboard).entries()
        indexed = {entry.entry_id: entry for entry in stored}
        if len(indexed) != len(stored):
            raise RankingSelectionError(
                "signal_store_invalid",
                "Saved leaderboard contains duplicate entry IDs",
            )
        missing = [key for key in entry_ids if key not in indexed]
        if missing:
            raise RankingSelectionError(
                "signal_entry_not_found",
                "Saved ML entries were not found: " + ", ".join(missing),
            )
        entries = [indexed[key] for key in entry_ids]
        return self._assemble_signal_ranking(
            entries,
            metric,
            allow_parameter_axes=allow_parameter_axes,
            allow_mixed=allow_mixed,
            require_complete_definitions=True,
            require_verified_baseline=require_verified_baseline,
        )

    def leaderboard(
        self,
        metric: str,
        *,
        dataset_id: str | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
        horizon: int | None = None,
        feature_set: str | None = None,
        family: str | None = None,
        top_k: int | None = None,
        allow_mixed: bool = False,
        allow_parameter_axes: bool = False,
        require_verified_baseline: bool = False,
    ) -> dict[str, Any]:
        """Rank recorded evaluations using the metric's declared direction.

        Filters narrow candidates by dataset, measurement conditions or method
        family. A supplied dataset is verified against its records. Mixed
        contexts raise ``ValueError`` unless ``allow_mixed`` is enabled; that
        opt-in does not make their measurements comparable.
        ``allow_parameter_axes`` permits the sweepable settings (window,
        horizon, n_quantiles) to differ within the saved identity.
        Cross-horizon rankings report raw market and evaluation row checks.
        Invalid metrics,
        datasets, families or empty results also fail. Returns a
        ``LeaderboardResponse`` payload.

        ``family`` selects one kind of method, such as every hand-set rule.
        Omitting it ranks whatever was recorded and reports the mix, because a
        fitted model and a rule chosen by hand are not equal evidence for the
        same score.
        """
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1")
        if family is not None and family not in METHOD_FAMILIES:
            raise ValueError(
                f"family must be one of {list(METHOD_FAMILIES)}, got {family!r}"
            )
        manifest = self._load_dataset(dataset_id)[1] if dataset_id is not None else None
        store = LeaderboardStore(self._workspace.ml_leaderboard)
        entries = store.entries(
            dataset_id=dataset_id,
            symbol=symbol,
            timeframe=timeframe,
            horizon=horizon,
            feature_set=feature_set,
            family=family,
        )
        if manifest is not None:
            for entry in entries:
                validate_dataset_context(entry, manifest)
        if not entries:
            raise ValueError(
                "no recorded evaluations; call evaluate_signal with record=True first"
            )
        ranking = self._assemble_signal_ranking(
            entries,
            metric,
            allow_parameter_axes=allow_parameter_axes,
            allow_mixed=allow_mixed,
            manifest=manifest,
            require_verified_baseline=require_verified_baseline,
        )
        ranked_rows = ranking.ranked[:top_k] if top_k is not None else ranking.ranked
        return {
            "success": True,
            "source": "signal",
            "metric": ranking.metric,
            "direction": ranking.direction,
            "n_candidates": ranking.n_candidates,
            "n_ranked": len(ranked_rows),
            "context": ranking.context,
            "families": ranking.families,
            "parameter_axes": ranking.parameter_axes,
            "market_comparison": ranking.market_comparison,
            "ranked": [
                {
                    "source": "signal",
                    "rank": item.rank,
                    "entry_id": item.entry.entry_id,
                    "series_artifact_id": item.entry.series_artifact_id,
                    "label": item.entry.label,
                    "model_id": item.entry.model_id,
                    "dataset_id": item.entry.dataset_id,
                    "method_family": item.entry.family,
                    "method_name": item.entry.method_name,
                    "training_dataset_id": item.entry.training_dataset_id,
                    "producer_source": item.entry.producer_source.value,
                    "horizon": item.entry.context.horizon,
                    "window": item.entry.context.window,
                    "n_quantiles": item.entry.context.n_quantiles,
                    "parameters": dict(item.entry.parameters),
                    "signal_fingerprint": item.entry.signal_fingerprint,
                    "value": item.value,
                    "tied": item.tied,
                    "n_observations": item.entry.n_observations,
                    "summary": {
                        key: None if value is None else float(value)
                        for key, value in summarize_signal_metrics(
                            dict(item.entry.metrics)
                        ).items()
                        if value is None or isinstance(value, (int, float))
                    },
                }
                for item in ranked_rows
            ],
            "skipped": [
                {
                    "source": "signal",
                    "entry_id": item.entry.entry_id,
                    "series_artifact_id": item.entry.series_artifact_id,
                    "label": item.entry.label,
                    "method_family": item.entry.family,
                    "method_name": item.entry.method_name,
                    "training_dataset_id": item.entry.training_dataset_id,
                    "producer_source": item.entry.producer_source.value,
                    "reason": item.reason,
                    # A candidate with no score is still a point on the grid:
                    # without these coordinates a failed run leaves a hole that
                    # reads as two adjacent settings.
                    "horizon": item.entry.context.horizon,
                    "window": item.entry.context.window,
                    "n_quantiles": item.entry.context.n_quantiles,
                }
                for item in ranking.skipped
            ],
            "caveats": list(ranking.caveats),
        }

    def rank_signal_candidates(
        self,
        metric: str,
        *,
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
        """Page recorded evaluations after comparing the full set on a signal metric."""
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100")
        result = self.leaderboard(
            metric,
            dataset_id=dataset_id,
            symbol=symbol,
            timeframe=timeframe,
            horizon=horizon,
            feature_set=feature_set,
            family=family,
            allow_mixed=allow_mixed,
            allow_parameter_axes=allow_parameter_axes,
            require_verified_baseline=require_verified_baseline,
        )
        ranked, skipped = result["ranked"], result["skipped"]
        total = max(len(ranked), len(skipped))
        if offset > total:
            raise ValueError(f"offset exceeds ranked row count ({total})")
        end = min(offset + limit, total)
        return {
            **result,
            "ranked": ranked[offset:end],
            "skipped": skipped[offset:end],
            "n_skipped": len(skipped),
            "offset": offset,
            "limit": limit,
            "next_offset": end if end < total else None,
        }

    def evaluation_series_page(
        self,
        *,
        kind: str | None = None,
        dataset_id: str | None = None,
        entry_id: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Discover bounded saved series without loading any model."""
        raw = self.series_store.page(
            kind=kind,
            dataset_id=dataset_id,
            entry_id=entry_id,
            offset=offset,
            limit=limit,
        )
        keys = (
            "artifact_id",
            "kind",
            "evaluation_id",
            "dataset_id",
            "entry_id",
            "row_count",
            "training_status",
            "holdout_relationship",
            "created_at",
        )
        return {
            **raw,
            "items": [{key: item[key] for key in keys} for item in raw["items"]],
        }

    def evaluation_series_export(self, artifact_id: str) -> dict[str, Any]:
        """Read one complete saved series; missing evidence stays unavailable."""
        try:
            return self.series_store.export(artifact_id)
        except FileNotFoundError as error:
            raise ValueError(
                f"evaluation series {artifact_id} is unavailable"
            ) from error

    def evaluation_series_rows_page(
        self, artifact_id: str, *, offset: int = 0, limit: int = 50
    ) -> dict[str, Any]:
        """Read one artifact's rows in pages that reassemble to the export."""
        try:
            return self.series_store.rows_page(artifact_id, offset=offset, limit=limit)
        except FileNotFoundError as error:
            raise ValueError(
                f"evaluation series {artifact_id} is unavailable"
            ) from error

    def cleanup_evaluation_series(
        self, *, protected: Sequence[str] | None = None
    ) -> dict[str, Any]:
        """Remove unreferenced series; reports must name what they protect."""
        store = self.series_store
        with store.lock:
            if protected is None:
                referenced = {
                    entry.series_artifact_id
                    for entry in LeaderboardStore(
                        self._workspace.ml_leaderboard
                    ).entries()
                    if entry.series_artifact_id
                }
            else:
                referenced = set(protected)
            removed = store.prune(protected=frozenset(referenced))
        return {
            "success": True,
            "removed": removed,
            "protected_count": len(referenced),
        }

    def protect_evaluation_series(self, artifact_ids: Sequence[str]) -> int:
        """Keep artifacts cited by a saved report out of later cleanup."""
        for artifact_id in artifact_ids:
            self.series_store.protect(artifact_id)
        return len(set(artifact_ids))

    def build_dataset(
        self,
        *,
        symbol: str,
        timeframe: str,
        start_date: str,
        end_date: str,
        feature_set: str,
        horizon: int = 1,
        source: str = "binance_vision",
        market_type: str = "futures/um",
    ) -> dict[str, Any]:
        """Build immutable labelled features from existing cached OHLCV bars.

        Targets are signs of forward returns over ``horizon`` source bars.
        Drop incomplete feature/label rows here; feature builders preserve rows.
        Unknown features, non-positive horizons and missing market data fail.
        """
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        entry = self._feature_set(feature_set)

        labelled = self._symbol_frame(
            symbol=symbol,
            timeframe=timeframe,
            start_date=start_date,
            end_date=end_date,
            entry=entry,
            horizon=horizon,
            source=source,
            market_type=market_type,
        )
        dataset = labelled.frame
        dropped_rows = labelled.dropped_rows

        feature_columns = list(entry.columns)
        parquet_path, manifest = MLDatasetStore(self._workspace.ml_datasets).save(
            dataset,
            {
                "kind": "single",
                "symbol": symbol,
                "timeframe": timeframe,
                "start_date": start_date,
                "end_date": end_date,
                "source": source,
                "market_type": labelled.raw_market["market_type"],
                "feature_set": feature_set,
                "feature_columns": feature_columns,
                "code_fingerprint": self._code_fingerprint(),
                "label_column": "target",
                "horizon": horizon,
                "dropped_rows": int(dropped_rows),
                "raw_market": {
                    "version": RAW_MARKET_VERSION,
                    "series": [labelled.raw_market],
                },
            },
        )
        dataset_id = manifest["dataset_id"]
        content_hash = manifest["content_hash"]
        return {
            "success": True,
            "dataset": {
                "dataset_id": dataset_id,
                "source": manifest["source"],
                "market_type": manifest["market_type"],
                "symbol": symbol,
                "timeframe": timeframe,
                "start_date": start_date,
                "end_date": end_date,
                "feature_set": feature_set,
                "horizon": horizon,
                "rows": int(len(dataset)),
                "dropped_rows": int(dropped_rows),
                "n_features": len(feature_columns),
                "feature_columns": feature_columns,
                "label_column": "target",
                "content_hash": content_hash,
                "raw_market": manifest["raw_market"],
                "path": str(parquet_path),
                # Cache-hit status must not change dataset identity.
                "features_from_cache": labelled.features_from_cache,
            },
        }

    def build_panel(
        self,
        *,
        symbols: Sequence[str],
        timeframe: str,
        start_date: str,
        end_date: str,
        feature_set: str,
        horizon: int = 1,
        source: str = "binance_vision",
        market_type: str = "futures/um",
        calendar_mode: str = "intersection",
        missing_policy: str = "drop",
        max_staleness: int | None = None,
    ) -> dict[str, Any]:
        """Build a shared-calendar panel from at least two distinct symbols.

        Compute each symbol's features and labels before alignment. Intersection
        keeps common dates; union applies drop, error or forward-fill handling.
        Forward fill carries original values and label intervals for at most
        ``max_staleness`` calendar positions (``None`` is unbounded). Retain only
        dates every symbol supplies. Symbol order does not affect identity.

        Invalid symbols, features, calendar options or cached data fail.
        """
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        ordered = self._panel_symbols(symbols)
        mode = self._enum(CalendarMode, calendar_mode, "calendar mode")
        policy = self._enum(MissingPolicy, missing_policy, "missing policy")
        entry = self._feature_set(feature_set)

        frames: dict[str, pd.DataFrame] = {}
        raw_series: list[RawMarketSeries] = []
        dropped_rows = 0
        features_from_cache = True
        for symbol in ordered:
            labelled = self._symbol_frame(
                symbol=symbol,
                timeframe=timeframe,
                start_date=start_date,
                end_date=end_date,
                entry=entry,
                horizon=horizon,
                source=source,
                market_type=market_type,
            )
            dropped_rows += labelled.dropped_rows
            # A panel is cached only when every symbol is a hit.
            features_from_cache = features_from_cache and labelled.features_from_cache
            frames[symbol] = labelled.frame.set_index("timestamp")
            raw_series.append(labelled.raw_market)

        alignment = align_frames(
            frames, mode=mode, policy=policy, max_staleness=max_staleness
        )
        panel = (
            pd.concat(
                [alignment.frames[symbol] for symbol in ordered],
                keys=list(ordered),
                names=["symbol", "timestamp"],
            )
            .reset_index()
            .reset_index(drop=True)
        )

        calendar = self._calendar_summary(alignment, mode, policy, max_staleness)
        feature_columns = list(entry.columns)
        # Inactive options are normalized so identical panel requests share identity.
        inert = mode is CalendarMode.INTERSECTION
        calendar["missing_policy"] = "drop" if inert else policy.value
        calendar["max_staleness"] = None if inert else max_staleness
        parquet_path, manifest = MLDatasetStore(self._workspace.ml_datasets).save(
            panel,
            {
                "kind": "panel",
                "symbols": list(ordered),
                "timeframe": timeframe,
                "start_date": start_date,
                "end_date": end_date,
                "source": source,
                "market_type": raw_series[0]["market_type"],
                "feature_set": feature_set,
                "feature_columns": feature_columns,
                "code_fingerprint": self._code_fingerprint(),
                "label_column": "target",
                "horizon": horizon,
                "n_dates": int(alignment.calendar.n_dates),
                "dropped_rows": int(dropped_rows),
                "calendar": calendar,
                "raw_market": {"version": RAW_MARKET_VERSION, "series": raw_series},
            },
        )
        dataset_id = manifest["dataset_id"]
        content_hash = manifest["content_hash"]
        return {
            "success": True,
            "panel": {
                "dataset_id": dataset_id,
                "source": manifest["source"],
                "market_type": manifest["market_type"],
                "symbols": list(ordered),
                "timeframe": timeframe,
                "start_date": start_date,
                "end_date": end_date,
                "feature_set": feature_set,
                "horizon": horizon,
                "rows": int(len(panel)),
                "n_symbols": len(ordered),
                "n_dates": int(alignment.calendar.n_dates),
                "dropped_rows": int(dropped_rows),
                "n_features": len(feature_columns),
                "feature_columns": feature_columns,
                "label_column": "target",
                "calendar": calendar,
                "content_hash": content_hash,
                "raw_market": manifest["raw_market"],
                "path": str(parquet_path),
                "features_from_cache": features_from_cache,
            },
        }

    def train_model(
        self,
        *,
        dataset_id: str,
        model_kind: str,
        parameters: dict[str, Any] | None = None,
        validation: str | None = None,
        n_folds: int = 5,
        embargo: int = 0,
        min_train_bars: int | None = None,
    ) -> dict[str, Any]:
        """Fit a registered direction model and persist its pickled artifact.

        The final artifact fits all dataset rows; its training-data predictions
        are in-sample. Optional validation fits separate fold models and returns
        scores, not out-of-fold predictions. Walk-forward trains on the past;
        K-fold is retrospective. ``None`` skips validation.

        Purging uses saved label intervals and horizon; ``embargo`` adds a gap.
        ``min_train_bars`` counts distinct dates and defaults to half a block,
        leaving room for the first walk-forward fold's purge. Artifact identity
        binds effective parameters, ordered features and model bytes.

        Invalid IDs, model kinds, parameters or fold geometry raise ``ValueError``.
        """
        return MLTrainingService(self._workspace).train_model(
            dataset_id=dataset_id,
            model_kind=model_kind,
            parameters=parameters,
            validation=validation,
            n_folds=n_folds,
            embargo=embargo,
            min_train_bars=min_train_bars,
        )

    def predict(self, *, model_id: str, dataset_id: str) -> dict[str, Any]:
        """Predict with a verified stored model and dataset in saved row order.

        Verify blob integrity and exact ordered features before unpickling.
        Workspace model files must be trusted: hashing is not a sandbox.
        Return signals and saved forward returns; prediction does not establish
        out-of-sample provenance. Invalid IDs, blobs or feature contracts fail.
        """
        if not _MODEL_ID.match(model_id):
            raise ValueError(f"malformed model_id: {model_id}")
        frame, manifest = self._load_dataset(dataset_id)

        store = ModelArtifactStore(self._workspace.models)
        if not store.exists(model_id):
            raise ValueError(f"unknown model_id: {model_id}")
        try:
            artifact, model_bytes = store.load_with_bytes(model_id)
        except FileNotFoundError as exc:
            raise ValueError(f"model blob missing for id: {model_id}") from exc

        expected = tuple(manifest["feature_columns"])
        if tuple(artifact.feature_names) != expected:
            raise ValueError(
                "feature contract mismatch: model was trained on "
                f"{list(artifact.feature_names)} but the dataset supplies "
                f"{list(expected)}"
            )

        model = pickle.loads(model_bytes)
        signal = model.predict(frame).to_numpy(dtype=float).tolist()
        realized = frame["forward_return"].to_numpy(dtype=float).tolist()
        return {
            "success": True,
            "prediction": {
                "model_id": model_id,
                "dataset_id": dataset_id,
                "model_name": artifact.model_name,
                "framework": artifact.framework,
                "n_rows": len(signal),
                "horizon": int(manifest["horizon"]),
                "signal": signal,
                "forward_returns": realized,
                # Covers every saved row, not a page, so a re-run can be
                # compared with the fingerprint stored on the leaderboard.
                "signal_fingerprint": signal_fingerprint(signal),
            },
        }

    def predict_page(
        self,
        *,
        model_id: str,
        dataset_id: str,
        offset: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Expose a bounded preview; complete arrays stay in backend computation."""
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer between 1 and 500")
        prediction = self.predict(model_id=model_id, dataset_id=dataset_id)[
            "prediction"
        ]
        total = int(prediction["n_rows"])
        if offset > total:
            raise ValueError(f"offset exceeds prediction row count ({total})")
        end = min(offset + limit, total)
        return {
            "success": True,
            "prediction": {
                **prediction,
                "signal": prediction["signal"][offset:end],
                "forward_returns": prediction["forward_returns"][offset:end],
                "offset": offset,
                "limit": limit,
                "next_offset": end if end < total else None,
            },
        }

    def evaluate_prediction(
        self,
        *,
        model_id: str,
        dataset_id: str,
        window: int = 60,
        n_quantiles: int = 5,
        record: bool = False,
    ) -> dict[str, Any]:
        """Evaluate the entire verified model/dataset pair without an array relay.

        The dataset fixes row order, realised returns and the label horizon.
        Model identity establishes which saved model produced the signal; it
        does not establish that the evaluation rows were held out of training.
        """
        prediction = self.predict(model_id=model_id, dataset_id=dataset_id)[
            "prediction"
        ]
        result = self._evaluate_signal(
            prediction["signal"],
            prediction["forward_returns"],
            producer_source=ProducerSource.BACKEND_MODEL,
            horizon=prediction["horizon"],
            window=window,
            n_quantiles=n_quantiles,
            record=record,
            model_id=model_id,
            dataset_id=dataset_id,
        )
        return {**result, "model_id": model_id, "dataset_id": dataset_id}

    def evaluate_rule(
        self,
        *,
        dataset_id: str,
        column: str,
        threshold: float,
        direction: str = "above",
        window: int = 60,
        n_quantiles: int = 5,
        record: bool = False,
    ) -> dict[str, Any]:
        """Evaluate one threshold rule on a saved dataset, with no model involved.

        The rule reads a feature column of the dataset, so it is scored on the
        same rows and realised returns as every model trained on that version.
        Recording it with ``record=True`` places it on the same leaderboard
        under the ``rule`` family, which is what makes "did fitting beat a
        hand-set level" answerable from one table.

        Panel datasets, unknown or reserved columns, a non-finite column and a
        constant signal are refused. Binary signals still use the shared
        simulator's historical warm-up and horizon grid, not direct positions.
        """
        frame, manifest = self._load_dataset(dataset_id)
        if manifest.get("kind") == "panel":
            raise ValueError(
                "evaluate_rule requires a single-symbol dataset; a rule has no "
                "cross-sectional notion of a signal"
            )
        features = [str(name) for name in manifest.get("feature_columns") or []]
        if column not in features:
            raise ValueError(
                f"unknown rule column {column!r}; this dataset supplies "
                f"{features}. Reserved names such as forward_return or target "
                "are never readable"
            )
        rule = ThresholdRule.create(
            column=column, threshold=threshold, direction=direction
        )
        signal = rule.signal(frame[column].to_numpy(dtype=float))
        result = self._evaluate_signal(
            [float(value) for value in signal],
            frame["forward_return"].to_numpy(dtype=float).tolist(),
            producer_source=ProducerSource.BACKEND_RULE,
            horizon=int(manifest["horizon"]),
            window=window,
            n_quantiles=n_quantiles,
            record=record,
            dataset_id=dataset_id,
            method_family="rule",
            method_name=rule.name,
            method_parameters=rule.parameters,
        )
        return {**result, "dataset_id": dataset_id, "rule": rule.name}

    def _load_dataset(self, dataset_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Read the exact verified bytes of an immutable dataset version."""
        return MLDatasetStore(self._workspace.ml_datasets).load(dataset_id)

    @staticmethod
    def _feature_set(name: str) -> FeatureSet:
        """Resolve a feature set by name, as a ``ValueError`` for the tools."""
        try:
            return get_feature_set(name)
        except KeyError as exc:
            raise ValueError(f"unknown feature set: {name}") from exc

    @staticmethod
    def _market_identity(
        source: str,
        market_type: str,
        timeframe: str,
        start_date: str,
        end_date: str,
        symbol: str,
    ) -> DataIdentity:
        return DataIdentity.market(
            DataConfig(source=source, market_type=market_type),
            MarketDataRequest(
                symbol=symbol,
                timeframe=timeframe,
                start_date=start_date,
                end_date=end_date,
            ),
        )

    def _cached_bars(
        self,
        *,
        symbol: str,
        timeframe: str,
        start_date: str,
        end_date: str,
        source: str,
        market_type: str,
    ) -> pd.DataFrame:
        """Load one symbol's cached OHLCV bars, or say what is missing."""
        loaded = self._data_service.load_cached(
            symbol=symbol,
            timeframe=timeframe,
            start_date=start_date,
            end_date=end_date,
            source=source,
            market_type=market_type,
        )
        frame = loaded.frame.reset_index(drop=True)
        missing = [column for column in OHLCV_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"cached data is missing columns: {', '.join(missing)}")
        return frame

    def _feature_frame(
        self,
        bars: pd.DataFrame,
        *,
        symbol: str,
        timeframe: str,
        entry: FeatureSet,
    ) -> tuple[pd.DataFrame, bool]:
        """Return bars plus features and a cache-hit flag.

        Cache features before labelling so the same matrix serves all horizons.
        """
        identity = FeatureCacheIdentity(
            symbol=symbol,
            timeframe=timeframe,
            # Hash bar values in fixed column order, independent of file encoding.
            data_fingerprint=data_fingerprint(bars.loc[:, list(OHLCV_COLUMNS)]),
            feature_set=entry.name,
            code_fingerprint=self._code_fingerprint(),
        )
        cached = self._feature_cache.load(identity, feature_columns=entry.columns)
        features = (
            entry.build(bars) if cached is None else cached.reset_index(drop=True)
        )
        frame = bars.copy()
        for column in entry.columns:
            frame[column] = features[column]
        if cached is None:
            self._feature_cache.save(identity, frame, feature_columns=entry.columns)
        return frame, cached is not None

    def _symbol_frame(
        self,
        *,
        symbol: str,
        timeframe: str,
        start_date: str,
        end_date: str,
        entry: FeatureSet,
        horizon: int,
        source: str,
        market_type: str,
    ) -> LabelledFrame:
        """Label one symbol before panel alignment, dropping incomplete rows."""
        bars = self._cached_bars(
            symbol=symbol,
            timeframe=timeframe,
            start_date=start_date,
            end_date=end_date,
            source=source,
            market_type=market_type,
        )
        raw_market = raw_market_series(
            bars,
            self._market_identity(
                source, market_type, timeframe, start_date, end_date, symbol
            ),
        )
        dataset, features_from_cache = self._feature_frame(
            bars, symbol=symbol, timeframe=timeframe, entry=entry
        )
        dataset["raw_row"] = np.arange(len(bars), dtype=np.int64)
        forward = forward_returns(dataset["close"], horizon)
        # Keep returns for evaluation; training selects declared features only.
        dataset["forward_return"] = forward
        dataset["target"] = np.sign(forward).astype(float)
        dataset["label_start"] = dataset["timestamp"]
        dataset["label_end"] = dataset["timestamp"].shift(-horizon)

        rows_before = len(dataset)
        dataset = dataset.dropna(
            subset=[*entry.columns, "target", "forward_return", "label_end"]
        ).reset_index(drop=True)
        dropped_rows = rows_before - len(dataset)
        if dataset.empty:
            raise ValueError(f"no rows remain for {symbol} after dropping features")
        return LabelledFrame(
            frame=dataset,
            dropped_rows=dropped_rows,
            features_from_cache=features_from_cache,
            raw_market=raw_market,
        )

    @staticmethod
    def _panel_symbols(symbols: Sequence[str]) -> tuple[str, ...]:
        """Normalise the panel's symbol list: trimmed, unique, sorted."""
        cleaned = [symbol.strip() for symbol in symbols]
        if not cleaned or any(not symbol for symbol in cleaned):
            raise ValueError("at least one symbol is required")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError(f"duplicate symbols: {sorted(cleaned)}")
        ordered = tuple(sorted(set(cleaned)))
        if len(ordered) < 2:
            raise ValueError(
                "a panel needs at least two distinct symbols; use build_dataset for one"
            )
        return ordered

    @staticmethod
    def _enum(enum_cls: type[_EnumT], value: str, label: str) -> _EnumT:
        """Coerce an LLM-supplied option, naming the field in the error."""
        try:
            return enum_cls(value)
        except ValueError as exc:
            raise ValueError(f"unknown {label}: {value}") from exc

    @staticmethod
    def _calendar_summary(
        alignment: PanelAlignment,
        mode: CalendarMode,
        policy: MissingPolicy,
        max_staleness: int | None,
    ) -> dict[str, Any]:
        """Render the alignment's audit trail as a JSON-safe report."""
        return {
            "mode": mode.value,
            "missing_policy": policy.value,
            "max_staleness": max_staleness,
            "n_dates": int(alignment.calendar.n_dates),
            "start_date": alignment.calendar.start.isoformat(),
            "end_date": alignment.calendar.end.isoformat(),
            "n_dropped_dates": len(alignment.dropped_dates),
            "dropped_dates": [
                date.isoformat()
                for date in alignment.dropped_dates[:_MAX_REPORTED_DATES]
            ],
            "coverage": [
                {
                    "symbol": item.symbol,
                    "n_present": item.n_present,
                    "n_calendar_dates": item.n_calendar_dates,
                    "n_missing": item.n_missing,
                    "coverage": item.coverage,
                    "missing": [
                        date.isoformat() for date in item.missing[:_MAX_REPORTED_DATES]
                    ],
                }
                for item in alignment.coverage
            ],
            "forward_filled": dict(alignment.forward_filled),
        }

    @staticmethod
    def _align_length(
        signal: list[float], forward_returns: list[float]
    ) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "signal": pd.Series(signal, dtype=float),
                "forward": pd.Series(forward_returns, dtype=float),
            }
        )
        return frame.replace([np.inf, -np.inf], np.nan).dropna()

    @staticmethod
    def _finite(value: object) -> float | int | None:
        """Copy a finite number, mapping missing or non-finite inputs to None."""
        if value is None:
            return None
        number = float(value)  # type: ignore[arg-type]
        return number if math.isfinite(number) else None

    @staticmethod
    def _feature_set_summary(entry: FeatureSet) -> dict[str, Any]:
        return {
            "name": entry.name,
            "description": entry.description,
            "n_columns": len(entry.columns),
            "columns": list(entry.columns),
            "tags": list(entry.tags),
        }

    @staticmethod
    def _model_kind_summary(entry: RegisteredModelKind) -> dict[str, Any]:
        defaults = entry.config_cls().model_dump()
        return {
            "name": entry.name,
            "description": entry.description,
            "framework": entry.framework,
            "default_parameters": defaults,
        }

    @staticmethod
    def _evaluation_id(
        signal: list[float],
        forward_returns: list[float],
        horizon: int,
        window: int,
        n_quantiles: int,
    ) -> str:
        payload = json.dumps(
            {
                "signal": [float(value) for value in signal],
                "forward": [float(value) for value in forward_returns],
                "horizon": horizon,
                "window": window,
                "n_quantiles": n_quantiles,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"eval_{digest[:16]}"
