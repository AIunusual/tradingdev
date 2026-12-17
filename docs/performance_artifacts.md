# Performance Artifacts

Saved metric definitions, observation streams and integrity rules. Use
[Run Artifacts](run_artifacts.md#mcp-lookup) for discovery and query entry points,
and [Reports](reports.md) for derived HTML presentation.

## Metric Interpretation

Use `get_metric_catalog` for current metric definitions, units, applicability and
optimization directions, maintained in
[the metric catalog](../src/tradingdev/domain/performance/catalog.py). Historical
`get_run_metrics` reads each run's saved definitions rather than substituting
today's catalog. Summary omission does not imply an absent calculation.

`periods_per_year` means observed UTC daily returns per year, independent of bar
timeframe. `risk_free_rate` and `required_return` are annual decimal rates;
missing market dates are not filled with zero returns. Bar-level `max_drawdown`
is a nonnegative fraction and `max_drawdown_amount` a nonnegative quote-currency
amount; Calmar instead uses daily drawdown (`daily_max_drawdown`). A factor of 52
does not enable weekly annualization. Optimization rejects objectives whose
required daily observations are unavailable before creating a job.

Volume mode has no initial-capital return basis: use amount-based PnL/drawdown,
not missing returns as zero. Trade count, win rate, profit factor and expectancy
refer to closed trades after entry/exit costs; open trades are counted separately.

New runs use QuantStats for return/risk statistics and retain VectorBT's
closed-trade statistics. Sharpe uses the configured risk-free rate and Sortino
uses the separately configured required return, both converted to an observed-day
rate before calling QuantStats. Negative rates retain the same interpretation.
The `excess_return_adjustment` setting records this conversion. QuantStats's
automatic price detection cannot accept some valid nonnegative returns above
100%, and its drawdown interface requires timestamps. Narrow numerical fallbacks
preserve the metric definitions in these cases; `metadata.calculation_fallbacks`
records each affected metric's actual `provider` and `reason`, with its package
version in `metadata.providers`. Missing dates are never fabricated for these
calculations. No observed drawdown makes Calmar unavailable, and positive returns
with no downside make Sortino unbounded, rather than a finite zero. Historical
Empyrical results retain their original saved definitions, providers and values.

Annualized metrics, `daily_max_drawdown`, and daily/monthly PnL statistics require
a declared bar frequency of one day or finer. Coarser or unrecognized frequencies
retain bar observations, total return/PnL, bar drawdown, observed date/month counts
and trade statistics. Their `return_sampling` and `calmar_drawdown_sampling`
settings are `unavailable`, and converted per-period rates are `null`. Frequency
validation does not infer bar duration from missing dates or synthesize daily
equity. Existing saved results remain snapshots; this correction does not
recalculate previously published artifacts.

## Performance Scopes and Provenance

`performance.json` schema version 1 records `run_id`, `manifest_hash`,
`default_scope`, `scopes`, `definitions`, and optionally `benchmarks` and
`optimization_selection`. Each scope contains `values` and `metadata`, its
engine `mode`, `kind`, `split`, optional
fold/trial index, and parameter values. Definition snapshots describe unit,
provider, meaning, applicability, summary selection and optimization direction.
They are saved with the result; queries do not substitute the current catalog.

| Run type | Scopes | Default |
| --- | --- | --- |
| Backtest | `full` | `full` |
| Walk-forward | `fold/<index>/train`, `fold/<index>/test`, `test_summary` | `test_summary` |
| Optimization | `trial/<index>/train`, `test` | `test` |

New backtest and walk-forward scopes record the manifest's fixed, effective
constructor parameters, including defaults, in `parameters`. This includes
`test_summary`: its parameters describe the initial execution settings, not an
aggregation of learned fold settings. Generated strategies use their constructor
arguments; bundled strategies use the constructor's `config` object. Actual
values reported by `strategy.get_parameters()` are saved separately in
`metadata.strategy_parameters` for the full backtest or each train/test fold.
Walk-forward captures each fold's values independently after fitting; later
folds cannot overwrite earlier snapshots. The summary retains those values in
`metadata.fold_metadata`.

A strategy can report
`metadata.rolling_trace`: the rolls it actually ran, each with its training
window, labelled rows, whether a model was fitted, and how many bars it scored.
The optional trace hook is saved beside `strategy_parameters` for a full backtest,
each walk-forward fold frame, each fixed-comparison candidate, each optimization
training trial and the optimization's selected `test` evaluation. For bundled
ML strategies it is recorded for both automatic and named geometry; other
strategies that do not implement the hook retain their existing metadata. These
bundled strategies require training and support walk-forward execution only;
the hook on the other paths does not expand their supported modes. A supported
comparison candidate is a backtest in its own right, so its `full` scope can
carry the trace.
A fold captures an independent deep snapshot of the trace of each
frame separately, because the training replay and the evaluation frame call
`generate_signals` in turn and each produces its own schedule.
SafetyVolume's top-level trace describes its risk model. When ML direction is
enabled, `direction` contains another complete trace for that model; it remains
available in the saved artifact rather than in the compact query projection.

| Field | Meaning |
| --- | --- |
| `scheme` | `automatic` or the declared scheme name. |
| `rtype` | Effective window shape: `ROLL_SD` slides, `ROLL_EX` expands. |
| `step` | Effective bars between retrains, after defaults were resolved. |
| `window_size` | Effective sliding length, or null for an expanding window. |
| `min_train_bars` | Labelled rows a window must offer before a refit is attempted. |
| `predict_lookback` | Maximum preceding context bars, excluding the scored bar; the scored bar is also supplied, for up to `predict_lookback + 1` rows. |
| `label_horizon` | Bars a label reads ahead; rows past it are dropped before fitting. |
| `initial_model_available` | Whether the complete initial training frame precedes scoring; otherwise scoring waits for a successful refit. |
| `bars` | All bars in the scored frame, including unscored bars; overlap is removed from training history, not this frame. |
| `bars_scored` | Bars it actually scored; missing features or no available model leave the remainder. |
| `unscored_bars` | Positions that could not be scored; empty when every bar was. |
| `unavailable_counts` | Counts by unavailable reason; definitions are maintained in [UnavailableReason](../src/tradingdev/domain/ml/rolling_gen/engine.py). |
| `rolls` | One entry per roll, in order. |

Each `rolls` entry carries `index`; `retrain_bar`, its position in the scored
frame of the scheduled retrain attempt (fitting can be skipped); `train_start` and `train_end`, half-open
positions in the concatenated history-plus-scored frame, ending at the bar being
scored; `test_start` and `test_end`, the scored-frame interval that model was
assigned to score; `n_train_rows`, the labelled rows the window offered — zero
when the raw window could not contain one mature feature row and transformation
was not attempted;
`trained`, false when the window was too small and the previous model was kept;
and `bars_scored`, the subset of its interval that was actually scored.

`get_run_metrics` and `compare_runs` return a compact projection of every
`rolling_trace`, including nested `test_summary.metadata.fold_metadata` traces.
It retains scalar geometry and scored counts, plus `roll_count`,
`trained_roll_count` and `unscored_bar_count` (null when the corresponding list
was not recorded; trained count is also null if any training flag is missing or
not a boolean). `representation: "summary"` and `content_included: false`
make the omission explicit.

For published runs, `rolls` and `unscored_bars` remain complete in
`performance.json`. Use the returned `artifact_id` with
`get_artifact(include_content=true)` and its bounded text pagination.
`json_pointer` locates the trace in the saved JSON document, with JSON Pointer
escaping for slash and tilde in path components.
The saved trace remains the source for reports.

For partial optimization scopes, `get_run_metrics` summarizes the trace from
the SQLite trial ledger and sets
`content_unavailable_reason: "partial_optimization_ledger"`. The response omits
`artifact_id` and `json_pointer`. The current query API exposes only the summary
for these scopes.

Coordinates are positions rather than timestamps, and they use two frames.
`train_start` and `train_end` are positions in the concatenated
history-plus-scored frame. `retrain_bar`, `test_start`, `test_end` and every entry
of `unscored_bars` are positions in the scored frame alone. A bar's model is
therefore the roll whose `test_start`–`test_end` interval contains its
scored-frame position, unless that position appears in `unscored_bars`.

Optimization keeps its existing meaning: `parameters` contains the trial's
searched values (or the selected values for `test`), while
`metadata.strategy_parameters` contains the strategy's complete reported values.
Previously published artifacts are read unchanged. In older artifacts, full and
summary parameters may be empty and fold parameters may contain fitted values;
queries do not infer missing values from current strategy files.

Indices are zero-based. Optimization's `selected_train_scope` identifies the
winning training trial. A `backtest` scope contains scalar values; the
`fold_summary` scope contains `mean`, `std`, `min`, `max` and `valid_count` per
metric. Fold summaries are descriptive distributions, not portfolio returns over
the concatenated test periods, and have no fabricated observation series.

Metadata records provider versions, annualization and rate settings, daily return
sampling, bar drawdown sampling, UTC calendar aggregation, cost model, execution
context, and unavailable-value reasons. Examples include `not_applicable`,
`missing_annualization`, `missing_timestamps`, `no_trades`, `zero_denominator`,
`unbounded`, `unsupported_daily_sampling` (bars coarser than daily), and
`unknown_bar_frequency`. Numeric JSON values remain finite; unavailable values
use `null`.

`observations.json` has the same run and manifest identity. Backtest scopes retain
initial capital, equity, per-bar returns, UTC ISO timestamps and normalized trade
records. Each saved ISO timestamp identifies a fixed instant. A date alone means
midnight UTC, and a timestamp without an offset uses UTC. Instants must be
unique and strictly increasing within each scope. Publication and structured
observation reads validate the entire file. A relative label such as `today`
or `now` in any scope makes the file invalid, including for queries of another
scope (`performance_artifact_invalid`). After checking registration, path and digest,
[`PerformanceStore.load_observations`](../src/tradingdev/adapters/storage/performance.py) decodes the
observation bundle and validates it against the performance bundle. If either step
fails and the bytes are valid UTF-8, the store attaches the artifact ID and verified
SHA-256 to its error. [`TradeHistoryService.load_run`](../src/tradingdev/app/trade_history_service.py)
uses that reference to tell the caller how to inspect the original. A subsequent
failure to verify approved research bounds returns `research_evidence_invalid`
without this inspection hint.

To inspect the registered bytes through MCP, use the ID with `get_artifact(include_content=true)` and pass
the registered SHA-256 as `expected_sha256` on every page. See
[Reading Artifact Text](run_artifacts.md#reading-artifact-text) for paging details.
For a published run, `get_run_metrics` and `compare_runs` can still read saved
scope metrics if the separate `performance.json` verifies.
[Optimization selection evidence](#optimization-selection-evidence) also needs the
original observations when the bundle has no saved selection summary.

Volume returns and missing timestamps remain `null`. Available equity,
return and timestamp arrays align by bar; trade indices refer to that scope's
arrays. Open marks are separate from executed exits.

New signal-mode scopes additionally save `execution_records` and `account_history`.
Each execution record is one native VectorBT order attempt, including filled,
ignored and rejected outcomes. A reversal may be one fill closing a position and
opening the opposite position; it is not split into invented orders. Records keep
bar index/time, native IDs, requested size/type/direction/price/costs, actual filled
size/price/fees, original OHLC and cash/position/free-cash/debt/equity before and
after the attempt. An unlimited requested size is represented by a finite/null
value plus an explicit kind instead of emitting JSON Infinity. Unfilled attempts
never carry executed order details. Timestamps identify the bar, not an exact
intrabar fill or exchange order-book quote.

Before/after equity is cash plus signed position valued at the saved request price
before slippage. VectorBT's default log value is not updated after every fill;
the new records do not enable `update_value` or change simulation sizing to obtain
different log values. End-of-bar `account_history` comes from portfolio accessors
and contains cash, free cash, signed position, asset value, close price and equity.
These use VectorBT generic accounting, not exchange wallet, perpetual-contract
margin, liquidation or funding accounting. A negative position denotes short
base-asset quantity; it is not a stock share count. Market fields are the original
bar, so a daily record cannot supply intraday bid/ask prices.

The metadata's `observations` block declares availability and valuation/time
semantics. Old JSON missing these optional fields loads as `null` (`not_recorded`);
volume mode remains `null` (`unsupported_volume_accounting`). New signal runs with
no attempts save `[]`, meaning recorded but empty. No historical field is guessed
from paired trades. Filled transitions are checked against native orders and
accounting identities, and saved account/bar/timestamp/equity arrays must align.

For an incomplete optimization, use the trial ledger to discover explicitly
queryable scopes. See [optimization trial results](run_artifacts.md#optimization-trial-results)
for the partial result contract.

`get_run_metrics` defaults to the run's saved default scope; omit `metric_ids` to
read that scope in full. Unknown scopes and metric IDs produce structured errors
with discovery information. Summary omission never affects calculation or storage.
`get_run`, `get_run_metrics`, and each `compare_runs` row also return
`display_metrics` alongside unchanged raw `metrics`. Display values use each
run's saved definition: fractions are percentages with two decimal places and a
`%` suffix (`493.045775` becomes `49304.58%`); other units remain numeric strings
in their saved units. Integers remain exact; other numbers use two decimal places.
Use these rounded values for presentation and raw metrics for calculations.
Fold statistics retain their shape and numeric, unscaled `valid_count`; nulls
remain null with unavailable reasons in metadata. Metric selection also selects
display values. Without trustworthy saved definitions, including legacy runs,
the display mapping is empty; current catalog units are never substituted.
Comparisons retain the requested values and report comparability and reasons;
differences in mode, definitions, provider versions, sampling, annualization,
capital or execution context cannot silently become equivalent rankings.

`compare_runs` keys each row by a `(run_id, scope)` pair, so two scopes of one run
can be compared side by side; omit `scope` to use that run's default. Selections
that resolve to the same measurement are refused as duplicates, including an
omitted scope paired with the explicit name of that run's default. Each row reports
`metric_source`: `bundle` when the values came from the performance bundle,
`legacy_summary` for a default selection with no registered bundle. A damaged registered bundle yields an error. Comparability
reasons and `context_differences` identify a selection as `run_id` when its default
scope was used and as `run_id#scope` when a scope was named, so two scopes of one
run stay distinct instead of collapsing into one entry. Comparison reads stored
values only.

To compare net marked-to-market profit or loss after execution costs using a [RunService](../src/tradingdev/app/run_service.py)
instance named `runs`, call `runs.compare_runs(
selections=[("run-a", "fold/0/test"), ("run-b", "fold/0/test")], metric_ids=["total_pnl"])`.
Use `(run_id, None)` to select the default scope in Python. For scalar
walk-forward amounts, select individual folds.
If a scope never recorded the metric, `unknown_metric_id` lists the available
IDs. On success, read each row's `metrics["total_pnl"]`. For a saved null, check
the row's `metadata.unavailable` for a recorded reason or select a scope with
a finite amount. Compare two distinct measurements with finite values. Each covers
its scope's full period. Positive values mean profit and negative values mean loss.
Check `metric_compatibility["total_pnl"]`, periods, currencies and
costs before interpreting the difference.

Detailed reads verify supported schema, run/manifest identity and recorded
artifact digest. Missing or corrupted artifacts are errors rather than a request
to rerun a strategy. Publication validates and encodes data before writing;
existing different content is not overwritten. Retrying a background job's same
result also checks all registered artifact files and hashes before reporting
success; missing or corrupted files are explicit errors. File publication and SQLite writes
are not a cross-system transaction. A per-run `.result-publication` marker prevents
concurrent publishers. Handled exceptions restore the prior files and remove new
run/artifact records. An externally terminated process can leave the marker;
queries report the publication as busy instead of treating incomplete output as
legacy data. Ordinary readers do not delete the marker or repair stored data.
Comparison recovery is an explicit exception: after the caller confirms that the
owning worker has stopped, `ComparisonService.reconcile` may use
`RunPublisher.verify_published` to recover an already complete child publication.
It verifies the approved parent/child identity, all registered artifact paths and
digests, and the complete performance/observations pair before removing a leftover
marker and recording success. Partial or corrupt output remains unavailable;
recovery does not rerun strategy code or load a pipeline pickle. The worker's own
synchronous failure handler can also reconcile through this verification path;
external recovery must first confirm worker cleanup.

Historical runs without performance artifacts remain readable through ordinary
run lookup, marked as lacking detailed provenance. `get_run_metrics` reports
`performance_artifact_unavailable`; reads never migrate, unpickle or recompute
those results. Historical values are not asserted to follow the new definitions.

## Optimization Selection Evidence

Published optimizations embed a versioned `optimization_selection` summary in
`performance.json`. The worker takes counts and the winning position from the
committed trial ledger. Before storing the bundle, the run publisher verifies the
summary against the approved grid and saved objectives. It determines the winning
trial from the saved training objectives using the manifest's search direction
and verifies that `selected_train_scope` identifies that winner. It checks that
`test` uses the winner's parameters and that the saved observations fall within
their approved training or test ranges.
Trial values and calculation settings stay in their original scopes. The same
hashed bundle preserves metric definition snapshots from the committed evidence.
The selected training scope and `test` use the same grid overrides in distinct
measurement periods.

`planned`, `raw_attempted` and `completed` agree for a published complete grid.
Trials with an undefined objective count in all three. The finite objective count
and the unavailable objective count describe the values available to selection.
Partial jobs expose recorded attempts separately through `get_optimization_trials`.
An older bundle provides selection evidence only when its full scopes and original
observations verify against the saved manifest. Read-time verification leaves the
historical files intact. Newly published optimization bundles require a reader
that recognizes `optimization_selection`.

Use `get_selection_evidence` to page saved training trials behind a ranked
optimization. The [saved-run ranking contract](run_artifacts.md#ranking-saved-run-scopes)
describes the required reference, continuation and interpretation limits.

The statistics analysis builds its deflated-Sharpe population from the same
verified record, not from a ranking page. It re-verifies the manifest grid,
requires the complete set of `trial/<index>/train` scopes, and binds the
parameter axes, objective, direction, selected training scope, planned,
attempted and completed counts into a `grid_digest`, with the analysis source
hash and manifest hash stored beside it. Each trial must supply a finite Sharpe
and an aligned daily excess-return series on the frozen execution basis: mode,
capital, fees, slippage, frequency, annualisation, risk-free rate,
`return_std_ddof` and the observation grid. The equal-weighted average
off-diagonal correlation gives the paper's implied independent trial count
(`N = rho + (1 - rho) M`, Bailey and López de Prado 2014, Appendix A.3),
capped to `[1, M]`: negative average correlation would extrapolate above the
recorded attempts, so the reported `effective_trials` never exceeds `M`.
Recorded attempts, trials with a finite saved Sharpe, trials with aligned
returns, and the implied count are reported separately. A trial whose saved
Sharpe is null is excluded with `saved_sharpe_missing` even when its equity
could recompute a Sharpe; a missing, constant, unaligned or otherwise not
comparable trial keeps its reason and count in `excluded_trials` and makes the
DSR unavailable. A refusal before evaluation (non-Sharpe objective,
non-maximizing direction or over the trial bound) reports the two counts as
null with `not_evaluated`, not as measured zeros. The search size is never
inferred from the page or `top_k`. See the
[single-run statistics contract](statistics_analysis.md#有效獨立試驗數與-dsr-母體)
for the refusal reasons, computation bounds and measured calibration.

## Benchmarks

New backtest and walk-forward artifacts add a `benchmarks` mapping keyed by the
same scalar scope IDs. The baseline is chosen from the saved market requirement,
never from a request parameter: `binance_vision` and `binance_api` USDT-quoted markets use
`BTC/USDT`, and `yahoo_finance` US listings use `^GSPC`. Yahoo Taiwan listings
(`.TW` and `.TWO`, including ETFs) and `^TWII` use the Taiwan market baseline
`^TWII` under `tw_equity`. This is a listing-market policy, not an inference
about an ETF's underlying assets: overseas and bond ETFs listed in Taiwan also
use this same baseline. Both `^GSPC` and `^TWII` are price indices excluding
cash dividends, not total-return indices or directly tradable instruments.
A market with no defined asset class, an unsupported venue suffix, a Yahoo future or an FX pair is recorded as
`undefined` instead of borrowing a foreign index. Yahoo crypto pairs are not US
equities; Binance pairs quoted in another currency have no baseline until a
same-currency comparison is defined.
Supported Binance USDT markets include spot and futures; the baseline follows
the provider's effective market setting rather than excluding all futures.

Each entry always records `status` (`available`, `unavailable`, `undefined`),
`values` and `metadata`; `values` stays empty when the baseline is not
available. Every other field is optional and follows the entry's status: an
`available` entry records the definition snapshot, the aligned `timestamps`,
`equity_curve`, `returns`, `capital_basis` and the acquisition evidence it
used (`source`, `market_type`, `dataset_id`, `reused_run_frame`,
`fees`/`slippage`, `coverage`). `unavailable` and `undefined` entries always
carry a `reason` and may omit `fees`, `slippage`, `capital_basis` and
`coverage`; an entry that fails before alignment also omits the aligned
series. `capital_basis` is `run_init_cash` when the scope had initial capital,
and `normalized_unit` (capital `1.0`) when it did not.

The baseline buys once at the first aligned close and liquidates at the last
aligned close, paying the run's own per-side commission and slippage on both
fills. Intermediate equity is marked to market; final equity is the cash after
exit costs, including when only one bar is available. Its supported fees and slippage are
each in `[0, 1)`; either rate at or above 1 makes the baseline unavailable even
when the strategy accepts those finite nonnegative execution settings.
`values` uses the same metric catalog and annualization settings as the strategy.
The round trip contributes one closed trade to the shared metric calculations.
Benchmark metadata records both fills' prices, fees and notional amounts, and
the liquidation policy. Previously saved baselines keep their original values
and recorded exit policy; readers do not recalculate them under today's policy.
Bars align on shared UTC timestamps only:
`coverage` reports `scope_bars`, `aligned_bars`, `missing_bars` and `complete`,
and a missing bar is never back-filled. An unavailable baseline carries a
reason and no values, so it is never read as a zero return. Baseline
acquisition and metric-calculation failures do not fail the strategy run: the
run still completes and saves, and the baseline is recorded as `unavailable`
with its reason. A baseline is captured when the run executes. When the benchmark symbol equals the traded
symbol, the already loaded frame is reused. Its `source` records the requested
provider, not independent verification of an existing cache's provenance.
`market_type` records the effective provider setting and is null for adapters
that ignore it. `dataset_id` includes source, effective market and full UTC bounds.
Otherwise the baseline is fetched and processed in memory, without creating
temporary dataset files. Acquisition requires its provider to be available; no
ordinary cache is reused, rewritten or removed. A fixed comparison captures one
baseline before the candidate loop and shares that evidence with all candidates;
each derives its own aligned scalar-scope values. Other eligible executions
acquire their own baseline. The saved performance artifact retains the baseline
after acquisition completes.

Incomplete coverage retains the observed baseline values but prevents report
differences and excess returns against the full strategy period. The overview
also reports aligned/total bar counts.

The walk-forward `test_summary` has no baseline because it has no single equity
path. Optimization trial scopes are individual backtests, but the optimization
worker does not capture a baseline for them in this version, so they have none.
Artifacts saved before this field existed load unchanged and simply have no
`benchmarks` mapping; reads do not recompute them.
