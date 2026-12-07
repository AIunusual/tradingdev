# Run Artifacts

This contract explains saved identities, authority, retention and historical reads.
TradingDev stores indexed runtime metadata in `workspace/tradingdev.sqlite` and
files under `workspace/`. For authoring use [Strategy Contract](strategy_contract.md);
for approval use [Execution Plans](execution_plans.md).

## Artifact References

Use the relevant definition when implementing a writer, reader or inspection tool.
These repository references serve developers; MCP clients discover input/output
schemas through `tools/list` and use the [lookup tools](#mcp-lookup).

| Information needed | Maintained definition |
| --- | --- |
| Execution fields, schema version and digest | [ExecutionManifest and OptimizationSpec](../src/tradingdev/domain/execution.py) |
| Generated source/runtime binding and resource limits | [StrategyExecution and GeneratedProgram](../src/tradingdev/domain/strategies/execution.py), [RuntimeSpec and RuntimeLimits](../src/tradingdev/domain/runtime.py) |
| Comparison membership and candidate limits | [ComparisonManifest](../src/tradingdev/domain/comparison.py) |
| Research explanation fields and bindings | [ResearchEvidenceDraft, BoundResearchEvidence and bind_research_evidence](../src/tradingdev/domain/research_evidence.py); MCP `get_strategy_contract(section="evidence")` supplies authoring guidance |
| Runtime table columns and record updates | [SQLiteStore](../src/tradingdev/adapters/storage/sqlite.py), [ExecutionPlanStore](../src/tradingdev/adapters/storage/execution_plans.py) and [ResearchNoteStore](../src/tradingdev/adapters/storage/research_notes.py) |
| Publishing run files and registering artifact types | [RunPublisher](../src/tradingdev/app/run_publisher.py), [PerformanceStore](../src/tradingdev/adapters/storage/performance.py) and [TradeCaseStore](../src/tradingdev/adapters/storage/trade_cases.py) for run outputs. [StatisticsService._publish_artifact](../src/tradingdev/app/statistics_service.py) for derived statistics analyses. [PlateauStore.publish](../src/tradingdev/adapters/storage/plateau.py) registers the fixed parameter-grid JSON as `parameter_plateau`. |
| Saved metrics, observations and reporting | [Performance Artifacts](performance_artifacts.md) and [Reports](reports.md) |
| Representative record fields, size and version constraints | [RepresentativeRecord and RepresentativeSnapshot](../src/tradingdev/domain/representatives.py); [RepresentativeStore](../src/tradingdev/adapters/storage/representatives.py) owns their indexed SQLite versions |

The following sections retain cross-file meaning and failure behavior; they are
not a second field-by-field schema. A digest detects inconsistency only while its
expected value remains trusted, not against a writer controlling both records
and files.

## Workspace Layout

Choose a location by the artifact's owner; a path alone does not prove a complete
result exists. Standard roots are resolved by
[WorkspacePaths](../src/tradingdev/adapters/storage/filesystem.py).

| Location under the workspace | Owner and use |
| --- | --- |
| `generated_strategies/<strategy_id>/revisions/<revision_id>/` | Immutable `strategy.py` and base `config.yaml`, plus lifecycle `metadata.json`; the strategy's `current.json` selects the latest saved revision. |
| `generated_strategies/.locks/` | Per-strategy lifecycle locks, outside deletable revisions. |
| `configs/`, `data/raw/`, `data/processed/` | Execution projections and configured data/cache roots; see [market cache](#market-data-cache). |
| `runs/<run_id>/` | [Completed run files](#completed-run-files); a standalone job's manifest is already published here at submission. |
| `comparisons/<job_id>/` | Shared manifest/config, ledger and post-approval data snapshot/receipt; see [comparison evidence](#fixed-comparison-evidence). |
| `.workers/<launch_token>/` | Supervisor startup, readiness, stop request and cleanup acknowledgement; see [worker identity](#job-state-and-worker-identity). |
| `.workers/<launch_token>/runtime/`, `.strategy-runtime/` | Generated execution ownership records for supervised jobs or direct API sessions; retained only when cleanup is uncertain or a session is active. |
| `research_evidence/`, `submitted_research/` | Draft explanations and approved job snapshots, described below. |
| `execution_plans/<plan_id>/` | Saved confirmation text/HTML and approval lock; see [Execution Plans](execution_plans.md). |
| `ml_datasets/`, `ml_feature_cache/`, `models/`, `ml_leaderboard/` | Independent [ML stores](ml_research.md#ml-research-artifacts). Under `ml_leaderboard/evaluation_series/`, `artifacts/<artifact_id>/` holds immutable Parquet series and manifests, `protected/` holds permanent cleanup markers, and `.evaluation-series.lock` serializes publication, protection and cleanup; see [Saved pointwise evaluation series](ml_research.md#saved-pointwise-evaluation-series). |
| `reports/`, `research_archives/`, `feature_requests/` | Derived reports, notebook exports and recorded unsupported requests; see [Reports](reports.md). |
| `analyses/plateau/` | Immutable saved parameter-grid analysis with its source evidence and fixed paging identity; see [parameter plateau analysis](parameter_plateau.md). |
| `conversations/<export_id>/` | Fixed-version conversation HTML, JSON and manifest; see [recorded conversations](reports.md#recorded-conversations). |
| `.conversation-clients/<conversation_id>/` | Native client state and logs used for live conversation resume, not sharing artifacts; see [Codex recording](reports.md#codex-cli-recording-adapter). The original Codex profile is also required for resume. |

Strategy validation/dry-run use separate `tradingdev-strategy-check-*` system
temporary directories, not research runs. Request/response evidence binds the
selected revision and fixture; caches and supervisor controls stay inside the
temporary directory. Cleanup happens only after owned processes stop. Unverified
shutdown or failed file removal returns failure with the retained path, never
passing evidence. Guarantees and exclusions are in the
[strategy security model](strategy_contract.md#security-model).

## Research Evidence Records

`ResearchEvidenceService` saves client-authored explanations without fetching
sources, executing strategies or acquiring market data. Each
`research_evidence/<evidence_id>.json` is a size-bounded canonical UTF-8 record
with creation time, identity and content digest.
Publication does not replace an existing record; an identical record can be
retried. Reads check the ID, schema, digest and canonical bytes, rejecting unsafe
paths and symbolic links. These checks detect inconsistency, not an attacker
who can rewrite both the record and its digest; approved content must retain its
own expected digest.

The draft contains human parameter descriptions, trading conditions and formulas,
variable meanings, limitations, source declarations and parameter provenance.
Sources identify client-reported web retrieval or user-supplied references;
neither their presence nor a hash proves that browsing occurred or that a claim
is true. Reference-backed parameter declarations must cite explicit source claim
values matching the effective values, including JSON type. Every cited claim must
match each bound value; differently valued settings need separate declarations.
A source supporting only a formula cannot
also establish a suggested parameter value.

`bind_research_evidence` expands grouped provenance declarations against the
complete fixed execution, rejecting missing, overlapping or unknown targets and
parameter pointers. Values come from the manifest, not from a repeated client
copy. A single constructor uses target `base`; fixed comparisons use
`candidate_1` through `candidate_8`. Optimization also binds each search-axis
option's merged parameter subtree as `search_<group>_<option>`; the base value
alone does not explain the search grid. Bound content retains the complete record,
target values, execution identities and its own digest. These are explanation
bindings, not proof that the supplied formulas faithfully implement Python or ML.

Capacity is checked on both the saved draft and expanded binding, so a successful
save can still fail preparation. Optimization binds the base and each search-axis
option, not every Cartesian trial. Values also have independent finite/acyclic
JSON, depth, node, string and key limits. For exact budgets, read
`MAX_PARAMETER_TARGETS`, `MAX_PARAMETER_BINDINGS` and the models in
[research_evidence.py](../src/tradingdev/domain/research_evidence.py), plus
`MAX_RESEARCH_EVIDENCE_BYTES` and `bounded_json` in
[research_evidence_values.py](../src/tradingdev/domain/research_evidence_values.py).
The tool schema exposes field-level constraints. Reduce candidate complexity or
explanation size while retaining every required binding; do not silently split
the user's comparison or omit provenance to evade limits. Binding errors provide
required paths/values; save corrected evidence and prepare with the new ID.

Descriptions identify each effective constructor leaf with a distinct readable
label, explanation and optional unit. JSON pointers are relative to
`strategy_execution.constructor_kwargs` (for example `/fast_period` or
`/config/k_period`); their union covers base and effective candidates. Explanations
do not rescale values. The [confirmation contract](execution_plans.md) owns
presentation, approval and code-check coverage.

`ApprovedResearch` freezes bound declarations together with one versioned execution
policy disclosure per distinct manifest. Submission and worker startup compare the
saved policy with the simulator's current policy before acquiring data or running
the strategy. Historical reads validate the saved content and identity without
replacing its wording with today's policy.

Execution policy version and fixed simulator defaults are maintained in
[execution_policy.py](../src/tradingdev/domain/backtest/execution_policy.py); their
[signal/execution semantics](strategy_contract.md#signal-and-execution-semantics)
remain distinct from source-code validation. A policy change requires preparation
and confirmation again; historical results and disclosures are not rewritten.

`submitted_research/<job_id>.json` retains the complete target and approved snapshot
before worker launch; the job stores its expected `research_evidence_hash`. The
canonical envelope is limited to 4 MiB, with its size checked before confirmation.
Successful runs receive an independently readable `research_evidence.json`, registered
as artifact type `research_evidence` with its byte hash, parent job ID and approved
content hash. Publication rollback and comparison recovery include this artifact.
A failed comparison can retain its parent disclosure even when no run was published.
Removing the original draft, confirmation HTML or submitted copy does not invalidate
a completed run's registered copy. Missing or changed declared evidence is an error;
legacy runs and direct callers that never supplied evidence remain explicitly
`not_recorded`, rather than receiving reconstructed explanations.

Historical scope reads verify parameter membership before attaching provenance.
Optimization binds each training trial to its Cartesian search position, including
duplicate-valued options, and the selected test scope to the saved winning trial.
Walk-forward constructor settings remain distinct from fitted model parameters.
Walk-forward reads require the complete numbered train/test fold set and summary,
ordered disjoint test windows, and training observations before their test window.
Active explicit windows are checked using inclusive UTC calendar days. Automatic
fold checks do not reconstruct the original dataset or prove its split geometry.

## SQLite Tables

The core index stores jobs, completed runs, registered artifacts, job events and
the per-job optimization ledger in `optimization_trials`. See
[Optimization trial results](#optimization-trial-results) for ledger behavior.
It also stores the current [representative selection](#ranking-saved-run-scopes)
for each group and strategy, and indexes saved versions by their referenced run.
Plans and editable notes have separate table-owning stores; use the
[table definitions](#artifact-references) for exact columns and JSON payloads.
Schema initialization is not permission to migrate old execution evidence.

`job_id` and `run_id` are currently the same for completed standalone backtest,
walk-forward and optimization jobs. `get_job_status(job_id)` returns the `run_id`
once such a run is done. A fixed comparison has a parent job and separate candidate
run IDs recorded in its ledger; the parent has no performance run of its own.
Generated strategy jobs and runs carry their selected `revision_id`;
bundled strategies and historical records without revision identity expose
`null`. A successful explicit revision save changes only that strategy's current
pointer and does not change the
revision used by an existing job or completed run.

### Run Publication

`RunPublisher` verifies the owning job, strategy/revision, executed manifest,
configuration, source and performance identity before registering a result.
`RunPublicationBinding` identifies job, run and expected manifest, but comparison
children must also match the saved parent bundle and ledger; binding alone is not
approval evidence. Each child has its own manifest and run-scoped artifact IDs.
`JobStore.save_result` retains the single-run interface with `run_id == job_id`.

Publication locking, rollback and retries cover both files and lineage. Job
creation and child publication share a run-ID submission lock, preventing collisions
between jobs and child runs. Lock files remain for concurrent waiters. Files and
SQLite are not one transaction; complete verification and recovery rules are in
[Performance Artifacts](performance_artifacts.md#performance-scopes-and-provenance).
Artifact metadata differs by producer; resolve ownership through the registered
artifact's run and the run's `job_id`, not a presumed universal metadata field.

Draft cleanup scans raw jobs, run references and all stored manifests, including
orphans and failed/cancelled jobs. Ambiguous history blocks deletion. Lifecycle
locks stay outside revision directories and are not unlinked while waiters may
use them. Eligibility and partial-failure behavior are defined once in
[Draft Cleanup](strategy_contract.md#draft-cleanup).

Preparation returns a plan and manifest hash, not a job. Approval returns the
submitted job ID. Status/list responses use the parent hash; comparison child runs
carry their individual hashes and parent job ID. Missing historical manifest
identity stays `null`. Old jobs cannot resume through new workers: prepare a new
plan under a fixed specification. The removed `start_*` and `confirm_optimization`
MCP tools are not execution entry points.

### Job State and Worker Identity

Job field updates merge indexed columns and JSON payload within one SQLite
`BEGIN IMMEDIATE` transaction; execution identity is immutable. The first terminal
state wins, including its timestamps and error. Late process identity may be
attached without restoring an earlier lifecycle state. Poll/cancel operations
condition writes on active state and return the state actually saved, so concurrent
completion is not reported as cancellation.

Elapsed time ends at the saved terminal timestamp; only active jobs use query
time. Missing, invalid, timezone-less or reversed timestamps return an explicit
unavailable reason and `null`, without rewriting legacy records.

The job PID identifies the supervisor, not the strategy child. Its OS creation
time and unique `worker_control_id` bind a launch to `.workers/<launch_token>`;
do not trust a potentially reused PID alone. Control records remain in normal
workspaces for later cleanup verification. Temporary tests remove them only after
verified shutdown.

Generated units have separate daemon identity, container ID and owner leases.
The host supervisor recovers its units after stopping the worker group before
publishing cleanup acknowledgement. Direct API calls use the same container
ownership protocol. A lost controller leaves recoverable records and an
independent in-container deadline. Do not delete retained records to suppress a
cleanup error; restore the owning daemon and resolve the units first.

Persisted legacy jobs with `status: pending_confirmation` are incompatible with
the current job response contracts and are not migrated. `get_job_status` and
`cancel_job` reject their responses at the MCP boundary; even one such record
causes a `list_jobs` page containing that record to fail validation. Preparing another plan
in the same workspace does not repair those records. After using the version that
created the jobs to stop its workers and server and verify cleanup, preserve the
old workspace at its original location and configure the new MCP server with a
fresh `--workspace` directory. Do not copy the old SQLite database or worker
control files into it. The new workspace does not automatically import strategies
or history; old result files remain in the preserved workspace. This is a new
workspace recovery path, not an in-place migration or resumption of old jobs.

Cancellation requires a complete control identity before signalling a running
process; queued jobs without a process can be cancelled directly. Status checks
fail a started job whose supervisor identity is missing/mismatched. Comparisons
first require verified worker cleanup; failure leaves lifecycle states unchanged.
Cancellation likewise preserves states on cleanup failure. Both return the saved
job, so concurrent `done` may coexist with a cleanup diagnostic.

All job types check a stopped supervisor's cleanup acknowledgement, including when
the execution has already reached a terminal state. `get_job_status.cleanup_error`
reports unverified host/container cleanup independently of the saved outcome and
`detail_error` for result or comparison evidence. A null cleanup error alone does
not establish that a still-active supervisor has finished cleanup. Missing or failed
acknowledgement retains the control path; a saved `done` result is not overwritten.

Status failure returns its persisted error immediately; launch failure saves the
error and terminal timestamp before propagating. For response placement and codes,
read [JobService](../src/tradingdev/app/job_service.py) and its
[job response models](../src/tradingdev/app/contracts/jobs.py). A cleanup diagnostic
does not prove the process stopped; resolve it before deleting its workspace.

## ML Research Artifacts

Dataset, feature-cache, model and leaderboard identities and retention are defined
in [ML Research](ml_research.md#ml-research-artifacts). They use separate stores,
not backtest run IDs or the SQLite artifact index.

## Research Settings and Provenance

Research intake is not a separate persistent session. The shared resolver writes
one effective config before a generated revision or execution manifest is saved.
The required request modes, cost defaults and annualization rules are described
in the [research-input contract](strategy_contract.md#research-inputs-and-simulation-policy).

Effective research values live in their execution locations (`backtest`, the
outline in `research`, and the name in `strategy.display_name`); provenance does
not store a second copy. For exact paths, version and field constraints, read
`RESEARCH_FIELD_PATHS`, `ResearchMetadata` and `ResearchRevisionIdentity` in
[research.py](../src/tradingdev/domain/research.py).

Origins distinguish request, project default and explicitly selected revision.
They describe resolution paths, not proof of human input or approval. Inheritance
retains the selected identity and config hash. Revision `request_summary` is a
derived outline projection, not independent configuration authority.

The config hash and manifest hash cover these saved values and origins. Equal
numeric costs with different origins or policy versions can therefore have
different hashes. Reusing a saved manifest does not reapply current policy defaults;
a new research request resolves its policy before producing a new manifest.
Direct execution configs and older artifacts can have no research provenance;
confirmation displays that absence rather than fabricating request origins.
Direct Python override helpers remove research metadata from the effective config
when applying request-level market/date or backtest settings, since they cannot
preserve the original field origins for that new execution. They do not rewrite
the saved revision or its metadata.
Direct YAML loading through CLI or `BacktestService.run_config` does not use these
override helpers: it preserves supplied research metadata without rebuilding its
origins. When manually editing research-owned settings in an execution YAML copy,
remove the entire top-level `research` mapping to avoid recording stale origins.
Keep the generated strategy identity and revision-bound declarations unchanged;
the saved source revision remains intact. Only changing strategy parameters does
not require removing research metadata.

Revision creation, namespace collisions and current-pointer publication are
covered by [Revision Identity and Eligibility](strategy_contract.md#revision-identity-and-eligibility).

## Fixed Comparison Evidence

`ComparisonManifest` fixes a bounded ordered set of ordinary-backtest candidates,
including labels, rationale and complete manifests. Only effective constructor
parameters may differ; strategy/revision, research, data settings, execution
assumptions and seed must match. Labels are unique after trimming; repeated
effective parameter sets are rejected. Candidate count and field constraints
come from the [comparison definition](#artifact-references) and tool schema.

`prepare_comparison` captures the selected revision once without rewriting its
base. It accepts candidate-specific overrides, not a global `parameters` argument.
All candidates, including bundled strategies, pass both synthetic fixtures under
one shared preparation deadline. One confirmation covers the complete bundle;
no market data, engine or training runs first. Training-required and walk-forward
comparisons are unsupported. Fixed comparison performs no adaptive search or
automatic winner selection. See [Execution Plans](execution_plans.md) for receipts.

`ComparisonStore` uses `comparisons/<job_id>/manifest.json` and `ledger.json`.
Alongside them, `config.yaml` projects the shared configuration without selecting
one candidate's parameters; each child's manifest contains its complete settings.
The ledger reserves `<job_id>_candidate_N` run IDs and retains every candidate's
child manifest hash, status and failure reason. It progresses from `pending` to
`running`, then `succeeded`, `failed` or `cancelled`; untouched candidates can
become `not_run`. Identical retries preserve terminal outcomes. A reserved run ID
does not prove a result exists; the execution coordinator must verify published
child results before recording success. Metrics remain in each run's artifacts.

After approval, `snapshot.parquet` and `receipt.json` retain the actual merged
data bytes and their SHA-256, data binding, source request ID and comparison hash.
The coordinator verifies the snapshot's data binding against the accepted
execution; the storage adapter validates identity, JSON and file integrity.
This receipt does not change the approved manifest. Initial ledger publication
precedes the manifest completion marker; a missing ledger beside an existing
manifest is corruption and cannot reset completed candidates. Failed snapshot
publication rolls back only files created by that attempt. Draft cleanup scans
comparison children, including orphaned manifests, and blocks ambiguous history.

`ComparisonService` loads one merged dataset after approval and executes each
candidate independently against fresh decodes of that snapshot. It creates no
parent performance run or combined portfolio. Individual strategy failures retain
their reason and allow remaining candidates to run; shared source/data failures
stop the batch and mark untouched candidates `not_run`. Terminal candidates are
not replayed. The publisher binds each successful child to its parent, approved
child manifest and snapshot receipt. Recovery after publication but before ledger
update verifies the complete registered artifacts before recording success.

Cancellation and worker-death reconciliation happen only after worker cleanup is
verified. Parent `done` means all candidates were attempted, not that every one
succeeded: the compact `comparison` status includes `outcome`, counts, dataset
identity and every candidate's ID, label, run ID, child hash, status and reason.
`outcome=no_success` is explicit when none succeeded. Status reads receipt metadata
without loading the Parquet frame; execution and report creation verify actual
snapshot bytes. Constructor maps and proposal rationales stay in the confirmation
and report rather than being repeated on every poll. Generate reports with
`comparison_job_id` to retain every candidate, including failed or unexecuted ones.

## Execution Manifest

For a single execution, before spawning a background worker, the service publishes
`runs/<job_id>/manifest.json` and records its hash in the job. Publication never
replaces a different existing manifest. Atomic publication applies to the manifest
file; file publication and the database job write do not form one transaction.
The [ExecutionManifest definition](#artifact-references) owns the supported schema,
fields and digest calculation. `config` holds effective execution settings and
resolved absolute data/feature paths. `strategy_execution` separately captures
constructor values, including nested bundled config/fit defaults. Generated
executions also bind source hash, class, immutable runtime image and effective
resource limits. Bundled engine/parallel objects remain trusted injections outside
this JSON; generated constructors cannot receive them.
Research origins and display names are saved metadata, not constructor arguments.

Changing the configured runtime image or resource policy affects newly captured
executions only. Source drift or an unavailable fixed image rejects reuse; the
factory does not recapture defaults, switch images or fall back to host execution.
Generated manifests without this program identity are incompatible and must be
prepared again. Existing files are not migrated or deleted; preserve the original
workspace/version when its historical manifest readers are still needed.

Optimization fixes candidate ranges, objective/direction, calendar train/test
bounds and the timeout for each training trial and the held-out test. This
timeout is separate from MCP preflight's total process budget. The first training
trial provides the estimate when it completes. A known failure in that first trial
leaves the estimate unavailable and the search continues with the approved resource
policy. The supervisor has a separate startup and cleanup allowance. An
unresponsive process stops the job as an infrastructure fault.
Older optimization manifests with an estimation-only timeout retain their
historical identity. Prepare and approve a new plan to execute those settings.
Parameter names are
sorted while each caller-supplied option order is preserved. User approval occurs
before worker launch, not inside the worker.

`manifest_hash` covers canonical JSON including schema version and excluding the
hash itself. Job IDs and creation times are outside this specification.

Typed backtest, walk-forward, parallel, and data defaults have the same digest
whether implicit or explicit when the rest of the specification, including any
research provenance, is identical. Strategy identity and non-parameter declarations
remain bound to the revision. Without an MCP `parameters` override, or with
`parameters: null`, `config.strategy.parameters` retains the input configuration's
parameter mapping while constructor defaults are expanded separately into
`strategy_execution`. Direct backtest CLI execution likewise retains the parameter mapping from
its submitted YAML, which may already contain experiment settings.

An explicit MCP `parameters` mapping, including `{}`, recursively overlays the
captured values and replaces `config.strategy.parameters` with the complete
effective experiment parameters, including defaults. For bundled strategies this
is the captured constructor's `config` mapping; for generated strategies it is
the captured constructor keyword mapping. The run's `config.yaml` projection
reflects that replacement. The revision's original YAML and evidence stay unchanged.
Overrides can target only keys already captured from base parameters or constructor
defaults; unknown keys at any recursively merged mapping level are rejected.
Mappings merge recursively; other values replace the specified parameter. Empty
objects preserve existing mappings, and `**kwargs` does not permit new override keys.

Without overrides, omitted versus explicit constructor defaults in the input
parameter mapping can produce different digests despite equal effective values.
An explicit empty override can also differ from an omitted override if it expands
defaults absent from that mapping. Conversely, explicit override mappings that
produce identical full parameters have the same digest when the rest of the
manifest is identical. The hash records the stored specification, not whether
the caller explicitly supplied a particular override key.

Nested optimization candidates override only their specified leaves, preserving
the remaining fixed values; candidate structure and bundled model contracts are
validated before creating a job without constructing each candidate. Preparation
also constructs generated strategies with the base execution parameters and runs
80- and 240-row signal-contract fixtures, even without parameter overrides.
MCP preparation places these checks in the supervised preflight subprocess and
includes them in the preparation time budget. Direct application-service/CLI
execution does not acquire that MCP-specific preparation deadline. Each generated candidate is checked again
with its own parameters in the worker; constructor or execution errors can still
occur during the trial. Unsupported defaults or
candidates requiring new implicit fields are rejected. Integer candidates for
float fields are accepted only when conversion preserves their numeric value;
string/boolean coercion and precision loss are rejected.
Non-finite numbers in execution configuration or search values are rejected instead of
being converted to `null`. Invalid resolved execution settings return
`invalid_execution_request` for backtest/walk-forward submissions or
`invalid_optimization_request` for optimization, without creating a job.
For refusal codes and caller-specific error handling, use the relevant
[MCP execution tools](../src/tradingdev/mcp/tools/execution.py),
[JobService](../src/tradingdev/app/job_service.py) or
[OptimizationService](../src/tradingdev/app/optimization_service.py).
MCP preparation exceptions are mapped in
[`execute_preflight`](../src/tradingdev/adapters/execution/preflight_worker.py)
and forwarded by [PreflightService](../src/tradingdev/app/preflight_service.py).
The lower-level `BacktestService` raises exceptions rather than service responses.

The mode must match the presence of walk-forward
validation settings. Optimization has its own training/test split and rejects
configs containing `validation` with `invalid_optimization_request`.
Walk-forward replacement, mode-specific fields and inclusive calendar containment
follow [Strategy Walk-Forward Settings](strategy_contract.md#strategy-walk-forward-settings).
Invalid windows do not change the requested dates or publish a plan.

Manifest decoding preserves stored JSON without reapplying today's config defaults.
Before execution, current runtime models must accept the saved config and effective
strategy settings without adding fields or changing values. New required/defaulted
fields or incompatible normalization cause execution to fail, not reinterpret the
request. Schema version 5 requires the version, effective strategy fields,
performance settings, the fixed optimization direction, and the canonical
top-level `random_seed`; versions 1/2/3/4 or unknown versions require a new submission. No manifest is migrated
in place, and historical result metadata remains readable.

Workers receive only a job ID and load this fixed manifest path. They verify the
supported schema, content digest, expected job hash, and strategy/mode identity
before execution. Plan confirmation and result persistence verify the
same binding. Missing, modified, or unsupported manifests fail execution;
plan confirmation refuses to submit invalid content. Changing the original YAML,
the current strategy pointer, or the neighboring `config.yaml` does not redefine
the submitted request. A changed request requires a new job.

`config.yaml` is a readable projection of `manifest.config`; workers do not use
it as their source of execution settings. `config_hash` still hashes the YAML
projection (including the execution's strategy identity, non-parameter declarations,
and parameter mapping described above); resolved constructor
settings are available in the manifest's `strategy_execution` object.
`manifest_hash` covers the complete execution request. The
artifact's `sha256` hashes the actual `manifest.json` file bytes, including its
own `manifest_hash` field, and therefore is a separate digest.

This specification fixes the request, not the contents of referenced data files,
installed dependencies, engine environment, or RNG state. Absolute paths and
fingerprints do not make those inputs immutable or guarantee identical results
on a later run. Integrity verification assumes the job's expected digest remains
trusted; it is not a security boundary against someone controlling both the
database and workspace files.

## Market Data Cache

OHLCV cache v2 uses an exact identity: provider, effective market type, original
symbol (including case and punctuation), and timeframe. Providers that ignore
market type use `null` for it. `requirements.market.source` overrides
`data.source`. Request IDs additionally hash the full UTC start/end instants
and feature requirements; they identify requests, not immutable data contents.
Load, cached-only ML reads, sampling, availability and inspection share this
identity and honor configured raw/processed roots. The inventory tool uses the
default root; config inspection inventories the configured root.

Each root contains `cache-v2/<identity-sha256>/`. Raw CSV and processed Parquet
files use immutable generation IDs; `<year>.json` in the processed directory
points to the current generation and records identity, successful query bounds
and acquisition time. These bounds describe the provider query, not the first
or last returned candle. Empty successful queries have receipts too. Inspection
exposes query evidence and observed rows separately. `rows` is `null` when no
generation can be read; otherwise it counts the loaded annual generations,
including successful empty ones. This count can be partial when other requested
years are missing or unreadable. Callers must also inspect `exists` and `errors`;
a known row count does not establish that every requested year was read or that
the requested interval has complete observations.

The application queries each requested UTC year through its end or acquisition
time, whichever is earlier. A receipt is reusable only if it covers the requested
year slice and was acquired at least seven days after that slice ended. Recent
intervals refresh on every load; merely waiting seven days after an earlier
download does not make it reusable. Future request endpoints fail. Successful
queries do not prove complete observations or prevent later provider corrections.
Cached-only reads require reusable evidence and fail without downloading when it
is absent; empty observations cannot serve as ML input.

A per-identity/year file lock serializes refreshes. The storage adapter stages
CSV, Parquet and metadata, publishes immutable files, then atomically replaces
the receipt. Failures leave the previous receipt and generation readable and
remove unpublished attempt files; older or narrower query evidence cannot
replace newer evidence. Published generations remain available to concurrent
readers and are not automatically collected. Lock files may remain after release.
Legacy flat files are preserved but excluded because their source cannot be
proven; fetching again creates v2 data without relabeling or deleting them.

## Automatic DVOL Queries

Without an explicit feature `path`, `app/dvol_data.py` manages Deribit DVOL
queries in the configured raw/processed roots. The cache identity separates
DVOL from OHLCV and records provider, currency and timeframe. A
`query-<sha256>.json` receipt hashes the exact UTC start/end instants, so changing
either bound, including within one year, cannot reuse an unqueried interval.
Successful empty queries are recorded independently of observed timestamps.
The same seven-day acquisition rule, future-time rejection, file locks and
immutable atomic publication used for OHLCV apply here. Failed refreshes preserve
the previous query and data; old year-only files are retained but not inferred
to cover any automatic query.

Prepared execution configs retain `path: null` and `raw_path: null` for automatic
DVOL, using the already resolved data roots. Preparation must not convert an
automatic query into an unchecked local file. Explicit feature paths remain local
file inputs when present, with existing exact-join/forward-fill behavior; they
are not refreshed merely because a requested period changes. Missing explicit
DVOL files can be downloaded from Deribit to the specified path. A `raw_path`
requires an explicit `path`; omit both to use managed caching.

All automatic DVOL downloads require `source: deribit`, including pathless
managed queries and downloads to missing explicit paths. Existing explicit
local files may use another source label; they are read without downloading.

Inspection exposes `query` and `query_reusable` for managed DVOL. An unqueried
interval has no path or query, unknown row count and `query_reusable: false`;
a successful empty query has zero rows and its receipt. Explicit local files
have `null` query fields because no automatic query evidence is claimed.
Sampling reuses only a receipt for the original requested interval that satisfies
the reuse policy. Otherwise it fetches bounded selected timestamps into the
sample directory, leaving source caches unchanged and publishing no evidence
that the full research interval was queried.

## Bounded Historical Sampling

`DataService.load_sample` and crawler `fetch_sample` remain independent data
utilities; MCP confirmation preparation does not call them. Sampling uses the
selected market-data pipeline and effective settings and searches bounded calendar
windows within the requested dates, continuing past empty market-closure windows until it reaches the bar budget or end date.
Market requests normalize their bounds to UTC before selecting reusable cache receipts
or provider intervals. An offset timestamp near New Year can therefore select
the preceding or following UTC year. Reversed intervals fail before data access;
one inclusive instant remains valid for the data utilities.
Cached Parquet data is read in batches, interpreting timezone-naive timestamps
as UTC just like ordinary loading. Feature caches project only the timestamp
and requested value column, retaining exact matches to selected market bars.
Join cardinality is checked before materializing duplicate-key expansions;
Both sampling and ordinary loading use exact left joins followed by forward fill
from earlier matched values. Leading gaps remain missing; later observations
never fill earlier bars. Unmatched feature timestamps do not seed the fill.
Sampling does not rewrite source market or feature caches.

Custom crawlers must implement `fetch_sample(..., max_rows=...)` with bounds
enforced before frame materialization, including inclusive single-instant requests.
API sampling uses bounded pages/windows; streamed responses reject redirects and
extra HTTP compression before body reads. Binance Vision prefers daily archives,
falls back to monthly on missing daily files, and scans bounded CSV batches while
retaining earliest requested bars even if stored rows are unordered. It stops
before later-date archives once the row budget is satisfied.

For exact streaming, expansion and per-call budgets, inspect the selected
`fetch_sample` implementation through the [crawler modules](../src/tradingdev/domain/data/crawlers/)
and their shared [sampling helpers](../src/tradingdev/domain/data/crawlers/sampling.py).
Exceeding a limit fails; archives are downloaded in full before parsing, so bar
count is not proportional to traffic. These are application resource controls,
not OS memory limits or a Python sandbox.

## Execution Plans and Confirmation Documents

See [Execution Plans](execution_plans.md) for offline preparation, saved confirmation
documents, explicit user decisions, expiry and submission deduplication.
A plan fixes the manifest; preparing it does not start a formal job or backtest.

## MCP Lookup

Choose queries by purpose; exact arguments, bounds and output fields come from
the registered MCP schemas. Tool definitions and response models are maintained in
[`mcp/tools/`](../src/tradingdev/mcp/tools/) and
[`app/contracts/`](../src/tradingdev/app/contracts/).

| Need | Entry |
| --- | --- |
| Job progress or cancellation | `list_jobs`, `get_job_status`, `cancel_job` |
| Saved result identity and scopes | `list_runs`, `get_run`, `find_runs` |
| Choose, inspect or revise a [strategy representative](#ranking-saved-run-scopes) | `create_strategy_representative`, `get_strategy_representatives`, `revise_strategy_representative` |
| Optimization grid progress and partial trial scope discovery | `get_job_status`, `get_optimization_trials` |
| Training trials behind a ranked optimization | `get_selection_evidence` with the [ranking reference](#ranking-saved-run-scopes) |
| Current metric definitions or saved values/comparisons | `get_metric_catalog`, `get_run_metrics`, `compare_runs` |
| Statistical analysis of one saved run/scope | `analyze_run_statistics`; see [statistics analysis](statistics_analysis.md) |
| Parameter stability across saved optimization trials or signal candidates | `analyze_parameter_plateau` creates the analysis and `get_parameter_plateau` reads further grid pages. See [source selection and delivery](parameter_plateau.md). |
| Selected saved observations | `get_run_trades`, `get_run_equity`, `get_run_executions`, `get_run_account_history`, `get_run_cases` |
| Artifact metadata or original file text | `list_artifacts`, `get_artifact` |

### Discovery Pages

Growing discovery lists use [Page and PageRequest](../src/tradingdev/app/contracts/common.py).
Use each tool's schema and description for accepted filters, bounds and ordering.
Filters apply before paging; `total` counts all matches. An offset at or beyond
the total returns an empty page. Follow `next_offset` until `null` before claiming
complete discovery; a first page is not the full inventory.

Filters are exact matches, including symbol case and punctuation.
Ordering is deterministic for unchanged data; separate page calls
are not a snapshot across concurrent writes. Restart at offset zero if the
inventory changes before claiming complete discovery.

Strategy pages retain identities, lifecycle status and execution capabilities;
`get_strategy` provides source, configuration and full metadata. Run pages
contain identities, not metrics or growing scope catalogs; use `get_run` and
scoped metric/history tools for details. Artifact pages omit producer metadata;
`get_artifact` retrieves it. These are record-count bounds and deliberately
small projections, not a universal byte or token budget for arbitrary fields.
The existing strategy, run and artifact service list APIs retain complete lists
for their application callers; their MCP discovery methods return these pages.
The separate conversation service and reading CLI also provide paged discovery;
see the [conversation contract](reports.md#recorded-conversations).

### Reading Artifact Text

`get_artifact` returns metadata by default. Set `include_content=true` for one
original UTF-8 text page. Offsets count Unicode code points, not bytes. Bounds and
page fields are defined by the [artifact tool](../src/tradingdev/mcp/tools/artifacts.py)
and [read_text_page](../src/tradingdev/adapters/storage/artifact_text.py).
Follow `content_page.next_offset` to `null` and concatenate all pages before parsing
JSON or hashing a whole report. Use structured queries for selected observations.

Every content request streams the complete file to validate UTF-8, count
characters and hash its original bytes, while retaining only the requested
page. `content_sha256` identifies the bytes observed by that read; it is not a
claim that the file still matches the registered `artifact.sha256`. Send the
first page's `content_sha256` as `expected_sha256` on subsequent requests to
reject changed content. Reading pages does not rewrite files or normalize JSON.

Missing/unreadable files, invalid UTF-8 anywhere in the file, changed content and
invalid paging requests fail explicitly rather than returning partial evidence.
Metadata remains available for binary artifacts and does not read their contents.
Exact diagnostics are maintained in [ArtifactService.get_artifact](../src/tradingdev/app/artifact_service.py).
A server-local path is not a public download URL.

### Reading Artifact Delivery

`get_artifact_download(artifact_id, expected_sha256)` provides a short-lived HTTP
URL for registered execution confirmation HTML, research report HTML, research
archive ZIP and parameter plateau JSON. Obtain the identity/hash from the producer response or `get_artifact`
metadata. The [response schema](../src/tradingdev/app/contracts/research.py)
defines `ArtifactDownload`; [the tool](../src/tradingdev/mcp/tools/artifacts.py)
provides the client-visible contract. Other artifacts, including conversation
exports, arbitrary files and manifests, are not served by this endpoint.

`ArtifactService.read_download` delegates to
[read_delivery_artifact](../src/tradingdev/adapters/storage/artifact_delivery.py),
which restricts IDs/types to their canonical workspace paths, rejects symlinks and
non-regular or oversized files, and verifies the registration and exact bytes read
against the requested hash. The same reader validates research archive attachments
and saved ZIP downloads. Issuance and every HTTP GET repeat this verification;
changed, missing or unsupported files fail without regeneration. The byte limit is
defined by `MAX_DELIVERY_BYTES`; it is not a limit on metadata or paged text reads.

[ArtifactDownloads](../src/tradingdev/mcp/artifact_downloads.py) owns the common
`/artifact-download/{artifact_id}` route, URL lifetime and headers. It signs the
artifact ID, SHA-256 and expiry with a per-server secret. URLs are bearer
capabilities: anyone holding one can read those bytes until expiry. The download
handler authorizes requests using the signed capability; configure any additional
authentication or request filtering at the reverse proxy. Restarting invalidates
links, not saved files. Refresh by calling the tool again; this neither executes
research nor extends a plan's approval deadline. Invalid/expired capabilities
return 403; valid capabilities whose artifact is no longer available return 404.

HTML opens inline with an opaque sandbox origin; its CSP permits embedded scripts
and downloads but blocks network connections, forms and embedding by other pages.
ZIP and JSON use attachment disposition. Responses use no-store, no-referrer and nosniff
headers. These browser restrictions are not a sandbox for generated Python.
URL issuance returns metadata only to the MCP client, without file bytes in the
tool response or model context. The subsequent HTTP GET returns the file bytes.

Only an HTTP request context can issue URLs. `--public-base-url` supplies an explicit
public HTTP origin with an optional proxy prefix; otherwise the request base URL
is used. The option does not create a proxy or bypass its access controls. Deployment
must expose the common route and configure public addressing as described in the
[MCP setup](../README.md#2-啟動-mcp-server-並連接助手). Stdio returns
`artifact_delivery_unavailable`; use a verified host copy or an accessible local
file. Do not infer file access from the transport, invent a URL or append an
inaccessible server path. A successful issuance verifies server bytes, not human
access or approval; clients must report delivery failures.

### Completed Run Files

A revision's base YAML remains unchanged; a run's config projection contains its
fixed effective settings. [Execution Manifest](#execution-manifest) defines the
authority, overrides and hashes. For background runs, including comparison children,
the following files are independently registered under `runs/<run_id>/`:

| File | Purpose |
| --- | --- |
| `result.json` | Numerical result projection; normal job/run responses may select only a summary. |
| `performance.json`, `observations.json` | Complete saved metrics, definitions and observations by scope; see [Performance Artifacts](performance_artifacts.md). |
| `manifest.json` | Approved execution specification; single-job publication occurs at submission, child publication when saving its approved result. |
| `config.yaml` | Inspection projection checked against the executed manifest, without reloading caller YAML. |
| `strategy.py` | Source snapshot when a source path is available; generated source is from the selected immutable revision. |
| `dataset_fingerprint.json` | Dataset identity and fingerprint, not a complete archive of inputs. |
| `pipeline_result.pkl` | Dashboard cache for completed backtest/walk-forward runs, including successful backtest comparison children. It keeps the executed result without the case-capture arrays (`market_bars`, `bar_signals`, `bar_targets`); case evidence is persisted once, bounded, in `trade_cases.json`. |
| `trade_cases.json` | Bounded saved execution cases for the scopes of a run published from an executed pipeline (backtest, walk-forward fold, comparison child, CLI save). A signal-mode scope carries selected cases, an available empty result, or an explicit unavailable reason; a volume-mode scope carries an entry that reports why it has none. Optimization runs publish performance scopes without a pipeline, and runs published before this artifact existed have none. See [Saved Trade Cases](#saved-trade-cases). |
| `research_evidence.json` | Independently readable approved explanation when recorded; see [Research Evidence Records](#research-evidence-records). |

For both background runs and direct CLI backtests, saving a [statistics analysis](statistics_analysis.md)
of an eligible scope registers `runs/<run_id>/statistics_analysis/<sha256-prefix>.md`.
The prefix is the first 16 hex characters of the Markdown file's SHA-256.

For exact artifact type identifiers and metadata, use the [publishing references](#artifact-references)
or `list_artifacts`/`get_artifact`; do not infer registration from file presence.

For background runs, SQLite `runs.artifact_dir` must match the corresponding
`workspace/runs/<run_id>/` directory. `runs.config_hash` is the SHA-256 of the
serialized effective config snapshot, not the hash of the immutable revision's
base config. `runs.random_seed` records only the canonical
top-level `random_seed`; strategy-specific model parameters are not inferred as a
run seed. Run comparison,
dashboard rendering, and artifact lookup always read through SQLite first, then
resolve files from the recorded artifact paths.

Direct backtest CLI runs keep dashboard pickles under the processed-data `cache` directory, while
`runs.artifact_dir` points to `runs/cli_<cache_key>_<execution_id>/` with the
registered manifest and shared performance/observation JSON. Each save gets a
fresh execution ID and separate pickle; rerunning the same request can preserve
different results. Clearing the pickle leaves historical JSON readable but its
dashboard unavailable. No previous backtest is automatically reused.

The pipeline result embeds the executed config and manifest. Saving uses those
snapshots, not a later YAML read; `config_path` is descriptive metadata. The cache
key combines executed manifest, processed-file content and strategy revision/source
hashes, not current Git state, file size/mtime or a YAML fallback. Historical reads
resolve the registered run artifact without recomputing identity from today's
inputs. These fingerprints do not freeze all data or dependencies or guarantee
reproducibility. Inspect `compute_cache_key` in [cache.py](../src/tradingdev/shared/utils/cache.py)
and [ArtifactService](../src/tradingdev/app/artifact_service.py) when changing
dashboard cache publication or lookup.

Optimization trials share the same loaded frame values, dtypes and index/time
metadata; held-out evaluation preserves its corresponding test frame too.

### Optimization trial results

Each approved combination keeps its zero-based Cartesian position, including
duplicate parameter values. The worker records its start and atomically commits
complete observations or an attributable candidate failure in the workspace SQLite
ledger. Records are bound to the job, manifest and, after data load, dataset.
Complete observations retain saved metric definitions and use the same split,
parameter, execution context and observation checks as complete optimization runs.

With a valid ledger, `list_jobs` derives completed and total counts from it.
`get_job_status` exposes the full `optimization` projection defined by
[`OptimizationProgress`](../src/tradingdev/app/contracts/optimization.py)
alongside lifecycle status. Its outcome is `partial` for failed or cancelled jobs
too; it does not change their lifecycle status.
If ledger verification fails, `list_jobs` omits those counts and `get_job_status`
reports `detail_error`; a completed job still exposes its published run when that
run verifies.
Call `get_optimization_trials(job_id, offset, limit)` for trial states and follow
`trials.next_offset`. A completed trial can have a null objective. `completed`
counts full observations. `rankable` counts objectives representable as finite
floating-point numbers. An objective outside that range leaves its trial
unrankable. Trial and test projections return such objectives as `null` with
reason `metric_outside_numeric_range`, preserving the original saved evidence.
`search_complete` requires observations for the full grid. The
leader uses rankable objectives, with ties resolved by the first approved position.

Candidate exceptions and timeouts are recorded separately. Ordinary exceptions
raised within bundled strategy callbacks are recorded as candidate failures.
Generated strategies also run signal checks on synthetic data for the candidate's
parameters. The worker records signal-contract errors as candidate failures.
It also records generated callback failures and runtime timeouts when the
runtime supplies the classification and cleanup is verified. A recorded training
candidate failure allows the worker to continue through the approved grid.
Other errors from the synthetic checks, such as invalid execution settings or
an exception the pinned runtime cannot classify, stop the job with a diagnostic.

Infrastructure faults stop the job with status `failed`. Successfully committed
trials remain available. An attempted trial that never committed a result is
shown as interrupted once a failed or cancelled job ends.

The held-out test runs only when the full training grid has observations and a
finite leader. The ledger records its state separately. A job that exhausts its
candidates without a complete searchable grid, has no finite objective, or incurs
a known test failure ends as `partial`. A completed held-out test records one
evaluation on the approved dates and does not establish generalization.

Read available partial metrics using `get_run_metrics(run_id=job_id, scope=...)`
with an explicit scope from the ledger, such as `trial/0/train`. The response
reports partial completeness, with no default scope. A failed or unattempted
scope has an explicit unavailable reason. Ledger integrity errors are reported
instead of publishing corrupted evidence. Older failed jobs without a ledger return
evidence unavailable. Partial observations are retained in SQLite; completed-run
trade/equity, report and ranking tools require their published artifacts.

Only a full grid, finite winner and completed test are published as a successful
run. Optimization `result.json` includes the winning parameters, train/test
metrics, objective and fixed direction. Its complete numerical projection remains
in SQLite; `get_run` and completed `get_job_status` select a summary at read time.
The complete `performance.json` and `observations.json` preserve all trial and test
scopes with `test` as the default. Unsearched parameters retain the manifest's
captured constructor defaults and preparation-time overrides.

## Performance Scopes and Provenance

See [Performance Artifacts](performance_artifacts.md) for scope identities, saved
metric definitions and units, observations, unavailable values and publication
integrity. Historical reads use saved evidence rather than rerunning strategies.

## Historical Observation Queries

`find_runs` matches a historical effective parameter subset, strategy, symbol and
timeframe. Each scalar scope is a separate row; fixed constructor parameters from
the saved manifest are recursively overlaid with optimization trial parameters.
Fitted parameters remain separate metadata. Results expose parameter provenance
and completeness; incomplete legacy parameters are not assumed to match a filter.
Unreadable runs produce `issues` with `complete: false` alongside readable matches.

`get_run_trades` and `get_run_equity` accept `run_id`, optional `scope`, zero-based
`offset` and `limit` (1..500). Responses carry total/matched counts and `next_offset`.
Omitting scope chooses the saved default; an aggregate fold scope returns an error
and available scalar scopes. Trade filters include status, direction and entry
time; equity filters refer to bar time. Bounds are inclusive; a date-only upper
bound includes the entire UTC date, while timestamps select exact instants. Naive
times are UTC. When the scope has a timestamp array, individual trades with an
unknown entry time (for example, a legacy record without `entry_idx`) do not pass
an entry-time filter. If the entire scope's `timestamps` array is `null`, supplying
any time bound to either query returns `timestamps_unavailable`, rather than an
empty filtered page. Without time bounds, both queries can return observations
with unknown timestamps.

Trades retain an unmodified `record` and stable source-order `trade_id`, along with
normalized timestamps, prices, sizes, costs and PnL. An open position's mark is
separate from a real exit. Signal equity is account value; volume observations
are cumulative PnL, without fabricated account capital. Queries read verified
saved JSON only: no replay, current strategy loading, pickle, or data download.

`get_run_cases` reads bounded saved execution cases: without a selector it lists
the fixed-rule excerpt with its selection limits, and with `trade_id` or `case_id`
it returns that case's bars, signals, positions and recorded fills. `case_id`
reaches a rejected attempt, which has no trade. The two selectors cannot be
combined; supplying both returns `invalid_history_query`. An omitted `scope`
reads the run's saved default scope, and an aggregate scope such as
`test_summary` is rejected because it holds no single execution. `not_selected` has two
causes: a `trade_id` beyond the saved sequence returns `trade_not_found` and says
that scope has no such trade, while a trade that exists but was not kept by the
fixed-rule excerpt returns `trade_outside_saved_cases` and does not mean it never
filled. An unknown `case_id` returns `case_not_found` and proves nothing about
trades. See [Saved Trade Cases](#saved-trade-cases).

`get_run_executions` reads `records` with optional filled/ignored/rejected status,
buy/sell side and timestamp filters. Side refers to filled order direction;
unfilled attempts have no fill side. `get_run_account_history` reads `states`
with timestamp filters. Both use the same scope, offset/limit and inclusive UTC
date rules, returning availability, accounting and valuation/time semantics.
`available` with zero rows means a recorded empty or filtered sequence; legacy
`not_recorded` and volume `unsupported_volume_accounting` return explicit
unavailable status with zero rows, never reconstructed history. Records remain
aligned to their original bar indices after filtering and paging.

## Saved Trade Cases

`runs/<run_id>/trade_cases.json` holds bounded case evidence copied while an
authorized backtest executed. It answers only what happened on the bars that
execution observed: the strategy signal, the target and position the engine
applied, and the fills or rejections it recorded. It is not a re-download of
market data, a replay of the strategy, or a second simulation. Runs published
before this artifact existed have no case evidence, and viewing them never
creates it.

The file is one JSON object per run:

| Field | Meaning |
| --- | --- |
| `schema_version`, `run_id`, `manifest_hash` | Artifact format and the exact run/execution identity it belongs to. |
| `scopes` | One bundle per executed scalar scope, keyed by the same scope IDs as `performance.json` (`full`, `fold/<n>/train`, `fold/<n>/test`). |

Each scope bundle records `algorithm_version`, `split`, `fold_index`, `mode`,
`calendar_timezone` (`UTC`), the `identity` copied from the run (strategy ID,
revision, source hash, effective parameters, dataset ID, symbol, timeframe and
`rolling_trace_sha256`), the `selection` record, and `cases`. `rolling_trace_sha256`
records the digest of the `rolling_trace` the executed signals came from. It is
`null` when the strategy declared no rolling schedule, and also when a declared
trace could not be stored or digested; that scope is then unavailable with
`missing_model_evidence`, so a null digest alone does not prove that no schedule
was declared. The digest is taken over
the same storable form that is saved in `performance.json`, where dates are
written as ISO-8601, so the trace a reader finds there is the record the digest
names. The case reader does not re-verify that digest against `performance.json`. An unavailable scope instead carries `status:
"unavailable"` with an explicit `reason` and no cases; an available scope with
no events carries `empty_reason: "no_trades"`. Availability is a value, never an
omitted key.

**Case fields.** Each case has `case_id`, `kind`, `trade_id` and `direction` for
trade cases (`null` for a rejected attempt), `anchor_bar_index`,
`entry_bar_index`, `exit_bar_index`, `entry_in_window`, `exit_in_window`,
`window_start_index`, and `bars`. Every bar keeps its original `bar_index`, UTC
`timestamp`, `open`/`high`/`low`/`close`, the strategy `signal`, the applied
`target_position`, `position_after`, and the `fills` and `rejections` recorded on
that bar. `signal` is the strategy's decision at that bar's close, before the
one-bar execution delay; `target_position` is the direction the engine applied on
that bar, so a signal-driven fill appears on the bar after the signal that caused
it. A stop-loss or take-profit fill is also labelled `order` but follows its own
execution rule and can land on the signal bar itself. A fill keeps `execution_id`, `order_id`, `side`, `price`, `fees`,
`slippage_cost` and `reason`: `order` for any fill the engine produced from an
order, or `terminal_liquidation` for the appended final-close fill. The case does
not attribute a stop-loss or take-profit trigger; the execution ledger carries
that detail. A rejection keeps `execution_id` and its `reason`, which is the
recorded status text or the fallback `rejected` when the execution recorded none;
it is never drawn as a fill.

**Selection.** `rule: "fixed-kind-then-time-v1"` selects the earliest case of
each observed kind in the fixed order `long_entry`, `short_entry`, `reversal`,
`terminal_liquidation`, `open_position`, `rejected_order`, then fills the
remaining slots with the earliest evidence. Selection never ranks by profit or
loss. `max_cases` (8), `max_case_bars` (13), `window_before` (6) and
`window_after` (6) are saved with the cases; `candidate_counts` and `truncated`
state how much evidence the excerpt left out. Entries are anchored on their fill
bar; a still-open position and a final-close liquidation are anchored on the last
observed bar. A trade is `terminal_liquidation` only when the appended final-close
fill closed it, and an entry on a bar where an ordinary order closed another
position is a `reversal`, whether or not the new position is still open at the
end; an entry from flat stays `long_entry` or `short_entry`. The excerpt is not a complete behaviour or performance sample.

**Availability.** Cases are captured only for signal-mode scopes that recorded
`open`, `high`, `low` and `close`, timestamps, an execution ledger, per-bar
account states and the captured strategy signal and target position arrays. A run
can complete from `close` alone, with a missing `open` defaulted to it, but such a
scope has no case evidence and reports `missing_market_bars`. A volume-mode scope
still saves a bundle, which reports `unsupported_volume_accounting`. A scope
missing a captured observation reports `missing_market_bars`,
`missing_timestamps`, `missing_execution_records` or `missing_account_history`.

Bars and signals are withheld together when the strategy's own signal is missing,
boolean, non-integral, or outside `-1`/`0`/`1` on any bar; that reports
`missing_market_bars` even when OHLC bars exist. Because the arrays are withheld
as one unit, the detail names the bars rather than the signal, so it does not by
itself say which input was unusable.
The check runs on the recorded values, so a fractional signal is not truncated
into a valid one. An `object` column holding integral values is accepted, because
the signal contract allows finite real values. A captured signal that still
reaches case construction outside that vocabulary is rejected as
`case_evidence_failed`.

A scope whose captured bars or records cannot form a consistent case, such as an
incoherent OHLC bar, reports `case_evidence_failed` with the reason, and the
completed backtest is still published with that scope marked unavailable. That
handler covers construction from the arrays the engine already captured; a failure
while the engine itself captures them, such as an OHLC column that is not numeric,
fails the backtest before any case evidence exists. A cross-check that fails after a bundle
was built - the artifact and the saved observations disagree - is an internal
inconsistency, so publication fails instead of publishing evidence it cannot
verify.

A scope whose executed result declares a `rolling_trace` that records no
coherent model provenance reports `missing_model_evidence`. Two checks apply in
order. First every recorded roll must be structurally valid: where present,
`trained` must be boolean and `retrain_bar` a non-negative integer, and training
or test windows must not start after they end. A roll used as trained-model
evidence must also retrain inside the scored bars (`0 <= retrain_bar < bar
count`); an untrained roll or one that names a model is not range-checked, because
it does not claim to explain those bars. A window bound is a number or an
ISO-8601 timestamp; an impossible date, a number beside a timestamp, or a naive
beside an aware timestamp is rejected rather than compared. A trace that cannot be digested marks the scope unavailable. A trace that can be digested but cannot be stored in
the performance metadata is omitted there with `rolling_trace_omitted:
"unserializable"`, and the scope's case evidence still follows its own checks.
Either way the ordinary backtest result is published instead of failing on a
diagnostic field. Second a model must be named: an
available initial model (which also covers a run whose retrains were all skipped,
because the engine keeps scoring with that model), a non-empty model/revision
identifier string, or a roll marked `trained` that also carries its retrain bar and
training window. An empty
container, a malformed or backwards window, a bare `trained` flag, or a boolean or
numeric identifier is not evidence that a model produced the signals, and an
available initial model does not excuse a malformed roll. A scope that declares no rolling schedule records no such digest, and
the engine has no other signal for a strategy that retrains without exposing one.

An empty signal-mode input that still recorded its timestamps captures no bars to
select from and reports `no_trades`; without them the scope reports
`missing_timestamps`. A query for a run with no artifact returns
`case_artifact_missing`; a trade or case outside the excerpt returns
`not_selected` with the selection record, never an empty success.

**Integrity.** The artifact is registered with its SHA-256 and read back only
from those bytes, so any changed byte is rejected before the file is parsed.
Before a case is returned or rendered, the reader also cross-checks it against the
saved observations: every bar's timestamp, close and position must match the
recorded observation at that bar index; every fill must match its recorded
execution (bar, order, side, price and fees) and that execution's market close and
recorded OHLC; every rejection recorded in a case bar must match a rejected
execution on that bar, though a rejected case is not required to carry its own
rejection; and
every `trade_id` must match the saved entry, exit and direction; a closed trade
must keep its exit bar, and only a position still open at the end may omit it. A foreign scope,
an out-of-range bar or a disagreement in those fields is rejected, and a report
refuses to publish instead of showing the mismatch.

The cross-check is limited to fields that also exist in the observation artifact.
`signal` and `target_position` have no independent saved source; `close` is
checked on every bar while `open`/`high`/`low` are cross-checked only on bars that
carry a fill, and only where the saved execution recorded a value for that field;
and `slippage_cost`, the fill `reason` and the rejection `reason` are not compared
with the execution record.
Those values are bound by the registered digest, not re-derived. An artifact
rewritten with a matching new digest is therefore caught only where a saved
observation disagrees. Costs are the recorded fees; `slippage_cost` is the saved
filled-versus-requested price difference times the saved filled size, not a
re-estimated execution.

**Reading.** `get_run_cases` and the report's `cases` section take their content
from this file and cross-check it against the saved observations. They never
download market data, load a strategy, open `pipeline_result.pkl` or rerun a
backtest, and they do not write to the run. Removing the mutable market
cache, the pipeline pickle or the strategy snapshot leaves the cases readable.

A `RunPublisher` publication that intends to save cases writes a
`.cases-required` marker in the run directory and removes it only after the
artifact is registered. Recovery refuses a run whose marker survives without a
registered artifact, and a repeat publication that supplies the same cases repairs
the omission. Legacy runs never wrote the marker, so they keep their existing
behaviour. The CLI save path (`cache_pipeline_result`) publishes the case artifact
directly after verifying it and writes no marker. Each CLI save creates a new run
with its own identifier, so repeating a save adds a new run; it does not restore
an earlier run's missing artifact.

## Ranking Saved Run Scopes

**Explicit strategy representatives.**

`RepresentativeService.create(group_id, run_id, scope, reason)` creates a new
selection for one research group and strategy. `revise` requires its stable ID
and expected current version; it preserves the group and strategy and atomically
adds a version. Duplicate creation or reselecting the current run/scope fails.
Current reads, lists, writes and cleanup reject an inconsistent owner/current index
or a gap in the history beginning at version one. An explicit historical read can
tolerate a stale head version or damaged other history only while the head row
remains available and the selected version's snapshot and indexed identity verify.
Concurrent revisions from the same version have one winner; stale writers must
reread. `get` reads the current choice or an explicit historical version after a
restart. `get(group_id=...)` pages current representatives;
`get(run_id=...)` pages every version referencing that run, including superseded
choices. This retention lookup verifies the stored history before filtering. If a
damaged record prevents it from establishing the references, the lookup fails.
The formal models above define bounds; over-capacity snapshots fail
without publishing a selection.

MCP exposes these operations as `create_strategy_representative`,
`revise_strategy_representative` and `get_strategy_representatives`, with input
and output schemas in `tools/list`. `get_ml_contract.ranking.representatives` and
`guidance.representatives` are the client-readable discovery and workflow entry.
MCP does not accept caller-authored parameters or revision labels when selecting.

The immutable SQLite versions contain the actual run/scope, generated revision
or bundled source digest, execution manifest, complete effective constructor
parameters, saved scalar metrics/definitions and metadata, and the digests of
performance and observations. Constructor defaults come from that execution's
manifest, with the same recursive trial overlay as execution. Today's registry
never fills historical identity. Creation verifies the run row against the
manifest, the registered historical strategy source, both performance artifacts,
and the complete manifest/scope relationship. Creation and revision also require
an owning optimization job to be `done` when its record exists. Fold summaries are refused; a
numbered scalar fold can be selected, without claiming it is a concatenated
walk-forward path. New experiments and higher scores never change a choice.

Reads retain the snapshot when its original source disappears or changes, and
report `source_available: false` with `unavailable_reason`. These snapshots allow
historical interpretation; they are not raw observations or recomputation inputs.
The retention policy permits source removal with explicit unavailability on
subsequent reads, never automatic retargeting. Before removing run artifacts,
inspect all pages of the run-reference query. Generated draft cleanup also retains
revisions referenced by any representative version, even after run sources vanish.
Selecting a representative means inclusion in comparison, not verified holdout
status or evidence that a strategy is valid. These operations save representative
records; they do not execute strategies or publish runs/results.

For ranking, MCP `rank_candidates` accepts `representatives` with a
`run.<metric>` ID. Each selection object names a `representative_id` and a
`version`. In Python, pass a sequence of `RepresentativeRef`
values through `representatives` to either `RankingService.rank_candidates`
or `RankingService.rank_run_scopes`.
Use explicit versions, separately from unsaved `runs`/tuple selections and signal
filters. [`RepresentativeSelections`](../src/tradingdev/domain/representatives.py)
applies `MAX_REPRESENTATIVE_SELECTIONS` to each request. MCP clients can read
the limit from `get_ml_contract.ranking.representatives.max_selection`.
Every ranked representative has a `representative` binding containing its group,
version and saved content identities; its parameters are complete effective
values. Ranked and skipped representatives retain run/scope, trading conditions
and source identity whenever the stored record is readable. A lost or changed
source is skipped with `source_available: false`; a verified source with an
unusable metric retains `metric_unavailable_reason`, never zero. Corrupt or
unknown representative records retain the requested ID/version and failure reason.
An optimization representative preserves the selection evidence at the time of
the choice. If its source later disappears, the skipped row retains that historical
search summary, scope role and reference, or the recorded reason the search was
unavailable. Reading individual trials still requires the original artifacts.
For older versions that omitted search evidence, a verified source can supply it
for the current ranking. If that source is lost, the search is reported as
unavailable and the saved version stays intact.
Duplicate references and distinct references to the same verified run/scope are
refused. Saved definition compatibility, optimization search evidence, paging
and conditional-comparison caveats use the same application ranking path as
temporary run selections. Historical snapshot metrics cannot substitute for
unverifiable original sources.

`RankingService.rank_run_scopes` orders saved scopes by one metric a run already
recorded. The MCP `rank_candidates` tool exposes it through
`RankingService.rank_candidates`: a `run.<metric>` id with explicit `runs`
or representative-version selections is the public form of this contract, and
[the ML research contract](ml_research.md) documents the shared response shape,
source selection and paging. For direct run selections, Python takes
`(run_id, scope)` tuples and MCP takes objects with `run_id` and `scope`.
Both forms of `rank_candidates` page with `offset` and `limit`.
`RankingService.rank_run_scopes` accepts `top_k` for a top-ranked subset.
Arguments are exclusive to a source. A run ranking refuses signal filters and
the signal options `allow_mixed=True`, `allow_parameter_axes=True` and
`require_verified_baseline=True`. A signal ranking refuses both `runs` and
`representatives`.

A null `scope` selects that run's saved default. Duplicates are refused in two
layers. Identical requested pairs are refused before anything is loaded, so a
repeated unknown run is a `duplicate_selections` error rather than two skipped rows.
Differently spelled selections are compared only after they load and resolve, which
is what catches an omitted scope naming the same scalar scope as an explicit one. A
selection that cannot be loaded — an unknown run, a missing bundle, or an aggregate
fold summary — is skipped before that second comparison, so two spellings of it
appear as two skipped rows. Neither is ranked, so no comparison is invented either
way.

Each `(run_id, scope)` pair is one candidate, so several saved scopes of a single
run can be ranked in one result. The metric id is source-qualified (`run.<name>`)
and must exist in [the metric catalog](../src/tradingdev/domain/performance/catalog.py)
with a declared optimization direction; a `signal.` id is refused here because
recorded signal evaluations are a different measurement, ranked through the
the ranking tool's signal path; an id without a direction cannot order candidates.

A scope must hold scalar values. Scalar backtest scopes, including numbered
walk-forward folds such as `fold/0/test`, are rankable. Aggregate fold summaries
such as `test_summary` are skipped with a reason directing the caller to a numbered
fold; their descriptive statistics are not scalar backtest measurements. Other
valid selections still rank normally.

For temporary run selections, each row's `parameters` is the scope's saved mapping: simple and
walk-forward runs store constructor parameters including captured defaults;
optimization scopes store trial overrides, not the fully merged constructor.
That path does not reconstruct or merge these settings. Representative rows use
the complete parameters captured when the selection was created. Each row's `metadata` preserves the scope's
provenance and settings; fitted values remain separately identified by
`metadata.strategy_parameters` when recorded. Growing rolling traces retain the
summary and artifact references supplied by `get_run_metrics`.

Optimization rows carry `selection_evidence`, the search behind the run. The
`scope_role` distinguishes the selected test, selected training trial, and other
training trials. Each role refers to the same training search. Simple runs have
`selection_evidence: null`. If a historical search cannot be verified, an otherwise
readable ranking row reports `status: unavailable` with the reason. An
unavailable search has an unknown count. The ranking's candidate count covers
the selected rows, independent of each run's original search size.

Unpublished optimization jobs appear among skipped selections with their job
status. For a published optimization with an owning job record, ranking and
`get_selection_evidence` also require that job's status to be `done`. A non-done
job causes the ranking to skip the run and evidence lookup to report unavailable,
even if `get_run_metrics` can read its published values: result publication and
the job's lifecycle update are separate operations. A historical run without a
job record is not rejected solely for that absence; its saved manifest and
artifacts must still pass the applicable verification.

Call `get_selection_evidence` with `run_id` and `performance_sha256` from
`selection_evidence.reference`. Keep both values and follow `trials.next_offset`.
The reference also identifies the saved manifest. Its `source` is `trial_ledger`
for the summary published from committed trial records, or
`verified_historical_bundle` for a historical bundle verified against its manifest
and saved observations.

The page includes the selected training trial's execution context and any saved
definitions for the objective or training Sharpe. Each trial gives its grid
position, overrides, saved values and missing-value reasons, with calculation
settings, provider versions and applicable calculation fallbacks when recorded.
A saved metric outside the supported numeric range is returned as unavailable
with reason `metric_outside_numeric_range`.
For other trial values, pass the trial's `scope` to `get_run_metrics`. Paging
preserves the original search counts. The query rejects a mismatched reference
or evidence that cannot be verified. See
[optimization selection evidence](performance_artifacts.md#optimization-selection-evidence)
for publication and historical verification rules.

Trial dependence and manual searches across runs remain unknown. Raw attempts
count tried grid positions, including completed trials whose objective is
undefined. Training-trial Sharpe values characterize the training search.
They cannot establish a deflated Sharpe for the selected test returns.

The trading `conditions` describe the run's submitted manifest and remain the same
for all scopes of that run. They are not a fold's observed dates: use the scope's
saved `metadata.observations` for the actual measurement period. Missing metadata
remains unknown rather than being reconstructed from the run configuration.

Values come from the saved performance bundle; nothing is recomputed. Before a
value is used, the manifest recorded on the run is loaded and verified against the
hash stored with that run. A pair whose run, bundle, manifest or conditions cannot
be read is skipped with that reason: an unknown run, a bundle that never recorded
the metric, a run with no recorded manifest, an unreadable manifest, or a manifest
that no longer matches its hash. A skipped candidate keeps its place in the report
and is never zero filled, so a failed measurement cannot look like a low one. This
skip path also covers unsupported fold summaries and incompatible saved metric
definitions; neither invalidates the remaining candidates.

Ordering, shared ranks, the missing-value rule, the returned slice and the base
caveats all come from `rank_candidates`; `top_k` limits only the returned page,
while `ranked_total` counts every candidate that had a usable value. Two distinct
cases share a rank and must not be conflated. Values that are exactly equal are
ordered by candidate id, not by the order the pairs were requested in. Values that
are merely close within the core's tolerance also share a rank, but they keep their
numeric order, so a shared rank does not by itself imply candidate-id ordering.

Each ranked row carries the run's trading conditions: symbol, timeframe, the
resolved start and end timestamps, fees and slippage. Different conditions do not
make two results incomparable, but they do not establish a controlled comparison
either — a ranking across instruments, periods or cost models describes a
conditional ordering, and a reader must check the conditions before reading a
difference as an effect. See
[Performance Artifacts](performance_artifacts.md#metric-interpretation) for metric
meanings, units and the provider behind each value.

Ranking uses the current catalogue direction and unit only after verifying the
selected metric's saved definition against the current catalogue. A definition
mismatch is skipped with the differing fields rather than relabeling historical
values or silently converting units. No historical values are recomputed.
Provider package versions and measurement settings remain in each row's saved
metadata. These can differ even when catalogue definitions match; the response
always states that ordering is conditional, not proof of a controlled comparison.

## Research Notes and Archives

Editable research summaries live in the SQLite `research_notes` table. Versioned
exports live under `research_archives/`; they do not modify runs or execution
evidence. See the [notebook contract](reports.md#research-notebooks-and-archives)
for schemas, capacity, publication integrity and HTTP/stdio download behavior.

## Composable Offline Reports

See [Reports](reports.md) for section selection, detail navigation, complete exports
and immutable HTML publication. Report delivery includes the link and instructions
for opening the selected results; tool success alone does not establish delivery.

## JSON Values

Before writing `result.json` or SQLite `runs.metrics`, metric values are
recursively normalized: `NaN`, `Infinity`, and `-Infinity` become JSON `null`,
including values inside nested objects and arrays such as optimization metrics.

Legacy results are also normalized in memory when `JobStore.load_result` reads a
result file or `SQLiteStore` reads run metrics. These reads do not rewrite the
stored file or database row. Consequently, `get_run` and completed
`get_job_status` responses expose legacy non-finite metric values as `null`.

In contrast, `get_artifact(include_content=true)` returns pages of the original
UTF-8 file text without parsing or normalizing its contents. A legacy `result.json` may
therefore still contain `NaN` or `Infinity` even when result lookup returns `null`;
the content-equivalence statement above does not apply to these legacy artifacts.
The CLI displays missing or non-finite metrics as `N/A`, while keeping finite zero
values visible as zero.
