# Technical Specification

## Package & Runtime Constraints

- **Package**: `palm_stearin_batch`
- **Runtime**: Python 3.11+ standard library only (zero third-party runtime or test dependencies)
- **Configuration**: `config/defaults.json`

## Subpackage Contracts

| Subpackage | Core Responsibility | Primary Contracts |
| --- | --- | --- |
| `crystallizer_intake` | Slurry validation, padding & sentinel filtering, causal window cutoff, canonical sorting, deterministic shard partitioning, paged frame assembly | `SlurryReading`, `IntakePolicy`, `IntakeRejection`, `CanonicalSlurryFrame` |
| `resume_batch_session` | Resumable out-of-order fragment staging, deterministic system-selected batching, WAL-persisted sessions, whole-batch-parity finalization and booking basis | `SessionPlan`, `FragmentStagedResult`, `SessionStatusView`, `FinalizationBasis`, `FinalizedSessionResult`, `ResumeBenchmarkReport` |
| `stearin_moment_norm` | Median-anchored offset-invariant standardization, zero-spread & empty-stratum guards, revision cache reset, in-place consumed transforms | `StratumStats`, `NormalizedReading`, `NormalizationResult` |
| `tower_shard_merge` | Exact `fractions.Fraction` shard reduction, 12-decimal readout quantization, lossless late-lot retraction | `ShardContribution`, `MergedTowerSummary`, `RetractionReceipt` |
| `fraction_grad_sched` | Exact micro-batch gradient staging, coordinate/norm clipping, step-decay momentum updates, rollback buffer flush | `ScheduleConfig`, `MicroGradEnvelope`, `WeightSnapshot` |
| `olein_outlier_gate` | Crystal-size drift scoring, peak-shifted exponential confidence weights, outlier shard quarantine, revision locking | `GatePolicy`, `ShardGateScore`, `GateDecision` |
| `palm_version_store` | SQLite WAL ledger (`tower_epochs`, `crystallizer_receipts`, `retracted_lots`), optimistic revision locks, idempotent commits, atomic rollback | `TowerEpochRecord`, `ReceiptRecord`, `CommitResult`, `RollbackResult` |
| `stearin_parity_audit` | Six-mode parity audit (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), fault-replay verifier, `tracemalloc` benchmark | `ModeAuditEntry`, `ParityAuditReport`, `FaultReplayReport`, `BenchmarkReport` |

## SQLite Schema (`palm_version_store`)

- `tower_epochs(epoch_id, rule_revision, status, summary_digest, weights_json, gate_digest, created_ts)`
- `crystallizer_receipts(lot_key, rule_revision, payload_digest, item_count, status, epoch_id, recorded_ts)`
- `retracted_lots(retraction_id, lot_key, retracted_from_revision, reason, retracted_ts)`
- `resume_batch_sessions(lot_key, status, rule_revision, cutoff_ts, shard_count, target_fragment_size, expected_item_count, fragment_count, reference_frame_digest, plan_json, created_ts, updated_ts)` tracks resumable sessions; staging never advances `active_revision`
- `resume_batch_fragments(lot_key, fragment_index, fragment_digest, raw_count, accepted_count, rejected_count, padded_count, future_leak_count, non_finite_count, rejection_json, recorded_ts)` stores idempotent per-fragment headers
- `resume_batch_readings(lot_key, fragment_index, reading_order, reading_id, tower_code, batch_slot, event_ts, iodine_value, jacket_delta_c, agitation_rpm, slurry_viscosity_cp, stearin_yield_pct, crystal_size_um, is_padding)` stores accepted readings column-wise in a `WITHOUT ROWID` table for bounded, paged finalization
- `store_meta(meta_key, meta_value)` tracking `active_revision` and `optimistic_version`

Rollback marks open resume sessions bound to newer revisions as `aborted` inside the same `BEGIN IMMEDIATE` transaction that fences epochs and receipts.

## HTTP API Specification

Served via `http.server.ThreadingHTTPServer` using prefix-based dispatch in `StearinAPIDispatcher`:

- `GET /healthz`: Returns `200 OK` with service status and `active_revision`.
- `GET /routes`: Returns `200 OK` with registered endpoint catalog.
- `POST /api/v1/slurry/commit`: Commits a slurry lot. Returns `200 OK` on commit or idempotent replay, `409 Conflict` on optimistic revision mismatch or idempotency digest conflict, `400 Bad Request` on invalid input.
- `POST /api/v1/slurry/session/open`: Opens a resumable, revision-fenced sharded session, optionally capturing the whole-batch reference frame digest.
- `POST /api/v1/slurry/session/stage`: Filters (padding/non-finite/causal cutoff) and idempotently persists one fragment without advancing the rule revision; `409 Conflict` on stale revision or digest mismatch.
- `POST /api/v1/slurry/session/finalize`: Reassembles all staged fragments and books the lot through the shared whole-batch numerical path, returning the `FinalizationBasis` evidence; idempotent on replay.
- `GET /api/v1/slurry/session/status?lot_key=...`: Returns session status, staged fragment indices, accepted item totals, and rejection totals.
- `GET /api/v1/store/snapshot`: Returns `200 OK` with SQLite WAL ledger, rational merger, gradient weights, and gate policy state.
- `POST /api/v1/store/rollback`: Atomically rolls back to `target_revision` and fences downstream modules and open resume sessions. Returns `200 OK` or `404 Not Found` if revision does not exist.
- `POST /api/v1/audit/parity`: Runs six-mode numerical parity verification and returns `ParityAuditReport`.
- `POST /api/v1/audit/resume-parity`: Books the same lot whole-batch and via interrupted, shuffled, contaminated fragments and asserts identical summary, weights, and gate digests.

## CLI Specification

Invoked via `python3 -m palm_stearin_batch`:

- `demo [--db PATH]`: Runs deterministic multi-tower commit, idempotent replay, retraction, rollback, and parity verification.
- `bench [--items N] [--batches B]`: Measures throughput, P95 batch latency (ms), and `tracemalloc` peak memory (KiB).
- `resume-demo [--items N] [--fragment-size S]`: Demonstrates interrupted, out-of-order, contaminated fragment reporting and asserts whole-batch booking parity.
- `resume-bench [--items N] [--fragment-size S]`: Compares resumable sharded booking against the whole-batch elapsed-time and peak-memory envelope (default 1000 items).
- `fault-replay [--db PATH]`: Verifies six-mode parity, exact retraction, idempotency, rollback fencing, and stale-revision rejection.
- `serve [--host HOST] [--port PORT] [--db PATH]`: Starts the HTTP API server.

## Phase-2 Scope Boundaries

- Real-time PLC/OPC-UA ingestion connectors are out of scope for Phase 1; callers submit structured JSON batches over HTTP or CLI.
- Cross-host consensus replication for SQLite WAL files is deferred to Phase 2; Phase 1 guarantees single-host transactional durability via WAL and `BEGIN IMMEDIATE`.
