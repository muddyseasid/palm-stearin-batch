# Technical Specification

## Package & Runtime Constraints

- **Package**: `palm_stearin_batch`
- **Runtime**: Python 3.11+ standard library only (zero third-party runtime or test dependencies)
- **Configuration**: `config/defaults.json`

## Subpackage Contracts

| Subpackage | Core Responsibility | Primary Contracts |
| --- | --- | --- |
| `crystallizer_intake` | Slurry validation, padding & sentinel filtering, causal window cutoff, canonical sorting, deterministic shard partitioning | `SlurryReading`, `IntakePolicy`, `IntakeRejection`, `CanonicalSlurryFrame` |
| `stearin_moment_norm` | Median-anchored offset-invariant standardization, zero-spread & empty-stratum guards, revision cache reset | `StratumStats`, `NormalizedReading`, `NormalizationResult` |
| `tower_shard_merge` | Exact `fractions.Fraction` shard reduction, 12-decimal readout quantization, lossless late-lot retraction | `ShardContribution`, `MergedTowerSummary`, `RetractionReceipt` |
| `fraction_grad_sched` | Exact micro-batch gradient staging, coordinate/norm clipping, step-decay momentum updates, rollback buffer flush | `ScheduleConfig`, `MicroGradEnvelope`, `WeightSnapshot` |
| `olein_outlier_gate` | Crystal-size drift scoring, peak-shifted exponential confidence weights, outlier shard quarantine, revision locking | `GatePolicy`, `ShardGateScore`, `GateDecision` |
| `palm_version_store` | SQLite WAL ledger (`tower_epochs`, `crystallizer_receipts`, `retracted_lots`), optimistic revision locks, idempotent commits, atomic rollback | `TowerEpochRecord`, `ReceiptRecord`, `CommitResult`, `RollbackResult` |
| `stearin_parity_audit` | Six-mode parity audit (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), fault-replay verifier, `tracemalloc` benchmark | `ModeAuditEntry`, `ParityAuditReport`, `FaultReplayReport`, `BenchmarkReport` |

## SQLite Schema (`palm_version_store`)

- `tower_epochs(epoch_id, rule_revision, status, summary_digest, weights_json, gate_digest, created_ts)`
- `crystallizer_receipts(lot_key, rule_revision, payload_digest, item_count, status, epoch_id, recorded_ts)`
- `retracted_lots(retraction_id, lot_key, retracted_from_revision, reason, retracted_ts)`
- `store_meta(meta_key, meta_value)` tracking `active_revision` and `optimistic_version`

## HTTP API Specification

Served via `http.server.ThreadingHTTPServer` using prefix-based dispatch in `StearinAPIDispatcher`:

- `GET /healthz`: Returns `200 OK` with service status and `active_revision`.
- `GET /routes`: Returns `200 OK` with registered endpoint catalog.
- `POST /api/v1/slurry/commit`: Commits a slurry lot. Returns `200 OK` on commit or idempotent replay, `409 Conflict` on optimistic revision mismatch or idempotency digest conflict, `400 Bad Request` on invalid input.
- `GET /api/v1/store/snapshot`: Returns `200 OK` with SQLite WAL ledger, rational merger, gradient weights, and gate policy state.
- `POST /api/v1/store/rollback`: Atomically rolls back to `target_revision` and fences downstream modules. Returns `200 OK` or `404 Not Found` if revision does not exist.
- `POST /api/v1/audit/parity`: Runs six-mode numerical parity verification and returns `ParityAuditReport`.

## CLI Specification

Invoked via `python3 -m palm_stearin_batch`:

- `demo [--db PATH]`: Runs deterministic multi-tower commit, idempotent replay, retraction, rollback, and parity verification.
- `bench [--items N] [--batches B]`: Measures throughput, P95 batch latency (ms), and `tracemalloc` peak memory (KiB).
- `fault-replay [--db PATH]`: Verifies six-mode parity, exact retraction, idempotency, rollback fencing, and stale-revision rejection.
- `serve [--host HOST] [--port PORT] [--db PATH]`: Starts the HTTP API server.

## Phase-2 Scope Boundaries

- Real-time PLC/OPC-UA ingestion connectors are out of scope for Phase 1; callers submit structured JSON batches over HTTP or CLI.
- Cross-host consensus replication for SQLite WAL files is deferred to Phase 2; Phase 1 guarantees single-host transactional durability via WAL and `BEGIN IMMEDIATE`.
