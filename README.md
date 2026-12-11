> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# palm_stearin_batch

Batch-invariant micro-batch gradient accumulation, exact rational crystallizer shard reduction, and revision-fenced SQLite WAL persistence for multi-tower palm kernel oil fractionation stearin yield prediction. Built strictly with the Python 3.11 standard library and zero third-party runtime dependencies.

## Local Python Quickstart & Verification

Run the full unit test suite directly with Python 3.11+ (completes in under one second):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed in your local environment, you can also run:

```bash
PYTHONPATH=src pytest -q
```

Execute the built-in CLI workflows locally:

```bash
PYTHONPATH=src python3 -m palm_stearin_batch demo
PYTHONPATH=src python3 -m palm_stearin_batch bench --items 400 --batches 10
PYTHONPATH=src python3 -m palm_stearin_batch resume-demo --items 60 --fragment-size 20
PYTHONPATH=src python3 -m palm_stearin_batch resume-bench --items 1000 --fragment-size 128
PYTHONPATH=src python3 -m palm_stearin_batch fault-replay
PYTHONPATH=src python3 -m palm_stearin_batch serve --host 127.0.0.1 --port 8000
```

## Architecture & Domain Modules

The engine isolates seven domain subpackages under `src/palm_stearin_batch/` in a strict acyclic graph:

- `crystallizer_intake`: Multi-tower slurry ingestion, causal timestamp cutoff, drain/flush padding mask removal, non-finite sentinel filtering, canonical `(tower_code, batch_slot, reading_id)` sorting, and hash-based shard partitioning.
- `resume_batch_session`: Resumable, out-of-order, shard-safe batch reporting. Fragments are filtered and persisted to the WAL ledger without advancing the rule revision, then reassembled at finalization and booked through the shared whole-batch path so interrupted retries and shuffled fragments produce identical yields. Includes the deterministic system-selected batching planner and booking-basis evidence.
- `stearin_moment_norm`: Median-anchored offset-invariant standardization for `iodine_value`, `jacket_delta_c`, `agitation_rpm`, and `slurry_viscosity_cp`, with zero-spread and empty-stratum safe defaults.
- `tower_shard_merge`: Exact `fractions.Fraction` rational accumulator producing fixed 12-decimal summaries independent of item arrival order, micro-batch framing, or shard split, plus lossless late-lot retraction subtraction.
- `fraction_grad_sched`: Momentum-damped micro-batch gradient accumulation with coordinate and norm clipping, step-decay learning rate schedule, revision fencing, and staged-buffer flush on rollback.
- `olein_outlier_gate`: Cross-batch crystal-size drift detector, peak-shifted exponential confidence weighting safe against overflow and underflow, contaminated-slurry shard quarantine, and revision-locked thresholds.
- `palm_version_store`: Thread-safe SQLite WAL persistence (`tower_epochs`, `crystallizer_receipts`, `retracted_lots`) with `BEGIN IMMEDIATE` optimistic revision locks, idempotent lot deduplication, late retraction, and atomic rollback.
- `stearin_parity_audit`: Six-mode execution parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), rollback and retraction fault-replay suite, and `tracemalloc` bounded-memory benchmarker.

Detailed architecture and data contracts are documented in `docs/DESIGN.md` and `docs/SPEC.md`.

## HTTP API & Configuration

Runtime defaults live in `config/defaults.json` and can be overridden via `--config` or `--db`. The built-in `ThreadingHTTPServer` exposes prefix-dispatched JSON endpoints:

- `GET /healthz` — liveness check and active rule revision
- `GET /routes` — registered endpoint catalog
- `POST /api/v1/slurry/commit` — ingest, gate, train, and atomically commit a slurry lot
- `POST /api/v1/slurry/session/open` — open a resumable, revision-fenced sharded session
- `POST /api/v1/slurry/session/stage` — stage one filtered fragment without advancing revisions
- `POST /api/v1/slurry/session/finalize` — reassemble fragments and book the lot at whole-batch parity
- `GET /api/v1/slurry/session/status?lot_key=...` — inspect session, fragments, and rejection totals
- `GET /api/v1/store/snapshot` — inspect SQLite WAL ledger, rational tower summary, weights, and gate policy
- `POST /api/v1/store/rollback` — roll back to an earlier rule revision and fence downstream modules and open sessions
- `POST /api/v1/audit/parity` — execute six-mode numerical parity verification
- `POST /api/v1/audit/resume-parity` — verify fragmented/interrupted booking equals the whole-batch result

## Phase-2 Roadmap

- Distributed multi-worker shard reduction over serialized exact rational `ShardContribution` messages
- Non-linear cooling-curve feature basis expansions upstream of `fraction_grad_sched`
- Automated LIMS post-press assay webhook integration for late lot retractions

## Container Deployment (Optional)

To run the HTTP API inside a minimal Python 3.11 container mapping host port `18571` to container port `8000`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18571/healthz
docker compose down
```
