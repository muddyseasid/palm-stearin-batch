# Architecture & Numerical Design

## Domain Background

In dry fractionation of palm kernel oil (PKO), multiple crystallizer towers cool refined oil slurry under staged cooling jackets and controlled agitator speeds before membrane filter pressing separates solid stearin from liquid olein. Plant sensors report four process channels (`iodine_value`, `jacket_delta_c`, `agitation_rpm`, `slurry_viscosity_cp`), crystal diameter (`crystal_size_um`), and post-press stearin yield (`stearin_yield_pct`).

Operational pipelines frequently replay historical lots under varying batch sizes, shard counts, arrival orders, or drain/flush filler records. If aggregation or micro-batch gradient accumulation depends on floating-point summation order or micro-batch framing, identical crystallizer lots drift across replay runs.

## Module Topology (Strict DAG)

The package `palm_stearin_batch` is partitioned into seven physically isolated subpackages plus thin top-level orchestration:

```
crystallizer_intake
        |
        v
resume_batch_session (staging-only; never advances revisions)
        |
        v
stearin_moment_norm --------+
        |                   |
        v                   v
tower_shard_merge ---> olein_outlier_gate
        |
        v
fraction_grad_sched

palm_version_store (isolated SQLite WAL ledger, incl. resume session tables)

stearin_parity_audit (consumes all six domain subpackages + resume_batch_session)
pipeline             (coordinates live commits, retractions, rollbacks, and finalization)
http_api / cli       (transport adapters)
```

Cross-subpackage imports occur strictly through public `__init__.py`, `contracts.py`, or `service.py` boundaries with zero cyclic dependencies.

## Numerical Invariants

1. **Canonical Frame & Causal Isolation (`crystallizer_intake`)**
   - Drain/flush filler records (`is_padding=True`) and non-finite sensor sentinels (`NaN`, `Inf`) are rejected before any statistics or partitioning execute.
   - A strict causal timestamp cutoff (`event_ts <= causal_cutoff_ts`) blocks future crystallization cycles from contaminating earlier window normalization.
   - Accepted rows are deduplicated and sorted by `(tower_code, batch_slot, reading_id)` and assigned to shards via a hash of the canonical key alone.

1b. **Resumable Fragment Booking Parity (`resume_batch_session`)**
   - Fragments are staging-only material: each is filtered with the identical intake rules and persisted to WAL tables, but never touches the normalizer, merger, gate, or scheduler and never advances `active_revision`.
   - A deterministic planner assigns fragment and shard indices from the canonical-key BLAKE2b hash alone, so interrupted retries and shuffled arrivals converge on the same canonical frame; the plan rationale is returned as the booking basis.
   - Finalization rebuilds the canonical frame and routes it through the same `_commit_accepted_readings` numerical core as a one-shot whole-batch commit, making the booked yield, weights, and gate digest independent of fragment count or order.
   - Padding, non-finite sentinels, and post-cutoff samples are removed at staging time and therefore cannot alter the booked prediction; cross-fragment duplicate canonical keys are removed during final assembly.
   - Finalization pulls persisted readings through bounded pages, reuses the normalization list in place (`consume_input`), and interns low-cardinality strings, keeping the 1000-item peak memory within a tight envelope of the whole-batch path.

2. **Median-Anchored Offset Invariance (`stearin_moment_norm`)**
   - Sensor baselines with large DC offsets (such as `+1e9`) are centered around exact rational medians prior to computing shifted root-mean-square spread.
   - Constant channels (`spread == 0`) and empty strata emit deterministic safe defaults (`z = 0`, `scale = 1`) rather than dividing by zero.

3. **Exact Rational Shard Reduction (`tower_shard_merge`)**
   - Per-shard sufficient statistics are accumulated in `fractions.Fraction`, making addition commutative and associative across single-item, micro-batch, full-batch, shuffled, and multi-shard trees.
   - Quantization to fixed 12-decimal readout occurs only when emitting `MergedTowerSummary`.
   - Late-arriving lot retractions subtract exact stored rational totals, leaving zero floating-point residual.

4. **Batch-Size-Invariant Micro-Batch Gradients (`fraction_grad_sched`)**
   - Micro-batches evaluate squared-error gradients against frozen step weights and sum numerators in exact `fractions.Fraction` registers.
   - Coordinate clipping, L2 norm clipping, step-decay learning rate, and momentum updates execute once when `apply_staged_step` commits the lot.
   - Rolling back a rule revision flushes all staged micro-batch buffers and restores persisted checkpoint weights.

5. **Extreme-Safe Drift Gating (`olein_outlier_gate`)**
   - Shards exceeding crystal diameter bounds or drift thresholds are quarantined with zero confidence weight.
   - Accepted shard logits are shifted by the peak logit before exponentiation so extreme negative or positive scores never overflow or underflow.

6. **WAL Persistence & Revision Fencing (`palm_version_store`)**
   - SQLite WAL (`PRAGMA journal_mode=WAL`) with `BEGIN IMMEDIATE` transactions enforces optimistic revision locking across `tower_epochs`, `crystallizer_receipts`, and `retracted_lots`.
   - Duplicate `lot_key` submissions with matching payload digests return idempotent replay receipts; conflicting digests raise `IdempotencyMismatchError`.
   - Rollback marks newer epochs as `rolled_back`, fences newer receipts, and coordinates state resets across normalizer, shard merger, gradient scheduler, and outlier gate.

## Phase-2 Evolution Hooks

The current release intentionally scopes persistence and modeling to single-node pure Python 3.11 standard library execution. Three clean extension points are reserved for future phases:

- **Multi-process distributed shard transport**: `ShardContribution` serializes exact rational strings (`"num/den"`), allowing a future message queue or RPC worker pool to merge remote tower shards without altering `TowerShardMerger`.
- **Non-linear piecewise yield basis**: `FractionGradScheduler` consumes fixed-dimension `NormalizedReading.z_features`; adding polynomial interaction terms or spline basis expansion can be introduced between `stearin_moment_norm` and `fraction_grad_sched`.
- **Asynchronous external lab assay reconciliation**: `PalmStearinPipeline.retract_slurry_lot` exposes an explicit retraction boundary ready to hook into automated LIMS webhook callbacks in a later milestone.
