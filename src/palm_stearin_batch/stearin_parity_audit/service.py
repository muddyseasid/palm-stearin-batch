"""Six-mode execution parity auditor, fault-replay verifier, and memory benchmarker."""

from __future__ import annotations

import gc
import json
import math
import random
import time
import tracemalloc
from typing import Sequence

from palm_stearin_batch.crystallizer_intake import CrystallizerIntakeService, IntakePolicy, SlurryReading
from palm_stearin_batch.fraction_grad_sched import FractionGradScheduler, ScheduleConfig, WeightSnapshot
from palm_stearin_batch.olein_outlier_gate import GatePolicy, OleinOutlierGate
from palm_stearin_batch.palm_version_store import IdempotencyMismatchError, PalmVersionStore, RevisionConflictError
from palm_stearin_batch.stearin_moment_norm import StearinMomentNormalizer
from palm_stearin_batch.stearin_parity_audit.contracts import (
    BenchmarkReport,
    FaultReplayReport,
    ModeAuditEntry,
    ParityAuditReport,
    ResumeParityReport,
)
from palm_stearin_batch.resume_batch_session import (
    DEFAULT_TARGET_FRAGMENT_SIZE,
    ResumeBenchmarkReport,
    ResumeBatchPlanner,
    ResumeBatchService,
)
from palm_stearin_batch.tower_shard_merge import TowerShardMerger


def build_synthetic_slurry_lot(
    lot_key: str,
    count: int = 18,
    seed: int = 1502,
    base_ts: int = 1710000000,
    offset_shift: float = 0.0,
) -> tuple[SlurryReading, ...]:
    """Generate deterministic multi-tower palm kernel oil slurry readings."""
    rng = random.Random(seed)
    towers, slots = ("TWR-A", "TWR-B", "TWR-C"), ("SLOT-01", "SLOT-02")
    rows: list[SlurryReading] = []
    for idx in range(count):
        iv = round(offset_shift + 15.5 + rng.uniform(-1.8, 2.2), 4)
        jacket = round(offset_shift + 9.4 + rng.uniform(-1.2, 1.5), 4)
        rpm = round(offset_shift + 28.0 + rng.uniform(-4.5, 4.5), 4)
        visc = round(offset_shift + 145.0 + rng.uniform(-18.0, 22.0), 4)
        y_val = round(32.0 + 0.45 * (iv - offset_shift - 15.5) - 0.3 * (jacket - offset_shift - 9.4) + rng.uniform(-0.8, 0.8), 4)
        rows.append(
            SlurryReading(
                f"{lot_key}-R{idx:04d}", towers[idx % 3], slots[(idx // 3) % 2], base_ts + idx * 15,
                iv, jacket, rpm, visc, max(5.0, min(95.0, y_val)), round(88.0 + rng.uniform(-6.0, 6.0), 4),
                False, lot_key,
            )
        )
    return tuple(rows)


class StearinParityAuditor:
    """Verifies six-mode numerical invariance, fault fencing, and bounded memory."""

    def __init__(self, schedule_config: ScheduleConfig | None = None) -> None:
        self._schedule_config = schedule_config or ScheduleConfig()

    def _execute_mode(
        self,
        mode_name: str,
        raw_readings: Sequence[SlurryReading],
        lot_key: str,
        cutoff_ts: int | None,
        micro_batch_size: int,
        shard_count: int,
    ) -> ModeAuditEntry:
        """Run intake, normalization, rational reduction, gradient step, and gating."""
        started = time.perf_counter()
        intake = CrystallizerIntakeService(IntakePolicy(causal_cutoff_ts=cutoff_ts, shard_count=shard_count))
        frame = intake.ingest(raw_readings, lot_key=lot_key)
        norm_res = StearinMomentNormalizer(0).fit_and_transform(frame.accepted, rule_revision=0)
        merger = TowerShardMerger(0)
        scheduler = FractionGradScheduler(config=self._schedule_config, initial_revision=0)
        gate = OleinOutlierGate(GatePolicy(rule_revision=0))

        norm_by_key = {n.canonical_key(): n for n in norm_res.normalized}
        gate_shards = {
            sid: tuple(norm_by_key[r.canonical_key()] for r in items)
            for sid, items in intake.partition_shards(frame, shard_count=3).items()
        }

        if mode_name == "sharded":
            chunks = [
                (sid, tuple(norm_by_key[r.canonical_key()] for r in items))
                for sid, items in sorted(intake.partition_shards(frame, shard_count=shard_count).items())
            ]
        else:
            chunks = [
                (f"mb-{idx:03d}", tuple(norm_by_key[r.canonical_key()] for r in batch))
                for idx, batch in enumerate(intake.slice_micro_batches(frame, micro_batch_size))
            ]

        contribs = [merger.build_shard_contribution(cid, lot_key, items, 0) for cid, items in chunks]
        summary = merger.accumulate_lot(lot_key, contribs, 0)
        for _cid, items in chunks:
            scheduler.stage_micro_batch(items, lot_key=lot_key, rule_revision=0)

        weights = scheduler.apply_staged_step(0)
        decision = gate.evaluate(gate_shards, summary=summary, rule_revision=0)
        return ModeAuditEntry(
            mode_name, summary.total_count, summary.summary_digest, weights.state_digest,
            decision.decision_digest, summary.feature_means, weights.weights,
            (time.perf_counter() - started) * 1000.0,
        )

    def run_six_mode_parity(
        self,
        readings: Sequence[SlurryReading],
        lot_key: str = "parity-lot",
        cutoff_ts: int | None = None,
    ) -> ParityAuditReport:
        """Compare single, micro, full, shuffled, sharded, and padded execution modes."""
        base_list = list(readings)
        shuffled = list(base_list)
        random.Random(202611).shuffle(shuffled)

        padded: list[SlurryReading] = []
        for idx, item in enumerate(base_list):
            padded.append(item)
            if idx % 3 == 0:
                padded.append(
                    SlurryReading(
                        f"PAD-{idx:03d}", item.tower_code, item.batch_slot, item.event_ts,
                        9999.0, -500.0, 0.0, 0.0, 0.0, 0.0, is_padding=True, lot_key=lot_key,
                    )
                )
            if idx % 5 == 0:
                padded.append(
                    SlurryReading(
                        f"NAN-{idx:03d}", item.tower_code, item.batch_slot, item.event_ts,
                        float("nan"), 10.0, 25.0, 120.0, 30.0, 85.0, is_padding=False, lot_key=lot_key,
                    )
                )

        n_full = max(1, len(base_list))
        entries = (
            self._execute_mode("single", base_list, lot_key, cutoff_ts, 1, 3),
            self._execute_mode("micro", base_list, lot_key, cutoff_ts, 3, 3),
            self._execute_mode("full", base_list, lot_key, cutoff_ts, n_full, 3),
            self._execute_mode("shuffled", shuffled, lot_key, cutoff_ts, 4, 3),
            self._execute_mode("sharded", base_list, lot_key, cutoff_ts, n_full, 4),
            self._execute_mode("padded", padded, lot_key, cutoff_ts, 2, 3),
        )
        base_sig = (
            entries[0].summary_digest,
            entries[0].weights_digest,
            entries[0].gate_digest,
            entries[0].feature_means,
            entries[0].weights,
        )
        mismatched = tuple(
            e.mode_name
            for e in entries[1:]
            if (e.summary_digest, e.weights_digest, e.gate_digest, e.feature_means, e.weights) != base_sig
        )
        return ParityAuditReport(entries[0].mode_name, len(mismatched) == 0, mismatched, entries)

    def run_fault_replay(self, db_path: str = ":memory:") -> FaultReplayReport:
        """Replay parity, idempotency, late retraction, and rollback fencing faults."""
        lot_a = build_synthetic_slurry_lot("LOT-A", count=15, seed=101)
        lot_b = build_synthetic_slurry_lot("LOT-B", count=12, seed=202, base_ts=1710001000)
        parity = self.run_six_mode_parity(lot_a, lot_key="LOT-A")

        intake = CrystallizerIntakeService()
        norm = StearinMomentNormalizer(0)
        merger = TowerShardMerger(0)
        sched = FractionGradScheduler(config=self._schedule_config, initial_revision=0)
        gate = OleinOutlierGate(GatePolicy(rule_revision=0))
        store = PalmVersionStore(db_path=db_path)

        try:
            frame_a = intake.ingest(lot_a, lot_key="LOT-A")
            norm_a = norm.fit_and_transform(frame_a.accepted, 0)
            sum_a = merger.accumulate_lot("LOT-A", [merger.build_shard_contribution("s0", "LOT-A", norm_a.normalized, 0)], 0)
            sched.stage_micro_batch(norm_a.normalized, "LOT-A", 0)
            w_a = sched.apply_staged_step(0)
            gate_a = gate.evaluate({"s0": norm_a.normalized}, summary=sum_a, rule_revision=0)
            gate.update_baseline(sum_a, 0)

            w_json = json.dumps(w_a.to_dict())
            res_a = store.commit_lot("LOT-A", frame_a.frame_digest, len(frame_a.accepted), 0, sum_a.summary_digest, w_json, gate_a.decision_digest)
            replay_a = store.commit_lot("LOT-A", frame_a.frame_digest, len(frame_a.accepted), 0, sum_a.summary_digest, w_json, gate_a.decision_digest)
            mismatch_blocked = False
            try:
                store.commit_lot("LOT-A", "tampered", len(frame_a.accepted), res_a.rule_revision, sum_a.summary_digest, w_json, gate_a.decision_digest)
            except IdempotencyMismatchError:
                mismatch_blocked = True

            rev = res_a.rule_revision
            norm.reset_for_revision(rev)
            merger.sync_revision(rev)
            sched.sync_revision(rev)
            gate.sync_revision(rev)

            frame_b = intake.ingest(lot_b, lot_key="LOT-B")
            norm_b = norm.fit_and_transform(frame_b.accepted, rev)
            merger.accumulate_lot("LOT-B", [merger.build_shard_contribution("s0", "LOT-B", norm_b.normalized, rev)], rev)
            merger.retract_lot("LOT-B")
            post_retract = merger.snapshot_summary()
            retraction_exact = post_retract.summary_digest == sum_a.summary_digest and post_retract.total_count == sum_a.total_count

            sched.stage_micro_batch(norm_b.normalized[:3], "LOT-B", rev)
            rb = store.rollback_to_revision(0)
            norm.reset_for_revision(rb.target_revision)
            merger.reset_revision(rb.target_revision)
            parsed_w = json.loads(rb.restored_weights_json)
            sched.rollback_to_revision(rb.target_revision, WeightSnapshot.from_dict(parsed_w) if parsed_w else None)
            gate.reset_for_revision(GatePolicy(rule_revision=rb.target_revision))
            rollback_fenced = (
                sched.staged_count == 0
                and len(norm.cached_strata()) == 0
                and merger.snapshot_summary().total_count == 0
                and not gate.has_baseline
                and rb.invalidated_lots == ("LOT-A",)
            )

            stale_rejected = False
            try:
                store.commit_lot("LOT-STALE", "stale", 5, rev, "x", "{}", "g")
            except RevisionConflictError:
                stale_rejected = True

            return FaultReplayReport(
                parity.all_modes_identical, rollback_fenced, retraction_exact,
                replay_a.idempotent_replay and mismatch_blocked, stale_rejected,
                {
                    "baseline_digest": parity.entries[0].summary_digest[:16],
                    "retracted_digest": post_retract.summary_digest[:16],
                    "restored_revision": str(rb.target_revision),
                },
            )
        finally:
            store.close()

    def run_benchmark(self, total_items: int = 400, batch_count: int = 10) -> BenchmarkReport:
        """Measure throughput, P95 batch latency, and tracemalloc peak memory."""
        if total_items < 1 or batch_count < 1:
            raise ValueError("total_items and batch_count must be positive integers")
        per_batch = max(1, total_items // batch_count)
        actual_items = per_batch * batch_count
        intake = CrystallizerIntakeService()
        norm = StearinMomentNormalizer(0)
        merger = TowerShardMerger(0)
        sched = FractionGradScheduler(config=self._schedule_config, initial_revision=0)

        latencies_ms: list[float] = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()

        for b_idx in range(batch_count):
            b_start = time.perf_counter()
            lot_key = f"BENCH-{b_idx:03d}"
            raw = build_synthetic_slurry_lot(lot_key, per_batch, 5000 + b_idx, 1710100000 + b_idx * 1000)
            frame = intake.ingest(raw, lot_key=lot_key)
            norm_res = norm.fit_and_transform(frame.accepted, 0)
            merger.accumulate_lot(lot_key, [merger.build_shard_contribution("b0", lot_key, norm_res.normalized, 0)], 0)
            sched.stage_micro_batch(norm_res.normalized, lot_key, 0)
            sched.apply_staged_step(0)
            latencies_ms.append((time.perf_counter() - b_start) * 1000.0)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _cur, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        latencies_ms.sort()
        p95_ms = latencies_ms[min(len(latencies_ms) - 1, math.ceil(0.95 * len(latencies_ms)) - 1)]
        mem_per_item = peak_bytes / actual_items
        return BenchmarkReport(
            actual_items, batch_count, elapsed_ms, actual_items / max(elapsed_ms / 1000.0, 1e-9),
            p95_ms, peak_bytes / 1024.0, mem_per_item, mem_per_item < 65536.0,
        )

    # ------------------------------------------------------------------
    # Resumable / sharded / out-of-order whole-batch parity and resource budget
    # ------------------------------------------------------------------

    def _contaminate_fragments(
        self,
        fragments: list[list[SlurryReading]],
        lot_key: str,
        cutoff_ts: int,
    ) -> tuple[list[list[SlurryReading]], int]:
        """Inject padding, non-finite sentinels, and post-cutoff samples into fragments."""
        contaminated: list[list[SlurryReading]] = []
        excluded_total = 0
        for f_idx, group in enumerate(fragments):
            rows = list(group)
            if rows:
                anchor = rows[0]
                rows.append(
                    SlurryReading(
                        f"{lot_key}-PAD-{f_idx:02d}", anchor.tower_code, anchor.batch_slot,
                        anchor.event_ts, 9999.0, -500.0, 0.0, 0.0, 0.0, 0.0,
                        is_padding=True, lot_key=lot_key,
                    )
                )
                rows.append(
                    SlurryReading(
                        f"{lot_key}-NAN-{f_idx:02d}", anchor.tower_code, anchor.batch_slot,
                        anchor.event_ts, float("nan"), 10.0, 25.0, 120.0, 30.0, 85.0,
                        is_padding=False, lot_key=lot_key,
                    )
                )
                rows.append(
                    SlurryReading(
                        f"{lot_key}-FUT-{f_idx:02d}", anchor.tower_code, anchor.batch_slot,
                        cutoff_ts + 10_000 + f_idx, 16.0, 9.0, 28.0, 140.0, 33.0, 90.0,
                        is_padding=False, lot_key=lot_key,
                    )
                )
                excluded_total += 3
            contaminated.append(rows)
        return contaminated, excluded_total

    def run_resume_parity(
        self,
        readings: Sequence[SlurryReading],
        lot_key: str = "resume-lot",
        cutoff_ts: int | None = None,
        target_fragment_size: int = DEFAULT_TARGET_FRAGMENT_SIZE,
        db_path: str = ":memory:",
    ) -> ResumeParityReport:
        """Book the same lot whole-batch and via interrupted sharded fragments; require equality."""
        from palm_stearin_batch.pipeline import PalmStearinPipeline, PipelineConfig

        cutoff = cutoff_ts if cutoff_ts is not None else (max(r.event_ts for r in readings) + 1)
        full_pipeline = PalmStearinPipeline(PipelineConfig(db_path=db_path))
        resume_pipeline = PalmStearinPipeline(PipelineConfig(db_path=db_path))
        try:
            full_commit = full_pipeline.commit_slurry_lot(
                readings, lot_key=lot_key, expected_revision=0, cutoff_ts=cutoff
            )

            planner = ResumeBatchPlanner(
                target_fragment_size=target_fragment_size,
                shard_count=resume_pipeline.configured_shard_count,
            )
            ordered = sorted(readings, key=lambda r: r.canonical_key())
            fragment_count = planner.decide_fragment_count(len(ordered))
            grouped = planner.group_by_fragment(list(ordered), fragment_count)
            fragments, excluded_total = self._contaminate_fragments(
                [grouped[idx] for idx in range(fragment_count)], lot_key, cutoff
            )
            # Simulate out-of-order arrival: reverse fragment submission order.
            submission_order = list(reversed(range(fragment_count)))

            service = ResumeBatchService(resume_pipeline, target_fragment_size=target_fragment_size)
            service.open_session(
                lot_key=lot_key,
                cutoff_ts=cutoff,
                expected_item_count=len(ordered),
                expected_revision=0,
                reference_readings=ordered,
            )
            for f_idx in submission_order:
                service.stage_fragment(lot_key, f_idx, fragments[f_idx], expected_revision=0)
                # Re-staging the same fragment must be an idempotent no-op.
                service.stage_fragment(lot_key, f_idx, fragments[f_idx], expected_revision=0)
            finalized = service.finalize(lot_key, expected_revision=0)
            basis = finalized.basis

            full_summary = str(full_commit["summary"]["summary_digest"])
            full_weights = str(full_commit["weights"]["state_digest"])
            full_gate = str(full_commit["gate"]["decision_digest"])
            padding_ok = (
                finalized.accepted_count == full_commit["accepted_count"]
                and basis.frame_digest_matches_full_batch
                and sum(basis.rejection_totals.values()) >= excluded_total
            )
            digest_eq = (
                basis.summary_digest == full_summary
                and basis.weights_digest == full_weights
                and basis.gate_digest == full_gate
            )
            return ResumeParityReport(
                lot_key=lot_key,
                total_items=len(ordered),
                fragment_count=fragment_count,
                full_batch_summary_digest=full_summary,
                resume_summary_digest=basis.summary_digest,
                full_batch_weights_digest=full_weights,
                resume_weights_digest=basis.weights_digest,
                full_batch_gate_digest=full_gate,
                resume_gate_digest=basis.gate_digest,
                frame_digest_matches_full_batch=basis.frame_digest_matches_full_batch,
                padding_and_cutoff_excluded=padding_ok,
                parity_passed=digest_eq,
                details={
                    "accepted_count": str(finalized.accepted_count),
                    "full_batch_accepted_count": str(full_commit["accepted_count"]),
                    "rejection_totals": json.dumps(basis.rejection_totals, sort_keys=True),
                    "submission_order": ",".join(str(i) for i in submission_order),
                    "partition_basis": basis.partition_basis,
                },
            )
        finally:
            full_pipeline.close()
            resume_pipeline.close()

    def run_resume_benchmark(
        self,
        total_items: int = 1000,
        target_fragment_size: int = DEFAULT_TARGET_FRAGMENT_SIZE,
        seed: int = 9001,
        db_path: str = ":memory:",
    ) -> ResumeBenchmarkReport:
        """Compare elapsed time and tracemalloc peak of whole-batch vs resumable sharded booking."""
        from palm_stearin_batch.pipeline import PalmStearinPipeline, PipelineConfig

        if total_items < 1:
            raise ValueError("total_items must be a positive integer")
        readings = list(
            build_synthetic_slurry_lot("BENCH-RESUME", count=total_items, seed=seed)
        )
        cutoff = max(r.event_ts for r in readings) + 1

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()

        # Whole-batch reference run. The input is prepared first and the peak window opens only
        # for the booking commit, matching the resumable window which opens after staging lands.
        full_pipeline = PalmStearinPipeline(PipelineConfig(db_path=db_path))
        held_full_input = list(readings)
        gc.collect()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        full_commit = full_pipeline.commit_slurry_lot(
            held_full_input, lot_key="BENCH-FULL", expected_revision=0, cutoff_ts=cutoff
        )
        full_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _full_cur, full_peak = tracemalloc.get_traced_memory()
        full_pipeline.close()
        del held_full_input
        gc.collect()
        # Resumable fragmented run, fragments submitted in reverse order.
        resume_pipeline = PalmStearinPipeline(PipelineConfig(db_path=db_path))
        planner = ResumeBatchPlanner(
            target_fragment_size=target_fragment_size,
            shard_count=resume_pipeline.configured_shard_count,
        )
        ordered = sorted(readings, key=lambda r: r.canonical_key())
        fragment_count = planner.decide_fragment_count(len(ordered))
        grouped = planner.group_by_fragment(list(ordered), fragment_count)
        service = ResumeBatchService(resume_pipeline, target_fragment_size=target_fragment_size)

        t_stage_0 = time.perf_counter()
        service.open_session(
            lot_key="BENCH-FRAG",
            cutoff_ts=cutoff,
            expected_item_count=len(ordered),
            expected_revision=0,
            reference_readings=ordered,
        )
        for f_idx in reversed(range(fragment_count)):
            service.stage_fragment(
                "BENCH-FRAG", f_idx, grouped[f_idx], expected_revision=0
            )
        staging_elapsed_ms = (time.perf_counter() - t_stage_0) * 1000.0
        # Drop in-process staging containers; the staged data now lives only in the WAL ledger,
        # the resumable analogue of the caller-held whole-batch input.
        del grouped, ordered
        gc.collect()
        tracemalloc.reset_peak()
        t1 = time.perf_counter()
        finalized = service.finalize("BENCH-FRAG", expected_revision=0)
        finalize_elapsed_ms = (time.perf_counter() - t1) * 1000.0
        # Total elapsed includes the disk-backed staging work plus the final booking commit.
        resume_elapsed_ms = finalize_elapsed_ms + staging_elapsed_ms
        _res_cur, resume_peak = tracemalloc.get_traced_memory()
        resume_pipeline.close()

        if not was_tracing:
            tracemalloc.stop()

        summary_match = (
            finalized.basis.summary_digest == full_commit["summary"]["summary_digest"]
        )
        weights_match = (
            finalized.basis.weights_digest == full_commit["weights"]["state_digest"]
        )
        gate_match = finalized.basis.gate_digest == full_commit["gate"]["decision_digest"]
        peak_ratio = resume_peak / full_peak if full_peak > 0 else 1.0
        # The resumable path must stay inside a tight envelope relative to the existing
        # whole-batch implementation. Its only structural extra is WAL-backed reconstruction
        # (the whole-batch path already holds raw readings in memory); streaming paging,
        # in-place normalization, and low-cardinality string interning keep that overhead
        # bounded. Time includes disk staging, so it is allowed a wider margin.
        memory_envelope = 1.25
        time_envelope = 2.0
        return ResumeBenchmarkReport(
            total_items=total_items,
            fragment_count=fragment_count,
            full_batch_elapsed_ms=full_elapsed_ms,
            resume_elapsed_ms=resume_elapsed_ms,
            resume_to_full_elapsed_ratio=(
                resume_elapsed_ms / full_elapsed_ms if full_elapsed_ms > 0 else 1.0
            ),
            full_batch_peak_kib=full_peak / 1024.0,
            resume_peak_kib=resume_peak / 1024.0,
            resume_to_full_peak_ratio=peak_ratio,
            summary_digest_match=summary_match,
            weights_digest_match=weights_match,
            gate_digest_match=gate_match,
            within_existing_time_budget=resume_elapsed_ms <= full_elapsed_ms * time_envelope,
            within_existing_memory_budget=peak_ratio <= memory_envelope,
        )
