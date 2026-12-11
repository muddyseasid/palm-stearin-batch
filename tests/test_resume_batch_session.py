"""Unit tests for resumable, out-of-order, shard-safe batch session booking."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from palm_stearin_batch.crystallizer_intake import SlurryReading
from palm_stearin_batch.palm_version_store import PalmVersionStore
from palm_stearin_batch.pipeline import PalmStearinPipeline, PipelineConfig
from palm_stearin_batch.resume_batch_session import (
    DEFAULT_TARGET_FRAGMENT_SIZE,
    ResumeBatchPlanner,
    ResumeBatchService,
    ResumeSessionConflictError,
    ResumeSessionStateError,
)
from palm_stearin_batch.stearin_parity_audit import (
    StearinParityAuditor,
    build_synthetic_slurry_lot,
)


def _reading(
    rid: str,
    tower: str = "TWR-A",
    slot: str = "SLOT-01",
    event_ts: int = 1000,
    yield_pct: float = 33.5,
    is_padding: bool = False,
    lot: str = "LOT-R",
) -> SlurryReading:
    return SlurryReading(
        reading_id=rid,
        tower_code=tower,
        batch_slot=slot,
        event_ts=event_ts,
        iodine_value=16.0,
        jacket_delta_c=9.2,
        agitation_rpm=28.0,
        slurry_viscosity_cp=140.0,
        stearin_yield_pct=yield_pct,
        crystal_size_um=90.0,
        is_padding=is_padding,
        lot_key=lot,
    )


class TestResumeBatchPlanner(unittest.TestCase):
    """Deterministic, system-selected fragment and shard assignment."""

    def test_fragment_count_respects_target_size_cap(self) -> None:
        planner = ResumeBatchPlanner(target_fragment_size=10, shard_count=3)
        self.assertEqual(planner.decide_fragment_count(1), 1)
        self.assertEqual(planner.decide_fragment_count(10), 1)
        self.assertEqual(planner.decide_fragment_count(11), 2)
        self.assertEqual(planner.decide_fragment_count(25), 3)

    def test_assignment_is_deterministic_and_order_independent(self) -> None:
        planner = ResumeBatchPlanner(target_fragment_size=5, shard_count=3)
        rows = [_reading(f"R{i:03d}", tower=f"TWR-{i % 3}") for i in range(20)]
        plan_a = planner.plan("LOT", rows)
        plan_b = planner.plan("LOT", list(reversed(rows)))
        keys_a = {(a.canonical_key, a.fragment_index, a.shard_id) for a in plan_a.assignments}
        keys_b = {(a.canonical_key, a.fragment_index, a.shard_id) for a in plan_b.assignments}
        self.assertEqual(keys_a, keys_b)
        self.assertEqual(plan_a.fragment_count, plan_b.fragment_count)
        self.assertEqual(plan_a.partition_basis, "canonical_key_blake2b")
        self.assertTrue(plan_a.rationale)

    def test_shard_assignment_matches_intake_hash_basis(self) -> None:
        planner = ResumeBatchPlanner(target_fragment_size=50, shard_count=3)
        rows = [_reading(f"R{i:03d}") for i in range(15)]
        plan = planner.plan("LOT", rows)
        by_key = {a.canonical_key: a.shard_id for a in plan.assignments}
        for row in rows:
            self.assertEqual(planner.shard_for_key(row.canonical_key()), by_key[row.canonical_key()])

    def test_invalid_construction_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ResumeBatchPlanner(target_fragment_size=0)
        with self.assertRaises(ValueError):
            ResumeBatchPlanner(shard_count=0)


class TestResumeSessionParity(unittest.TestCase):
    """Fragmented, interrupted, out-of-order booking must equal the whole-batch result."""

    def setUp(self) -> None:
        self.pipeline = PalmStearinPipeline(PipelineConfig(db_path=":memory:"))
        self.service = ResumeBatchService(self.pipeline, target_fragment_size=10)

    def tearDown(self) -> None:
        self.pipeline.close()

    def _whole_batch_commit(self, readings, lot_key, cutoff):
        return self.pipeline.commit_slurry_lot(
            readings, lot_key=lot_key, expected_revision=0, cutoff_ts=cutoff
        )

    def test_out_of_order_fragments_match_whole_batch_digests(self) -> None:
        readings = list(build_synthetic_slurry_lot("PAR", count=30, seed=501))
        cutoff = max(r.event_ts for r in readings) + 1

        # Whole-batch reference on an independent pipeline at genesis revision 0.
        ref_pipeline = PalmStearinPipeline(PipelineConfig(db_path=":memory:"))
        try:
            full = ref_pipeline.commit_slurry_lot(
                readings, lot_key="LOT-FULL", expected_revision=0, cutoff_ts=cutoff
            )
        finally:
            ref_pipeline.close()

        planner = self.service.planner
        ordered = sorted(readings, key=lambda r: r.canonical_key())
        grouped = planner.group_by_fragment(ordered, planner.decide_fragment_count(len(ordered)))
        self.service.open_session(
            "LOT-FRAG", cutoff_ts=cutoff, expected_item_count=len(ordered), expected_revision=0
        )
        # Submit fragments in reverse (out-of-order) sequence.
        for f_idx in reversed(range(len(grouped))):
            self.service.stage_fragment("LOT-FRAG", f_idx, grouped[f_idx], expected_revision=0)
        finalized = self.service.finalize("LOT-FRAG", expected_revision=0)

        self.assertEqual(
            finalized.basis.summary_digest, full["summary"]["summary_digest"]
        )
        self.assertEqual(
            finalized.basis.weights_digest, full["weights"]["state_digest"]
        )
        self.assertEqual(
            finalized.basis.gate_digest, full["gate"]["decision_digest"]
        )
        self.assertTrue(finalized.basis.frame_digest_matches_full_batch)
        self.assertEqual(finalized.accepted_count, full["accepted_count"])

    def test_padding_non_finite_and_future_samples_never_change_booking(self) -> None:
        clean = [_reading(f"R{i:03d}", event_ts=1000 + i) for i in range(12)]
        cutoff = 2000
        ref_pipeline = PalmStearinPipeline(PipelineConfig(db_path=":memory:"))
        try:
            full = ref_pipeline.commit_slurry_lot(
                clean, lot_key="LOT-CLEAN", expected_revision=0, cutoff_ts=cutoff
            )
        finally:
            ref_pipeline.close()

        contaminated: list[SlurryReading] = []
        for idx, row in enumerate(clean):
            contaminated.append(row)
            contaminated.append(
                _reading(f"PAD{idx}", event_ts=1000 + idx, is_padding=True, lot="LOT-DIRTY")
            )
            contaminated.append(
                SlurryReading(
                    reading_id=f"NAN{idx}", tower_code="TWR-A", batch_slot="SLOT-01",
                    event_ts=1000 + idx, iodine_value=float("nan"), jacket_delta_c=9.0,
                    agitation_rpm=28.0, slurry_viscosity_cp=140.0, stearin_yield_pct=33.0,
                    crystal_size_um=90.0, is_padding=False, lot_key="LOT-DIRTY",
                )
            )
            contaminated.append(
                _reading(f"FUT{idx}", event_ts=cutoff + 100, lot="LOT-DIRTY")
            )
        # Split contaminated stream across three fragments arbitrarily.
        chunks = [contaminated[i::3] for i in range(3)]
        self.service.open_session(
            "LOT-DIRTY", cutoff_ts=cutoff, expected_item_count=len(clean), expected_revision=0
        )
        for f_idx, chunk in enumerate(chunks):
            staged = self.service.stage_fragment("LOT-DIRTY", f_idx, chunk, expected_revision=0)
            self.assertGreaterEqual(staged.padded_count + staged.non_finite_count, 0)
        finalized = self.service.finalize("LOT-DIRTY", expected_revision=0)

        self.assertEqual(
            finalized.basis.summary_digest, full["summary"]["summary_digest"]
        )
        self.assertEqual(finalized.accepted_count, len(clean))
        totals = finalized.basis.rejection_totals
        self.assertIn("drain_flush_padding", totals)
        self.assertIn("non_finite_sentinel", totals)
        self.assertIn("causal_window_violation", totals)

    def test_interrupted_resume_is_idempotent_per_fragment(self) -> None:
        readings = [_reading(f"R{i:03d}", event_ts=1000 + i) for i in range(15)]
        self.service.open_session("LOT-IDEM", expected_revision=0)
        first = self.service.stage_fragment("LOT-IDEM", 0, readings[:8], expected_revision=0)
        replay = self.service.stage_fragment("LOT-IDEM", 0, readings[:8], expected_revision=0)
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(replay.idempotent_replay)
        self.service.stage_fragment("LOT-IDEM", 1, readings[8:], expected_revision=0)
        status = self.service.get_session_status("LOT-IDEM")
        self.assertEqual(status.staged_fragment_count, 2)
        self.assertEqual(status.staged_accepted_items, 15)
        finalized = self.service.finalize("LOT-IDEM", expected_revision=0)
        # Finalizing an already finalized lot returns an idempotent replay without error.
        again = self.service.finalize("LOT-IDEM", expected_revision=finalized.rule_revision)
        self.assertTrue(again.idempotent_replay)
        self.assertEqual(again.rule_revision, finalized.rule_revision)

    def test_conflicting_fragment_digest_raises_idempotency_mismatch(self) -> None:
        from palm_stearin_batch.palm_version_store import IdempotencyMismatchError

        readings = [_reading(f"R{i:03d}") for i in range(6)]
        self.service.open_session("LOT-CONF", expected_revision=0)
        self.service.stage_fragment("LOT-CONF", 0, readings[:3], expected_revision=0)
        tampered = [
            SlurryReading(**{**r.to_dict(), "stearin_yield_pct": r.stearin_yield_pct + 1.0})
            for r in readings[:3]
        ]
        with self.assertRaises(IdempotencyMismatchError):
            self.service.stage_fragment("LOT-CONF", 0, tampered, expected_revision=0)

    def test_stale_revision_blocks_staging_and_finalize(self) -> None:
        readings = [_reading(f"R{i:03d}") for i in range(6)]
        self.service.open_session("LOT-REV", expected_revision=0)
        # Advance the active revision via an unrelated whole-batch commit.
        self.pipeline.commit_slurry_lot(
            [_reading("OTHER", tower="TWR-C")], lot_key="LOT-OTHER", expected_revision=0
        )
        with self.assertRaises(ResumeSessionConflictError):
            self.service.stage_fragment("LOT-REV", 0, readings, expected_revision=1)
        with self.assertRaises(ResumeSessionConflictError):
            self.service.finalize("LOT-REV", expected_revision=1)

    def test_aborted_session_cannot_finalize_but_can_be_discarded(self) -> None:
        readings = [_reading(f"R{i:03d}") for i in range(6)]
        self.service.open_session("LOT-ABORT", expected_revision=0)
        self.service.stage_fragment("LOT-ABORT", 0, readings, expected_revision=0)
        view = self.service.abort_session("LOT-ABORT")
        self.assertEqual(view.status, "aborted")
        with self.assertRaises(ResumeSessionStateError):
            self.service.finalize("LOT-ABORT", expected_revision=0)
        self.service.discard_session("LOT-ABORT")
        with self.assertRaises(KeyError):
            self.service.get_session_status("LOT-ABORT")

    def test_finalize_without_fragments_is_rejected(self) -> None:
        self.service.open_session("LOT-EMPTY", expected_revision=0)
        with self.assertRaises(ResumeSessionStateError):
            self.service.finalize("LOT-EMPTY", expected_revision=0)

    def test_booking_basis_records_per_tower_counts_and_rationale(self) -> None:
        readings = [
            _reading(f"R{i:03d}", tower=("TWR-A", "TWR-B", "TWR-C")[i % 3])
            for i in range(12)
        ]
        self.service.open_session("LOT-BASIS", expected_revision=0)
        self.service.stage_fragment("LOT-BASIS", 0, readings, expected_revision=0)
        finalized = self.service.finalize("LOT-BASIS", expected_revision=0)
        basis = finalized.basis
        self.assertEqual(sum(basis.tower_accepted_counts.values()), 12)
        self.assertEqual(set(basis.tower_accepted_counts), {"TWR-A", "TWR-B", "TWR-C"})
        self.assertTrue(basis.planner_rationale)
        self.assertEqual(basis.partition_basis, "canonical_key_blake2b")
        self.assertEqual(basis.staged_fragment_indices, (0,))


class TestResumeSessionPersistence(unittest.TestCase):
    """WAL-backed sessions survive service interruption across connections."""

    def test_session_and_fragments_persist_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "resume.sqlite3")
            readings = list(build_synthetic_slurry_lot("PERSIST", count=18, seed=707))
            cutoff = max(r.event_ts for r in readings) + 1

            pipe_a = PalmStearinPipeline(PipelineConfig(db_path=db_file))
            svc_a = ResumeBatchService(pipe_a, target_fragment_size=8)
            try:
                planner = svc_a.planner
                ordered = sorted(readings, key=lambda r: r.canonical_key())
                grouped = planner.group_by_fragment(
                    ordered, planner.decide_fragment_count(len(ordered))
                )
                svc_a.open_session(
                    "PERSIST", cutoff_ts=cutoff, expected_item_count=len(ordered),
                    expected_revision=0, reference_readings=ordered,
                )
                partial = sorted(grouped.keys())[:-1]
                for f_idx in partial:
                    svc_a.stage_fragment("PERSIST", f_idx, grouped[f_idx], expected_revision=0)
            finally:
                pipe_a.close()

            # Reopen after the interruption and finish the remaining fragment.
            pipe_b = PalmStearinPipeline(PipelineConfig(db_path=db_file))
            svc_b = ResumeBatchService(pipe_b, target_fragment_size=8)
            try:
                status = svc_b.get_session_status("PERSIST")
                self.assertEqual(status.status, "open")
                self.assertEqual(status.cutoff_ts, cutoff)
                all_indices = sorted(grouped.keys())
                for f_idx in all_indices:
                    if f_idx not in partial:
                        svc_b.stage_fragment("PERSIST", f_idx, grouped[f_idx], expected_revision=0)
                finalized = svc_b.finalize("PERSIST", expected_revision=0)
                self.assertEqual(finalized.accepted_count, len(ordered))
                self.assertTrue(finalized.basis.frame_digest_matches_full_batch)
            finally:
                pipe_b.close()

    def test_rollback_fences_open_sessions_newer_than_target(self) -> None:
        pipe = PalmStearinPipeline(PipelineConfig(db_path=":memory:"))
        svc = ResumeBatchService(pipe)
        try:
            readings = [_reading(f"R{i:03d}") for i in range(6)]
            svc.open_session("LOT-FENCE", expected_revision=0)
            svc.stage_fragment("LOT-FENCE", 0, readings, expected_revision=0)
            commit = pipe.commit_slurry_lot(
                [_reading("BASE", tower="TWR-B")], lot_key="LOT-BASE", expected_revision=0
            )
            # Open a second session bound to the newer revision, then roll back.
            svc.open_session("LOT-NEW", expected_revision=commit["rule_revision"])
            pipe.rollback_rule_revision(0)
            self.assertEqual(svc.get_session_status("LOT-NEW").status, "aborted")
        finally:
            pipe.close()


class TestResumeAuditAndBenchmark(unittest.TestCase):
    """Auditor-level parity proof and bounded-resource benchmark."""

    def test_resume_parity_report_passes_with_contamination(self) -> None:
        auditor = StearinParityAuditor()
        readings = build_synthetic_slurry_lot("AUD", count=40, seed=808)
        report = auditor.run_resume_parity(
            readings, lot_key="AUD", target_fragment_size=12
        )
        self.assertTrue(report.all_passed)
        self.assertTrue(report.frame_digest_matches_full_batch)
        self.assertEqual(
            report.resume_summary_digest, report.full_batch_summary_digest
        )

    def test_benchmark_for_thousand_items_stays_within_envelope(self) -> None:
        auditor = StearinParityAuditor()
        report = auditor.run_resume_benchmark(
            total_items=1000, target_fragment_size=DEFAULT_TARGET_FRAGMENT_SIZE
        )
        self.assertEqual(report.total_items, 1000)
        self.assertTrue(report.summary_digest_match)
        self.assertTrue(report.weights_digest_match)
        self.assertTrue(report.gate_digest_match)
        self.assertTrue(report.within_existing_time_budget)
        self.assertTrue(report.within_existing_memory_budget)
        self.assertGreater(report.full_batch_peak_kib, 0.0)
        self.assertTrue(math.isfinite(report.resume_to_full_peak_ratio))


if __name__ == "__main__":
    unittest.main()
