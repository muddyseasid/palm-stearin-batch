"""Unit tests for stearin_parity_audit six-mode parity, fault replay, and benchmarks."""

from __future__ import annotations

import unittest

from palm_stearin_batch.pipeline import PalmStearinPipeline, PipelineConfig
from palm_stearin_batch.stearin_parity_audit import (
    StearinParityAuditor,
    build_synthetic_slurry_lot,
)


class TestStearinParityAudit(unittest.TestCase):
    """Verify six-mode batch invariance, fault-replay fencing, and O(N) memory benchmark."""

    def setUp(self) -> None:
        self.auditor = StearinParityAuditor()

    def test_six_mode_parity_identical_across_all_execution_modes(self) -> None:
        readings = build_synthetic_slurry_lot("PARITY-01", count=18, seed=1502)
        report = self.auditor.run_six_mode_parity(readings, lot_key="PARITY-01")
        self.assertTrue(report.all_modes_identical)
        self.assertEqual(report.mismatched_modes, ())
        self.assertEqual(
            [e.mode_name for e in report.entries],
            ["single", "micro", "full", "shuffled", "sharded", "padded"],
        )

    def test_large_offset_six_mode_parity_matches_unshifted_baseline(self) -> None:
        base = build_synthetic_slurry_lot("SHIFT-LOT", count=15, seed=77, offset_shift=0.0)
        shifted = build_synthetic_slurry_lot("SHIFT-LOT", count=15, seed=77, offset_shift=1e8)
        rep_base = self.auditor.run_six_mode_parity(base, lot_key="SHIFT-LOT")
        rep_shift = self.auditor.run_six_mode_parity(shifted, lot_key="SHIFT-LOT")
        self.assertTrue(rep_base.all_modes_identical)
        self.assertTrue(rep_shift.all_modes_identical)
        self.assertEqual(rep_base.entries[0].summary_digest, rep_shift.entries[0].summary_digest)
        self.assertEqual(rep_base.entries[0].weights_digest, rep_shift.entries[0].weights_digest)

    def test_causal_cutoff_enforced_identically_across_six_modes(self) -> None:
        readings = build_synthetic_slurry_lot("CUT-LOT", count=16, seed=88, base_ts=1710000000)
        cutoff = 1710000000 + 9 * 15
        report = self.auditor.run_six_mode_parity(readings, lot_key="CUT-LOT", cutoff_ts=cutoff)
        self.assertTrue(report.all_modes_identical)
        for entry in report.entries:
            self.assertEqual(entry.item_count, 10)

    def test_fault_replay_verifies_retraction_idempotency_and_rollback_fencing(self) -> None:
        report = self.auditor.run_fault_replay(db_path=":memory:")
        self.assertTrue(report.all_passed)
        self.assertTrue(report.parity_passed)
        self.assertTrue(report.retraction_exact)
        self.assertTrue(report.idempotency_verified)
        self.assertTrue(report.rollback_fenced)
        self.assertTrue(report.stale_revision_rejected)

    def test_pipeline_end_to_end_retraction_and_rollback_syncs_all_modules(self) -> None:
        pipe = PalmStearinPipeline(PipelineConfig(db_path=":memory:"))
        try:
            lot1 = build_synthetic_slurry_lot("P-LOT-1", count=12, seed=11)
            lot2 = build_synthetic_slurry_lot("P-LOT-2", count=12, seed=22, base_ts=1710001000)
            c1 = pipe.commit_slurry_lot(lot1, lot_key="P-LOT-1", expected_revision=0)
            c2 = pipe.commit_slurry_lot(lot2, lot_key="P-LOT-2", expected_revision=c1["rule_revision"])
            self.assertEqual(c2["rule_revision"], 2)
            retracted = pipe.retract_slurry_lot("P-LOT-2", reason="late_lab_check")
            self.assertEqual(retracted["remaining_count"], 12)
            rb = pipe.rollback_rule_revision(c1["rule_revision"])
            self.assertTrue(rb["staged_buffer_flushed"])
            self.assertEqual(pipe.active_revision, c1["rule_revision"])
        finally:
            pipe.close()

    def test_benchmark_reports_bounded_memory_and_positive_throughput(self) -> None:
        report = self.auditor.run_benchmark(total_items=120, batch_count=6)
        self.assertEqual(report.total_items, 120)
        self.assertEqual(report.batch_count, 6)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)
        self.assertTrue(report.bounded_memory_ok)


if __name__ == "__main__":
    unittest.main()
