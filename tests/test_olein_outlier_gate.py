"""Unit tests for olein_outlier_gate crystal drift detector and confidence weighting."""

from __future__ import annotations

from decimal import Decimal
import unittest

from palm_stearin_batch.olein_outlier_gate import GatePolicy, OleinOutlierGate
from palm_stearin_batch.stearin_moment_norm import NormalizedReading
from palm_stearin_batch.tower_shard_merge import MergedTowerSummary


def _mk_crystal_row(rid: str, crystal_um: float, rev: int = 0) -> NormalizedReading:
    return NormalizedReading(
        reading_id=rid,
        tower_code="TWR-A",
        batch_slot="SLOT-01",
        lot_key="LOT-GATE",
        rule_revision=rev,
        event_ts=1710000000,
        z_features=("0.000000000000", "0.000000000000", "0.000000000000", "0.000000000000"),
        stearin_yield_pct="33.000000000000",
        crystal_size_um=f"{crystal_um:.12f}",
    )


class TestOleinOutlierGate(unittest.TestCase):
    """Verify extreme-safe confidence weighting, outlier quarantine, and revision fencing."""

    def test_extreme_logits_do_not_overflow_or_underflow(self) -> None:
        high_weights = OleinOutlierGate.stabilized_confidence_weights([1500.0, 1499.0, 1498.0])
        low_weights = OleinOutlierGate.stabilized_confidence_weights([-1500.0, -1501.0, -1502.0])
        self.assertEqual(high_weights, low_weights)
        self.assertEqual(sum(Decimal(w) for w in high_weights), Decimal("1.000000000000"))

    def test_contaminated_outlier_shard_is_quarantined_with_zero_weight(self) -> None:
        gate = OleinOutlierGate(GatePolicy(rule_revision=0, drift_z_limit="3.0"))
        shards = {
            "shard-00": [_mk_crystal_row("R1", 89.0), _mk_crystal_row("R2", 91.0)],
            "shard-01": [_mk_crystal_row("R3", 90.0), _mk_crystal_row("R4", 92.0)],
            "shard-02": [_mk_crystal_row("R5", 91.0), _mk_crystal_row("R6", 88.0)],
            "shard-bad": [_mk_crystal_row("R7", 340.0), _mk_crystal_row("R8", 350.0)],
        }
        decision = gate.evaluate(shards, rule_revision=0)
        self.assertIn("shard-bad", decision.quarantined_shards)
        self.assertNotIn("shard-bad", decision.accepted_shards)
        self.assertEqual(decision.weight_sum, "1.000000000000")
        bad_score = next(s for s in decision.shard_scores if s.shard_id == "shard-bad")
        self.assertEqual(bad_score.confidence_weight, "0.000000000000")
        self.assertEqual(bad_score.reason, "crystal_drift_quarantine")

    def test_crystal_bounds_violation_quarantined_immediately(self) -> None:
        gate = OleinOutlierGate(GatePolicy(rule_revision=0, min_crystal_um="10.0", max_crystal_um="200.0"))
        shards = {
            "shard-ok": [_mk_crystal_row("R1", 90.0)],
            "shard-huge": [_mk_crystal_row("R2", 750.0)],
        }
        decision = gate.evaluate(shards, rule_revision=0)
        self.assertEqual(decision.accepted_shards, ("shard-ok",))
        self.assertEqual(decision.quarantined_shards, ("shard-huge",))

    def test_cross_batch_baseline_detects_subsequent_drift(self) -> None:
        gate = OleinOutlierGate(GatePolicy(rule_revision=0, drift_z_limit="2.5"))
        summary = MergedTowerSummary(
            rule_revision=0,
            active_lots=("LOT-0",),
            retracted_lots=(),
            total_count=10,
            feature_means=("0.0", "0.0", "0.0", "0.0"),
            feature_variances=("1.0", "1.0", "1.0", "1.0"),
            target_mean="33.0",
            covariance_vector=("0.0", "0.0", "0.0", "0.0"),
            crystal_mean="90.000000000000",
            crystal_std="2.000000000000",
            summary_digest="abc",
        )
        gate.update_baseline(summary, rule_revision=0)
        drifted = {"shard-00": [_mk_crystal_row("R1", 115.0)]}
        decision = gate.evaluate(drifted, rule_revision=0)
        self.assertEqual(decision.accepted_shards, ())
        self.assertEqual(decision.quarantined_shards, ("shard-00",))
        self.assertEqual(decision.weight_sum, "0.000000000000")

    def test_revision_fence_and_rollback_reset_clear_baseline(self) -> None:
        gate = OleinOutlierGate(GatePolicy(rule_revision=1))
        summary = MergedTowerSummary(
            rule_revision=1,
            active_lots=("LOT-1",),
            retracted_lots=(),
            total_count=5,
            feature_means=("0.0", "0.0", "0.0", "0.0"),
            feature_variances=("1.0", "1.0", "1.0", "1.0"),
            target_mean="33.0",
            covariance_vector=("0.0", "0.0", "0.0", "0.0"),
            crystal_mean="90.000000000000",
            crystal_std="2.000000000000",
            summary_digest="def",
        )
        gate.update_baseline(summary, rule_revision=1)
        self.assertTrue(gate.has_baseline)
        with self.assertRaises(ValueError):
            gate.evaluate({"s0": [_mk_crystal_row("R1", 90.0, rev=0)]}, rule_revision=0)

        gate.reset_for_revision(GatePolicy(rule_revision=0))
        self.assertFalse(gate.has_baseline)
        self.assertEqual(gate.rule_revision, 0)

    def test_empty_shard_is_marked_quarantined_safely(self) -> None:
        gate = OleinOutlierGate(GatePolicy(rule_revision=0))
        decision = gate.evaluate(
            {"shard-empty": [], "shard-ok": [_mk_crystal_row("R1", 90.0)]},
            rule_revision=0,
        )
        self.assertEqual(decision.accepted_shards, ("shard-ok",))
        self.assertEqual(decision.quarantined_shards, ("shard-empty",))


if __name__ == "__main__":
    unittest.main()
