"""Unit tests for tower_shard_merge exact rational accumulator."""

from __future__ import annotations

import random
import unittest

from palm_stearin_batch.stearin_moment_norm import NormalizedReading
from palm_stearin_batch.tower_shard_merge import TowerShardMerger


def _norm_row(idx: int, lot_key: str = "LOT-M", rev: int = 0) -> NormalizedReading:
    base = (idx - 4) * 0.371234567891
    return NormalizedReading(
        reading_id=f"{lot_key}-R{idx:02d}",
        tower_code=f"TWR-{idx % 3}",
        batch_slot="SLOT-01",
        lot_key=lot_key,
        rule_revision=rev,
        event_ts=1710000000 + idx,
        z_features=(
            f"{base:.12f}",
            f"{(base * -0.5 + 0.123456789012):.12f}",
            f"{(idx * 0.111111111111):.12f}",
            f"{((idx % 4) * 0.25):.12f}",
        ),
        stearin_yield_pct=f"{(30.0 + idx * 0.432109876543):.12f}",
        crystal_size_um=f"{(85.0 + idx * 1.25):.12f}",
    )


class TestTowerShardMerge(unittest.TestCase):
    """Verify exact rational shard reduction, permutation invariance, and late retraction."""

    def test_exact_invariance_across_single_micro_full_and_sharded_reductions(self) -> None:
        rows = [_norm_row(i) for i in range(12)]
        m_full = TowerShardMerger(0)
        s_full = m_full.accumulate_lot(
            "LOT-M",
            [m_full.build_shard_contribution("all", "LOT-M", rows, 0)],
            0,
        )

        m_single = TowerShardMerger(0)
        single_contribs = [
            m_single.build_shard_contribution(f"s{i}", "LOT-M", [row], 0)
            for i, row in enumerate(rows)
        ]
        s_single = m_single.accumulate_lot("LOT-M", single_contribs, 0)

        m_sharded = TowerShardMerger(0)
        shard_contribs = [
            m_sharded.build_shard_contribution(f"p{p}", "LOT-M", rows[p::4], 0)
            for p in range(4)
        ]
        s_sharded = m_sharded.accumulate_lot("LOT-M", shard_contribs, 0)

        self.assertEqual(s_full.summary_digest, s_single.summary_digest)
        self.assertEqual(s_full.summary_digest, s_sharded.summary_digest)
        self.assertEqual(s_full.feature_means, s_single.feature_means)
        self.assertEqual(s_full.covariance_vector, s_sharded.covariance_vector)

    def test_shuffled_shard_order_produces_identical_summary(self) -> None:
        rows = [_norm_row(i) for i in range(15)]
        shuffled = list(rows)
        random.Random(99).shuffle(shuffled)

        m1 = TowerShardMerger(0)
        s1 = m1.accumulate_lot("LOT-M", [m1.build_shard_contribution("s0", "LOT-M", rows, 0)], 0)
        m2 = TowerShardMerger(0)
        s2 = m2.accumulate_lot("LOT-M", [m2.build_shard_contribution("s0", "LOT-M", shuffled, 0)], 0)
        self.assertEqual(s1.summary_digest, s2.summary_digest)
        self.assertEqual(s1.crystal_std, s2.crystal_std)

    def test_late_lot_retraction_leaves_zero_numerical_residual(self) -> None:
        lot_a = [_norm_row(i, lot_key="LOT-A") for i in range(6)]
        lot_b = [_norm_row(i + 10, lot_key="LOT-B") for i in range(6)]

        merger = TowerShardMerger(0)
        s_only_a = merger.accumulate_lot("LOT-A", [merger.build_shard_contribution("a", "LOT-A", lot_a, 0)], 0)
        merger.accumulate_lot("LOT-B", [merger.build_shard_contribution("b", "LOT-B", lot_b, 0)], 0)
        receipt = merger.retract_lot("LOT-B")
        s_after_retract = merger.snapshot_summary()

        self.assertEqual(receipt.removed_count, 6)
        self.assertEqual(receipt.new_total_count, 6)
        self.assertEqual(s_after_retract.summary_digest, s_only_a.summary_digest)
        self.assertEqual(s_after_retract.feature_means, s_only_a.feature_means)
        self.assertEqual(s_after_retract.feature_variances, s_only_a.feature_variances)

    def test_retract_unknown_lot_raises_key_error(self) -> None:
        merger = TowerShardMerger(0)
        with self.assertRaises(KeyError):
            merger.retract_lot("NON-EXISTENT")

    def test_revision_fence_blocks_mismatched_contributions(self) -> None:
        merger = TowerShardMerger(initial_revision=2)
        stale_rows = [_norm_row(0, rev=1)]
        with self.assertRaises(ValueError):
            merger.build_shard_contribution("s0", "LOT-M", stale_rows, rule_revision=2)
        valid_rows = [_norm_row(0, rev=2)]
        contrib = merger.build_shard_contribution("s0", "LOT-M", valid_rows, rule_revision=2)
        with self.assertRaises(ValueError):
            merger.accumulate_lot("LOT-M", [contrib], rule_revision=1)

    def test_reset_revision_clears_registers_cleanly(self) -> None:
        merger = TowerShardMerger(initial_revision=1)
        rows = [_norm_row(i, rev=1) for i in range(4)]
        merger.accumulate_lot("LOT-1", [merger.build_shard_contribution("s", "LOT-1", rows, 1)], 1)
        merger.reset_revision(0)
        snap = merger.snapshot_summary()
        self.assertEqual(snap.rule_revision, 0)
        self.assertEqual(snap.total_count, 0)
        self.assertEqual(snap.active_lots, ())


if __name__ == "__main__":
    unittest.main()
