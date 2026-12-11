"""Unit tests for fraction_grad_sched micro-batch gradient scheduler."""

from __future__ import annotations

from decimal import Decimal
import random
import unittest

from palm_stearin_batch.fraction_grad_sched import (
    FractionGradScheduler,
    ScheduleConfig,
    WeightSnapshot,
)
from palm_stearin_batch.stearin_moment_norm import NormalizedReading


def _mk_norm(idx: int, yield_pct: float = 34.0, rev: int = 0) -> NormalizedReading:
    z0 = (idx - 3) * 0.45
    z1 = (idx % 3 - 1) * 0.65
    z2 = (idx - 2) * -0.25
    z3 = (idx % 4 - 1.5) * 0.50
    return NormalizedReading(
        reading_id=f"G-{idx:02d}",
        tower_code="TWR-A",
        batch_slot="SLOT-01",
        lot_key="LOT-G",
        rule_revision=rev,
        event_ts=1710000000 + idx,
        z_features=(f"{z0:.12f}", f"{z1:.12f}", f"{z2:.12f}", f"{z3:.12f}"),
        stearin_yield_pct=f"{yield_pct:.12f}",
        crystal_size_um="90.000000000000",
    )


class TestFractionGradSched(unittest.TestCase):
    """Verify micro-batch invariance, clipping, decay, revision fence, and rollback flush."""

    def test_single_micro_full_and_shuffled_staging_produce_identical_weights(self) -> None:
        rows = [_mk_norm(i, yield_pct=31.0 + i * 0.7) for i in range(9)]
        shuffled = list(rows)
        random.Random(42).shuffle(shuffled)

        s_full = FractionGradScheduler(initial_revision=0)
        s_full.stage_micro_batch(rows, lot_key="LOT-G", rule_revision=0)
        w_full = s_full.apply_staged_step(rule_revision=0)

        s_single = FractionGradScheduler(initial_revision=0)
        for row in rows:
            s_single.stage_micro_batch([row], lot_key="LOT-G", rule_revision=0)
        w_single = s_single.apply_staged_step(rule_revision=0)

        s_micro = FractionGradScheduler(initial_revision=0)
        for offset in range(0, len(shuffled), 3):
            s_micro.stage_micro_batch(shuffled[offset : offset + 3], lot_key="LOT-G", rule_revision=0)
        w_micro = s_micro.apply_staged_step(rule_revision=0)

        self.assertEqual(w_full.state_digest, w_single.state_digest)
        self.assertEqual(w_full.state_digest, w_micro.state_digest)
        self.assertEqual(w_full.weights, w_micro.weights)
        self.assertEqual(w_full.bias, w_single.bias)

    def test_coordinate_and_norm_clipping_bound_extreme_gradients(self) -> None:
        cfg = ScheduleConfig(coord_clip="1.0", norm_clip="1.5", base_lr="0.1")
        sched = FractionGradScheduler(config=cfg, initial_revision=0)
        extreme = [_mk_norm(5, yield_pct=99.0)]
        sched.stage_micro_batch(extreme, lot_key="LOT-EXT", rule_revision=0)
        snap = sched.apply_staged_step(rule_revision=0)
        self.assertLessEqual(Decimal(snap.last_grad_norm), Decimal("1.500000000000"))

    def test_step_decay_schedule_reduces_learning_rate(self) -> None:
        cfg = ScheduleConfig(base_lr="0.10", decay_factor="0.50", decay_every_steps=2)
        sched = FractionGradScheduler(config=cfg, initial_revision=0)
        rows = [_mk_norm(i, yield_pct=35.0) for i in range(4)]
        lr0 = Decimal(sched.snapshot().effective_lr)
        for _ in range(2):
            sched.stage_micro_batch(rows, lot_key="LOT-DECAY", rule_revision=0)
            sched.apply_staged_step(rule_revision=0)
        lr2 = Decimal(sched.snapshot().effective_lr)
        self.assertEqual(lr0, Decimal("0.100000000000"))
        self.assertEqual(lr2, Decimal("0.050000000000"))

    def test_revision_fence_rejects_stale_staging_and_apply(self) -> None:
        sched = FractionGradScheduler(initial_revision=3)
        with self.assertRaises(ValueError):
            sched.stage_micro_batch([_mk_norm(0, rev=2)], lot_key="LOT-S", rule_revision=2)
        with self.assertRaises(ValueError):
            sched.stage_micro_batch([_mk_norm(0, rev=2)], lot_key="LOT-S", rule_revision=3)
        with self.assertRaises(ValueError):
            sched.apply_staged_step(rule_revision=2)

    def test_rollback_flushes_staged_buffers_and_restores_checkpoint(self) -> None:
        sched = FractionGradScheduler(initial_revision=0)
        rows = [_mk_norm(i, yield_pct=33.0) for i in range(4)]
        sched.stage_micro_batch(rows, lot_key="LOT-1", rule_revision=0)
        ckpt = sched.apply_staged_step(rule_revision=0)
        sched.sync_revision(1)
        # Stage uncommitted micro-batch on revision 1, then roll back to revision 0.
        sched.stage_micro_batch([_mk_norm(0, rev=1), _mk_norm(1, rev=1)], lot_key="LOT-2", rule_revision=1)
        self.assertEqual(sched.staged_count, 2)

        restored = sched.rollback_to_revision(0, restored_snapshot=WeightSnapshot.from_dict(ckpt.to_dict()))
        self.assertEqual(sched.staged_count, 0)
        self.assertEqual(restored.state_digest, ckpt.state_digest)
        self.assertEqual(restored.rule_revision, 0)

    def test_predict_yield_updates_after_gradient_step(self) -> None:
        sched = FractionGradScheduler(initial_revision=0)
        sample = _mk_norm(2, yield_pct=40.0)
        before = Decimal(sched.predict_yield(sample))
        sched.stage_micro_batch([sample], lot_key="LOT-P", rule_revision=0)
        sched.apply_staged_step(rule_revision=0)
        after = Decimal(sched.predict_yield(sample))
        self.assertEqual(before, Decimal("0.000000000000"))
        self.assertGreater(after, before)


if __name__ == "__main__":
    unittest.main()
