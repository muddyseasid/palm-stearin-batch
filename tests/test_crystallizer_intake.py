"""Unit tests for crystallizer_intake module."""

from __future__ import annotations

import unittest

from palm_stearin_batch.crystallizer_intake import (
    CrystallizerIntakeService,
    IntakePolicy,
    SlurryReading,
)


def _sample_reading(
    reading_id: str,
    tower_code: str = "TWR-A",
    batch_slot: str = "SLOT-01",
    event_ts: int = 1000,
    iv: float = 16.0,
    visc: float = 140.0,
    yield_pct: float = 33.5,
    is_padding: bool = False,
) -> SlurryReading:
    return SlurryReading(
        reading_id=reading_id,
        tower_code=tower_code,
        batch_slot=batch_slot,
        event_ts=event_ts,
        iodine_value=iv,
        jacket_delta_c=9.2,
        agitation_rpm=28.0,
        slurry_viscosity_cp=visc,
        stearin_yield_pct=yield_pct,
        crystal_size_um=90.0,
        is_padding=is_padding,
        lot_key="LOT-1",
    )


class TestCrystallizerIntake(unittest.TestCase):
    """Verify intake masking, causal window cutoff, sorting, and sharding."""

    def setUp(self) -> None:
        self.svc = CrystallizerIntakeService()

    def test_padding_mask_rows_are_isolated_from_digest_and_counts(self) -> None:
        clean = [_sample_reading("R1"), _sample_reading("R2", tower_code="TWR-B")]
        with_pad = clean + [
            _sample_reading("PAD-1", iv=9999.0, is_padding=True),
            _sample_reading("PAD-2", iv=-9999.0, is_padding=True),
        ]
        f_clean = self.svc.ingest(clean, lot_key="LOT-PAD")
        f_pad = self.svc.ingest(with_pad, lot_key="LOT-PAD")
        self.assertEqual(f_clean.frame_digest, f_pad.frame_digest)
        self.assertEqual(f_pad.padded_count, 2)
        self.assertEqual(len(f_pad.accepted), 2)

    def test_non_finite_sentinels_rejected(self) -> None:
        rows = [
            _sample_reading("R1"),
            _sample_reading("R-NAN", iv=float("nan")),
            _sample_reading("R-INF", visc=float("inf")),
            _sample_reading("R-NINF", yield_pct=float("-inf")),
        ]
        frame = self.svc.ingest(rows, lot_key="LOT-FIN")
        self.assertEqual(frame.non_finite_count, 3)
        self.assertEqual(len(frame.accepted), 1)
        self.assertEqual(frame.accepted[0].reading_id, "R1")

    def test_causal_cutoff_blocks_future_window_leakage(self) -> None:
        rows = [
            _sample_reading("R-PAST", event_ts=1000),
            _sample_reading("R-EDGE", event_ts=1200),
            _sample_reading("R-FUTURE", event_ts=1201),
        ]
        policy = IntakePolicy(causal_cutoff_ts=1200)
        frame = self.svc.ingest(rows, lot_key="LOT-CAUSAL", policy=policy)
        self.assertEqual(frame.future_leak_count, 1)
        self.assertEqual([r.reading_id for r in frame.accepted], ["R-EDGE", "R-PAST"])

    def test_canonical_ordering_is_permutation_invariant(self) -> None:
        rows = [
            _sample_reading("R3", tower_code="TWR-C", batch_slot="SLOT-02"),
            _sample_reading("R1", tower_code="TWR-A", batch_slot="SLOT-01"),
            _sample_reading("R2", tower_code="TWR-B", batch_slot="SLOT-01"),
        ]
        f1 = self.svc.ingest(rows, lot_key="LOT-ORD")
        f2 = self.svc.ingest(list(reversed(rows)), lot_key="LOT-ORD")
        self.assertEqual(f1.frame_digest, f2.frame_digest)
        self.assertEqual(
            [r.canonical_key() for r in f1.accepted],
            [("TWR-A", "SLOT-01", "R1"), ("TWR-B", "SLOT-01", "R2"), ("TWR-C", "SLOT-02", "R3")],
        )

    def test_deterministic_shard_partitioning_independent_of_arrival_order(self) -> None:
        rows = [_sample_reading(f"R{i}", tower_code=f"TWR-{i % 3}") for i in range(12)]
        f_fwd = self.svc.ingest(rows, lot_key="LOT-SHARD")
        f_rev = self.svc.ingest(list(reversed(rows)), lot_key="LOT-SHARD")
        s_fwd = self.svc.partition_shards(f_fwd, shard_count=4)
        s_rev = self.svc.partition_shards(f_rev, shard_count=4)
        self.assertEqual(s_fwd, s_rev)
        self.assertEqual(sum(len(v) for v in s_fwd.values()), 12)

    def test_duplicate_canonical_key_and_physical_bounds_filtered(self) -> None:
        rows = [
            _sample_reading("R1", iv=16.0),
            _sample_reading("R1", iv=16.5),
            _sample_reading("R-NEG", visc=-5.0),
            _sample_reading("R-YIELD", yield_pct=120.0),
        ]
        frame = self.svc.ingest(rows, lot_key="LOT-BOUNDS")
        self.assertEqual(len(frame.accepted), 1)
        reasons = {rej.reason for rej in frame.rejected}
        self.assertIn("duplicate_canonical_key", reasons)
        self.assertIn("negative_viscosity", reasons)
        self.assertIn("yield_out_of_bounds", reasons)


if __name__ == "__main__":
    unittest.main()
