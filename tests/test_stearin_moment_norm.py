"""Unit tests for stearin_moment_norm module."""

from __future__ import annotations

import unittest

from palm_stearin_batch.crystallizer_intake import SlurryReading
from palm_stearin_batch.stearin_moment_norm import StearinMomentNormalizer


def _mk_reading(
    rid: str,
    iv: float,
    jacket: float,
    rpm: float,
    visc: float,
    slot: str = "SLOT-01",
    offset: float = 0.0,
) -> SlurryReading:
    return SlurryReading(
        reading_id=rid,
        tower_code="TWR-A",
        batch_slot=slot,
        event_ts=1710000000,
        iodine_value=iv + offset,
        jacket_delta_c=jacket + offset,
        agitation_rpm=rpm + offset,
        slurry_viscosity_cp=visc + offset,
        stearin_yield_pct=34.0,
        crystal_size_um=88.0,
        lot_key="LOT-NORM",
    )


class TestStearinMomentNorm(unittest.TestCase):
    """Verify median-anchored shift invariance, zero-spread guards, and revision reset."""

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_rows = [
            _mk_reading("R1", 14.2, 8.5, 25.0, 120.0, offset=0.0),
            _mk_reading("R2", 15.8, 9.5, 28.0, 145.0, offset=0.0),
            _mk_reading("R3", 17.4, 10.5, 31.0, 170.0, offset=0.0),
            _mk_reading("R4", 16.0, 9.0, 29.5, 150.0, offset=0.0),
        ]
        shifted_rows = [
            _mk_reading("R1", 14.2, 8.5, 25.0, 120.0, offset=1e9),
            _mk_reading("R2", 15.8, 9.5, 28.0, 145.0, offset=1e9),
            _mk_reading("R3", 17.4, 10.5, 31.0, 170.0, offset=1e9),
            _mk_reading("R4", 16.0, 9.0, 29.5, 150.0, offset=1e9),
        ]
        n1 = StearinMomentNormalizer(initial_revision=0)
        n2 = StearinMomentNormalizer(initial_revision=0)
        res_base = n1.fit_and_transform(base_rows, rule_revision=0)
        res_shift = n2.fit_and_transform(shifted_rows, rule_revision=0)
        self.assertEqual(res_base.digest, res_shift.digest)
        self.assertEqual(
            [r.z_features for r in res_base.normalized],
            [r.z_features for r in res_shift.normalized],
        )

    def test_zero_spread_channel_returns_zero_without_nan(self) -> None:
        rows = [
            _mk_reading("R1", 16.0, 9.0, 28.0, 140.0),
            _mk_reading("R2", 16.0, 9.0, 28.0, 140.0),
            _mk_reading("R3", 16.0, 9.0, 28.0, 140.0),
        ]
        norm = StearinMomentNormalizer(initial_revision=0)
        res = norm.fit_and_transform(rows, rule_revision=0)
        stats = res.stats_by_stratum["global"]
        self.assertEqual(stats.zero_spread_flags, (True, True, True, True))
        for item in res.normalized:
            self.assertEqual(
                item.z_features,
                ("0.000000000000", "0.000000000000", "0.000000000000", "0.000000000000"),
            )

    def test_empty_stratum_safe_default(self) -> None:
        norm = StearinMomentNormalizer(initial_revision=0)
        res = norm.fit_and_transform((), rule_revision=0)
        self.assertEqual(res.normalized, ())
        stats = res.stats_by_stratum["global"]
        self.assertTrue(stats.is_empty)
        self.assertEqual(stats.count, 0)
        self.assertEqual(stats.scales[0], "1.000000000000")

    def test_order_invariance_across_shuffled_inputs(self) -> None:
        rows = [
            _mk_reading("R1", 14.0, 8.0, 24.0, 115.0),
            _mk_reading("R2", 16.5, 9.2, 27.5, 138.0),
            _mk_reading("R3", 19.0, 11.4, 33.0, 169.0),
        ]
        r_fwd = StearinMomentNormalizer(0).fit_and_transform(rows, rule_revision=0)
        r_rev = StearinMomentNormalizer(0).fit_and_transform(list(reversed(rows)), rule_revision=0)
        self.assertEqual(r_fwd.digest, r_rev.digest)

    def test_stratified_normalization_isolates_slots(self) -> None:
        rows = [
            _mk_reading("R1", 10.0, 8.0, 20.0, 100.0, slot="SLOT-A"),
            _mk_reading("R2", 14.0, 10.0, 30.0, 120.0, slot="SLOT-A"),
            _mk_reading("R3", 50.0, 15.0, 40.0, 200.0, slot="SLOT-B"),
            _mk_reading("R4", 54.0, 17.0, 50.0, 220.0, slot="SLOT-B"),
        ]
        res = StearinMomentNormalizer(0).fit_and_transform(rows, rule_revision=0, stratify_by_slot=True)
        self.assertIn("SLOT-A", res.stats_by_stratum)
        self.assertIn("SLOT-B", res.stats_by_stratum)
        self.assertEqual(res.normalized[0].z_features, res.normalized[2].z_features)

    def test_revision_reset_clears_cache_and_blocks_stale_revision(self) -> None:
        norm = StearinMomentNormalizer(initial_revision=1)
        row = _mk_reading("R1", 15.0, 9.0, 28.0, 130.0)
        res = norm.fit_and_transform([row], rule_revision=1)
        self.assertEqual(len(norm.cached_strata()), 1)
        norm.reset_for_revision(2)
        self.assertEqual(len(norm.cached_strata()), 0)
        with self.assertRaises(ValueError):
            norm.transform_reading(row, res.stats_by_stratum["global"])
        with self.assertRaises(ValueError):
            norm.fit_and_transform([row], rule_revision=1)


if __name__ == "__main__":
    unittest.main()
