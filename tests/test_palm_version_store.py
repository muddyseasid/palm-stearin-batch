"""Unit tests for palm_version_store SQLite WAL persistence."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from palm_stearin_batch.palm_version_store import (
    IdempotencyMismatchError,
    PalmVersionStore,
    RevisionConflictError,
    UnknownRevisionError,
)


class TestPalmVersionStore(unittest.TestCase):
    """Verify SQLite WAL mode, optimistic locks, idempotency, retraction, and rollback."""

    def test_file_backed_store_enables_wal_and_persists_commits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "tower_ledger.sqlite3")
            store = PalmVersionStore(db_path=db_file)
            try:
                self.assertEqual(store.journal_mode, "wal")
                res = store.commit_lot(
                    lot_key="LOT-WAL-1",
                    payload_digest="dig-1",
                    item_count=10,
                    expected_revision=0,
                    summary_digest="sum-1",
                    weights_json='{"step_index": 1}',
                    gate_digest="gate-1",
                )
                self.assertEqual(res.rule_revision, 1)
                self.assertFalse(res.idempotent_replay)
            finally:
                store.close()

            reopened = PalmVersionStore(db_path=db_file)
            try:
                self.assertEqual(reopened.active_revision(), 1)
                rec = reopened.get_receipt("LOT-WAL-1")
                self.assertIsNotNone(rec)
                assert rec is not None
                self.assertEqual(rec.payload_digest, "dig-1")
            finally:
                reopened.close()

    def test_idempotent_replay_returns_existing_receipt_without_bumping_revision(self) -> None:
        store = PalmVersionStore(":memory:")
        try:
            first = store.commit_lot("LOT-IDEM", "same-digest", 8, 0, "s1", "{}", "g1")
            replay = store.commit_lot("LOT-IDEM", "same-digest", 8, 0, "s1", "{}", "g1")
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.rule_revision, first.rule_revision)
            self.assertEqual(store.active_revision(), 1)
        finally:
            store.close()

    def test_conflicting_payload_for_same_lot_key_raises_idempotency_mismatch(self) -> None:
        store = PalmVersionStore(":memory:")
        try:
            store.commit_lot("LOT-DUP", "digest-A", 8, 0, "s1", "{}", "g1")
            with self.assertRaises(IdempotencyMismatchError):
                store.commit_lot("LOT-DUP", "digest-B", 8, 1, "s2", "{}", "g2")
        finally:
            store.close()

    def test_optimistic_revision_lock_rejects_stale_writer(self) -> None:
        store = PalmVersionStore(":memory:")
        try:
            store.commit_lot("LOT-1", "d1", 5, 0, "s1", "{}", "g1")
            with self.assertRaises(RevisionConflictError):
                store.commit_lot("LOT-2", "d2", 5, 0, "s2", "{}", "g2")
        finally:
            store.close()

    def test_late_retraction_marks_receipt_retracted_and_advances_revision(self) -> None:
        store = PalmVersionStore(":memory:")
        try:
            c1 = store.commit_lot("LOT-R", "d1", 6, 0, "s1", "{}", "g1")
            ep = store.retract_lot("LOT-R", c1.rule_revision, "lab_override", "s0", "{}", "g0")
            self.assertEqual(ep.rule_revision, 2)
            rec = store.get_receipt("LOT-R")
            assert rec is not None
            self.assertEqual(rec.status, "retracted")
            snap = store.snapshot()
            self.assertEqual(snap["retracted_count"], 1)
        finally:
            store.close()

    def test_rollback_fences_later_lots_and_rejects_unknown_revision(self) -> None:
        store = PalmVersionStore(":memory:")
        try:
            c1 = store.commit_lot("LOT-1", "d1", 6, 0, "s1", '{"w": 1}', "g1")
            store.commit_lot("LOT-2", "d2", 6, c1.rule_revision, "s2", '{"w": 2}', "g2")
            rb = store.rollback_to_revision(1)
            self.assertEqual(rb.target_revision, 1)
            self.assertEqual(rb.invalidated_lots, ("LOT-2",))
            self.assertEqual(rb.restored_weights_json, '{"w": 1}')
            rec2 = store.get_receipt("LOT-2")
            assert rec2 is not None
            self.assertEqual(rec2.status, "fenced")
            with self.assertRaises(UnknownRevisionError):
                store.rollback_to_revision(99)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
