"""HTTP dispatcher tests for resumable sharded batch session endpoints."""

from __future__ import annotations

import json
import unittest

from palm_stearin_batch.http_api import StearinAPIDispatcher
from palm_stearin_batch.pipeline import PalmStearinPipeline, PipelineConfig
from palm_stearin_batch.stearin_parity_audit import build_synthetic_slurry_lot


class TestResumeSessionHttpApi(unittest.TestCase):
    """Exercise open/stage/finalize/status and resume-parity over the JSON dispatcher."""

    def setUp(self) -> None:
        self.pipeline = PalmStearinPipeline(PipelineConfig(db_path=":memory:"))
        self.dispatcher = StearinAPIDispatcher(self.pipeline)
        self.readings = [
            r.to_dict() for r in build_synthetic_slurry_lot("HTTP-RESUME", count=24, seed=424)
        ]

    def tearDown(self) -> None:
        self.pipeline.close()

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        return self.dispatcher.dispatch(
            "POST", path, json.dumps(payload).encode("utf-8")
        )

    def test_full_resume_session_lifecycle_over_http(self) -> None:
        lot = "HTTP-RESUME"
        code, opened = self._post(
            "/api/v1/slurry/session/open",
            {"lot_key": lot, "expected_revision": 0, "expected_item_count": len(self.readings)},
        )
        self.assertEqual(int(code), 200)
        self.assertEqual(opened["status"], "open")

        half = len(self.readings) // 2
        c1, s1 = self._post(
            "/api/v1/slurry/session/stage",
            {"lot_key": lot, "fragment_index": 1, "expected_revision": 0,
             "readings": self.readings[half:]},
        )
        self.assertEqual(int(c1), 200)
        # Out-of-order: fragment 1 arrives before fragment 0.
        c0, s0 = self._post(
            "/api/v1/slurry/session/stage",
            {"lot_key": lot, "fragment_index": 0, "expected_revision": 0,
             "readings": self.readings[:half]},
        )
        self.assertEqual(int(c0), 200)
        self.assertEqual(s0["session_status"], "open")

        code, status = self.dispatcher.dispatch(
            "GET", f"/api/v1/slurry/session/status?lot_key={lot}"
        )
        self.assertEqual(int(code), 200)
        self.assertEqual(status["staged_fragment_count"], 2)
        self.assertEqual(status["staged_accepted_items"], len(self.readings))

        code, finalized = self._post(
            "/api/v1/slurry/session/finalize",
            {"lot_key": lot, "expected_revision": 0},
        )
        self.assertEqual(int(code), 200)
        self.assertEqual(finalized["status"], "finalized")
        self.assertTrue(finalized["basis"]["frame_digest_matches_full_batch"])
        self.assertEqual(finalized["accepted_count"], len(self.readings))

    def test_padding_and_future_samples_rejected_at_staging(self) -> None:
        lot = "HTTP-DIRTY"
        max_ts = max(r["event_ts"] for r in self.readings)
        cutoff = max_ts
        self._post(
            "/api/v1/slurry/session/open", {"lot_key": lot, "cutoff_ts": cutoff}
        )
        dirty = list(self.readings)
        dirty.append(
            {
                "reading_id": "PAD-1", "tower_code": "TWR-A", "batch_slot": "SLOT-01",
                "event_ts": 1000, "iodine_value": 1.0, "jacket_delta_c": 1.0,
                "agitation_rpm": 1.0, "slurry_viscosity_cp": 1.0, "stearin_yield_pct": 1.0,
                "crystal_size_um": 1.0, "is_padding": True, "lot_key": lot,
            }
        )
        dirty.append(
            {
                "reading_id": "FUT-1", "tower_code": "TWR-A", "batch_slot": "SLOT-01",
                "event_ts": cutoff + 10_000, "iodine_value": 16.0, "jacket_delta_c": 9.0,
                "agitation_rpm": 28.0, "slurry_viscosity_cp": 140.0, "stearin_yield_pct": 33.0,
                "crystal_size_um": 90.0, "is_padding": False, "lot_key": lot,
            }
        )
        code, staged = self._post(
            "/api/v1/slurry/session/stage",
            {"lot_key": lot, "fragment_index": 0, "readings": dirty},
        )
        self.assertEqual(int(code), 200)
        self.assertEqual(staged["padded_count"], 1)
        self.assertEqual(staged["future_leak_count"], 1)
        self.assertEqual(staged["accepted_count"], len(self.readings))

    def test_resume_parity_endpoint_reports_equality(self) -> None:
        code, body = self._post(
            "/api/v1/audit/resume-parity",
            {"lot_key": "HTTP-AUDIT", "sample_count": 30, "target_fragment_size": 10},
        )
        self.assertEqual(int(code), 200)
        self.assertTrue(body["all_passed"])
        self.assertTrue(body["frame_digest_matches_full_batch"])

    def test_missing_lot_key_returns_bad_request(self) -> None:
        code, body = self._post("/api/v1/slurry/session/open", {"expected_item_count": 5})
        self.assertEqual(int(code), 400)
        self.assertEqual(body["error"], "missing_lot_key")

    def test_unknown_session_status_returns_not_found(self) -> None:
        code, body = self.dispatcher.dispatch(
            "GET", "/api/v1/slurry/session/status?lot_key=NOPE"
        )
        self.assertEqual(int(code), 404)
        self.assertEqual(body["error"], "session_not_found")

    def test_finalize_aborted_session_returns_conflict(self) -> None:
        lot = "HTTP-ABORT"
        self._post("/api/v1/slurry/session/open", {"lot_key": lot})
        self._post(
            "/api/v1/slurry/session/stage",
            {"lot_key": lot, "fragment_index": 0, "readings": self.readings[:4]},
        )
        self.pipeline.version_store.mark_resume_session(lot, "aborted")
        code, body = self._post(
            "/api/v1/slurry/session/finalize", {"lot_key": lot, "expected_revision": 0}
        )
        self.assertEqual(int(code), 409)
        self.assertEqual(body["error"], "ResumeSessionStateError")


if __name__ == "__main__":
    unittest.main()
