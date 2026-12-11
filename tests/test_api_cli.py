"""Unit tests for HTTP API prefix dispatcher, live ephemeral server, and CLI subcommands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import urlopen

from palm_stearin_batch.cli import main as cli_main
from palm_stearin_batch.http_api import StearinAPIDispatcher, create_http_server
from palm_stearin_batch.pipeline import PalmStearinPipeline, PipelineConfig
from palm_stearin_batch.stearin_parity_audit import build_synthetic_slurry_lot


class TestApiAndCli(unittest.TestCase):
    """Verify socket-free HTTP dispatch, ephemeral server smoke test, and CLI modes."""

    def setUp(self) -> None:
        self.pipeline = PalmStearinPipeline(PipelineConfig(db_path=":memory:"))
        self.dispatcher = StearinAPIDispatcher(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        code_h, body_h = self.dispatcher.dispatch("GET", "/healthz")
        self.assertEqual(int(code_h), 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_revision"], 0)

        code_r, body_r = self.dispatcher.dispatch("GET", "/routes")
        self.assertEqual(int(code_r), 200)
        paths = {item["path"] for item in body_r["routes"]}
        self.assertIn("/api/v1/slurry/commit", paths)
        self.assertIn("/api/v1/store/rollback", paths)
        self.assertIn("/api/v1/audit/parity", paths)

    def test_commit_idempotent_replay_and_conflict_over_http_dispatch(self) -> None:
        readings = [r.to_dict() for r in build_synthetic_slurry_lot("HTTP-LOT-1", count=9, seed=31)]
        payload = json.dumps({"lot_key": "HTTP-LOT-1", "expected_revision": 0, "readings": readings}).encode("utf-8")

        c1, b1 = self.dispatcher.dispatch("POST", "/api/v1/slurry/commit", payload)
        self.assertEqual(int(c1), 200)
        self.assertEqual(b1["rule_revision"], 1)
        self.assertFalse(b1["idempotent_replay"])

        c2, b2 = self.dispatcher.dispatch("POST", "/api/v1/slurry/commit", payload)
        self.assertEqual(int(c2), 200)
        self.assertTrue(b2["idempotent_replay"])

        # Conflicting expected_revision for a new lot must return 409 Conflict.
        stale = json.dumps({"lot_key": "HTTP-LOT-2", "expected_revision": 0, "readings": readings}).encode("utf-8")
        c3, b3 = self.dispatcher.dispatch("POST", "/api/v1/slurry/commit", stale)
        self.assertEqual(int(c3), 409)
        self.assertEqual(b3["error"], "RevisionConflictError")

    def test_store_snapshot_and_rollback_dispatch(self) -> None:
        readings = [r.to_dict() for r in build_synthetic_slurry_lot("RB-LOT-1", count=9, seed=41)]
        commit_body = json.dumps({"lot_key": "RB-LOT-1", "readings": readings}).encode("utf-8")
        self.dispatcher.dispatch("POST", "/api/v1/slurry/commit", commit_body)

        c_snap, snap = self.dispatcher.dispatch("GET", "/api/v1/store/snapshot")
        self.assertEqual(int(c_snap), 200)
        self.assertEqual(snap["active_revision"], 1)

        c_rb, rb = self.dispatcher.dispatch(
            "POST",
            "/api/v1/store/rollback",
            json.dumps({"target_revision": 0}).encode("utf-8"),
        )
        self.assertEqual(int(c_rb), 200)
        self.assertEqual(rb["target_revision"], 0)
        self.assertEqual(rb["invalidated_lots"], ["RB-LOT-1"])

    def test_parity_audit_http_endpoint(self) -> None:
        code, body = self.dispatcher.dispatch(
            "POST",
            "/api/v1/audit/parity",
            json.dumps({"lot_key": "HTTP-PARITY", "sample_count": 12}).encode("utf-8"),
        )
        self.assertEqual(int(code), 200)
        self.assertTrue(body["all_modes_identical"])
        self.assertEqual(len(body["entries"]), 6)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "palm_stearin_batch")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_and_fault_replay_emit_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["six_mode_parity_ok"])
        self.assertTrue(demo_out["idempotent_replay_ok"])

        buf_rep = io.StringIO()
        with contextlib.redirect_stdout(buf_rep):
            rc_rep = cli_main(["fault-replay"])
        self.assertEqual(rc_rep, 0)
        rep_out = json.loads(buf_rep.getvalue())
        self.assertTrue(rep_out["all_passed"])

    def test_cli_bench_emits_bounded_memory_metrics(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "100", "--batches", "5"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["command"], "bench")
        self.assertTrue(out["bounded_memory_ok"])
        self.assertGreater(out["throughput_items_per_sec"], 0.0)


if __name__ == "__main__":
    unittest.main()
