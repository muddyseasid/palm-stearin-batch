"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from palm_stearin_batch.http_api import create_http_server
from palm_stearin_batch.pipeline import PalmStearinPipeline, PipelineConfig
from palm_stearin_batch.stearin_parity_audit import (
    StearinParityAuditor,
    build_synthetic_slurry_lot,
)


def _load_config(config_path: str | None, db_override: str | None = None) -> PipelineConfig:
    """Load default JSON configuration with optional SQLite database path override."""
    if config_path:
        base = PipelineConfig.from_json_file(config_path)
    else:
        candidate = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
        base = PipelineConfig.from_json_file(candidate) if candidate.exists() else PipelineConfig()
    if db_override is None:
        return base
    return PipelineConfig(
        db_path=db_override,
        shard_count=base.shard_count,
        micro_batch_size=base.micro_batch_size,
        drift_z_limit=base.drift_z_limit,
        temperature=base.temperature,
        base_lr=base.base_lr,
        momentum=base.momentum,
        decay_factor=base.decay_factor,
        decay_every_steps=base.decay_every_steps,
        coord_clip=base.coord_clip,
        norm_clip=base.norm_clip,
        l2_penalty=base.l2_penalty,
    )


def run_demo(config: PipelineConfig) -> dict[str, object]:
    """Execute a deterministic multi-tower commit, retraction, and rollback walkthrough."""
    pipeline = PalmStearinPipeline(config=config)
    try:
        lot_1 = build_synthetic_slurry_lot("PKO-LOT-01", count=15, seed=1502)
        lot_2 = build_synthetic_slurry_lot("PKO-LOT-02", count=12, seed=1503, base_ts=1710002000)
        commit_1 = pipeline.commit_slurry_lot(lot_1, lot_key="PKO-LOT-01", expected_revision=0)
        replay_1 = pipeline.commit_slurry_lot(lot_1, lot_key="PKO-LOT-01", expected_revision=0)
        commit_2 = pipeline.commit_slurry_lot(
            lot_2,
            lot_key="PKO-LOT-02",
            expected_revision=commit_1["rule_revision"],
        )
        retract_2 = pipeline.retract_slurry_lot("PKO-LOT-02", reason="post_press_reassay")
        rollback_0 = pipeline.rollback_rule_revision(commit_1["rule_revision"])
        auditor = StearinParityAuditor()
        parity = auditor.run_six_mode_parity(lot_1, lot_key="PKO-LOT-01")
        return {
            "command": "demo",
            "commit_1_revision": commit_1["rule_revision"],
            "idempotent_replay_ok": replay_1["idempotent_replay"],
            "commit_2_revision": commit_2["rule_revision"],
            "retracted_lot": retract_2["lot_key"],
            "retract_remaining_count": retract_2["remaining_count"],
            "rollback_target_revision": rollback_0["target_revision"],
            "six_mode_parity_ok": parity.all_modes_identical,
            "final_snapshot": pipeline.snapshot(),
        }
    finally:
        pipeline.close()


def run_bench(items: int, batches: int) -> dict[str, object]:
    """Run bounded-memory O(N) benchmark and return JSON-serializable report."""
    auditor = StearinParityAuditor()
    report = auditor.run_benchmark(total_items=items, batch_count=batches)
    return {
        "command": "bench",
        **report.to_dict(),
    }


def run_resume_demo(fragment_size: int, items: int) -> dict[str, object]:
    """Demonstrate interrupted, out-of-order fragment reporting with whole-batch parity."""
    auditor = StearinParityAuditor()
    readings = build_synthetic_slurry_lot("RESUME-DEMO", count=items, seed=2601)
    parity = auditor.run_resume_parity(
        readings,
        lot_key="RESUME-DEMO",
        target_fragment_size=fragment_size,
    )
    return {
        "command": "resume-demo",
        **parity.to_dict(),
    }


def run_resume_bench(items: int, fragment_size: int) -> dict[str, object]:
    """Benchmark resumable sharded booking against the whole-batch time/memory envelope."""
    auditor = StearinParityAuditor()
    report = auditor.run_resume_benchmark(
        total_items=items,
        target_fragment_size=fragment_size,
    )
    return {
        "command": "resume-bench",
        **report.to_dict(),
    }


def run_fault_replay(db_path: str) -> tuple[int, dict[str, object]]:
    """Run six-mode parity and rollback/retraction fault-replay verification."""
    auditor = StearinParityAuditor()
    report = auditor.run_fault_replay(db_path=db_path)
    exit_code = 0 if report.all_passed else 1
    return exit_code, {
        "command": "fault-replay",
        **report.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build top-level argparse CLI for palm_stearin_batch."""
    parser = argparse.ArgumentParser(
        prog="palm_stearin_batch",
        description="Palm kernel oil fractionation crystallizer batch-invariant stearin engine.",
    )
    parser.add_argument("--config", default=None, help="Optional JSON configuration path.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_cmd = subparsers.add_parser("demo", help="Run deterministic multi-tower pipeline demo.")
    demo_cmd.add_argument("--db", default=":memory:", help="SQLite WAL database path.")

    bench_cmd = subparsers.add_parser("bench", help="Run tracemalloc throughput and memory benchmark.")
    bench_cmd.add_argument("--items", type=int, default=400, help="Total slurry readings to process.")
    bench_cmd.add_argument("--batches", type=int, default=10, help="Number of sequential micro-batches.")

    resume_demo_cmd = subparsers.add_parser(
        "resume-demo", help="Demonstrate interrupted out-of-order fragment booking parity."
    )
    resume_demo_cmd.add_argument("--items", type=int, default=60, help="Slurry readings in the demo lot.")
    resume_demo_cmd.add_argument(
        "--fragment-size", type=int, default=20, help="System target fragment size."
    )

    resume_bench_cmd = subparsers.add_parser(
        "resume-bench", help="Benchmark resumable booking against whole-batch time/memory."
    )
    resume_bench_cmd.add_argument("--items", type=int, default=1000, help="Total slurry readings.")
    resume_bench_cmd.add_argument(
        "--fragment-size", type=int, default=128, help="System target fragment size."
    )

    replay_cmd = subparsers.add_parser("fault-replay", help="Verify parity, retraction, and rollback fencing.")
    replay_cmd.add_argument("--db", default=":memory:", help="SQLite WAL database path for replay.")

    serve_cmd = subparsers.add_parser("serve", help="Start ThreadingHTTPServer API.")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind host address.")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind TCP port.")
    serve_cmd.add_argument("--db", default=":memory:", help="SQLite WAL database path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute CLI subcommand and emit structured JSON to stdout."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        cfg = _load_config(args.config, db_override=args.db)
        payload = run_demo(cfg)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        payload = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "resume-demo":
        payload = run_resume_demo(fragment_size=args.fragment_size, items=args.items)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["all_passed"] else 1

    if args.command == "resume-bench":
        payload = run_resume_bench(items=args.items, fragment_size=args.fragment_size)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["within_existing_memory_budget"] else 1

    if args.command == "fault-replay":
        code, payload = run_fault_replay(db_path=args.db)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return code

    if args.command == "serve":
        cfg = _load_config(args.config, db_override=args.db)
        pipeline = PalmStearinPipeline(config=cfg)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            pipeline.close()
        return 0

    parser.print_help(sys.stderr)
    return 2
