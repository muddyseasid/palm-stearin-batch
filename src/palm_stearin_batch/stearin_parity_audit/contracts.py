"""Contracts for six-mode execution parity, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModeAuditEntry:
    """Numerical fingerprint produced by one batch execution mode."""

    mode_name: str
    item_count: int
    summary_digest: str
    weights_digest: str
    gate_digest: str
    feature_means: tuple[str, ...]
    weights: tuple[str, ...]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit entry to a JSON-compatible dictionary."""
        return {
            "mode_name": self.mode_name, "item_count": self.item_count,
            "summary_digest": self.summary_digest, "weights_digest": self.weights_digest,
            "gate_digest": self.gate_digest, "feature_means": list(self.feature_means),
            "weights": list(self.weights), "elapsed_ms": round(self.elapsed_ms, 4),
        }


@dataclass(frozen=True)
class ParityAuditReport:
    """Cross-mode invariance verification report across all six execution modes."""

    baseline_mode: str
    all_modes_identical: bool
    mismatched_modes: tuple[str, ...]
    entries: tuple[ModeAuditEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity report to JSON-compatible dictionary."""
        return {
            "baseline_mode": self.baseline_mode,
            "all_modes_identical": self.all_modes_identical,
            "mismatched_modes": list(self.mismatched_modes),
            "entries": [e.to_dict() for e in self.entries],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end fault replay verification covering parity, retraction, and rollback."""

    parity_passed: bool
    rollback_fenced: bool
    retraction_exact: bool
    idempotency_verified: bool
    stale_revision_rejected: bool
    details: dict[str, str]

    @property
    def all_passed(self) -> bool:
        """Return True when every fault-replay invariant succeeded."""
        return (
            self.parity_passed
            and self.rollback_fenced
            and self.retraction_exact
            and self.idempotency_verified
            and self.stale_revision_rejected
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault-replay outcome to a JSON-safe dictionary."""
        return {
            "all_passed": self.all_passed, "parity_passed": self.parity_passed,
            "rollback_fenced": self.rollback_fenced, "retraction_exact": self.retraction_exact,
            "idempotency_verified": self.idempotency_verified,
            "stale_revision_rejected": self.stale_revision_rejected, "details": dict(self.details),
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, tail latency, and tracemalloc peak memory measurements."""

    total_items: int
    batch_count: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    memory_per_item_bytes: float
    bounded_memory_ok: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark metrics for CLI or HTTP inspection."""
        return {
            "total_items": self.total_items, "batch_count": self.batch_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "memory_per_item_bytes": round(self.memory_per_item_bytes, 2),
            "bounded_memory_ok": self.bounded_memory_ok,
        }


@dataclass(frozen=True)
class ResumeParityReport:
    """Verification that fragmented, interrupted, out-of-order booking matches whole batch."""

    lot_key: str
    total_items: int
    fragment_count: int
    full_batch_summary_digest: str
    resume_summary_digest: str
    full_batch_weights_digest: str
    resume_weights_digest: str
    full_batch_gate_digest: str
    resume_gate_digest: str
    frame_digest_matches_full_batch: bool
    padding_and_cutoff_excluded: bool
    parity_passed: bool
    details: dict[str, str]

    @property
    def all_passed(self) -> bool:
        """Return True only when every booking invariant matches the whole-batch path."""
        return (
            self.parity_passed
            and self.frame_digest_matches_full_batch
            and self.padding_and_cutoff_excluded
            and self.full_batch_summary_digest == self.resume_summary_digest
            and self.full_batch_weights_digest == self.resume_weights_digest
            and self.full_batch_gate_digest == self.resume_gate_digest
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize resume parity outcome to a JSON-safe dictionary."""
        return {
            "lot_key": self.lot_key,
            "total_items": self.total_items,
            "fragment_count": self.fragment_count,
            "full_batch_summary_digest": self.full_batch_summary_digest,
            "resume_summary_digest": self.resume_summary_digest,
            "full_batch_weights_digest": self.full_batch_weights_digest,
            "resume_weights_digest": self.resume_weights_digest,
            "full_batch_gate_digest": self.full_batch_gate_digest,
            "resume_gate_digest": self.resume_gate_digest,
            "frame_digest_matches_full_batch": self.frame_digest_matches_full_batch,
            "padding_and_cutoff_excluded": self.padding_and_cutoff_excluded,
            "parity_passed": self.parity_passed,
            "all_passed": self.all_passed,
            "details": dict(self.details),
        }
