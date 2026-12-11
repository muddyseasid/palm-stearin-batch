"""Immutable contracts for resumable, out-of-order, shard-safe crystallizer batch sessions.

A resume session accumulates slurry *fragments* (partial shard submissions produced by
interrupted reporting or out-of-order delivery) inside the SQLite WAL ledger without ever
advancing the active rule revision. Only ``finalize`` rebuilds the canonical frame and
commits it through the exact same intake/normalizer/merger/gate/scheduler path as a
whole-batch submission, which is what guarantees identical booking yields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ResumeSessionConflictError(RuntimeError):
    """Raised when a resume-session optimistic revision expectation is stale."""


class ResumeSessionStateError(ValueError):
    """Raised when a session operation is invalid for the current session status."""


@dataclass(frozen=True)
class FragmentAssignment:
    """Deterministic planner mapping of one canonical reading to a target fragment."""

    canonical_key: tuple[str, str, str]
    fragment_index: int
    shard_id: str

    def to_dict(self) -> dict[str, Any]:
        tower_code, batch_slot, reading_id = self.canonical_key
        return {
            "canonical_key": [tower_code, batch_slot, reading_id],
            "fragment_index": self.fragment_index,
            "shard_id": self.shard_id,
        }


@dataclass(frozen=True)
class SessionPlan:
    """System-selected deterministic batching plan and its booking rationale."""

    lot_key: str
    expected_item_count: int
    fragment_count: int
    target_fragment_size: int
    shard_count: int
    partition_basis: str
    rationale: str
    assignments: tuple[FragmentAssignment, ...]

    def fragment_indices(self) -> tuple[int, ...]:
        return tuple(range(self.fragment_count))

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_key": self.lot_key,
            "expected_item_count": self.expected_item_count,
            "fragment_count": self.fragment_count,
            "target_fragment_size": self.target_fragment_size,
            "shard_count": self.shard_count,
            "partition_basis": self.partition_basis,
            "rationale": self.rationale,
            "assignments": [a.to_dict() for a in self.assignments],
        }


@dataclass(frozen=True)
class FragmentStagedResult:
    """Outcome of staging (or idempotently replaying) one slurry fragment."""

    lot_key: str
    fragment_index: int
    fragment_digest: str
    raw_count: int
    accepted_count: int
    rejected_count: int
    padded_count: int
    future_leak_count: int
    non_finite_count: int
    idempotent_replay: bool
    session_status: str
    staged_fragment_indices: tuple[int, ...]
    staged_accepted_items: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_key": self.lot_key,
            "fragment_index": self.fragment_index,
            "fragment_digest": self.fragment_digest,
            "raw_count": self.raw_count,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "padded_count": self.padded_count,
            "future_leak_count": self.future_leak_count,
            "non_finite_count": self.non_finite_count,
            "idempotent_replay": self.idempotent_replay,
            "session_status": self.session_status,
            "staged_fragment_indices": list(self.staged_fragment_indices),
            "staged_accepted_items": self.staged_accepted_items,
        }


@dataclass(frozen=True)
class SessionStatusView:
    """Serializable observability view of one resume session and its fragments."""

    lot_key: str
    status: str
    rule_revision: int
    cutoff_ts: int | None
    shard_count: int
    target_fragment_size: int
    expected_item_count: int
    fragment_count: int
    staged_fragment_count: int
    staged_accepted_items: int
    rejection_totals: dict[str, int]
    fragment_indices: tuple[int, ...]
    fragment_digests: tuple[str, ...]
    created_ts: int
    updated_ts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_key": self.lot_key,
            "status": self.status,
            "rule_revision": self.rule_revision,
            "cutoff_ts": self.cutoff_ts,
            "shard_count": self.shard_count,
            "target_fragment_size": self.target_fragment_size,
            "expected_item_count": self.expected_item_count,
            "fragment_count": self.fragment_count,
            "staged_fragment_count": self.staged_fragment_count,
            "staged_accepted_items": self.staged_accepted_items,
            "rejection_totals": dict(self.rejection_totals),
            "fragment_indices": list(self.fragment_indices),
            "fragment_digests": list(self.fragment_digests),
            "created_ts": self.created_ts,
            "updated_ts": self.updated_ts,
        }


@dataclass(frozen=True)
class FinalizationBasis:
    """Booking evidence proving why the finalized yield equals the whole-batch result."""

    lot_key: str
    rule_revision: int
    fragment_count: int
    staged_fragment_indices: tuple[int, ...]
    raw_item_total: int
    accepted_item_total: int
    rejected_item_total: int
    rejection_totals: dict[str, int]
    canonical_frame_digest: str
    full_batch_frame_digest: str
    frame_digest_matches_full_batch: bool
    partition_basis: str
    planner_rationale: str
    tower_accepted_counts: dict[str, int]
    summary_digest: str
    weights_digest: str
    gate_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_key": self.lot_key,
            "rule_revision": self.rule_revision,
            "fragment_count": self.fragment_count,
            "staged_fragment_indices": list(self.staged_fragment_indices),
            "raw_item_total": self.raw_item_total,
            "accepted_item_total": self.accepted_item_total,
            "rejected_item_total": self.rejected_item_total,
            "rejection_totals": dict(self.rejection_totals),
            "canonical_frame_digest": self.canonical_frame_digest,
            "full_batch_frame_digest": self.full_batch_frame_digest,
            "frame_digest_matches_full_batch": self.frame_digest_matches_full_batch,
            "partition_basis": self.partition_basis,
            "planner_rationale": self.planner_rationale,
            "tower_accepted_counts": dict(self.tower_accepted_counts),
            "summary_digest": self.summary_digest,
            "weights_digest": self.weights_digest,
            "gate_digest": self.gate_digest,
        }


@dataclass(frozen=True)
class FinalizedSessionResult:
    """Commit outcome returned when a resume session is finalized into the WAL ledger."""

    lot_key: str
    status: str
    idempotent_replay: bool
    rule_revision: int
    epoch_id: int
    accepted_count: int
    rejected_count: int
    commit_result: dict[str, Any]
    basis: FinalizationBasis

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_key": self.lot_key,
            "status": self.status,
            "idempotent_replay": self.idempotent_replay,
            "rule_revision": self.rule_revision,
            "epoch_id": self.epoch_id,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "commit_result": dict(self.commit_result),
            "basis": self.basis.to_dict(),
        }


@dataclass(frozen=True)
class ResumeBenchmarkReport:
    """Performance comparison between whole-batch and resumable sharded execution."""

    total_items: int
    fragment_count: int
    full_batch_elapsed_ms: float
    resume_elapsed_ms: float
    resume_to_full_elapsed_ratio: float
    full_batch_peak_kib: float
    resume_peak_kib: float
    resume_to_full_peak_ratio: float
    summary_digest_match: bool
    weights_digest_match: bool
    gate_digest_match: bool
    within_existing_time_budget: bool
    within_existing_memory_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "fragment_count": self.fragment_count,
            "full_batch_elapsed_ms": round(self.full_batch_elapsed_ms, 4),
            "resume_elapsed_ms": round(self.resume_elapsed_ms, 4),
            "resume_to_full_elapsed_ratio": round(self.resume_to_full_elapsed_ratio, 4),
            "full_batch_peak_kib": round(self.full_batch_peak_kib, 4),
            "resume_peak_kib": round(self.resume_peak_kib, 4),
            "resume_to_full_peak_ratio": round(self.resume_to_full_peak_ratio, 4),
            "summary_digest_match": self.summary_digest_match,
            "weights_digest_match": self.weights_digest_match,
            "gate_digest_match": self.gate_digest_match,
            "within_existing_time_budget": self.within_existing_time_budget,
            "within_existing_memory_budget": self.within_existing_memory_budget,
        }


# Re-exported default fragment sizing knob shared by planner and service defaults.
DEFAULT_TARGET_FRAGMENT_SIZE: int = 128
PARTITION_BASIS_CANONICAL_HASH: str = "canonical_key_blake2b"
