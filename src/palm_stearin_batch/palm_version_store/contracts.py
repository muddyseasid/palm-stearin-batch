"""Contracts and domain exceptions for the SQLite WAL crystallizer version store."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class RevisionConflictError(RuntimeError):
    """Raised when an optimistic revision lock does not match the active epoch."""


class IdempotencyMismatchError(ValueError):
    """Raised when a repeated lot_key carries a conflicting payload digest."""


class UnknownRevisionError(KeyError):
    """Raised when rollback targets a non-existent or invalid rule revision."""


@dataclass(frozen=True)
class TowerEpochRecord:
    """Persisted checkpoint row in tower_epochs."""

    epoch_id: int
    rule_revision: int
    status: str
    summary_digest: str
    weights_json: str
    gate_digest: str
    created_ts: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize epoch row into a JSON-compatible dictionary."""
        return {
            "epoch_id": self.epoch_id, "rule_revision": self.rule_revision, "status": self.status,
            "summary_digest": self.summary_digest, "weights_json": self.weights_json,
            "gate_digest": self.gate_digest, "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class ReceiptRecord:
    """Persisted batch commitment row in crystallizer_receipts."""

    lot_key: str
    rule_revision: int
    payload_digest: str
    item_count: int
    status: str
    epoch_id: int
    recorded_ts: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize receipt row into a JSON-compatible dictionary."""
        return {
            "lot_key": self.lot_key, "rule_revision": self.rule_revision,
            "payload_digest": self.payload_digest, "item_count": self.item_count,
            "status": self.status, "epoch_id": self.epoch_id, "recorded_ts": self.recorded_ts,
        }


@dataclass(frozen=True)
class CommitResult:
    """Outcome of a transactional lot commit or idempotent replay."""

    lot_key: str
    epoch_id: int
    rule_revision: int
    idempotent_replay: bool
    status: str


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of an atomic rule revision rollback."""

    previous_revision: int
    target_revision: int
    restored_epoch_id: int
    invalidated_lots: tuple[str, ...]
    restored_weights_json: str
