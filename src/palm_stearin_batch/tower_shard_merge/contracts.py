"""Immutable contracts for exact rational tower shard aggregation and retraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ShardContribution:
    """Lossless rational sufficient statistics produced by one shard or micro-batch."""

    shard_id: str
    lot_key: str
    rule_revision: int
    item_count: int
    reading_ids: tuple[str, ...]
    feature_sums: tuple[str, ...]
    feature_sq_sums: tuple[str, ...]
    target_sum: str
    cross_sums: tuple[str, ...]
    crystal_sum: str
    crystal_sq_sum: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize contribution into a JSON-compatible dictionary."""
        return {
            "shard_id": self.shard_id,
            "lot_key": self.lot_key,
            "rule_revision": self.rule_revision,
            "item_count": self.item_count,
            "reading_ids": list(self.reading_ids),
            "feature_sums": list(self.feature_sums),
            "feature_sq_sums": list(self.feature_sq_sums),
            "target_sum": self.target_sum,
            "cross_sums": list(self.cross_sums),
            "crystal_sum": self.crystal_sum,
            "crystal_sq_sum": self.crystal_sq_sum,
        }


@dataclass(frozen=True)
class MergedTowerSummary:
    """Quantized 12-decimal readout derived from exact rational tower registers."""

    rule_revision: int
    active_lots: tuple[str, ...]
    retracted_lots: tuple[str, ...]
    total_count: int
    feature_means: tuple[str, ...]
    feature_variances: tuple[str, ...]
    target_mean: str
    covariance_vector: tuple[str, ...]
    crystal_mean: str
    crystal_std: str
    summary_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize tower summary into a JSON-safe dictionary."""
        return {
            "rule_revision": self.rule_revision,
            "active_lots": list(self.active_lots),
            "retracted_lots": list(self.retracted_lots),
            "total_count": self.total_count,
            "feature_means": list(self.feature_means),
            "feature_variances": list(self.feature_variances),
            "target_mean": self.target_mean,
            "covariance_vector": list(self.covariance_vector),
            "crystal_mean": self.crystal_mean,
            "crystal_std": self.crystal_std,
            "summary_digest": self.summary_digest,
        }


@dataclass(frozen=True)
class RetractionReceipt:
    """Audit confirmation of an exact rational lot subtraction."""

    lot_key: str
    removed_count: int
    rule_revision: int
    new_total_count: int
