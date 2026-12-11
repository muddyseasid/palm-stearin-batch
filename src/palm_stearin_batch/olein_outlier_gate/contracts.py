"""Contracts for crystal-size drift detection, shard quarantine, and confidence gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GatePolicy:
    """Revision-bound thresholds controlling contaminated-slurry shard quarantine."""

    rule_revision: int = 0
    drift_z_limit: str = "3.0"
    temperature: str = "1.0"
    min_crystal_um: str = "5.0"
    max_crystal_um: str = "600.0"
    min_spread_floor: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate policy to JSON-safe dictionary."""
        return {
            "rule_revision": self.rule_revision,
            "drift_z_limit": self.drift_z_limit,
            "temperature": self.temperature,
            "min_crystal_um": self.min_crystal_um,
            "max_crystal_um": self.max_crystal_um,
            "min_spread_floor": self.min_spread_floor,
        }


@dataclass(frozen=True)
class ShardGateScore:
    """Per-shard crystal drift assessment and normalized confidence weight."""

    shard_id: str
    sample_count: int
    crystal_mean_um: str
    drift_score: str
    raw_logit: str
    confidence_weight: str
    quarantined: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize shard score for HTTP or audit output."""
        return {
            "shard_id": self.shard_id,
            "sample_count": self.sample_count,
            "crystal_mean_um": self.crystal_mean_um,
            "drift_score": self.drift_score,
            "raw_logit": self.raw_logit,
            "confidence_weight": self.confidence_weight,
            "quarantined": self.quarantined,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateDecision:
    """Complete shard acceptance and quarantine outcome for one rule revision."""

    rule_revision: int
    baseline_crystal_um: str
    baseline_crystal_std: str
    accepted_shards: tuple[str, ...]
    quarantined_shards: tuple[str, ...]
    shard_scores: tuple[ShardGateScore, ...]
    weight_sum: str
    decision_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate decision into a JSON-compatible structure."""
        return {
            "rule_revision": self.rule_revision,
            "baseline_crystal_um": self.baseline_crystal_um,
            "baseline_crystal_std": self.baseline_crystal_std,
            "accepted_shards": list(self.accepted_shards),
            "quarantined_shards": list(self.quarantined_shards),
            "shard_scores": [s.to_dict() for s in self.shard_scores],
            "weight_sum": self.weight_sum,
            "decision_digest": self.decision_digest,
        }
