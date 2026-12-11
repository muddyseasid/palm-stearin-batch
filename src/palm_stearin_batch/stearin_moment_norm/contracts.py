"""Contracts for median-anchored offset-invariant feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "iodine_value",
    "jacket_delta_c",
    "agitation_rpm",
    "slurry_viscosity_cp",
)


@dataclass(frozen=True)
class StratumStats:
    """Robust location and spread statistics anchored at exact sample medians."""

    stratum_key: str
    rule_revision: int
    count: int
    medians: tuple[str, ...]
    scales: tuple[str, ...]
    zero_spread_flags: tuple[bool, ...]
    is_empty: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize stratum statistics to a JSON-safe dictionary."""
        return {
            "stratum_key": self.stratum_key,
            "rule_revision": self.rule_revision,
            "count": self.count,
            "medians": list(self.medians),
            "scales": list(self.scales),
            "zero_spread_flags": list(self.zero_spread_flags),
            "is_empty": self.is_empty,
        }


@dataclass(frozen=True)
class NormalizedReading:
    """Standardized crystallizer slurry record with quantized 12-decimal features."""

    reading_id: str
    tower_code: str
    batch_slot: str
    lot_key: str
    rule_revision: int
    event_ts: int
    z_features: tuple[str, ...]
    stearin_yield_pct: str
    crystal_size_um: str

    def canonical_key(self) -> tuple[str, str, str]:
        """Return canonical ordering key matching raw intake semantics."""
        return (self.tower_code, self.batch_slot, self.reading_id)

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized reading to a JSON-safe dictionary."""
        return {
            "reading_id": self.reading_id,
            "tower_code": self.tower_code,
            "batch_slot": self.batch_slot,
            "lot_key": self.lot_key,
            "rule_revision": self.rule_revision,
            "event_ts": self.event_ts,
            "z_features": list(self.z_features),
            "stearin_yield_pct": self.stearin_yield_pct,
            "crystal_size_um": self.crystal_size_um,
        }


@dataclass(frozen=True)
class NormalizationResult:
    """Batch normalization output carrying stratum snapshots and digest."""

    rule_revision: int
    stats_by_stratum: dict[str, StratumStats]
    normalized: tuple[NormalizedReading, ...]
    digest: str
