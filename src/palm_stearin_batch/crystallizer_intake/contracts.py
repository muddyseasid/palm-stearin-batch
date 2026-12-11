"""Immutable data contracts for palm kernel oil crystallizer slurry intake."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SlurryReading:
    """Single sensor sample captured from a fractionation crystallizer tower."""

    reading_id: str
    tower_code: str
    batch_slot: str
    event_ts: int
    iodine_value: float
    jacket_delta_c: float
    agitation_rpm: float
    slurry_viscosity_cp: float
    stearin_yield_pct: float
    crystal_size_um: float
    is_padding: bool = False
    lot_key: str = "default-lot"

    def canonical_key(self) -> tuple[str, str, str]:
        """Return deterministic ordering key independent of transport arrival."""
        return (self.tower_code, self.batch_slot, self.reading_id)

    def feature_tuple(self) -> tuple[float, float, float, float]:
        """Return raw process features in canonical column order."""
        return (
            self.iodine_value,
            self.jacket_delta_c,
            self.agitation_rpm,
            self.slurry_viscosity_cp,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize reading into a JSON-compatible dictionary."""
        return {
            "reading_id": self.reading_id,
            "tower_code": self.tower_code,
            "batch_slot": self.batch_slot,
            "event_ts": self.event_ts,
            "iodine_value": self.iodine_value,
            "jacket_delta_c": self.jacket_delta_c,
            "agitation_rpm": self.agitation_rpm,
            "slurry_viscosity_cp": self.slurry_viscosity_cp,
            "stearin_yield_pct": self.stearin_yield_pct,
            "crystal_size_um": self.crystal_size_um,
            "is_padding": self.is_padding,
            "lot_key": self.lot_key,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], default_lot: str = "default-lot") -> "SlurryReading":
        """Construct a reading from a JSON dictionary with strict type coercion."""
        return cls(
            reading_id=str(payload["reading_id"]),
            tower_code=str(payload["tower_code"]),
            batch_slot=str(payload["batch_slot"]),
            event_ts=int(payload["event_ts"]),
            iodine_value=float(payload["iodine_value"]),
            jacket_delta_c=float(payload["jacket_delta_c"]),
            agitation_rpm=float(payload["agitation_rpm"]),
            slurry_viscosity_cp=float(payload["slurry_viscosity_cp"]),
            stearin_yield_pct=float(payload["stearin_yield_pct"]),
            crystal_size_um=float(payload["crystal_size_um"]),
            is_padding=bool(payload.get("is_padding", False)),
            lot_key=str(payload.get("lot_key", default_lot)),
        )


@dataclass(frozen=True)
class IntakePolicy:
    """Validation and causal window boundaries for slurry intake."""

    causal_cutoff_ts: int | None = None
    allowed_towers: tuple[str, ...] = ()
    shard_count: int = 3
    reject_negative_viscosity: bool = True
    min_yield_pct: float = 0.0
    max_yield_pct: float = 100.0


@dataclass(frozen=True)
class IntakeRejection:
    """Audit record explaining why a raw slurry sample was excluded."""

    reading_id: str
    tower_code: str
    reason: str


@dataclass(frozen=True)
class CanonicalSlurryFrame:
    """Validated, canonically sorted slurry frame ready for downstream statistics."""

    lot_key: str
    cutoff_ts: int | None
    accepted: tuple[SlurryReading, ...]
    rejected: tuple[IntakeRejection, ...]
    padded_count: int
    future_leak_count: int
    non_finite_count: int
    frame_digest: str
