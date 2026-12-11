"""Contracts for exact micro-batch gradient accumulation and step-decay scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScheduleConfig:
    """Hyperparameters for momentum-damped stearin yield optimization."""

    base_lr: str = "0.05"
    momentum: str = "0.80"
    decay_factor: str = "0.90"
    decay_every_steps: int = 2
    coord_clip: str = "2.5"
    norm_clip: str = "4.0"
    l2_penalty: str = "0.01"

    def to_dict(self) -> dict[str, Any]:
        """Serialize schedule configuration to a JSON-safe dictionary."""
        return {
            "base_lr": self.base_lr,
            "momentum": self.momentum,
            "decay_factor": self.decay_factor,
            "decay_every_steps": self.decay_every_steps,
            "coord_clip": self.coord_clip,
            "norm_clip": self.norm_clip,
            "l2_penalty": self.l2_penalty,
        }


@dataclass(frozen=True)
class MicroGradEnvelope:
    """Exact rational gradient sums staged from one micro-batch."""

    lot_key: str
    rule_revision: int
    sample_count: int
    grad_w_num: tuple[str, ...]
    grad_b_num: str
    loss_num: str


@dataclass(frozen=True)
class WeightSnapshot:
    """Quantized 12-decimal checkpoint of model weights and momentum state."""

    rule_revision: int
    step_index: int
    effective_lr: str
    weights: tuple[str, ...]
    bias: str
    velocity_w: tuple[str, ...]
    velocity_b: str
    staged_count: int
    last_grad_norm: str
    state_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot to JSON-compatible dictionary for ledger storage."""
        return {
            "rule_revision": self.rule_revision,
            "step_index": self.step_index,
            "effective_lr": self.effective_lr,
            "weights": list(self.weights),
            "bias": self.bias,
            "velocity_w": list(self.velocity_w),
            "velocity_b": self.velocity_b,
            "staged_count": self.staged_count,
            "last_grad_norm": self.last_grad_norm,
            "state_digest": self.state_digest,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WeightSnapshot":
        """Restore a WeightSnapshot from persisted JSON state."""
        return cls(
            rule_revision=int(payload["rule_revision"]),
            step_index=int(payload["step_index"]),
            effective_lr=str(payload["effective_lr"]),
            weights=tuple(str(x) for x in payload["weights"]),
            bias=str(payload["bias"]),
            velocity_w=tuple(str(x) for x in payload["velocity_w"]),
            velocity_b=str(payload["velocity_b"]),
            staged_count=int(payload.get("staged_count", 0)),
            last_grad_norm=str(payload.get("last_grad_norm", "0.000000000000")),
            state_digest=str(payload["state_digest"]),
        )
