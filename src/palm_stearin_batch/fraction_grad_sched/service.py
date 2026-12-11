"""Exact micro-batch gradient accumulation, clipping, momentum update, and rollback fencing."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import hashlib
from typing import Iterable

from palm_stearin_batch.fraction_grad_sched.contracts import (
    MicroGradEnvelope,
    ScheduleConfig,
    WeightSnapshot,
)
from palm_stearin_batch.stearin_moment_norm.contracts import FEATURE_NAMES, NormalizedReading

_DIM = len(FEATURE_NAMES)
_QUANT_12 = Decimal("0.000000000001")
_ZERO_STR = "0.000000000000"


def _dec_to_frac(value: str) -> Fraction:
    """Convert a decimal string to an exact Fraction."""
    return Fraction(Decimal(value))


def _frac_to_quant12(val: Fraction) -> str:
    """Quantize an exact rational value to 12 decimals."""
    with localcontext() as ctx:
        ctx.prec = 34
        dec = Decimal(val.numerator) / Decimal(val.denominator)
        q = dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        return _ZERO_STR if q == Decimal(0) else format(q, "f")


def _dec_quant12(val: Decimal) -> str:
    """Quantize a Decimal value to 12 decimal places."""
    with localcontext() as ctx:
        ctx.prec = 34
        q = val.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        return _ZERO_STR if q == Decimal(0) else format(q, "f")


class FractionGradScheduler:
    """Batch-size-invariant micro-batch optimizer for stearin yield regression."""

    def __init__(
        self,
        config: ScheduleConfig | None = None,
        initial_revision: int = 0,
    ) -> None:
        self._config = config or ScheduleConfig()
        if self._config.decay_every_steps < 1:
            raise ValueError("decay_every_steps must be >= 1")
        self._rule_revision = initial_revision
        self._step_index = 0
        self._weights: list[Fraction] = [Fraction(0) for _ in range(_DIM)]
        self._bias: Fraction = Fraction(0)
        self._velocity_w: list[Fraction] = [Fraction(0) for _ in range(_DIM)]
        self._velocity_b: Fraction = Fraction(0)
        self._staged_grad_w: list[Fraction] = [Fraction(0) for _ in range(_DIM)]
        self._staged_grad_b: Fraction = Fraction(0)
        self._staged_count: int = 0
        self._last_grad_norm: str = _ZERO_STR

    @property
    def rule_revision(self) -> int:
        """Return currently fenced rule revision."""
        return self._rule_revision

    @property
    def staged_count(self) -> int:
        """Return number of samples currently buffered in staged gradient registers."""
        return self._staged_count

    def effective_learning_rate(self, step_index: int | None = None) -> Fraction:
        """Compute step-decayed learning rate for a given optimization step."""
        idx = self._step_index if step_index is None else step_index
        exp_steps = idx // self._config.decay_every_steps
        base = _dec_to_frac(self._config.base_lr)
        decay = _dec_to_frac(self._config.decay_factor)
        return base * (decay ** exp_steps)

    def predict_yield(self, reading: NormalizedReading) -> str:
        """Predict stearin yield percentage from quantized model weights."""
        acc = self._bias
        for idx in range(_DIM):
            acc += self._weights[idx] * _dec_to_frac(reading.z_features[idx])
        return _frac_to_quant12(acc)

    def stage_micro_batch(
        self,
        readings: Iterable[NormalizedReading],
        lot_key: str,
        rule_revision: int | None = None,
    ) -> MicroGradEnvelope:
        """Accumulate exact rational squared-error gradients into staged registers."""
        rev = self._rule_revision if rule_revision is None else rule_revision
        if rev != self._rule_revision:
            raise ValueError(
                f"Revision fence blocked staging: expected {self._rule_revision}, got {rev}"
            )
        local_gw = [Fraction(0) for _ in range(_DIM)]
        local_gb = Fraction(0)
        local_loss = Fraction(0)
        local_count = 0

        for item in readings:
            if item.rule_revision != rev:
                raise ValueError(
                    f"Reading revision {item.rule_revision} mismatches scheduler revision {rev}"
                )
            z_vals = [_dec_to_frac(v) for v in item.z_features]
            y_true = _dec_to_frac(item.stearin_yield_pct)
            y_pred = self._bias + sum(self._weights[i] * z_vals[i] for i in range(_DIM))
            err = y_pred - y_true
            local_loss += err * err
            two_err = 2 * err
            local_gb += two_err
            for idx in range(_DIM):
                local_gw[idx] += two_err * z_vals[idx]
            local_count += 1

        self._staged_count += local_count
        self._staged_grad_b += local_gb
        for idx in range(_DIM):
            self._staged_grad_w[idx] += local_gw[idx]

        return MicroGradEnvelope(
            lot_key=lot_key,
            rule_revision=rev,
            sample_count=local_count,
            grad_w_num=tuple(f"{g.numerator}/{g.denominator}" for g in local_gw),
            grad_b_num=f"{local_gb.numerator}/{local_gb.denominator}",
            loss_num=f"{local_loss.numerator}/{local_loss.denominator}",
        )

    def apply_staged_step(self, rule_revision: int | None = None) -> WeightSnapshot:
        """Normalize staged gradients, clip coordinates and norm, and apply momentum step."""
        rev = self._rule_revision if rule_revision is None else rule_revision
        if rev != self._rule_revision:
            raise ValueError(
                f"Revision fence blocked apply_staged_step: expected {self._rule_revision}, got {rev}"
            )
        if self._staged_count <= 0:
            return self.snapshot()

        l2 = _dec_to_frac(self._config.l2_penalty)
        coord_limit = Decimal(self._config.coord_clip)
        norm_limit = Decimal(self._config.norm_clip)
        momentum = Decimal(self._config.momentum)

        with localcontext() as ctx:
            ctx.prec = 34
            raw_grads: list[Decimal] = []
            for idx in range(_DIM):
                avg_g = (self._staged_grad_w[idx] / self._staged_count) + (2 * l2 * self._weights[idx])
                g_dec = Decimal(avg_g.numerator) / Decimal(avg_g.denominator)
                g_clipped = max(-coord_limit, min(coord_limit, g_dec))
                raw_grads.append(g_clipped)

            avg_gb = self._staged_grad_b / self._staged_count
            gb_dec = Decimal(avg_gb.numerator) / Decimal(avg_gb.denominator)
            gb_clipped = max(-coord_limit, min(coord_limit, gb_dec))

            sq_norm = sum(g * g for g in raw_grads) + gb_clipped * gb_clipped
            grad_norm = sq_norm.sqrt() if sq_norm > 0 else Decimal(0)
            if grad_norm > norm_limit and grad_norm > 0:
                scale = norm_limit / grad_norm
                raw_grads = [g * scale for g in raw_grads]
                gb_clipped = gb_clipped * scale
                effective_norm = norm_limit
            else:
                effective_norm = grad_norm

            lr_frac = self.effective_learning_rate()
            lr_dec = Decimal(lr_frac.numerator) / Decimal(lr_frac.denominator)

            for idx in range(_DIM):
                v_prev = Decimal(self._velocity_w[idx].numerator) / Decimal(self._velocity_w[idx].denominator)
                v_next = (momentum * v_prev + raw_grads[idx]).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
                w_prev = Decimal(self._weights[idx].numerator) / Decimal(self._weights[idx].denominator)
                w_next = (w_prev - lr_dec * v_next).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
                self._velocity_w[idx] = Fraction(v_next)
                self._weights[idx] = Fraction(w_next)

            vb_prev = Decimal(self._velocity_b.numerator) / Decimal(self._velocity_b.denominator)
            vb_next = (momentum * vb_prev + gb_clipped).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
            b_prev = Decimal(self._bias.numerator) / Decimal(self._bias.denominator)
            b_next = (b_prev - lr_dec * vb_next).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
            self._velocity_b = Fraction(vb_next)
            self._bias = Fraction(b_next)
            self._last_grad_norm = _dec_quant12(effective_norm)

        self._step_index += 1
        self.clear_staged_buffers()
        return self.snapshot()

    def clear_staged_buffers(self) -> None:
        """Flush all staged micro-batch gradient buffers without touching committed weights."""
        self._staged_grad_w = [Fraction(0) for _ in range(_DIM)]
        self._staged_grad_b = Fraction(0)
        self._staged_count = 0

    def sync_revision(self, new_revision: int) -> None:
        """Advance bound rule revision after a successful ledger commit."""
        if new_revision < self._rule_revision:
            raise ValueError("Use rollback_to_revision when reverting to an earlier revision")
        self._rule_revision = new_revision

    def rollback_to_revision(
        self,
        new_revision: int,
        restored_snapshot: WeightSnapshot | None = None,
    ) -> WeightSnapshot:
        """Flush staged buffers and restore exact checkpoint weights for target revision."""
        if new_revision < 0:
            raise ValueError("new_revision must be non-negative")
        self.clear_staged_buffers()
        self._rule_revision = new_revision
        if restored_snapshot is None:
            self._step_index = 0
            self._weights = [Fraction(0) for _ in range(_DIM)]
            self._bias = Fraction(0)
            self._velocity_w = [Fraction(0) for _ in range(_DIM)]
            self._velocity_b = Fraction(0)
            self._last_grad_norm = _ZERO_STR
        else:
            self._step_index = restored_snapshot.step_index
            self._weights = [_dec_to_frac(w) for w in restored_snapshot.weights]
            self._bias = _dec_to_frac(restored_snapshot.bias)
            self._velocity_w = [_dec_to_frac(v) for v in restored_snapshot.velocity_w]
            self._velocity_b = _dec_to_frac(restored_snapshot.velocity_b)
            self._last_grad_norm = restored_snapshot.last_grad_norm
        return self.snapshot()

    def snapshot(self) -> WeightSnapshot:
        """Emit an immutable quantized snapshot of model weights and momentum state."""
        w_tuple = tuple(_frac_to_quant12(w) for w in self._weights)
        b_str = _frac_to_quant12(self._bias)
        vw_tuple = tuple(_frac_to_quant12(v) for v in self._velocity_w)
        vb_str = _frac_to_quant12(self._velocity_b)
        lr_str = _frac_to_quant12(self.effective_learning_rate())
        digest_payload = "|".join(
            [str(self._step_index), lr_str, *w_tuple, b_str, *vw_tuple, vb_str, self._last_grad_norm]
        )
        digest = hashlib.sha256(digest_payload.encode("ascii")).hexdigest()
        return WeightSnapshot(
            rule_revision=self._rule_revision,
            step_index=self._step_index,
            effective_lr=lr_str,
            weights=w_tuple,
            bias=b_str,
            velocity_w=vw_tuple,
            velocity_b=vb_str,
            staged_count=self._staged_count,
            last_grad_norm=self._last_grad_norm,
            state_digest=digest,
        )
