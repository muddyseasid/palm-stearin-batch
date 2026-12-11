"""Crystal-size drift gate with max-shifted exponential normalization and quarantine."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import hashlib
import math
from typing import Mapping, Sequence

from palm_stearin_batch.olein_outlier_gate.contracts import (
    GateDecision,
    GatePolicy,
    ShardGateScore,
)
from palm_stearin_batch.stearin_moment_norm.contracts import NormalizedReading
from palm_stearin_batch.tower_shard_merge.contracts import MergedTowerSummary

_QUANT_12 = Decimal("0.000000000001")
_ZERO_STR = "0.000000000000"


def _quant12_dec(val: Decimal) -> str:
    """Quantize a Decimal value to 12 decimal places."""
    with localcontext() as ctx:
        ctx.prec = 34
        q = val.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        return _ZERO_STR if q == Decimal(0) else format(q, "f")


def _quant12_float(val: float) -> str:
    """Quantize a finite float to 12 decimal places."""
    if not math.isfinite(val):
        raise ValueError("Non-finite value encountered during gate quantization")
    return _quant12_dec(Decimal(repr(val)))


def _exact_median_frac(values: Sequence[Fraction]) -> Fraction:
    """Return exact median of a non-empty Fraction sequence."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


class OleinOutlierGate:
    """Detects crystal-size drift, quarantines outlier shards, and stabilizes weights."""

    def __init__(self, policy: GatePolicy | None = None) -> None:
        self._policy = policy or GatePolicy()
        self._baseline_mean: Fraction | None = None
        self._baseline_std: Fraction | None = None

    @property
    def policy(self) -> GatePolicy:
        """Return currently active revision-locked gate policy."""
        return self._policy

    @property
    def rule_revision(self) -> int:
        """Return currently bound rule revision."""
        return self._policy.rule_revision

    @property
    def has_baseline(self) -> bool:
        """Indicate whether cross-batch crystal baseline has been calibrated."""
        return self._baseline_mean is not None

    def sync_revision(self, new_revision: int) -> None:
        """Advance policy revision while keeping calibrated baseline intact."""
        if new_revision < self._policy.rule_revision:
            raise ValueError("Use reset_for_revision when reverting to an earlier revision")
        self._policy = GatePolicy(
            rule_revision=new_revision,
            drift_z_limit=self._policy.drift_z_limit,
            temperature=self._policy.temperature,
            min_crystal_um=self._policy.min_crystal_um,
            max_crystal_um=self._policy.max_crystal_um,
            min_spread_floor=self._policy.min_spread_floor,
        )

    def reset_for_revision(self, new_policy: GatePolicy) -> None:
        """Reset crystal drift baseline and bind gate to a fresh revision policy."""
        self._policy = new_policy
        self._baseline_mean = None
        self._baseline_std = None

    def update_baseline(self, summary: MergedTowerSummary, rule_revision: int | None = None) -> None:
        """Calibrate cross-batch crystal baseline from an accepted tower summary."""
        rev = self._policy.rule_revision if rule_revision is None else rule_revision
        if rev != self._policy.rule_revision:
            raise ValueError(
                f"Gate baseline revision mismatch: expected {self._policy.rule_revision}, got {rev}"
            )
        if summary.total_count <= 0:
            return
        self._baseline_mean = Fraction(Decimal(summary.crystal_mean))
        floor = Fraction(Decimal(self._policy.min_spread_floor))
        summary_std = Fraction(Decimal(summary.crystal_std))
        self._baseline_std = summary_std if summary_std > floor else floor

    @staticmethod
    def stabilized_confidence_weights(
        raw_logits: Sequence[float],
        temperature: float = 1.0,
    ) -> tuple[str, ...]:
        """Compute overflow- and underflow-safe normalized confidence weights."""
        if not raw_logits:
            return ()
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise ValueError("temperature must be a finite positive float")
        scaled = [val / temperature for val in raw_logits]
        peak = max(scaled)
        # Shift by peak before exponentiation to keep every exponent <= 0.0.
        shifted_exp = [math.exp(max(-700.0, s - peak)) for s in scaled]
        denom = math.fsum(shifted_exp)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = Decimal(1) / Decimal(len(raw_logits))
            return tuple(_quant12_dec(uniform) for _ in raw_logits)
        with localcontext() as ctx:
            ctx.prec = 34
            raw_dec = [Decimal(repr(v)) / Decimal(repr(denom)) for v in shifted_exp]
            quantized = [d.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN) for d in raw_dec]
            # Absorb rounding residual into the highest-weight entry so total equals 1.
            residual = Decimal(1) - sum(quantized, Decimal(0))
            max_idx = max(range(len(quantized)), key=lambda i: quantized[i])
            quantized[max_idx] += residual
            return tuple(_quant12_dec(q) for q in quantized)

    def evaluate(
        self,
        shard_readings: Mapping[str, Sequence[NormalizedReading]],
        summary: MergedTowerSummary | None = None,
        rule_revision: int | None = None,
    ) -> GateDecision:
        """Score shards for crystal drift, quarantine outliers, and normalize weights."""
        rev = self._policy.rule_revision if rule_revision is None else rule_revision
        if rev != self._policy.rule_revision:
            raise ValueError(
                f"Gate revision fence triggered: expected {self._policy.rule_revision}, got {rev}"
            )
        min_um = Fraction(Decimal(self._policy.min_crystal_um))
        max_um = Fraction(Decimal(self._policy.max_crystal_um))
        drift_limit = Fraction(Decimal(self._policy.drift_z_limit))
        spread_floor = Fraction(Decimal(self._policy.min_spread_floor))
        temp_float = float(Decimal(self._policy.temperature))

        non_empty_means: dict[str, tuple[int, Fraction]] = {}
        for shard_id in sorted(shard_readings.keys()):
            items = shard_readings[shard_id]
            if not items:
                continue
            total_c = sum((Fraction(Decimal(r.crystal_size_um)) for r in items), Fraction(0))
            non_empty_means[shard_id] = (len(items), total_c / len(items))

        if self._baseline_mean is not None and self._baseline_std is not None:
            base_mean = self._baseline_mean
            base_std = self._baseline_std
        elif non_empty_means:
            means_only = [val[1] for val in non_empty_means.values()]
            base_mean = _exact_median_frac(means_only)
            abs_devs = [abs(m - base_mean) for m in means_only]
            mad = _exact_median_frac(abs_devs)
            scaled_mad = mad * Fraction(14826, 10000)
            base_std = scaled_mad if scaled_mad > spread_floor else spread_floor
        elif summary is not None and summary.total_count > 0:
            base_mean = Fraction(Decimal(summary.crystal_mean))
            s_std = Fraction(Decimal(summary.crystal_std))
            base_std = s_std if s_std > spread_floor else spread_floor
        else:
            base_mean = Fraction(0)
            base_std = spread_floor

        preliminary: list[tuple[str, int, Fraction, Fraction, float, bool, str]] = []
        accepted_indices: list[int] = []
        accepted_logits: list[float] = []

        for shard_id in sorted(shard_readings.keys()):
            if shard_id not in non_empty_means:
                preliminary.append((shard_id, 0, Fraction(0), Fraction(0), -1000.0, True, "empty_shard"))
                continue
            cnt, c_mean = non_empty_means[shard_id]
            drift = abs(c_mean - base_mean) / base_std
            logit = -float(drift)
            if c_mean < min_um or c_mean > max_um:
                preliminary.append((shard_id, cnt, c_mean, drift, logit, True, "crystal_bounds_violation"))
            elif drift > drift_limit:
                preliminary.append((shard_id, cnt, c_mean, drift, logit, True, "crystal_drift_quarantine"))
            else:
                accepted_indices.append(len(preliminary))
                accepted_logits.append(logit)
                preliminary.append((shard_id, cnt, c_mean, drift, logit, False, "accepted"))

        norm_weights = self.stabilized_confidence_weights(accepted_logits, temperature=temp_float)
        weight_by_idx = {idx: norm_weights[pos] for pos, idx in enumerate(accepted_indices)}

        scores: list[ShardGateScore] = []
        accepted_ids: list[str] = []
        quarantined_ids: list[str] = []
        total_w = Decimal(0)
        for idx, (shard_id, cnt, c_mean, drift, logit, is_q, reason) in enumerate(preliminary):
            w_str = _ZERO_STR if is_q else weight_by_idx[idx]
            if is_q:
                quarantined_ids.append(shard_id)
            else:
                accepted_ids.append(shard_id)
                total_w += Decimal(w_str)
            with localcontext() as ctx:
                ctx.prec = 34
                cm_dec = Decimal(c_mean.numerator) / Decimal(c_mean.denominator)
                dr_dec = Decimal(drift.numerator) / Decimal(drift.denominator)
            scores.append(
                ShardGateScore(
                    shard_id=shard_id,
                    sample_count=cnt,
                    crystal_mean_um=_quant12_dec(cm_dec),
                    drift_score=_quant12_dec(dr_dec),
                    raw_logit=_quant12_float(logit),
                    confidence_weight=w_str,
                    quarantined=is_q,
                    reason=reason,
                )
            )

        with localcontext() as ctx:
            ctx.prec = 34
            bm_str = _quant12_dec(Decimal(base_mean.numerator) / Decimal(base_mean.denominator))
            bs_str = _quant12_dec(Decimal(base_std.numerator) / Decimal(base_std.denominator))
        w_sum_str = _quant12_dec(total_w)
        digest = self._decision_digest(rev, bm_str, bs_str, scores)
        return GateDecision(
            rule_revision=rev,
            baseline_crystal_um=bm_str,
            baseline_crystal_std=bs_str,
            accepted_shards=tuple(accepted_ids),
            quarantined_shards=tuple(quarantined_ids),
            shard_scores=tuple(scores),
            weight_sum=w_sum_str,
            decision_digest=digest,
        )

    @staticmethod
    def _decision_digest(
        rule_revision: int,
        base_mean: str,
        base_std: str,
        scores: Sequence[ShardGateScore],
    ) -> str:
        """Compute deterministic SHA-256 digest of gate decision."""
        parts = [f"rev={rule_revision}", base_mean, base_std]
        for sc in scores:
            parts.append(
                f"{sc.shard_id}:{sc.sample_count}:{sc.crystal_mean_um}:{sc.drift_score}:{sc.confidence_weight}:{int(sc.quarantined)}"
            )
        return hashlib.sha256("|".join(parts).encode("ascii")).hexdigest()
