"""Exact fractions.Fraction shard reducer with lossless late-lot retraction."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import hashlib
from typing import Iterable, Sequence

from palm_stearin_batch.stearin_moment_norm.contracts import FEATURE_NAMES, NormalizedReading
from palm_stearin_batch.tower_shard_merge.contracts import (
    MergedTowerSummary,
    RetractionReceipt,
    ShardContribution,
)

_DIM = len(FEATURE_NAMES)
_QUANT_12 = Decimal("0.000000000001")
_ZERO_STR = "0.000000000000"


def _to_frac(value: str) -> Fraction:
    """Parse either a decimal string or a 'num/den' rational string into Fraction."""
    if "/" in value:
        return Fraction(value)
    return Fraction(Decimal(value))


def _frac_to_rational_str(val: Fraction) -> str:
    """Encode an exact Fraction losslessly as 'numerator/denominator'."""
    return f"{val.numerator}/{val.denominator}"


def _frac_to_quant12(val: Fraction) -> str:
    """Quantize an exact rational number to fixed 12-decimal readout."""
    with localcontext() as ctx:
        ctx.prec = 34
        dec = Decimal(val.numerator) / Decimal(val.denominator)
        q = dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        return _ZERO_STR if q == Decimal(0) else format(q, "f")


def _frac_sqrt_quant12(val: Fraction) -> str:
    """Quantize the square root of a non-negative rational value to 12 decimals."""
    if val <= 0:
        return _ZERO_STR
    with localcontext() as ctx:
        ctx.prec = 34
        dec = (Decimal(val.numerator) / Decimal(val.denominator)).sqrt()
        q = dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        return _ZERO_STR if q == Decimal(0) else format(q, "f")


class _ExactRegister:
    """Mutable exact rational accumulator for one lot or running tower total."""

    def __init__(self) -> None:
        self.count: int = 0
        self.feat_sum: list[Fraction] = [Fraction(0) for _ in range(_DIM)]
        self.feat_sq: list[Fraction] = [Fraction(0) for _ in range(_DIM)]
        self.target_sum: Fraction = Fraction(0)
        self.cross_sum: list[Fraction] = [Fraction(0) for _ in range(_DIM)]
        self.crystal_sum: Fraction = Fraction(0)
        self.crystal_sq: Fraction = Fraction(0)

    def add_contribution(self, contrib: ShardContribution, sign: int = 1) -> None:
        """Add or subtract a lossless ShardContribution in exact rational arithmetic."""
        self.count += sign * contrib.item_count
        for idx in range(_DIM):
            self.feat_sum[idx] += sign * _to_frac(contrib.feature_sums[idx])
            self.feat_sq[idx] += sign * _to_frac(contrib.feature_sq_sums[idx])
            self.cross_sum[idx] += sign * _to_frac(contrib.cross_sums[idx])
        self.target_sum += sign * _to_frac(contrib.target_sum)
        self.crystal_sum += sign * _to_frac(contrib.crystal_sum)
        self.crystal_sq += sign * _to_frac(contrib.crystal_sq_sum)


class TowerShardMerger:
    """Order- and partition-invariant exact rational reducer across crystallizer shards."""

    def __init__(self, initial_revision: int = 0) -> None:
        self._rule_revision = initial_revision
        self._total = _ExactRegister()
        self._lot_contributions: dict[str, ShardContribution] = {}
        self._retracted_lots: list[str] = []

    @property
    def rule_revision(self) -> int:
        """Return currently bound rule revision."""
        return self._rule_revision

    def sync_revision(self, new_revision: int) -> None:
        """Advance bound rule revision without discarding retained exact registers."""
        if new_revision < self._rule_revision:
            raise ValueError("Use reset_revision when rolling back to an earlier revision")
        self._rule_revision = new_revision

    def reset_revision(self, new_revision: int) -> None:
        """Clear all accumulated rational registers and bind to a rolled-back revision."""
        if new_revision < 0:
            raise ValueError("new_revision must be non-negative")
        self._rule_revision = new_revision
        self._total = _ExactRegister()
        self._lot_contributions.clear()
        self._retracted_lots.clear()

    def build_shard_contribution(
        self,
        shard_id: str,
        lot_key: str,
        readings: Iterable[NormalizedReading],
        rule_revision: int | None = None,
    ) -> ShardContribution:
        """Reduce a shard or micro-batch of normalized readings into exact rational sums."""
        rev = self._rule_revision if rule_revision is None else rule_revision
        reg = _ExactRegister()
        ids: list[str] = []
        for item in readings:
            if item.rule_revision != rev:
                raise ValueError(
                    f"NormalizedReading revision {item.rule_revision} does not match expected {rev}"
                )
            ids.append(item.reading_id)
            y_val = _to_frac(item.stearin_yield_pct)
            c_val = _to_frac(item.crystal_size_um)
            reg.count += 1
            reg.target_sum += y_val
            reg.crystal_sum += c_val
            reg.crystal_sq += c_val * c_val
            for idx in range(_DIM):
                x_val = _to_frac(item.z_features[idx])
                reg.feat_sum[idx] += x_val
                reg.feat_sq[idx] += x_val * x_val
                reg.cross_sum[idx] += x_val * y_val

        return ShardContribution(
            shard_id=shard_id,
            lot_key=lot_key,
            rule_revision=rev,
            item_count=reg.count,
            reading_ids=tuple(sorted(ids)),
            feature_sums=tuple(_frac_to_rational_str(v) for v in reg.feat_sum),
            feature_sq_sums=tuple(_frac_to_rational_str(v) for v in reg.feat_sq),
            target_sum=_frac_to_rational_str(reg.target_sum),
            cross_sums=tuple(_frac_to_rational_str(v) for v in reg.cross_sum),
            crystal_sum=_frac_to_rational_str(reg.crystal_sum),
            crystal_sq_sum=_frac_to_rational_str(reg.crystal_sq),
        )

    def merge_contributions(
        self,
        contributions: Sequence[ShardContribution],
        lot_key: str,
        rule_revision: int | None = None,
    ) -> ShardContribution:
        """Combine arbitrary shard contributions commutatively and associatively."""
        rev = self._rule_revision if rule_revision is None else rule_revision
        reg = _ExactRegister()
        ids: list[str] = []
        for contrib in contributions:
            if contrib.rule_revision != rev:
                raise ValueError(
                    f"ShardContribution revision {contrib.rule_revision} mismatches {rev}"
                )
            reg.add_contribution(contrib, sign=1)
            ids.extend(contrib.reading_ids)
        return ShardContribution(
            shard_id="merged",
            lot_key=lot_key,
            rule_revision=rev,
            item_count=reg.count,
            reading_ids=tuple(sorted(ids)),
            feature_sums=tuple(_frac_to_rational_str(v) for v in reg.feat_sum),
            feature_sq_sums=tuple(_frac_to_rational_str(v) for v in reg.feat_sq),
            target_sum=_frac_to_rational_str(reg.target_sum),
            cross_sums=tuple(_frac_to_rational_str(v) for v in reg.cross_sum),
            crystal_sum=_frac_to_rational_str(reg.crystal_sum),
            crystal_sq_sum=_frac_to_rational_str(reg.crystal_sq),
        )

    def accumulate_lot(
        self,
        lot_key: str,
        contributions: Sequence[ShardContribution],
        rule_revision: int | None = None,
    ) -> MergedTowerSummary:
        """Merge a lot's shard contributions and add them to running exact registers."""
        rev = self._rule_revision if rule_revision is None else rule_revision
        if rev != self._rule_revision:
            raise ValueError(
                f"Revision mismatch in TowerShardMerger: expected {self._rule_revision}, got {rev}"
            )
        if lot_key in self._lot_contributions:
            raise ValueError(f"Lot '{lot_key}' is already accumulated in active registers")
        merged = self.merge_contributions(contributions, lot_key=lot_key, rule_revision=rev)
        self._lot_contributions[lot_key] = merged
        self._total.add_contribution(merged, sign=1)
        return self.snapshot_summary()

    def retract_lot(self, lot_key: str) -> RetractionReceipt:
        """Subtract a previously accumulated lot with zero floating-point residual."""
        if lot_key not in self._lot_contributions:
            raise KeyError(f"Lot '{lot_key}' is not active in TowerShardMerger")
        contrib = self._lot_contributions.pop(lot_key)
        self._total.add_contribution(contrib, sign=-1)
        self._retracted_lots.append(lot_key)
        return RetractionReceipt(lot_key, contrib.item_count, self._rule_revision, self._total.count)

    def snapshot_summary(self) -> MergedTowerSummary:
        """Produce a deterministic 12-decimal readout of the current rational state."""
        active_lots = tuple(sorted(self._lot_contributions.keys()))
        retracted = tuple(sorted(set(self._retracted_lots)))
        n = self._total.count
        if n <= 0:
            means = tuple(_ZERO_STR for _ in range(_DIM))
            variances = tuple(_ZERO_STR for _ in range(_DIM))
            covs = tuple(_ZERO_STR for _ in range(_DIM))
            target_mean = _ZERO_STR
            crystal_mean = _ZERO_STR
            crystal_std = _ZERO_STR
        else:
            t_mean_frac = self._total.target_sum / n
            c_mean_frac = self._total.crystal_sum / n
            c_var_frac = max(Fraction(0), (self._total.crystal_sq / n) - (c_mean_frac * c_mean_frac))
            means_list: list[str] = []
            vars_list: list[str] = []
            covs_list: list[str] = []
            for idx in range(_DIM):
                m_f = self._total.feat_sum[idx] / n
                v_f = max(Fraction(0), (self._total.feat_sq[idx] / n) - (m_f * m_f))
                cov_f = (self._total.cross_sum[idx] / n) - (m_f * t_mean_frac)
                means_list.append(_frac_to_quant12(m_f))
                vars_list.append(_frac_to_quant12(v_f))
                covs_list.append(_frac_to_quant12(cov_f))
            means = tuple(means_list)
            variances = tuple(vars_list)
            covs = tuple(covs_list)
            target_mean = _frac_to_quant12(t_mean_frac)
            crystal_mean = _frac_to_quant12(c_mean_frac)
            crystal_std = _frac_sqrt_quant12(c_var_frac)

        digest = self._compute_digest(
            n, means, variances, target_mean, covs, crystal_mean, crystal_std
        )
        return MergedTowerSummary(
            rule_revision=self._rule_revision,
            active_lots=active_lots,
            retracted_lots=retracted,
            total_count=n,
            feature_means=means,
            feature_variances=variances,
            target_mean=target_mean,
            covariance_vector=covs,
            crystal_mean=crystal_mean,
            crystal_std=crystal_std,
            summary_digest=digest,
        )

    @staticmethod
    def _compute_digest(
        total_count: int,
        means: tuple[str, ...],
        variances: tuple[str, ...],
        target_mean: str,
        covs: tuple[str, ...],
        crystal_mean: str,
        crystal_std: str,
    ) -> str:
        """Hash quantized numerical statistics independently of lot split count."""
        payload = "|".join([str(total_count), *means, *variances, target_mean, *covs, crystal_mean, crystal_std])
        return hashlib.sha256(payload.encode("ascii")).hexdigest()
