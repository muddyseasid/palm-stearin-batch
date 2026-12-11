"""Median-anchored shift-invariant feature normalizer with exact rational centering."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import hashlib
from typing import Iterable, Sequence

from palm_stearin_batch.crystallizer_intake.contracts import SlurryReading
from palm_stearin_batch.stearin_moment_norm.contracts import (
    FEATURE_NAMES,
    NormalizationResult,
    NormalizedReading,
    StratumStats,
)

_QUANT_12 = Decimal("0.000000000001")
_ZERO_STR = "0.000000000000"
_ONE_STR = "1.000000000000"


def _float_to_fraction(value: float) -> Fraction:
    """Convert a finite float into an exact decimal-parsed Fraction."""
    return Fraction(Decimal(repr(value)))


def _fraction_to_decimal_str(value: Fraction) -> str:
    """Quantize an exact rational value to 12 decimal places with half-even rounding."""
    with localcontext() as ctx:
        ctx.prec = 34
        dec_val = Decimal(value.numerator) / Decimal(value.denominator)
        quantized = dec_val.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        if quantized == Decimal(0):
            return _ZERO_STR
        return format(quantized, "f")


def _fraction_sqrt_decimal(value: Fraction) -> Decimal:
    """Compute a high-precision Decimal square root of a non-negative Fraction."""
    if value <= 0:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = 34
        return (Decimal(value.numerator) / Decimal(value.denominator)).sqrt()


def _exact_median(values: Sequence[Fraction]) -> Fraction:
    """Return the exact rational median of a non-empty sequence."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


class StearinMomentNormalizer:
    """Computes offset-invariant z-scores anchored at exact feature medians."""

    def __init__(self, initial_revision: int = 0) -> None:
        self._rule_revision = initial_revision
        self._cached_stats: dict[str, StratumStats] = {}

    @property
    def rule_revision(self) -> int:
        """Return currently active rule revision."""
        return self._rule_revision

    def cached_strata(self) -> dict[str, StratumStats]:
        """Return shallow copy of cached stratum statistics."""
        return dict(self._cached_stats)

    def reset_for_revision(self, new_revision: int) -> None:
        """Drop all cached stratum moments and bind normalizer to a new revision."""
        if new_revision < 0:
            raise ValueError("new_revision must be non-negative")
        self._rule_revision = new_revision
        self._cached_stats.clear()

    def fit_stratum(
        self,
        stratum_key: str,
        readings: Sequence[SlurryReading],
        rule_revision: int | None = None,
    ) -> StratumStats:
        """Estimate exact median location and shifted RMS spread for one stratum."""
        rev = self._rule_revision if rule_revision is None else rule_revision
        if rev != self._rule_revision:
            raise ValueError(
                f"Revision mismatch in normalizer: expected {self._rule_revision}, got {rev}"
            )
        dim = len(FEATURE_NAMES)
        if not readings:
            empty_stats = StratumStats(
                stratum_key=stratum_key,
                rule_revision=rev,
                count=0,
                medians=tuple(_ZERO_STR for _ in range(dim)),
                scales=tuple(_ONE_STR for _ in range(dim)),
                zero_spread_flags=tuple(True for _ in range(dim)),
                is_empty=True,
            )
            self._cached_stats[stratum_key] = empty_stats
            return empty_stats

        columns: list[list[Fraction]] = [[] for _ in range(dim)]
        for reading in readings:
            feats = reading.feature_tuple()
            for idx in range(dim):
                columns[idx].append(_float_to_fraction(feats[idx]))

        medians_out: list[str] = []
        scales_out: list[str] = []
        zero_flags: list[bool] = []
        count = len(readings)

        for col in columns:
            med = _exact_median(col)
            # Subtract exact median before squaring to prevent catastrophic cancellation.
            shifted_sq = sum((val - med) * (val - med) for val in col) / count
            spread_dec = _fraction_sqrt_decimal(shifted_sq)
            medians_out.append(_fraction_to_decimal_str(med))
            if spread_dec == Decimal(0):
                scales_out.append(_ONE_STR)
                zero_flags.append(True)
            else:
                with localcontext() as ctx:
                    ctx.prec = 34
                    scales_out.append(format(spread_dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN), "f"))
                zero_flags.append(False)

        stats = StratumStats(
            stratum_key=stratum_key,
            rule_revision=rev,
            count=count,
            medians=tuple(medians_out),
            scales=tuple(scales_out),
            zero_spread_flags=tuple(zero_flags),
            is_empty=False,
        )
        self._cached_stats[stratum_key] = stats
        return stats

    def transform_reading(
        self,
        reading: SlurryReading,
        stats: StratumStats,
    ) -> NormalizedReading:
        """Transform a single reading against previously fitted stratum stats."""
        if stats.rule_revision != self._rule_revision:
            raise ValueError(
                f"Stale stratum stats revision {stats.rule_revision} for active revision {self._rule_revision}"
            )
        z_out: list[str] = []
        feats = reading.feature_tuple()
        with localcontext() as ctx:
            ctx.prec = 34
            for idx, raw_val in enumerate(feats):
                if stats.is_empty or stats.zero_spread_flags[idx]:
                    z_out.append(_ZERO_STR)
                    continue
                med_frac = Fraction(Decimal(stats.medians[idx]))
                scale_dec = Decimal(stats.scales[idx])
                diff_frac = _float_to_fraction(raw_val) - med_frac
                diff_dec = Decimal(diff_frac.numerator) / Decimal(diff_frac.denominator)
                z_val = (diff_dec / scale_dec).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
                z_out.append(_ZERO_STR if z_val == Decimal(0) else format(z_val, "f"))

        return NormalizedReading(
            reading_id=reading.reading_id,
            tower_code=reading.tower_code,
            batch_slot=reading.batch_slot,
            lot_key=reading.lot_key,
            rule_revision=self._rule_revision,
            event_ts=reading.event_ts,
            z_features=tuple(z_out),
            stearin_yield_pct=_fraction_to_decimal_str(_float_to_fraction(reading.stearin_yield_pct)),
            crystal_size_um=_fraction_to_decimal_str(_float_to_fraction(reading.crystal_size_um)),
        )

    def fit_and_transform(
        self,
        readings: Iterable[SlurryReading],
        rule_revision: int | None = None,
        stratify_by_slot: bool = False,
        consume_input: bool = False,
    ) -> NormalizationResult:
        """Fit exact median-anchored moments and normalize all readings deterministically.

        When ``consume_input`` is True and a list is supplied, it is sorted in place and
        treated as owned by this method, avoiding a duplicate list during large-lot
        finalization while preserving identical outputs.
        """
        rev = self._rule_revision if rule_revision is None else rule_revision
        if rev != self._rule_revision:
            raise ValueError(
                f"Revision mismatch in fit_and_transform: expected {self._rule_revision}, got {rev}"
            )
        if consume_input and isinstance(readings, list):
            readings.sort(key=lambda r: r.canonical_key())
            ordered = readings
        else:
            ordered = sorted(readings, key=lambda r: r.canonical_key())
        grouped: dict[str, list[SlurryReading]] = {}
        if not ordered:
            empty = self.fit_stratum("global", (), rule_revision=rev)
            return NormalizationResult(
                rule_revision=rev,
                stats_by_stratum={"global": empty},
                normalized=(),
                digest=self._digest_normalized(rev, ()),
            )

        for item in ordered:
            key = item.batch_slot if stratify_by_slot else "global"
            grouped.setdefault(key, []).append(item)

        stats_map: dict[str, StratumStats] = {}
        for key in sorted(grouped):
            stats_map[key] = self.fit_stratum(key, grouped[key], rule_revision=rev)
        # Stratum moments are captured; the grouped raw-reading references can be released so
        # the transform peak holds the raw ordered list plus only the emerging normalized set.
        grouped.clear()

        if consume_input and isinstance(ordered, list):
            # Reuse the same backing list: replace each raw SlurryReading in place with its
            # NormalizedReading, so raw and normalized per-reading objects never coexist as
            # two full collections during large-lot finalization.
            for idx, item in enumerate(ordered):
                ordered[idx] = self.transform_reading(
                    item,
                    stats_map[item.batch_slot if stratify_by_slot else "global"],
                )
            normalized_tuple = tuple(ordered)
            del ordered
        else:
            normalized_list = [
                self.transform_reading(
                    item,
                    stats_map[item.batch_slot if stratify_by_slot else "global"],
                )
                for item in ordered
            ]
            normalized_tuple = tuple(normalized_list)
            del normalized_list
        return NormalizationResult(
            rule_revision=rev,
            stats_by_stratum=stats_map,
            normalized=normalized_tuple,
            digest=self._digest_normalized(rev, normalized_tuple),
        )

    @staticmethod
    def _digest_normalized(rule_revision: int, items: Sequence[NormalizedReading]) -> str:
        """Compute deterministic SHA-256 digest of normalized outputs."""
        hasher = hashlib.sha256()
        hasher.update(f"rev={rule_revision}".encode("ascii"))
        for item in items:
            row = "|".join(
                [
                    item.tower_code,
                    item.batch_slot,
                    item.reading_id,
                    *item.z_features,
                    item.stearin_yield_pct,
                    item.crystal_size_um,
                ]
            )
            hasher.update(b";")
            hasher.update(row.encode("utf-8"))
        return hasher.hexdigest()
