"""Intake filtering, causal window enforcement, and deterministic shard partitioning."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable

from palm_stearin_batch.crystallizer_intake.contracts import (
    CanonicalSlurryFrame,
    IntakePolicy,
    IntakeRejection,
    SlurryReading,
)


def _reading_payload_signature(reading: SlurryReading) -> str:
    """Compute a stable SHA-256 fingerprint for one validated reading."""
    encoded = json.dumps(
        [
            reading.tower_code,
            reading.batch_slot,
            reading.reading_id,
            reading.event_ts,
            f"{reading.iodine_value:.12g}",
            f"{reading.jacket_delta_c:.12g}",
            f"{reading.agitation_rpm:.12g}",
            f"{reading.slurry_viscosity_cp:.12g}",
            f"{reading.stearin_yield_pct:.12g}",
            f"{reading.crystal_size_um:.12g}",
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_all_finite(reading: SlurryReading) -> bool:
    """Verify every numeric sensor channel is finite."""
    values = (
        reading.iodine_value,
        reading.jacket_delta_c,
        reading.agitation_rpm,
        reading.slurry_viscosity_cp,
        reading.stearin_yield_pct,
        reading.crystal_size_um,
    )
    return all(math.isfinite(val) for val in values)


class CrystallizerIntakeService:
    """Validates raw crystallizer slurry streams and produces canonical frames."""

    def __init__(self, default_policy: IntakePolicy | None = None) -> None:
        self._default_policy = default_policy or IntakePolicy()

    def ingest(
        self,
        readings: Iterable[SlurryReading],
        lot_key: str,
        policy: IntakePolicy | None = None,
    ) -> CanonicalSlurryFrame:
        """Filter, deduplicate, and canonically order a slurry lot."""
        active_policy = policy or self._default_policy
        if active_policy.shard_count < 1:
            raise ValueError("shard_count must be at least 1")

        valid_candidates: list[tuple[tuple[str, str, str], str, SlurryReading]] = []
        rejections: list[IntakeRejection] = []
        padded_count = 0
        future_leak_count = 0
        non_finite_count = 0
        allowed_set = set(active_policy.allowed_towers)

        for raw in readings:
            reading = (
                raw
                if raw.lot_key == lot_key
                else SlurryReading(
                    reading_id=raw.reading_id,
                    tower_code=raw.tower_code,
                    batch_slot=raw.batch_slot,
                    event_ts=raw.event_ts,
                    iodine_value=raw.iodine_value,
                    jacket_delta_c=raw.jacket_delta_c,
                    agitation_rpm=raw.agitation_rpm,
                    slurry_viscosity_cp=raw.slurry_viscosity_cp,
                    stearin_yield_pct=raw.stearin_yield_pct,
                    crystal_size_um=raw.crystal_size_um,
                    is_padding=raw.is_padding,
                    lot_key=lot_key,
                )
            )
            if reading.is_padding:
                padded_count += 1
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "drain_flush_padding")
                )
                continue

            if not _is_all_finite(reading):
                non_finite_count += 1
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "non_finite_sentinel")
                )
                continue

            if active_policy.causal_cutoff_ts is not None and reading.event_ts > active_policy.causal_cutoff_ts:
                future_leak_count += 1
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "causal_window_violation")
                )
                continue

            if allowed_set and reading.tower_code not in allowed_set:
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "tower_not_authorized")
                )
                continue

            if active_policy.reject_negative_viscosity and reading.slurry_viscosity_cp < 0.0:
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "negative_viscosity")
                )
                continue

            if not (active_policy.min_yield_pct <= reading.stearin_yield_pct <= active_policy.max_yield_pct):
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "yield_out_of_bounds")
                )
                continue

            valid_candidates.append(
                (reading.canonical_key(), _reading_payload_signature(reading), reading)
            )

        valid_candidates.sort(key=lambda item: (item[0], item[1]))
        deduped: list[SlurryReading] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for key, _sig, item in valid_candidates:
            if key in seen_keys:
                rejections.append(
                    IntakeRejection(item.reading_id, item.tower_code, "duplicate_canonical_key")
                )
                continue
            seen_keys.add(key)
            deduped.append(item)

        rejections.sort(key=lambda r: (r.tower_code, r.reading_id, r.reason))
        frame_digest = self.compute_frame_digest(lot_key, deduped)
        return CanonicalSlurryFrame(
            lot_key=lot_key,
            cutoff_ts=active_policy.causal_cutoff_ts,
            accepted=tuple(deduped),
            rejected=tuple(rejections),
            padded_count=padded_count,
            future_leak_count=future_leak_count,
            non_finite_count=non_finite_count,
            frame_digest=frame_digest,
        )

    def partition_shards(
        self,
        frame: CanonicalSlurryFrame,
        shard_count: int | None = None,
    ) -> dict[str, tuple[SlurryReading, ...]]:
        """Assign accepted readings to deterministic shards by canonical key hash."""
        count = shard_count if shard_count is not None else self._default_policy.shard_count
        if count < 1:
            raise ValueError("shard_count must be >= 1")
        buckets: dict[str, list[SlurryReading]] = {
            f"shard-{idx:02d}": [] for idx in range(count)
        }
        for reading in frame.accepted:
            key_bytes = "|".join(reading.canonical_key()).encode("utf-8")
            digest = hashlib.blake2b(key_bytes, digest_size=8).digest()
            shard_idx = int.from_bytes(digest, "big") % count
            buckets[f"shard-{shard_idx:02d}"].append(reading)
        return {
            shard_id: tuple(sorted(items, key=lambda r: r.canonical_key()))
            for shard_id, items in buckets.items()
        }

    def partition_readings(
        self,
        readings: Iterable[Any],
        shard_count: int,
    ) -> dict[str, tuple[Any, ...]]:
        """Hash-partition raw or normalized reading-like objects by canonical key.

        Every accepted type exposes ``canonical_key()``, so the same deterministic hash
        basis applies before and after normalization without needing a full frame.
        """
        if shard_count < 1:
            raise ValueError("shard_count must be >= 1")
        buckets: dict[str, list[Any]] = {
            f"shard-{idx:02d}": [] for idx in range(shard_count)
        }
        for reading in readings:
            key_bytes = "|".join(reading.canonical_key()).encode("utf-8")
            digest = hashlib.blake2b(key_bytes, digest_size=8).digest()
            shard_idx = int.from_bytes(digest, "big") % shard_count
            buckets[f"shard-{shard_idx:02d}"].append(reading)
        return {
            shard_id: tuple(sorted(items, key=lambda r: r.canonical_key()))
            for shard_id, items in buckets.items()
        }

    def slice_micro_batches(
        self,
        frame: CanonicalSlurryFrame,
        micro_batch_size: int,
    ) -> tuple[tuple[SlurryReading, ...], ...]:
        """Split a canonical frame into deterministic contiguous micro-batches."""
        if micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")
        accepted = frame.accepted
        if not accepted:
            return ()
        return tuple(
            accepted[offset : offset + micro_batch_size]
            for offset in range(0, len(accepted), micro_batch_size)
        )

    def ingest_stream(
        self,
        readings: Iterable[SlurryReading],
        lot_key: str,
        policy: IntakePolicy | None = None,
    ) -> CanonicalSlurryFrame:
        """Ingest a lazy iterable without retaining the caller's input container.

        Identical semantics to :meth:`ingest`, but readings are consumed lazily and only
        validated candidates are retained, so callers streaming rows out of a persistence
        ledger never hold the raw input sequence and the canonical frame at the same time.
        """
        active_policy = policy or self._default_policy
        if active_policy.shard_count < 1:
            raise ValueError("shard_count must be at least 1")

        valid_candidates: list[tuple[tuple[str, str, str], str, SlurryReading]] = []
        rejections: list[IntakeRejection] = []
        padded_count = 0
        future_leak_count = 0
        non_finite_count = 0
        allowed_set = set(active_policy.allowed_towers)

        for raw in readings:
            reading = (
                raw
                if raw.lot_key == lot_key
                else SlurryReading(
                    reading_id=raw.reading_id,
                    tower_code=raw.tower_code,
                    batch_slot=raw.batch_slot,
                    event_ts=raw.event_ts,
                    iodine_value=raw.iodine_value,
                    jacket_delta_c=raw.jacket_delta_c,
                    agitation_rpm=raw.agitation_rpm,
                    slurry_viscosity_cp=raw.slurry_viscosity_cp,
                    stearin_yield_pct=raw.stearin_yield_pct,
                    crystal_size_um=raw.crystal_size_um,
                    is_padding=raw.is_padding,
                    lot_key=lot_key,
                )
            )
            if reading.is_padding:
                padded_count += 1
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "drain_flush_padding")
                )
                continue

            if not _is_all_finite(reading):
                non_finite_count += 1
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "non_finite_sentinel")
                )
                continue

            if active_policy.causal_cutoff_ts is not None and reading.event_ts > active_policy.causal_cutoff_ts:
                future_leak_count += 1
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "causal_window_violation")
                )
                continue

            if allowed_set and reading.tower_code not in allowed_set:
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "tower_not_authorized")
                )
                continue

            if active_policy.reject_negative_viscosity and reading.slurry_viscosity_cp < 0.0:
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "negative_viscosity")
                )
                continue

            if not (active_policy.min_yield_pct <= reading.stearin_yield_pct <= active_policy.max_yield_pct):
                rejections.append(
                    IntakeRejection(reading.reading_id, reading.tower_code, "yield_out_of_bounds")
                )
                continue

            valid_candidates.append(
                (reading.canonical_key(), _reading_payload_signature(reading), reading)
            )

        valid_candidates.sort(key=lambda item: (item[0], item[1]))
        deduped: list[SlurryReading] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for key, _sig, item in valid_candidates:
            if key in seen_keys:
                rejections.append(
                    IntakeRejection(item.reading_id, item.tower_code, "duplicate_canonical_key")
                )
                continue
            seen_keys.add(key)
            deduped.append(item)

        rejections.sort(key=lambda r: (r.tower_code, r.reading_id, r.reason))
        frame_digest = self.compute_frame_digest(lot_key, deduped)
        return CanonicalSlurryFrame(
            lot_key=lot_key,
            cutoff_ts=active_policy.causal_cutoff_ts,
            accepted=tuple(deduped),
            rejected=tuple(rejections),
            padded_count=padded_count,
            future_leak_count=future_leak_count,
            non_finite_count=non_finite_count,
            frame_digest=frame_digest,
        )

    @staticmethod
    def compute_frame_digest(lot_key: str, readings: Iterable[SlurryReading]) -> str:
        """Build a stable SHA-256 digest over lot key and canonical sorted readings."""
        hasher = hashlib.sha256()
        hasher.update(lot_key.encode("utf-8"))
        for reading in readings:
            hasher.update(b"|")
            hasher.update(_reading_payload_signature(reading).encode("ascii"))
        return hasher.hexdigest()

    def frame_from_filtered(
        self,
        readings: Iterable[SlurryReading],
        lot_key: str,
        cutoff_ts: int | None,
    ) -> CanonicalSlurryFrame:
        """Assemble a canonical frame from readings already filtered at fragment staging.

        Padding, non-finite sentinels, and post-cutoff samples were removed when each
        fragment was staged, so this path only sorts, deduplicates canonical keys, and hashes.
        A supplied list is sorted and deduplicated in place and ownership transferred to the
        frame, so the resumable finalization path keeps exactly one raw-reading collection.
        """
        if isinstance(readings, list):
            readings.sort(key=lambda r: (r.canonical_key(), _reading_payload_signature(r)))
            ordered = readings
        else:
            ordered = sorted(readings, key=lambda r: (r.canonical_key(), _reading_payload_signature(r)))
        # Deduplicate in place: compact the unique prefix into the same list, then drop the
        # tail so exactly one raw-reading collection survives into the frame.
        seen_keys: set[tuple[str, str, str]] = set()
        write_idx = 0
        for item in ordered:
            key = item.canonical_key()
            if key in seen_keys:
                continue
            seen_keys.add(key)
            ordered[write_idx] = item
            write_idx += 1
        del ordered[write_idx:]
        frame_digest = self.compute_frame_digest(lot_key, ordered)
        return CanonicalSlurryFrame(
            lot_key=lot_key,
            cutoff_ts=cutoff_ts,
            accepted=tuple(ordered),
            rejected=(),
            padded_count=0,
            future_leak_count=0,
            non_finite_count=0,
            frame_digest=frame_digest,
        )

    def frame_from_paged_tuples(
        self,
        page_fetcher: Any,
        row_to_reading: Any,
        lot_key: str,
        cutoff_ts: int | None,
        page_size: int = 128,
    ) -> CanonicalSlurryFrame:
        """Assemble a canonical frame by pulling storage pages and converting rows in place.

        Each page is fetched, converted to SlurryReading objects, and released before the
        next page is requested, so storage tuple rows never coexist with the full reading
        set. The single accumulated list is handed to :meth:`frame_from_filtered`, which
        sorts it in place; no duplicate raw-reading collection is retained.
        """
        collected: list[SlurryReading] = []
        offset = 0
        while True:
            page = page_fetcher(lot_key, page_size, offset)
            if not page:
                break
            for row in page:
                collected.append(row_to_reading(row, lot_key))
            if len(page) < page_size:
                break
            offset += page_size
        return self.frame_from_filtered(collected, lot_key=lot_key, cutoff_ts=cutoff_ts)
