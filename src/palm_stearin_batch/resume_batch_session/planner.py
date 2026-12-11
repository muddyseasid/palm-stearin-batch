"""Pure deterministic batch planning for resumable crystallizer reporting.

The planner never performs I/O and never depends on fragment arrival order. It decides how
a lot's canonical readings are spread across fragments and shards using only the canonical
key ``(tower_code, batch_slot, reading_id)`` and a stable BLAKE2b hash, which is the same
hash basis already used by ``CrystallizerIntakeService.partition_shards``.

Design rationale returned in the plan doubles as the booking evidence ("入账依据"):
fragment framing is a transport concern, while every numerical statistic is rebuilt from
the canonical frame at finalization, so per-fragment boundaries cannot bias tower yields.
"""

from __future__ import annotations

import hashlib

from palm_stearin_batch.crystallizer_intake import SlurryReading
from palm_stearin_batch.resume_batch_session.contracts import (
    DEFAULT_TARGET_FRAGMENT_SIZE,
    PARTITION_BASIS_CANONICAL_HASH,
    FragmentAssignment,
    SessionPlan,
)


def canonical_key_hash(canonical_key: tuple[str, str, str]) -> int:
    """Return the stable 64-bit BLAKE2b integer hash of a canonical reading key."""
    key_bytes = "|".join(canonical_key).encode("utf-8")
    digest = hashlib.blake2b(key_bytes, digest_size=8).digest()
    return int.from_bytes(digest, "big")


class ResumeBatchPlanner:
    """Deterministically maps canonical readings to system-selected fragments and shards."""

    def __init__(
        self,
        target_fragment_size: int = DEFAULT_TARGET_FRAGMENT_SIZE,
        shard_count: int = 3,
    ) -> None:
        if target_fragment_size < 1:
            raise ValueError("target_fragment_size must be >= 1")
        if shard_count < 1:
            raise ValueError("shard_count must be >= 1")
        self._target_fragment_size = target_fragment_size
        self._shard_count = shard_count

    @property
    def target_fragment_size(self) -> int:
        return self._target_fragment_size

    @property
    def shard_count(self) -> int:
        return self._shard_count

    def decide_fragment_count(self, expected_item_count: int) -> int:
        """Choose fragment count from expected volume and the bounded fragment-size cap."""
        if expected_item_count < 1:
            return 1
        full, remainder = divmod(expected_item_count, self._target_fragment_size)
        return max(1, full + (1 if remainder else 0))

    def shard_for_key(self, canonical_key: tuple[str, str, str]) -> str:
        """Return the canonical hash shard identifier identical to intake partitioning."""
        shard_idx = canonical_key_hash(canonical_key) % self._shard_count
        return f"shard-{shard_idx:02d}"

    def fragment_for_key(
        self,
        canonical_key: tuple[str, str, str],
        fragment_count: int,
    ) -> int:
        """Assign a reading to a fragment via an independent deterministic hash domain."""
        key_bytes = ("fragment|".encode("utf-8") + "|".join(canonical_key).encode("utf-8"))
        digest = hashlib.blake2b(key_bytes, digest_size=8).digest()
        return int.from_bytes(digest, "big") % max(1, fragment_count)

    def plan(
        self,
        lot_key: str,
        readings: list[SlurryReading],
        expected_item_count: int | None = None,
    ) -> SessionPlan:
        """Produce the system-selected deterministic plan for one lot.

        ``readings`` are only used to enumerate canonical keys; filtering and acceptance are
        handled separately by the intake service. When the expected count is unknown the
        current reading volume is used and the fragment count stays valid as more fragments
        arrive (fragment indices are content-addressed, not position-addressed).
        """
        expected = expected_item_count if expected_item_count is not None else len(readings)
        fragment_count = self.decide_fragment_count(max(1, expected))
        assignments: list[FragmentAssignment] = []
        for reading in sorted(readings, key=lambda r: r.canonical_key()):
            key = reading.canonical_key()
            assignments.append(
                FragmentAssignment(
                    canonical_key=key,
                    fragment_index=self.fragment_for_key(key, fragment_count),
                    shard_id=self.shard_for_key(key),
                )
            )
        rationale = (
            "system-determined deterministic partitioning: fragment_index and shard_id are "
            "derived solely from the canonical key hash, so interrupted retries and shuffled "
            "fragments converge on the same canonical frame; per-tower sufficient statistics "
            "are reduced in exact fractions.Fraction only after the whole lot is reassembled, "
            "keeping booking yields identical to the whole-batch path"
        )
        return SessionPlan(
            lot_key=lot_key,
            expected_item_count=expected,
            fragment_count=fragment_count,
            target_fragment_size=self._target_fragment_size,
            shard_count=self._shard_count,
            partition_basis=PARTITION_BASIS_CANONICAL_HASH,
            rationale=rationale,
            assignments=tuple(assignments),
        )

    def group_by_fragment(
        self,
        readings: list[SlurryReading],
        fragment_count: int,
    ) -> dict[int, list[SlurryReading]]:
        """Split readings into the fragment buckets they would be submitted under."""
        buckets: dict[int, list[SlurryReading]] = {idx: [] for idx in range(max(1, fragment_count))}
        for reading in readings:
            idx = self.fragment_for_key(reading.canonical_key(), fragment_count)
            buckets[idx].append(reading)
        return buckets
