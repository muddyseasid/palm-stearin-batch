"""End-to-end crystallizer pipeline coordinating revision fencing and rollback."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
from pathlib import Path
from typing import Any, Callable, Iterable

from palm_stearin_batch.crystallizer_intake import (
    CanonicalSlurryFrame,
    CrystallizerIntakeService,
    IntakePolicy,
    SlurryReading,
)
from palm_stearin_batch.fraction_grad_sched import (
    FractionGradScheduler,
    ScheduleConfig,
    WeightSnapshot,
)
from palm_stearin_batch.olein_outlier_gate import GatePolicy, OleinOutlierGate
from palm_stearin_batch.palm_version_store import (
    IdempotencyMismatchError,
    PalmVersionStore,
    RevisionConflictError,
)
from palm_stearin_batch.stearin_moment_norm import StearinMomentNormalizer
from palm_stearin_batch.tower_shard_merge import TowerShardMerger


@dataclass(frozen=True)
class FrameBookingMeta:
    """Lightweight booking metadata retained after a streamed frame is released."""

    frame_digest: str
    accepted_count: int
    rejected_count: int
    tower_codes: tuple[str, ...]
    tower_accepted_counts: dict[str, int]

    @classmethod
    def from_frame(cls, frame: "CanonicalSlurryFrame") -> "FrameBookingMeta":
        counts: dict[str, int] = {}
        for reading in frame.accepted:
            counts[reading.tower_code] = counts.get(reading.tower_code, 0) + 1
        return cls(
            frame_digest=frame.frame_digest,
            accepted_count=len(frame.accepted),
            rejected_count=len(frame.rejected),
            tower_codes=tuple(sorted(counts)),
            tower_accepted_counts=dict(sorted(counts.items())),
        )


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime configuration loaded from defaults.json or caller overrides."""

    db_path: str = ":memory:"
    shard_count: int = 3
    micro_batch_size: int = 4
    drift_z_limit: str = "3.0"
    temperature: str = "1.0"
    base_lr: str = "0.05"
    momentum: str = "0.80"
    decay_factor: str = "0.90"
    decay_every_steps: int = 2
    coord_clip: str = "2.5"
    norm_clip: str = "4.0"
    l2_penalty: str = "0.01"

    @classmethod
    def from_json_file(cls, path: str | Path) -> "PipelineConfig":
        """Load pipeline defaults from a JSON configuration file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            db_path=str(raw.get("db_path", ":memory:")),
            shard_count=int(raw.get("shard_count", 3)),
            micro_batch_size=int(raw.get("micro_batch_size", 4)),
            drift_z_limit=str(raw.get("drift_z_limit", "3.0")),
            temperature=str(raw.get("temperature", "1.0")),
            base_lr=str(raw.get("base_lr", "0.05")),
            momentum=str(raw.get("momentum", "0.80")),
            decay_factor=str(raw.get("decay_factor", "0.90")),
            decay_every_steps=int(raw.get("decay_every_steps", 2)),
            coord_clip=str(raw.get("coord_clip", "2.5")),
            norm_clip=str(raw.get("norm_clip", "4.0")),
            l2_penalty=str(raw.get("l2_penalty", "0.01")),
        )


class PalmStearinPipeline:
    """Orchestrates intake, normalization, rational merging, gating, gradients, and WAL store."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        self._store = PalmVersionStore(db_path=self._config.db_path)
        active_rev = self._store.active_revision()
        self._intake = CrystallizerIntakeService(
            IntakePolicy(shard_count=self._config.shard_count)
        )
        self._normalizer = StearinMomentNormalizer(initial_revision=active_rev)
        self._merger = TowerShardMerger(initial_revision=active_rev)
        self._scheduler = FractionGradScheduler(
            config=ScheduleConfig(
                base_lr=self._config.base_lr,
                momentum=self._config.momentum,
                decay_factor=self._config.decay_factor,
                decay_every_steps=self._config.decay_every_steps,
                coord_clip=self._config.coord_clip,
                norm_clip=self._config.norm_clip,
                l2_penalty=self._config.l2_penalty,
            ),
            initial_revision=active_rev,
        )
        self._gate = OleinOutlierGate(
            GatePolicy(
                rule_revision=active_rev,
                drift_z_limit=self._config.drift_z_limit,
                temperature=self._config.temperature,
            )
        )
        self._last_gate_digest = "genesis"

    @property
    def active_revision(self) -> int:
        """Return currently active rule revision from the version store."""
        return self._store.active_revision()

    @property
    def version_store(self) -> PalmVersionStore:
        """Expose the WAL ledger for sub-orchestrators (e.g. resume batch sessions)."""
        return self._store

    @property
    def intake_service(self) -> CrystallizerIntakeService:
        """Expose the canonical intake service shared by every commit path."""
        return self._intake

    @property
    def configured_shard_count(self) -> int:
        """Return the pipeline-wide deterministic shard count."""
        return self._config.shard_count

    def close(self) -> None:
        """Close the backing SQLite WAL ledger."""
        self._store.close()

    def commit_slurry_lot(
        self,
        raw_readings: Iterable[SlurryReading | dict[str, Any]],
        lot_key: str,
        expected_revision: int | None = None,
        cutoff_ts: int | None = None,
        micro_batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Process and atomically commit one crystallizer slurry lot."""
        parsed = [
            r if isinstance(r, SlurryReading) else SlurryReading.from_dict(r, default_lot=lot_key)
            for r in raw_readings
        ]
        policy = IntakePolicy(
            causal_cutoff_ts=cutoff_ts,
            shard_count=self._config.shard_count,
        )
        frame = self._intake.ingest(parsed, lot_key=lot_key, policy=policy)

        existing = self._store.get_receipt(lot_key)
        if existing is not None and existing.status == "committed":
            if existing.payload_digest != frame.frame_digest:
                raise IdempotencyMismatchError(
                    f"Lot '{lot_key}' replay digest mismatch against committed ledger receipt"
                )
            return {
                "lot_key": lot_key,
                "status": "idempotent_replay",
                "idempotent_replay": True,
                "rule_revision": existing.rule_revision,
                "epoch_id": existing.epoch_id,
                "accepted_count": len(frame.accepted),
                "rejected_count": len(frame.rejected),
                "summary": self._merger.snapshot_summary().to_dict(),
                "weights": self._scheduler.snapshot().to_dict(),
            }

        return self._commit_canonical_frame(
            frame=frame,
            lot_key=lot_key,
            expected_revision=expected_revision,
            micro_batch_size=micro_batch_size,
        )

    def commit_canonical_frame(
        self,
        frame: "CanonicalSlurryFrame",
        lot_key: str,
        expected_revision: int | None = None,
        micro_batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Commit an already validated canonical frame through the standard numerical path.

        This is the single entry point shared by whole-batch commits and resumable shard
        finalization. Because the frame was produced by the same intake rules, the booked
        yield is independent of whether readings arrived in one batch or many fragments.
        """
        return self._commit_frame_factory(
            frame_factory=lambda: frame,
            lot_key=lot_key,
            expected_revision=expected_revision,
            micro_batch_size=micro_batch_size,
        )

    def commit_paged_tuples(
        self,
        page_fetcher: Callable[[str, int, int], tuple[tuple[Any, ...], ...]],
        row_to_reading: Callable[[tuple[Any, ...], str], SlurryReading],
        lot_key: str,
        cutoff_ts: int | None,
        expected_revision: int | None = None,
        micro_batch_size: int | None = None,
    ) -> tuple[dict[str, Any], "FrameBookingMeta"]:
        """Book a resumable lot by pulling storage pages with no cross-pipeline row retention."""
        meta_holder: dict[str, FrameBookingMeta] = {}

        def factory() -> CanonicalSlurryFrame:
            frame = self._intake.frame_from_paged_tuples(
                page_fetcher=page_fetcher,
                row_to_reading=row_to_reading,
                lot_key=lot_key,
                cutoff_ts=cutoff_ts,
            )
            meta_holder["meta"] = FrameBookingMeta.from_frame(frame)
            return frame

        result = self._commit_frame_factory(
            frame_factory=factory,
            lot_key=lot_key,
            expected_revision=expected_revision,
            micro_batch_size=micro_batch_size,
        )
        return result, meta_holder["meta"]

    def _commit_frame_factory(
        self,
        frame_factory: Callable[[], "CanonicalSlurryFrame"],
        lot_key: str,
        expected_revision: int | None = None,
        micro_batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Build the frame via factory and run the shared revision-fenced numerical path.

        The frame is consumed eagerly: its accepted tuple is converted into an owned list and
        every frame reference (including the factory closure's) is dropped and collected
        before normalization, so the fit peak holds only one raw-reading collection.
        """
        frame = frame_factory()
        existing = self._store.get_receipt(lot_key)
        if existing is not None and existing.status == "committed":
            if existing.payload_digest != frame.frame_digest:
                raise IdempotencyMismatchError(
                    f"Lot '{lot_key}' replay digest mismatch against committed ledger receipt"
                )
            replay = {
                "lot_key": lot_key,
                "status": "idempotent_replay",
                "idempotent_replay": True,
                "rule_revision": existing.rule_revision,
                "epoch_id": existing.epoch_id,
                "accepted_count": len(frame.accepted),
                "rejected_count": len(frame.rejected),
                "summary": self._merger.snapshot_summary().to_dict(),
                "weights": self._scheduler.snapshot().to_dict(),
            }
            del frame
            return replay

        # Move the accepted readings out of the immutable frame tuple into an owned list and
        # capture all scalars, then drop the frame and force collection before the fit peak.
        frame_digest = frame.frame_digest
        rejected_count = len(frame.rejected)
        padded_count = frame.padded_count
        future_leak_count = frame.future_leak_count
        accepted_readings = list(frame.accepted)
        accepted_count = len(accepted_readings)
        del frame
        gc.collect()
        return self._commit_accepted_readings(
            accepted_readings=accepted_readings,
            lot_key=lot_key,
            active_revision=self._store.active_revision(),
            expected_revision=expected_revision,
            micro_batch_size=micro_batch_size,
            frame_digest=frame_digest,
            accepted_count=accepted_count,
            rejected_count=rejected_count,
            padded_count=padded_count,
            future_leak_count=future_leak_count,
        )

    def _commit_canonical_frame(
        self,
        frame: "CanonicalSlurryFrame",
        lot_key: str,
        expected_revision: int | None = None,
        micro_batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Take ownership of a frame's readings and run the shared numerical commit core."""
        active_rev = self._store.active_revision()
        exp_rev = active_rev if expected_revision is None else expected_revision
        if exp_rev != active_rev:
            raise RevisionConflictError(
                f"Expected revision {exp_rev} conflicts with active revision {active_rev}"
            )
        accepted_readings = list(frame.accepted)
        scalars = dict(
            frame_digest=frame.frame_digest,
            accepted_count=len(frame.accepted),
            rejected_count=len(frame.rejected),
            padded_count=frame.padded_count,
            future_leak_count=frame.future_leak_count,
        )
        del frame
        gc.collect()
        return self._commit_accepted_readings(
            accepted_readings=accepted_readings,
            lot_key=lot_key,
            active_revision=active_rev,
            expected_revision=expected_revision,
            micro_batch_size=micro_batch_size,
            **scalars,
        )

    def _commit_accepted_readings(
        self,
        accepted_readings: list[SlurryReading],
        lot_key: str,
        active_revision: int,
        expected_revision: int | None,
        micro_batch_size: int | None,
        frame_digest: str,
        accepted_count: int,
        rejected_count: int,
        padded_count: int,
        future_leak_count: int,
    ) -> dict[str, Any]:
        """Run normalization, gate, exact rational merge, gradients, and WAL commit."""
        active_rev = active_revision
        exp_rev = active_rev if expected_revision is None else expected_revision
        if exp_rev != active_rev:
            raise RevisionConflictError(
                f"Expected revision {exp_rev} conflicts with active revision {active_rev}"
            )

        norm_result = self._normalizer.fit_and_transform(
            accepted_readings, rule_revision=active_rev, consume_input=True
        )
        # Raw readings are no longer needed once normalized outputs exist.
        del accepted_readings
        gc.collect()
        # Partition the normalized readings directly; the resulting shards own the only
        # per-reading representation, so no parallel lookup dict or duplicate list is retained.
        norm_shards = self._intake.partition_readings(
            norm_result.normalized,
            shard_count=self._config.shard_count,
        )
        del norm_result
        gc.collect()
        gate_decision = self._gate.evaluate(norm_shards, summary=None, rule_revision=active_rev)

        accepted_shard_set = set(gate_decision.accepted_shards)
        contribs = [
            self._merger.build_shard_contribution(sid, lot_key, items, rule_revision=active_rev)
            for sid, items in sorted(norm_shards.items())
            if sid in accepted_shard_set and items
        ]
        summary = self._merger.accumulate_lot(lot_key, contribs, rule_revision=active_rev)

        accepted_norm = [
            item
            for sid in sorted(gate_decision.accepted_shards)
            for item in norm_shards.get(sid, ())
        ]
        del norm_shards
        mb_size = micro_batch_size or self._config.micro_batch_size
        for offset in range(0, len(accepted_norm), max(1, mb_size)):
            self._scheduler.stage_micro_batch(
                accepted_norm[offset : offset + max(1, mb_size)],
                lot_key=lot_key,
                rule_revision=active_rev,
            )
        del accepted_norm
        weight_snap = self._scheduler.apply_staged_step(rule_revision=active_rev)
        self._gate.update_baseline(summary, rule_revision=active_rev)

        commit_res = self._store.commit_lot(
            lot_key=lot_key,
            payload_digest=frame_digest,
            item_count=accepted_count,
            expected_revision=exp_rev,
            summary_digest=summary.summary_digest,
            weights_json=json.dumps(weight_snap.to_dict()),
            gate_digest=gate_decision.decision_digest,
        )
        new_rev = commit_res.rule_revision
        self._normalizer.reset_for_revision(new_rev)
        self._merger.sync_revision(new_rev)
        self._scheduler.sync_revision(new_rev)
        self._gate.sync_revision(new_rev)
        self._last_gate_digest = gate_decision.decision_digest

        return {
            "lot_key": lot_key,
            "status": commit_res.status,
            "idempotent_replay": commit_res.idempotent_replay,
            "rule_revision": new_rev,
            "epoch_id": commit_res.epoch_id,
            "accepted_count": accepted_count,
            "rejected_count": rejected_count,
            "padded_count": padded_count,
            "future_leak_count": future_leak_count,
            "gate": gate_decision.to_dict(),
            "summary": self._merger.snapshot_summary().to_dict(),
            "weights": self._scheduler.snapshot().to_dict(),
        }

    def retract_slurry_lot(self, lot_key: str, reason: str = "late_lab_reassay") -> dict[str, Any]:
        """Subtract a previously committed lot from exact rational totals and record in WAL."""
        active_rev = self._store.active_revision()
        receipt = self._merger.retract_lot(lot_key)
        summary = self._merger.snapshot_summary()
        weights = self._scheduler.snapshot()
        epoch = self._store.retract_lot(
            lot_key=lot_key,
            expected_revision=active_rev,
            reason=reason,
            updated_summary_digest=summary.summary_digest,
            updated_weights_json=json.dumps(weights.to_dict()),
            gate_digest=self._last_gate_digest,
        )
        new_rev = epoch.rule_revision
        self._normalizer.reset_for_revision(new_rev)
        self._merger.sync_revision(new_rev)
        self._scheduler.sync_revision(new_rev)
        self._gate.sync_revision(new_rev)
        return {
            "lot_key": lot_key,
            "removed_count": receipt.removed_count,
            "new_rule_revision": new_rev,
            "remaining_count": receipt.new_total_count,
            "summary": self._merger.snapshot_summary().to_dict(),
        }

    def rollback_rule_revision(self, target_revision: int) -> dict[str, Any]:
        """Roll back ledger to target_revision and atomically fence all downstream modules."""
        rb = self._store.rollback_to_revision(target_revision)
        self._normalizer.reset_for_revision(rb.target_revision)
        self._merger.reset_revision(rb.target_revision)
        restored_weights: WeightSnapshot | None = None
        parsed = json.loads(rb.restored_weights_json)
        if parsed:
            restored_weights = WeightSnapshot.from_dict(parsed)
        restored_snap = self._scheduler.rollback_to_revision(
            rb.target_revision,
            restored_snapshot=restored_weights,
        )
        self._gate.reset_for_revision(
            GatePolicy(
                rule_revision=rb.target_revision,
                drift_z_limit=self._config.drift_z_limit,
                temperature=self._config.temperature,
            )
        )
        self._last_gate_digest = "rolled_back"
        return {
            "previous_revision": rb.previous_revision,
            "target_revision": rb.target_revision,
            "restored_epoch_id": rb.restored_epoch_id,
            "invalidated_lots": list(rb.invalidated_lots),
            "staged_buffer_flushed": self._scheduler.staged_count == 0,
            "weights": restored_snap.to_dict(),
        }

    def snapshot(self) -> dict[str, Any]:
        """Return unified observability snapshot across store, merger, scheduler, and gate."""
        return {
            "active_revision": self.active_revision,
            "store": self._store.snapshot(),
            "merger": self._merger.snapshot_summary().to_dict(),
            "scheduler": self._scheduler.snapshot().to_dict(),
            "gate_policy": self._gate.policy.to_dict(),
        }
