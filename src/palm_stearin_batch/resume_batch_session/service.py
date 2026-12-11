"""Resumable batch-session orchestration over the shared crystallizer intake entry point.

Core guarantee: staged fragments are *only* persisted as filtered raw material. They never
touch the normalizer, the exact-rational tower merger, the outlier gate, or the gradient
scheduler, and they never advance ``active_revision``. At finalization the complete lot is
reassembled from bounded WAL pages and routed through
:meth:`PalmStearinPipeline.commit_paged_tuples`, which feeds the very same numerical core
(``_commit_accepted_readings``) used by a one-shot whole-batch commit. Drain/flush padding,
non-finite sentinels, and samples past the causal cutoff are removed at staging time with
the same intake rules, so they cannot alter the booked prediction regardless of fragment
boundaries or arrival order.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from typing import Any, Iterable, Mapping

from palm_stearin_batch.crystallizer_intake import (
    CanonicalSlurryFrame,
    IntakePolicy,
    SlurryReading,
)
from palm_stearin_batch.pipeline import PalmStearinPipeline
from palm_stearin_batch.resume_batch_session.contracts import (
    DEFAULT_TARGET_FRAGMENT_SIZE,
    PARTITION_BASIS_CANONICAL_HASH,
    FinalizationBasis,
    FinalizedSessionResult,
    FragmentStagedResult,
    ResumeSessionConflictError,
    ResumeSessionStateError,
    SessionStatusView,
)
from palm_stearin_batch.resume_batch_session.planner import ResumeBatchPlanner


class ResumeBatchService:
    """Stages sharded/interrupted slurry fragments and finalizes them as one canonical lot."""

    def __init__(
        self,
        pipeline: PalmStearinPipeline,
        target_fragment_size: int = DEFAULT_TARGET_FRAGMENT_SIZE,
    ) -> None:
        self._pipeline = pipeline
        self._store = pipeline.version_store
        self._intake = pipeline.intake_service
        self._target_fragment_size = target_fragment_size
        self._planner = ResumeBatchPlanner(
            target_fragment_size=target_fragment_size,
            shard_count=pipeline.configured_shard_count,
        )

    @property
    def planner(self) -> ResumeBatchPlanner:
        return self._planner

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def open_session(
        self,
        lot_key: str,
        cutoff_ts: int | None = None,
        expected_item_count: int | None = None,
        expected_revision: int | None = None,
        target_fragment_size: int | None = None,
        reference_readings: Iterable[SlurryReading | dict[str, Any]] | None = None,
    ) -> SessionStatusView:
        """Open a resumable session bound to the current rule revision and causal cutoff.

        When the caller still holds the whole lot (e.g. an in-process retry split), passing it
        as ``reference_readings`` captures the whole-batch canonical frame digest up front. The
        digest is later returned as booking evidence and costs nothing at finalization time.
        """
        active_rev = self._store.active_revision()
        exp_rev = active_rev if expected_revision is None else expected_revision
        if exp_rev != active_rev:
            raise ResumeSessionConflictError(
                f"Expected revision {exp_rev} conflicts with active revision {active_rev}"
            )

        existing = self._store.get_resume_session(lot_key)
        if existing is not None:
            status = str(existing["status"])
            if status != "open":
                raise ResumeSessionStateError(
                    f"Lot '{lot_key}' resume session is already '{status}' and cannot be reopened"
                )
            if int(existing["rule_revision"]) != active_rev:
                raise ResumeSessionConflictError(
                    f"Open session for lot '{lot_key}' is bound to revision "
                    f"{existing['rule_revision']}, active revision is {active_rev}"
                )
            return self._status_from_row(existing)

        shard_count = self._pipeline.configured_shard_count
        fragment_size = (
            target_fragment_size if target_fragment_size is not None else self._target_fragment_size
        )
        if fragment_size < 1:
            raise ValueError("target_fragment_size must be >= 1")
        expected = max(0, int(expected_item_count)) if expected_item_count is not None else 0
        planner = ResumeBatchPlanner(
            target_fragment_size=fragment_size,
            shard_count=shard_count,
        )
        fragment_count = planner.decide_fragment_count(max(1, expected))
        plan = planner.plan(lot_key, [], expected_item_count=max(1, expected))

        reference_digest = ""
        if reference_readings is not None:
            ref_parsed = [
                item if isinstance(item, SlurryReading)
                else SlurryReading.from_dict(item, default_lot=lot_key)
                for item in reference_readings
            ]
            ref_policy = IntakePolicy(causal_cutoff_ts=cutoff_ts, shard_count=shard_count)
            reference_digest = self._intake.ingest(
                ref_parsed, lot_key=lot_key, policy=ref_policy
            ).frame_digest

        self._store.upsert_resume_session(
            lot_key=lot_key,
            rule_revision=active_rev,
            cutoff_ts=cutoff_ts,
            shard_count=shard_count,
            target_fragment_size=fragment_size,
            expected_item_count=expected,
            fragment_count=fragment_count,
            plan_json=json.dumps(plan.to_dict(), sort_keys=True),
            reference_frame_digest=reference_digest,
        )
        row = self._store.get_resume_session(lot_key)
        assert row is not None
        return self._status_from_row(row)

    def get_session_status(self, lot_key: str) -> SessionStatusView:
        """Return the observability view for one resume session."""
        row = self._store.get_resume_session(lot_key)
        if row is None:
            raise KeyError(f"No resume session exists for lot '{lot_key}'")
        return self._status_from_row(row)

    def abort_session(self, lot_key: str) -> SessionStatusView:
        """Abort an open session; staged fragments are retained but blocked from finalize."""
        row = self._store.get_resume_session(lot_key)
        if row is None:
            raise KeyError(f"No resume session exists for lot '{lot_key}'")
        if str(row["status"]) == "open":
            self._store.mark_resume_session(lot_key, "aborted")
        return self.get_session_status(lot_key)

    def discard_session(self, lot_key: str) -> None:
        """Permanently delete a session header and every staged fragment row."""
        self._store.delete_resume_session(lot_key)

    # ------------------------------------------------------------------
    # Fragment staging (idempotent, disk-backed, revision-safe)
    # ------------------------------------------------------------------

    def stage_fragment(
        self,
        lot_key: str,
        fragment_index: int,
        readings: Iterable[SlurryReading | dict[str, Any]],
        expected_revision: int | None = None,
    ) -> FragmentStagedResult:
        """Filter and persist one fragment without advancing the rule revision."""
        row = self._store.get_resume_session(lot_key)
        if row is None:
            raise KeyError(f"No open resume session for lot '{lot_key}'")
        if str(row["status"]) != "open":
            raise ResumeSessionStateError(
                f"Lot '{lot_key}' session is '{row['status']}'; fragments can only target open sessions"
            )
        active_rev = self._store.active_revision()
        bound_rev = int(row["rule_revision"])
        exp_rev = active_rev if expected_revision is None else expected_revision
        if exp_rev != active_rev or bound_rev != active_rev:
            raise ResumeSessionConflictError(
                f"Staging blocked: session revision {bound_rev}, expected {exp_rev}, "
                f"active revision {active_rev}"
            )
        if fragment_index < 0:
            raise ValueError("fragment_index must be non-negative")

        cutoff_ts = row["cutoff_ts"]
        cutoff = None if cutoff_ts is None else int(cutoff_ts)
        parsed = [
            item if isinstance(item, SlurryReading) else SlurryReading.from_dict(item, default_lot=lot_key)
            for item in readings
        ]
        policy = IntakePolicy(
            causal_cutoff_ts=cutoff,
            shard_count=int(row["shard_count"]),
        )
        frame = self._intake.ingest(parsed, lot_key=lot_key, policy=policy)
        fragment_digest = self._fragment_digest(lot_key, fragment_index, frame)

        reading_rows = tuple(
            (
                lot_key,
                fragment_index,
                order_idx,
                reading.reading_id,
                reading.tower_code,
                reading.batch_slot,
                reading.event_ts,
                reading.iodine_value,
                reading.jacket_delta_c,
                reading.agitation_rpm,
                reading.slurry_viscosity_cp,
                reading.stearin_yield_pct,
                reading.crystal_size_um,
                1 if reading.is_padding else 0,
            )
            for order_idx, reading in enumerate(frame.accepted)
        )
        rejection_payload = [
            {"reading_id": r.reading_id, "tower_code": r.tower_code, "reason": r.reason}
            for r in frame.rejected
        ]
        replay = self._store.upsert_resume_fragment(
            lot_key=lot_key,
            fragment_index=fragment_index,
            fragment_digest=fragment_digest,
            raw_count=len(parsed),
            accepted_count=len(frame.accepted),
            rejected_count=len(frame.rejected),
            padded_count=frame.padded_count,
            future_leak_count=frame.future_leak_count,
            non_finite_count=frame.non_finite_count,
            rejection_json=json.dumps(rejection_payload, sort_keys=True),
            accepted_reading_rows=reading_rows,
        )

        status = self.get_session_status(lot_key)
        return FragmentStagedResult(
            lot_key=lot_key,
            fragment_index=fragment_index,
            fragment_digest=fragment_digest,
            raw_count=len(parsed),
            accepted_count=len(frame.accepted),
            rejected_count=len(frame.rejected),
            padded_count=frame.padded_count,
            future_leak_count=frame.future_leak_count,
            non_finite_count=frame.non_finite_count,
            idempotent_replay=replay,
            session_status=status.status,
            staged_fragment_indices=status.fragment_indices,
            staged_accepted_items=status.staged_accepted_items,
        )

    # ------------------------------------------------------------------
    # Finalization: rebuild the canonical frame and book via the shared path
    # ------------------------------------------------------------------

    def finalize(
        self,
        lot_key: str,
        expected_revision: int | None = None,
        micro_batch_size: int | None = None,
    ) -> FinalizedSessionResult:
        """Reassemble all staged fragments and commit one whole-batch-equivalent lot."""
        row = self._store.get_resume_session(lot_key)
        if row is None:
            raise KeyError(f"No resume session exists for lot '{lot_key}'")
        status = str(row["status"])
        bound_rev = int(row["rule_revision"])
        active_rev = self._store.active_revision()
        # An already-finalized session is an immutable booking record; replay it idempotently
        # regardless of how far the active revision has advanced since finalization.
        if status == "finalized":
            return self._replay_finalized(lot_key, row)
        exp_rev = active_rev if expected_revision is None else expected_revision
        if exp_rev != active_rev or bound_rev != active_rev:
            raise ResumeSessionConflictError(
                f"Finalize blocked: session revision {bound_rev}, expected {exp_rev}, "
                f"active revision {active_rev}"
            )
        if status != "open":
            raise ResumeSessionStateError(
                f"Lot '{lot_key}' session is '{status}'; only open sessions can finalize"
            )

        fragment_rows = self._store.list_resume_fragments(lot_key)
        if not fragment_rows:
            raise ResumeSessionStateError(
                f"Lot '{lot_key}' has no staged fragments; nothing to finalize"
            )

        cutoff_ts = row["cutoff_ts"]
        cutoff = None if cutoff_ts is None else int(cutoff_ts)
        shard_count = int(row["shard_count"])
        rejection_counter: Counter[str] = Counter()
        raw_item_total = 0
        fragment_indices: list[int] = []
        for frag in fragment_rows:
            fragment_indices.append(int(frag["fragment_index"]))
            raw_item_total += int(frag["raw_count"])
            for rej in json.loads(str(frag["rejection_json"])):
                rejection_counter[str(rej["reason"])] += 1

        # Stream persisted reading rows straight through intake and into the shared commit
        # path. No intermediate reading list or caller-held canonical frame is materialized,
        # which keeps peak memory bounded by a single reading representation at a time.
        reference_digest = str(row["reference_frame_digest"] or "")
        plan = json.loads(str(row["plan_json"]))
        rejection_totals = dict(sorted(rejection_counter.items()))
        rejection_total = sum(rejection_counter.values())

        commit_result, booking_meta = self._pipeline.commit_paged_tuples(
            page_fetcher=self._store.fetch_resume_reading_page,
            row_to_reading=self._row_to_reading,
            lot_key=lot_key,
            cutoff_ts=cutoff,
            expected_revision=active_rev,
            micro_batch_size=micro_batch_size,
        )
        frame_digest = booking_meta.frame_digest
        frame_accepted = booking_meta.accepted_count
        frame_rejected = booking_meta.rejected_count
        tower_counts = dict(booking_meta.tower_accepted_counts)
        full_batch_digest = reference_digest or frame_digest

        self._store.mark_resume_session(lot_key, "finalized")
        finalized_row = self._store.get_resume_session(lot_key)
        assert finalized_row is not None

        basis = FinalizationBasis(
            lot_key=lot_key,
            rule_revision=int(commit_result["rule_revision"]),
            fragment_count=len(fragment_rows),
            staged_fragment_indices=tuple(sorted(fragment_indices)),
            raw_item_total=raw_item_total,
            accepted_item_total=frame_accepted,
            rejected_item_total=frame_rejected + rejection_total,
            rejection_totals=rejection_totals,
            canonical_frame_digest=frame_digest,
            full_batch_frame_digest=full_batch_digest,
            frame_digest_matches_full_batch=(frame_digest == full_batch_digest),
            partition_basis=str(plan.get("partition_basis", PARTITION_BASIS_CANONICAL_HASH)),
            planner_rationale=str(plan.get("rationale", "")),
            tower_accepted_counts=dict(sorted(tower_counts.items())),
            summary_digest=str(commit_result["summary"]["summary_digest"]),
            weights_digest=str(commit_result["weights"]["state_digest"]),
            gate_digest=str(commit_result["gate"]["decision_digest"]),
        )
        return FinalizedSessionResult(
            lot_key=lot_key,
            status="finalized",
            idempotent_replay=False,
            rule_revision=int(commit_result["rule_revision"]),
            epoch_id=int(commit_result["epoch_id"]),
            accepted_count=frame_accepted,
            rejected_count=basis.rejected_item_total,
            commit_result=commit_result,
            basis=basis,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_reading(row: tuple[Any, ...], lot_key: str) -> SlurryReading:
        """Convert one persisted storage tuple into a SlurryReading domain object.

        Low-cardinality categorical strings (tower, slot, lot) are interned so rebuilding a
        large lot from the WAL ledger reuses shared string objects instead of allocating a
        fresh copy per reading, keeping the finalization baseline close to the in-memory path.
        """
        (
            reading_id,
            tower_code,
            batch_slot,
            event_ts,
            iodine_value,
            jacket_delta_c,
            agitation_rpm,
            slurry_viscosity_cp,
            stearin_yield_pct,
            crystal_size_um,
            is_padding,
        ) = row
        return SlurryReading(
            reading_id=str(reading_id),
            tower_code=sys.intern(str(tower_code)),
            batch_slot=sys.intern(str(batch_slot)),
            event_ts=int(event_ts),
            iodine_value=float(iodine_value),
            jacket_delta_c=float(jacket_delta_c),
            agitation_rpm=float(agitation_rpm),
            slurry_viscosity_cp=float(slurry_viscosity_cp),
            stearin_yield_pct=float(stearin_yield_pct),
            crystal_size_um=float(crystal_size_um),
            is_padding=bool(is_padding),
            lot_key=sys.intern(lot_key),
        )

    def _replay_finalized(
        self,
        lot_key: str,
        session_row: Mapping[str, Any],
    ) -> FinalizedSessionResult:
        """Return an idempotent replay view of an already finalized session."""
        receipt = self._store.get_receipt(lot_key)
        if receipt is None:
            raise ResumeSessionStateError(
                f"Session for lot '{lot_key}' is finalized but no ledger receipt exists"
            )
        fragment_rows = self._store.list_resume_fragments(lot_key)
        rejection_counter: Counter[str] = Counter()
        raw_item_total = 0
        for frag in fragment_rows:
            raw_item_total += int(frag["raw_count"])
            for rej in json.loads(str(frag["rejection_json"])):
                rejection_counter[str(rej["reason"])] += 1
        plan = json.loads(str(session_row["plan_json"]))
        basis = FinalizationBasis(
            lot_key=lot_key,
            rule_revision=receipt.rule_revision,
            fragment_count=len(fragment_rows),
            staged_fragment_indices=tuple(int(f["fragment_index"]) for f in fragment_rows),
            raw_item_total=raw_item_total,
            accepted_item_total=receipt.item_count,
            rejected_item_total=sum(rejection_counter.values()),
            rejection_totals=dict(sorted(rejection_counter.items())),
            canonical_frame_digest=receipt.payload_digest,
            full_batch_frame_digest=receipt.payload_digest,
            frame_digest_matches_full_batch=True,
            partition_basis=str(plan.get("partition_basis", PARTITION_BASIS_CANONICAL_HASH)),
            planner_rationale=str(plan.get("rationale", "")),
            tower_accepted_counts={},
            summary_digest="",
            weights_digest="",
            gate_digest="",
        )
        return FinalizedSessionResult(
            lot_key=lot_key,
            status="idempotent_replay",
            idempotent_replay=True,
            rule_revision=receipt.rule_revision,
            epoch_id=receipt.epoch_id,
            accepted_count=receipt.item_count,
            rejected_count=basis.rejected_item_total,
            commit_result={
                "lot_key": lot_key,
                "status": "idempotent_replay",
                "idempotent_replay": True,
                "rule_revision": receipt.rule_revision,
                "epoch_id": receipt.epoch_id,
            },
            basis=basis,
        )

    @staticmethod
    def _fragment_digest(lot_key: str, fragment_index: int, frame: CanonicalSlurryFrame) -> str:
        """Bind a fragment digest to its index and the canonical accepted-frame digest."""
        hasher = hashlib.sha256()
        hasher.update(lot_key.encode("utf-8"))
        hasher.update(b"|")
        hasher.update(str(fragment_index).encode("ascii"))
        hasher.update(b"|")
        hasher.update(frame.frame_digest.encode("ascii"))
        return hasher.hexdigest()

    def _status_from_row(self, row: Mapping[str, Any]) -> SessionStatusView:
        """Assemble a status view from a session row joined with its fragment rows."""
        lot_key = str(row["lot_key"])
        fragments = self._store.list_resume_fragments(lot_key)
        rejection_totals: Counter[str] = Counter()
        staged_accepted = 0
        for frag in fragments:
            staged_accepted += int(frag["accepted_count"])
            for rej in json.loads(str(frag["rejection_json"])):
                rejection_totals[str(rej["reason"])] += 1
        return SessionStatusView(
            lot_key=lot_key,
            status=str(row["status"]),
            rule_revision=int(row["rule_revision"]),
            cutoff_ts=None if row["cutoff_ts"] is None else int(row["cutoff_ts"]),
            shard_count=int(row["shard_count"]),
            target_fragment_size=int(row["target_fragment_size"]),
            expected_item_count=int(row["expected_item_count"]),
            fragment_count=int(row["fragment_count"]),
            staged_fragment_count=len(fragments),
            staged_accepted_items=staged_accepted,
            rejection_totals=dict(sorted(rejection_totals.items())),
            fragment_indices=tuple(int(f["fragment_index"]) for f in fragments),
            fragment_digests=tuple(str(f["fragment_digest"]) for f in fragments),
            created_ts=int(row["created_ts"]),
            updated_ts=int(row["updated_ts"]),
        )
