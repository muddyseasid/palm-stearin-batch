"""SQLite WAL persistence with BEGIN IMMEDIATE locking, idempotency, and rollback."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from palm_stearin_batch.palm_version_store.contracts import (
    CommitResult,
    IdempotencyMismatchError,
    ReceiptRecord,
    RevisionConflictError,
    RollbackResult,
    TowerEpochRecord,
    UnknownRevisionError,
)

_SCHEMA_SQL: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS tower_epochs ("
    "epoch_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_revision INTEGER NOT NULL UNIQUE, "
    "status TEXT NOT NULL, summary_digest TEXT NOT NULL, weights_json TEXT NOT NULL, "
    "gate_digest TEXT NOT NULL, created_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS crystallizer_receipts ("
    "lot_key TEXT PRIMARY KEY, rule_revision INTEGER NOT NULL, payload_digest TEXT NOT NULL, "
    "item_count INTEGER NOT NULL, status TEXT NOT NULL, epoch_id INTEGER NOT NULL, "
    "recorded_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retracted_lots ("
    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, lot_key TEXT NOT NULL UNIQUE, "
    "retracted_from_revision INTEGER NOT NULL, reason TEXT NOT NULL, retracted_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS resume_batch_sessions ("
    "lot_key TEXT PRIMARY KEY, status TEXT NOT NULL, rule_revision INTEGER NOT NULL, "
    "cutoff_ts INTEGER, shard_count INTEGER NOT NULL, target_fragment_size INTEGER NOT NULL, "
    "expected_item_count INTEGER NOT NULL, fragment_count INTEGER NOT NULL, "
    "reference_frame_digest TEXT NOT NULL DEFAULT '', plan_json TEXT NOT NULL, "
    "created_ts INTEGER NOT NULL, updated_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS resume_batch_fragments ("
    "lot_key TEXT NOT NULL, fragment_index INTEGER NOT NULL, fragment_digest TEXT NOT NULL, "
    "raw_count INTEGER NOT NULL, accepted_count INTEGER NOT NULL, rejected_count INTEGER NOT NULL, "
    "padded_count INTEGER NOT NULL, future_leak_count INTEGER NOT NULL, non_finite_count INTEGER NOT NULL, "
    "rejection_json TEXT NOT NULL, recorded_ts INTEGER NOT NULL, "
    "PRIMARY KEY (lot_key, fragment_index))",
    "CREATE TABLE IF NOT EXISTS resume_batch_readings ("
    "lot_key TEXT NOT NULL, fragment_index INTEGER NOT NULL, reading_order INTEGER NOT NULL, "
    "reading_id TEXT NOT NULL, tower_code TEXT NOT NULL, batch_slot TEXT NOT NULL, event_ts INTEGER NOT NULL, "
    "iodine_value REAL NOT NULL, jacket_delta_c REAL NOT NULL, agitation_rpm REAL NOT NULL, "
    "slurry_viscosity_cp REAL NOT NULL, stearin_yield_pct REAL NOT NULL, crystal_size_um REAL NOT NULL, "
    "is_padding INTEGER NOT NULL, "
    "PRIMARY KEY (lot_key, fragment_index, reading_order)) WITHOUT ROWID",
    "CREATE TABLE IF NOT EXISTS store_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL)",
)


class PalmVersionStore:
    """Thread-safe SQLite WAL ledger tracking tower epochs, receipts, and retractions."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    def _init_schema(self) -> str:
        """Configure WAL pragmas and bootstrap genesis epoch 0."""
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
            journal_mode = str(mode_row[0]).lower() if mode_row else "memory"
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA cache_size=-2000")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in _SCHEMA_SQL:
                    self._conn.execute(stmt)
                row = self._conn.execute(
                    "SELECT meta_value FROM store_meta WHERE meta_key = 'active_revision'"
                ).fetchone()
                if row is None:
                    now_ts = int(time.time())
                    self._conn.execute(
                        "INSERT INTO tower_epochs (rule_revision, status, summary_digest, weights_json, gate_digest, created_ts) "
                        "VALUES (0, 'active', 'genesis', '{}', 'genesis', ?)",
                        (now_ts,),
                    )
                    self._conn.execute("INSERT INTO store_meta VALUES ('active_revision', '0')")
                    self._conn.execute("INSERT INTO store_meta VALUES ('optimistic_version', '0')")
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return journal_mode

    @property
    def journal_mode(self) -> str:
        """Return active SQLite journal mode."""
        return self._journal_mode

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            self._conn.close()

    def active_revision(self) -> int:
        """Return currently active rule revision from store_meta."""
        with self._lock:
            row = self._conn.execute(
                "SELECT meta_value FROM store_meta WHERE meta_key = 'active_revision'"
            ).fetchone()
            return int(row["meta_value"]) if row else 0

    def get_receipt(self, lot_key: str) -> ReceiptRecord | None:
        """Look up a crystallizer receipt by lot_key."""
        with self._lock:
            row = self._conn.execute(
                "SELECT lot_key, rule_revision, payload_digest, item_count, status, epoch_id, recorded_ts "
                "FROM crystallizer_receipts WHERE lot_key = ?",
                (lot_key,),
            ).fetchone()
            if row is None:
                return None
            return ReceiptRecord(
                str(row["lot_key"]), int(row["rule_revision"]), str(row["payload_digest"]),
                int(row["item_count"]), str(row["status"]), int(row["epoch_id"]), int(row["recorded_ts"]),
            )

    def _next_revision(self, active_rev: int) -> int:
        max_rev = int(
            self._conn.execute("SELECT COALESCE(MAX(rule_revision), 0) AS m FROM tower_epochs").fetchone()["m"]
        )
        return max(active_rev, max_rev) + 1

    def commit_lot(
        self,
        lot_key: str,
        payload_digest: str,
        item_count: int,
        expected_revision: int,
        summary_digest: str,
        weights_json: str,
        gate_digest: str,
        ts: int | None = None,
    ) -> CommitResult:
        """Atomically commit a lot under optimistic locking with idempotent deduplication."""
        now_ts = int(time.time()) if ts is None else int(ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT rule_revision, payload_digest, status, epoch_id FROM crystallizer_receipts WHERE lot_key = ?",
                    (lot_key,),
                ).fetchone()
                if existing is not None and str(existing["status"]) == "committed":
                    if str(existing["payload_digest"]) != payload_digest:
                        raise IdempotencyMismatchError(f"Lot '{lot_key}' digest conflict")
                    self._conn.execute("COMMIT")
                    return CommitResult(lot_key, int(existing["epoch_id"]), int(existing["rule_revision"]), True, "idempotent_replay")

                active_rev = self.active_revision()
                if expected_revision != active_rev:
                    raise RevisionConflictError(f"Expected rev {expected_revision}, active is {active_rev}")

                next_rev = self._next_revision(active_rev)
                cur = self._conn.execute(
                    "INSERT INTO tower_epochs (rule_revision, status, summary_digest, weights_json, gate_digest, created_ts) "
                    "VALUES (?, 'active', ?, ?, ?, ?)",
                    (next_rev, summary_digest, weights_json, gate_digest, now_ts),
                )
                epoch_id = int(cur.lastrowid)
                self._conn.execute(
                    "INSERT INTO crystallizer_receipts (lot_key, rule_revision, payload_digest, item_count, status, epoch_id, recorded_ts) "
                    "VALUES (?, ?, ?, ?, 'committed', ?, ?) "
                    "ON CONFLICT(lot_key) DO UPDATE SET rule_revision=excluded.rule_revision, "
                    "payload_digest=excluded.payload_digest, item_count=excluded.item_count, "
                    "status='committed', epoch_id=excluded.epoch_id, recorded_ts=excluded.recorded_ts",
                    (lot_key, next_rev, payload_digest, item_count, epoch_id, now_ts),
                )
                self._bump_meta(next_rev)
                self._conn.execute("COMMIT")
                return CommitResult(lot_key, epoch_id, next_rev, False, "committed")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_lot(
        self,
        lot_key: str,
        expected_revision: int,
        reason: str,
        updated_summary_digest: str,
        updated_weights_json: str,
        gate_digest: str,
        ts: int | None = None,
    ) -> TowerEpochRecord:
        """Record a late lot retraction and advance epoch revision atomically."""
        now_ts = int(time.time()) if ts is None else int(ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_rev = self.active_revision()
                if expected_revision != active_rev:
                    raise RevisionConflictError(f"Expected rev {expected_revision}, active is {active_rev}")
                rec = self._conn.execute(
                    "SELECT status FROM crystallizer_receipts WHERE lot_key = ?", (lot_key,)
                ).fetchone()
                if rec is None or str(rec["status"]) != "committed":
                    raise KeyError(f"Lot '{lot_key}' is not currently committed")

                next_rev = self._next_revision(active_rev)
                self._conn.execute(
                    "INSERT INTO retracted_lots (lot_key, retracted_from_revision, reason, retracted_ts) VALUES (?, ?, ?, ?)",
                    (lot_key, active_rev, reason, now_ts),
                )
                self._conn.execute(
                    "UPDATE crystallizer_receipts SET status = 'retracted' WHERE lot_key = ?", (lot_key,)
                )
                cur = self._conn.execute(
                    "INSERT INTO tower_epochs (rule_revision, status, summary_digest, weights_json, gate_digest, created_ts) "
                    "VALUES (?, 'active', ?, ?, ?, ?)",
                    (next_rev, updated_summary_digest, updated_weights_json, gate_digest, now_ts),
                )
                epoch_id = int(cur.lastrowid)
                self._bump_meta(next_rev)
                self._conn.execute("COMMIT")
                return TowerEpochRecord(
                    epoch_id, next_rev, "active", updated_summary_digest, updated_weights_json, gate_digest, now_ts
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_revision(self, target_revision: int, ts: int | None = None) -> RollbackResult:
        """Atomically fence all epochs and receipts newer than target_revision."""
        _ = int(time.time()) if ts is None else int(ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_rev = self.active_revision()
                target_row = self._conn.execute(
                    "SELECT epoch_id, weights_json FROM tower_epochs WHERE rule_revision = ?",
                    (target_revision,),
                ).fetchone()
                if target_row is None or target_revision > active_rev:
                    raise UnknownRevisionError(f"Invalid rollback target revision {target_revision}")
                inv_rows = self._conn.execute(
                    "SELECT lot_key FROM crystallizer_receipts WHERE rule_revision > ? AND status = 'committed' ORDER BY lot_key",
                    (target_revision,),
                ).fetchall()
                invalidated = tuple(str(r["lot_key"]) for r in inv_rows)
                self._conn.execute("UPDATE tower_epochs SET status = 'rolled_back' WHERE rule_revision > ?", (target_revision,))
                self._conn.execute("UPDATE tower_epochs SET status = 'active' WHERE rule_revision = ?", (target_revision,))
                self._conn.execute("UPDATE crystallizer_receipts SET status = 'fenced' WHERE rule_revision > ?", (target_revision,))
                self._fence_resume_sessions_in_tx(target_revision)
                self._bump_meta(target_revision)
                self._conn.execute("COMMIT")
                return RollbackResult(
                    active_rev, target_revision, int(target_row["epoch_id"]), invalidated, str(target_row["weights_json"])
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent summary of store epochs, receipts, and metadata."""
        with self._lock:
            active_rev = self.active_revision()
            opt_ver = int(
                self._conn.execute("SELECT meta_value FROM store_meta WHERE meta_key = 'optimistic_version'").fetchone()["meta_value"]
            )
            ep = self._conn.execute(
                "SELECT epoch_id, rule_revision, status, summary_digest, weights_json, gate_digest "
                "FROM tower_epochs WHERE rule_revision = ?",
                (active_rev,),
            ).fetchone()
            counts = {
                str(r["status"]): int(r["cnt"])
                for r in self._conn.execute("SELECT status, COUNT(*) AS cnt FROM crystallizer_receipts GROUP BY status").fetchall()
            }
            retracted_cnt = int(self._conn.execute("SELECT COUNT(*) AS cnt FROM retracted_lots").fetchone()["cnt"])
            total_epochs = int(self._conn.execute("SELECT COUNT(*) AS cnt FROM tower_epochs").fetchone()["cnt"])
            return {
                "journal_mode": self._journal_mode, "active_revision": active_rev,
                "optimistic_version": opt_ver, "total_epochs": total_epochs,
                "receipt_counts": counts, "retracted_count": retracted_cnt,
                "active_epoch": {
                    "epoch_id": int(ep["epoch_id"]), "rule_revision": int(ep["rule_revision"]),
                    "status": str(ep["status"]), "summary_digest": str(ep["summary_digest"]),
                    "gate_digest": str(ep["gate_digest"]), "weights_snapshot": json.loads(str(ep["weights_json"])),
                } if ep else None,
            }

    def _bump_meta(self, new_active_rev: int) -> None:
        """Update active_revision and increment optimistic_version inside an open transaction."""
        opt_row = self._conn.execute(
            "SELECT meta_value FROM store_meta WHERE meta_key = 'optimistic_version'"
        ).fetchone()
        next_opt = (int(opt_row["meta_value"]) if opt_row else 0) + 1
        self._conn.execute("UPDATE store_meta SET meta_value = ? WHERE meta_key = 'active_revision'", (str(new_active_rev),))
        self._conn.execute("UPDATE store_meta SET meta_value = ? WHERE meta_key = 'optimistic_version'", (str(next_opt),))

    # ------------------------------------------------------------------
    # Resumable batch-session ledger operations (staging never bumps active_revision)
    # ------------------------------------------------------------------

    def upsert_resume_session(
        self,
        lot_key: str,
        rule_revision: int,
        cutoff_ts: int | None,
        shard_count: int,
        target_fragment_size: int,
        expected_item_count: int,
        fragment_count: int,
        plan_json: str,
        reference_frame_digest: str = "",
        ts: int | None = None,
    ) -> None:
        """Create or re-affirm a resume session header without advancing any revision."""
        now_ts = int(time.time()) if ts is None else int(ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT lot_key FROM resume_batch_sessions WHERE lot_key = ?", (lot_key,)
                ).fetchone()
                if row is None:
                    self._conn.execute(
                        "INSERT INTO resume_batch_sessions "
                        "(lot_key, status, rule_revision, cutoff_ts, shard_count, target_fragment_size, "
                        "expected_item_count, fragment_count, reference_frame_digest, plan_json, "
                        "created_ts, updated_ts) "
                        "VALUES (?, 'open', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            lot_key, rule_revision, cutoff_ts, shard_count, target_fragment_size,
                            expected_item_count, fragment_count, reference_frame_digest, plan_json,
                            now_ts, now_ts,
                        ),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_resume_session(self, lot_key: str) -> sqlite3.Row | None:
        """Fetch the raw resume session header row, if one exists."""
        with self._lock:
            return self._conn.execute(
                "SELECT lot_key, status, rule_revision, cutoff_ts, shard_count, target_fragment_size, "
                "expected_item_count, fragment_count, reference_frame_digest, plan_json, created_ts, updated_ts "
                "FROM resume_batch_sessions WHERE lot_key = ?",
                (lot_key,),
            ).fetchone()

    def upsert_resume_fragment(
        self,
        lot_key: str,
        fragment_index: int,
        fragment_digest: str,
        raw_count: int,
        accepted_count: int,
        rejected_count: int,
        padded_count: int,
        future_leak_count: int,
        non_finite_count: int,
        rejection_json: str,
        accepted_reading_rows: tuple[tuple[Any, ...], ...],
        ts: int | None = None,
    ) -> bool:
        """Persist one fragment header and its reading rows idempotently.

        Returns ``True`` when an identical fragment already existed (idempotent replay).
        Reading rows are stored column-wise so finalization never allocates a JSON blob per
        fragment, keeping the resumable peak memory at or below the whole-batch envelope.
        """
        now_ts = int(time.time()) if ts is None else int(ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT fragment_digest FROM resume_batch_fragments WHERE lot_key = ? AND fragment_index = ?",
                    (lot_key, fragment_index),
                ).fetchone()
                replay = existing is not None
                if existing is not None:
                    if str(existing["fragment_digest"]) != fragment_digest:
                        raise IdempotencyMismatchError(
                            f"Fragment {fragment_index} of lot '{lot_key}' replay digest mismatch"
                        )
                else:
                    self._conn.execute(
                        "INSERT INTO resume_batch_fragments "
                        "(lot_key, fragment_index, fragment_digest, raw_count, accepted_count, rejected_count, "
                        "padded_count, future_leak_count, non_finite_count, rejection_json, recorded_ts) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            lot_key, fragment_index, fragment_digest, raw_count, accepted_count,
                            rejected_count, padded_count, future_leak_count, non_finite_count,
                            rejection_json, now_ts,
                        ),
                    )
                    if accepted_reading_rows:
                        self._conn.executemany(
                            "INSERT INTO resume_batch_readings "
                            "(lot_key, fragment_index, reading_order, reading_id, tower_code, batch_slot, "
                            "event_ts, iodine_value, jacket_delta_c, agitation_rpm, slurry_viscosity_cp, "
                            "stearin_yield_pct, crystal_size_um, is_padding) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            accepted_reading_rows,
                        )
                    self._conn.execute(
                        "UPDATE resume_batch_sessions SET updated_ts = ? WHERE lot_key = ?",
                        (now_ts, lot_key),
                    )
                self._conn.execute("COMMIT")
                return replay
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_resume_fragment(self, lot_key: str, fragment_index: int) -> sqlite3.Row | None:
        """Fetch one persisted fragment header row."""
        with self._lock:
            return self._conn.execute(
                "SELECT lot_key, fragment_index, fragment_digest, raw_count, accepted_count, rejected_count, "
                "padded_count, future_leak_count, non_finite_count, rejection_json, recorded_ts "
                "FROM resume_batch_fragments WHERE lot_key = ? AND fragment_index = ?",
                (lot_key, fragment_index),
            ).fetchone()

    def list_resume_fragments(self, lot_key: str) -> tuple[sqlite3.Row, ...]:
        """Return all persisted fragment headers for a session in deterministic order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT lot_key, fragment_index, fragment_digest, raw_count, accepted_count, rejected_count, "
                "padded_count, future_leak_count, non_finite_count, rejection_json, recorded_ts "
                "FROM resume_batch_fragments WHERE lot_key = ? ORDER BY fragment_index",
                (lot_key,),
            ).fetchall()
            return tuple(rows)

    def fetch_resume_reading_page(
        self,
        lot_key: str,
        limit: int,
        offset: int,
    ) -> tuple[tuple[Any, ...], ...]:
        """Fetch one bounded page of persisted readings as plain tuples.

        The lock is held only for this single query and released on return, so callers that
        convert rows into domain objects do not keep storage rows (or the write lock) alive
        across pages.
        """
        if limit < 1 or offset < 0:
            raise ValueError("limit must be >= 1 and offset must be >= 0")
        with self._lock:
            cursor = self._conn.execute(
                "SELECT reading_id, tower_code, batch_slot, event_ts, iodine_value, jacket_delta_c, "
                "agitation_rpm, slurry_viscosity_cp, stearin_yield_pct, crystal_size_um, is_padding "
                "FROM resume_batch_readings WHERE lot_key = ? "
                "ORDER BY fragment_index, reading_order LIMIT ? OFFSET ?",
                (lot_key, limit, offset),
            )
            # Materialize plain tuples row-by-row so the sqlite3.Row wrapper list is never
            # retained alongside the returned tuples, minimizing transient peak per page.
            page: list[tuple[Any, ...]] = [tuple(row) for row in cursor]
            return tuple(page)

    def mark_resume_session(
        self,
        lot_key: str,
        status: str,
        ts: int | None = None,
    ) -> None:
        """Transition a resume session to ``open``, ``finalized``, or ``aborted``."""
        now_ts = int(time.time()) if ts is None else int(ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    "UPDATE resume_batch_sessions SET status = ?, updated_ts = ? WHERE lot_key = ?",
                    (status, now_ts, lot_key),
                )
                if cur.rowcount == 0:
                    raise KeyError(f"Resume session for lot '{lot_key}' does not exist")
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def delete_resume_session(self, lot_key: str) -> None:
        """Remove a session header and all of its staged fragments and reading rows."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM resume_batch_readings WHERE lot_key = ?", (lot_key,))
                self._conn.execute("DELETE FROM resume_batch_fragments WHERE lot_key = ?", (lot_key,))
                self._conn.execute("DELETE FROM resume_batch_sessions WHERE lot_key = ?", (lot_key,))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def fence_resume_sessions_at_or_after_revision(self, target_revision: int) -> tuple[str, ...]:
        """Abort open sessions bound to revisions strictly newer than the rollback target."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                lot_keys = self._fence_resume_sessions_in_tx(target_revision)
                self._conn.execute("COMMIT")
                return lot_keys
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _fence_resume_sessions_in_tx(self, target_revision: int) -> tuple[str, ...]:
        """Mark newer open resume sessions aborted; must run inside an open transaction."""
        rows = self._conn.execute(
            "SELECT lot_key FROM resume_batch_sessions WHERE status = 'open' AND rule_revision > ? "
            "ORDER BY lot_key",
            (target_revision,),
        ).fetchall()
        lot_keys = tuple(str(r["lot_key"]) for r in rows)
        if lot_keys:
            placeholders = ",".join("?" for _ in lot_keys)
            self._conn.execute(
                f"UPDATE resume_batch_sessions SET status = 'aborted' WHERE lot_key IN ({placeholders})",
                lot_keys,
            )
        return lot_keys
