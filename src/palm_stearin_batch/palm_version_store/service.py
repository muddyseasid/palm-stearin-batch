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
