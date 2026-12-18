"""WAL-backed, irreversible attempts and recoverable exposure accounting."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import time

from .data import canonical, digest


class Ledger:
    def __init__(self, path: Path, identity):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS run (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS attempts (
                phase TEXT NOT NULL, idx INTEGER NOT NULL, receipt TEXT NOT NULL,
                status TEXT NOT NULL, PRIMARY KEY (phase, idx));
            CREATE TABLE IF NOT EXISTS recoveries (
                phase TEXT NOT NULL, reason TEXT NOT NULL, cursor INTEGER NOT NULL,
                created REAL NOT NULL);
        """)
        stored = self.get("identity")
        if stored is not None and stored != identity:
            raise ValueError("Run directory identity disagrees with the immutable campaign plan")
        if stored is None:
            self.set("identity", identity)
            self.set("created", time.time())

    def get(self, key):
        row = self.db.execute("SELECT value FROM run WHERE key=?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def set(self, key, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO run VALUES (?, ?)",
                            (key, canonical(value).decode()))

    def begin_rollback(self, pending):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO run VALUES (?, ?)",
                            ("rollback_used", canonical({"phase": pending["phase"],
                                                         "attempt": pending["attempt"]}).decode()))
            self.db.execute("INSERT OR REPLACE INTO run VALUES (?, ?)",
                            ("pending_rollback", canonical(pending).decode()))

    def cursor(self, phase):
        return self.db.execute("SELECT COUNT(*) FROM attempts WHERE phase=?",
                               (phase,)).fetchone()[0]

    def reserve(self, phase, idx, receipt):
        if self.cursor(phase) != idx:
            raise ValueError("Attempt cursor must advance exactly once")
        with self.db:
            self.db.execute("INSERT INTO attempts VALUES (?, ?, ?, 'reserved')",
                            (phase, idx, canonical(receipt).decode()))

    def complete(self, phase, idx, skipped, *, skip_streak=None, diagnostic=None):
        with self.db:
            changed = self.db.execute(
                "UPDATE attempts SET status=? WHERE phase=? AND idx=? AND status='reserved'",
                ("amp_skipped" if skipped else "diagnostic_discarded" if phase == "startup" else "retained",
                 phase, idx)).rowcount
            if changed != 1:
                raise ValueError("An optimizer outcome needs one existing reservation")
            if diagnostic is not None:
                self.db.execute("INSERT OR REPLACE INTO run VALUES (?, ?)",
                                (f"startup_result_{idx}", canonical(diagnostic).decode()))
            if skip_streak is not None:
                self.db.execute("INSERT OR REPLACE INTO run VALUES (?, ?)",
                                (f"amp_skip_streak_{phase}", str(skip_streak)))

    def startup_state(self):
        return list(self.db.execute("SELECT idx, status FROM attempts WHERE phase='startup' ORDER BY idx"))

    def require_startup_success(self, updates):
        from dataclasses import asdict

        rows = self.db.execute("SELECT idx, status, receipt FROM attempts WHERE phase='startup' ORDER BY idx")
        actual = [(idx, status, json.loads(receipt).get("allocation_sha256"))
                  for idx, status, receipt in rows]
        expected = [(idx, "diagnostic_discarded", digest(asdict(update))) for idx, update in enumerate(updates)]
        if not updates or actual != expected or not self.get("startup_passed"):
            raise ValueError("The reserved startup plan has no matching successful diagnostic ledger")

    def recover(self, phase, cursor, reason):
        if reason not in {"rollback", "resume", "timeout", "oom"}:
            raise ValueError("Invalid recovery reason")
        with self.db:
            self.db.execute("UPDATE attempts SET status=? WHERE phase=? AND idx>=? "
                            "AND status IN ('retained', 'reserved')",
                            ("discarded_" + reason, phase, cursor))
            self.db.execute("INSERT INTO recoveries VALUES (?, ?, ?, ?)",
                            (phase, reason, cursor, time.time()))

    def totals(self):
        totals = defaultdict(lambda: defaultdict(Counter))
        for phase, receipt, status in self.db.execute("SELECT phase, receipt, status FROM attempts"):
            totals[phase]["presentations"][status] += 1
            for category, counts in json.loads(receipt).items():
                if isinstance(counts, dict):
                    totals[phase][f"consumed_{category}"].update(counts)
                    totals[phase][f"{status}_{category}"].update(counts)
        return {phase: {name: dict(counts) for name, counts in table.items()}
                for phase, table in totals.items()}
