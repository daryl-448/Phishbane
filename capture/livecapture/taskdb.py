"""The crawler's task table, `state/tasks.sqlite`. States: queued -> running -> done | failed, and running -> queued
when a crashed capture still has an attempt left."""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from .feeds import POLL_S

MAX_ATTEMPTS = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    label TEXT NOT NULL CHECK (label IN ('phish', 'benign')),
    source TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('feed', 'home', 'deep', 'login', 'notfound')),
    listed_at REAL NOT NULL,
    rank INTEGER,
    parent TEXT,
    tranco_list TEXT,
    state TEXT NOT NULL DEFAULT 'queued' CHECK (state IN ('queued', 'running', 'done', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    outcome TEXT,
    started_at REAL,
    finished_at REAL,
    record TEXT
);
CREATE INDEX IF NOT EXISTS tasks_state ON tasks (state);
CREATE TABLE IF NOT EXISTS sightings (
    url TEXT NOT NULL,
    source TEXT NOT NULL,
    seen_at REAL NOT NULL,
    PRIMARY KEY (url, source)
);
CREATE TABLE IF NOT EXISTS polls (
    source TEXT PRIMARY KEY,
    polled_at REAL NOT NULL,
    ok INTEGER NOT NULL,
    urls INTEGER,
    error TEXT
);
"""


@dataclass(frozen=True)
class Task:
    task_id: str
    url: str
    label: str
    source: str
    kind: str
    listed_at: float
    rank: int | None = None
    parent: str | None = None
    tranco_list: str | None = None
    attempts: int = 0

    def record(self) -> dict:
        """The CaptureTask columns that a Capture record carries."""
        fields = asdict(self)
        del fields["attempts"]
        return fields


def task_id(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def new_task(url: str, label: str, source: str, kind: str, listed_at: float, **extra) -> Task:
    return Task(task_id(url), url, label, source, kind, listed_at, **extra)


def next_state(attempts: int, outcome: str) -> str:
    """Only a crash retries. nav_error and timeout are final results."""
    if outcome != "crashed":
        return "done"
    return "queued" if attempts < MAX_ATTEMPTS else "failed"


_TASK_COLUMNS = tuple(Task.__dataclass_fields__)


class TaskDB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    @contextmanager
    def _tx(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    def reconcile(self, captures: Path) -> None:
        """Settle tasks a dead process left running. The capture JSON is the evidence that a capture finished."""
        for row in self.db.execute("SELECT task_id, attempts FROM tasks WHERE state = 'running'").fetchall():
            found = next(captures.glob(f"*/{row['task_id']}.json.gz"), None)
            if found is None:
                state = "failed" if row["attempts"] >= MAX_ATTEMPTS else "queued"
                self.db.execute("UPDATE tasks SET state = ? WHERE task_id = ?", (state, row["task_id"]))
                continue
            with gzip.open(found, "rt") as f:
                rec = json.load(f)
            self.db.execute(
                "UPDATE tasks SET state = 'done', outcome = ?, started_at = ?, finished_at = ?, record = ? WHERE task_id = ?",
                (rec["outcome"], rec["started_at"], rec["finished_at"], str(found.relative_to(captures)), row["task_id"]),
            )

    def enqueue(self, tasks: list[Task], seen_at: float) -> int:
        """Insert new tasks and record a sighting of each URL by its source. Re-listing a URL is a no-op."""
        added = 0
        with self._tx():
            for t in tasks:
                cur = self.db.execute(
                    "INSERT OR IGNORE INTO tasks (task_id, url, label, source, kind, listed_at, rank, parent, tranco_list)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (t.task_id, t.url, t.label, t.source, t.kind, t.listed_at, t.rank, t.parent, t.tranco_list),
                )
                added += cur.rowcount
                self.db.execute("INSERT OR IGNORE INTO sightings VALUES (?, ?, ?)", (t.url, t.source, seen_at))
        return added

    def claim(self, task_id: str | None = None, first: str = "phish") -> Task | None:
        """Mark the next task running, from label `first` while it has queued tasks: phish newest poll round first,
        benign oldest first. Within a round the feeds take turns, so a backlog from one feed cannot hold back the
        other. With task_id, that task."""
        with self._tx():
            if task_id is None:
                row = self.db.execute(
                    "SELECT * FROM (SELECT *, rowid AS rid, CAST(listed_at / :round AS INTEGER) AS round,"
                    " ROW_NUMBER() OVER (PARTITION BY label, CAST(listed_at / :round AS INTEGER), source"
                    " ORDER BY listed_at DESC, rowid) AS turn FROM tasks) WHERE state = 'queued'"
                    " ORDER BY label = :first DESC, CASE WHEN label = 'phish' THEN -round ELSE 0 END,"
                    " CASE WHEN label = 'phish' THEN turn ELSE 0 END,"
                    " CASE WHEN label = 'phish' THEN -listed_at ELSE listed_at END, rid LIMIT 1",
                    {"round": POLL_S * 1000, "first": first},
                ).fetchone()
            else:
                row = self.db.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            self.db.execute("UPDATE tasks SET state = 'running', attempts = attempts + 1 WHERE task_id = ?", (row["task_id"],))
        return Task(**{c: row[c] for c in _TASK_COLUMNS} | {"attempts": row["attempts"] + 1})

    def finish(self, task: Task, state: str, outcome: str, started_at: float, finished_at: float, record: str | None) -> None:
        self.db.execute(
            "UPDATE tasks SET state = ?, outcome = ?, started_at = ?, finished_at = ?, record = ? WHERE task_id = ?",
            (state, outcome, started_at, finished_at, record, task.task_id),
        )

    def release(self, task: Task) -> None:
        """Undo a claim whose capture was abandoned on shutdown."""
        self.db.execute(
            "UPDATE tasks SET state = 'queued', attempts = attempts - 1 WHERE task_id = ? AND state = 'running'", (task.task_id,)
        )

    def sources(self, url: str, before: float) -> list[str]:
        rows = self.db.execute("SELECT source FROM sightings WHERE url = ? AND seen_at <= ? ORDER BY seen_at, source", (url, before))
        return [r[0] for r in rows]

    def queued(self, label: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM tasks WHERE state = 'queued' AND label = ?", (label,)).fetchone()[0]

    def exists(self, task_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM tasks WHERE task_id = ?", (task_id,)).fetchone() is not None

    def polled(self, source: str, polled_at: float, ok: bool, urls: int | None = None, error: str | None = None) -> None:
        self.db.execute("INSERT OR REPLACE INTO polls VALUES (?, ?, ?, ?, ?)", (source, polled_at, int(ok), urls, error))

    def last_poll(self, source: str) -> float | None:
        row = self.db.execute("SELECT polled_at FROM polls WHERE source = ?", (source,)).fetchone()
        return row[0] if row else None

    def state(self, task_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()

    def summary(self) -> dict:
        def by(column: str) -> dict:
            rows = self.db.execute(f"SELECT {column}, COUNT(*) FROM tasks WHERE {column} IS NOT NULL GROUP BY {column}")
            return dict(rows.fetchall())

        per_day: dict[str, dict[str, int]] = {}
        for day, label, n in self.db.execute(
            "SELECT strftime('%Y-%m-%d', started_at / 1000, 'unixepoch'), label, COUNT(*) FROM tasks"
            " WHERE record IS NOT NULL GROUP BY 1, 2 ORDER BY 1"
        ):
            per_day.setdefault(day, {})[label] = n
        queue = dict(self.db.execute("SELECT label, COUNT(*) FROM tasks WHERE state = 'queued' GROUP BY label").fetchall())
        polls = {
            r["source"]: {"polled_at": r["polled_at"], "ok": bool(r["ok"]), "urls": r["urls"], "error": r["error"]}
            for r in self.db.execute("SELECT * FROM polls ORDER BY source")
        }
        return {
            "by_state": by("state"),
            "by_label": by("label"),
            "by_kind": by("kind"),
            "by_outcome": by("outcome"),
            "captures_per_day": per_day,
            "last_capture_at": self.db.execute("SELECT MAX(finished_at) FROM tasks WHERE record IS NOT NULL").fetchone()[0],
            "feeds": polls,
            "queue": {"phish": queue.get("phish", 0), "benign": queue.get("benign", 0), "total": sum(queue.values())},
        }
