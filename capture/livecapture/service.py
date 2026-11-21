"""The capture service: poll feeds, keep benign tasks queued, claim, capture, record."""

from __future__ import annotations

import logging
import random
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import crawl, feeds
from .taskdb import MAX_ATTEMPTS, Task, TaskDB, new_task, next_state

log = logging.getLogger("livecapture")

RELAUNCH_EVERY = 50
MIN_FREE_BYTES = 2 << 30
BENIGN_QUEUE = 20
IDLE_S = 5
LOW_DISK_S = 60
LAUNCH_RETRY_S = 30


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def db(self) -> Path:
        return self.root / "state" / "tasks.sqlite"

    @property
    def captures(self) -> Path:
        return self.root / "captures"

    @property
    def feeds(self) -> Path:
        return self.root / "feeds"

    @property
    def tranco(self) -> Path:
        return self.feeds / "tranco" / f"{feeds.TRANCO_LIST}.csv"


def code_version() -> str:
    version = crawl.ROOT / "VERSION"
    if version.exists():
        return version.read_text().strip() or "unknown"
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=crawl.ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def now_ms() -> float:
    return round(time.time() * 1000, 1)


def process(db: TaskDB, browser: crawl.Browser, task: Task, paths: Paths, version: str, stop=lambda: False, final=False):
    """Capture one claimed task and settle it. Returns (Capture, record path or None when the task is requeued)."""
    sources = db.sources(task.url, now_ms())
    cap = crawl.capture(browser, task, sources=sources, code_version=version, stop=stop)
    state = next_state(MAX_ATTEMPTS if final else task.attempts, cap.outcome)
    record = crawl.write_capture(paths.captures, cap) if state != "queued" else None
    rel = str(record.relative_to(paths.captures)) if record else None
    db.finish(task, state, cap.outcome, cap.record["started_at"], cap.record["finished_at"], rel)
    return cap, record


def derived_tasks(home: Task, cap: crawl.Capture, listed_at: float) -> list[Task]:
    loaded = cap.snapshot_html("loaded")
    if home.kind != "home" or cap.outcome != "loaded" or loaded is None:
        return []
    final_url, html = loaded
    pairs = feeds.derive(home.url, final_url, feeds.links_of(html, final_url), random.Random(home.task_id))
    return [
        new_task(url, "benign", home.source, kind, listed_at, rank=home.rank, parent=home.task_id, tranco_list=home.tranco_list)
        for kind, url in pairs
    ]


class _Benign:
    """Walks the seeded Tranco order, skipping homepages that already have a task."""

    def __init__(self, sites: list[tuple[int, str]]):
        self.order = feeds.home_order(sites)
        self.next = 0

    def take(self, db: TaskDB, n: int) -> list[Task]:
        out = []
        now = now_ms()
        while len(out) < n and self.next < len(self.order):
            rank, domain = self.order[self.next]
            self.next += 1
            t = new_task(f"https://{domain}/", "benign", "tranco", "home", now, rank=rank, tranco_list=feeds.TRANCO_LIST)
            if not db.exists(t.task_id):
                out.append(t)
        return out


def poll(db: TaskDB, paths: Paths, source: str, feed: feeds.Feed) -> None:
    at = now_ms()
    try:
        content = feeds.fetch(feed.url)
        urls = feed.parse(content.decode("utf-8", "replace"))
    except Exception as e:
        log.warning("feed %s failed: %s", source, e)
        db.polled(source, at, ok=False, error=str(e)[:500])
        return
    listed = len(urls)
    if feed.new_only:
        previous = feeds.latest_snapshot(paths.feeds / source)
        old = set(urls if previous is None else feed.parse(previous.decode("utf-8", "replace")))
        urls = [u for u in urls if u not in old]
    feeds.save_snapshot(paths.feeds / source, content, datetime.now(timezone.utc))
    added = db.enqueue([new_task(u, "phish", source, "feed", at) for u in urls], seen_at=at)
    db.polled(source, at, ok=True, urls=listed)
    log.info("feed %s: %d urls, %d new", source, listed, added)


def serve(data: Path, *, phish_feeds=feeds.PHISH_FEEDS, benign_queue=BENIGN_QUEUE) -> int:
    paths = Paths(data)
    db = TaskDB(paths.db)
    db.reconcile(paths.captures)
    version = code_version()
    stop = threading.Event()
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    benign: _Benign | None = None
    browser: crawl.Browser | None = None
    last_label = None
    log.info("serving %s at %s", data, version)
    try:
        while not stop.is_set():
            for source, feed in phish_feeds.items():
                last = db.last_poll(source)
                if last is None or now_ms() - last >= feed.poll_s * 1000:
                    poll(db, paths, source, feed)
            if benign is None and benign_queue > 0:
                try:
                    benign = _Benign(feeds.tranco_sites(paths.tranco))
                except Exception as e:
                    log.warning("tranco list unavailable: %s", e)
            if benign is not None and (need := benign_queue - db.queued("benign")) > 0:
                db.enqueue(benign.take(db, need), seen_at=now_ms())
            free = shutil.disk_usage(data).free
            if free < MIN_FREE_BYTES:
                log.warning("free disk %.2f GB is below 2 GB; not claiming", free / 2**30)
                stop.wait(LOW_DISK_S)
                continue
            if browser is not None and (browser.dead or browser.captures >= RELAUNCH_EVERY):
                browser.close()
                browser = None
            if browser is None:
                try:
                    browser = crawl.Browser()
                except Exception:
                    log.exception("browser launch failed; retrying in %d s", LAUNCH_RETRY_S)
                    stop.wait(LAUNCH_RETRY_S)
                    continue
            # Phish and benign take turns when both are queued, so a busy feed cannot starve the benign side.
            task = db.claim(first="benign" if last_label == "phish" else "phish")
            if task is None:
                stop.wait(IDLE_S)
                continue
            last_label = task.label
            try:
                started = time.monotonic()
                cap, record = process(db, browser, task, paths, version, stop=stop.is_set)
                log.info(
                    "%s %s/%s %s %.1fs%s", task.task_id, task.label, task.kind, cap.outcome,
                    time.monotonic() - started, "" if record else " (requeued)",
                )
                db.enqueue(derived_tasks(task, cap, now_ms()), seen_at=now_ms())
            except crawl.Abandoned:
                db.release(task)
                log.info("%s abandoned on shutdown", task.task_id)
            except Exception:
                log.exception("task %s failed", task.task_id)
                db.finish(task, next_state(task.attempts, "crashed"), "crashed", now_ms(), now_ms(), None)
                browser.dead = True
    finally:
        if browser is not None:
            browser.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    log.info("stopped")
    return 0


def once(data: Path, url: str, label: str) -> Path | None:
    paths = Paths(data)
    db = TaskDB(paths.db)
    at = now_ms()
    task = new_task(url, label, "manual", "feed" if label == "phish" else "home", at)
    db.enqueue([task], seen_at=at)
    task = db.claim(task.task_id)
    with crawl.Browser() as browser:
        _, record = process(db, browser, task, paths, code_version(), final=True)
    return record


def _iso(ms: float | None) -> str | None:
    return None if ms is None else datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat(timespec="seconds")


def status(data: Path) -> dict:
    out = TaskDB(Paths(data).db).summary()
    out["last_capture_at"] = _iso(out["last_capture_at"])
    for poll_state in out["feeds"].values():
        poll_state["polled_at"] = _iso(poll_state["polled_at"])
    out["free_disk_gb"] = round(shutil.disk_usage(data).free / 2**30, 2)
    return out
