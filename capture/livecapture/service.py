"""The capture service: poll feeds, keep benign tasks queued, claim, capture, record."""

from __future__ import annotations

import hashlib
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


def _split(task_id: str) -> bool:
    return int(hashlib.sha256(b"holdings:" + task_id.encode()).hexdigest(), 16) % 2 == 1


# Whether the stub wallet fakes holdings for a task, by holdings mode. `split` decides by the task id alone, so a
# retried task keeps its arm. A record's crawler.wallet.fake_holdings is the arm its capture had.
HOLDINGS = {"empty": lambda task_id: False, "fake": lambda task_id: True, "split": _split}


def process(
    db: TaskDB, browser: crawl.Browser, task: Task, paths: Paths, version: str, stop=lambda: False, final=False,
    holdings: str = "empty",
):
    """Capture one claimed task and settle it. Returns (Capture, record path or None when the task is requeued)."""
    sources = db.sources(task.url, now_ms())
    cap = crawl.capture(
        browser, task, sources=sources, code_version=version, stop=stop, fake_holdings=HOLDINGS[holdings](task.task_id)
    )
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


class _Walk:
    """One list's homepages in its seeded order, skipping homepages that already have a task."""

    def __init__(self, name: str, blist: feeds.BenignList, homes: list[feeds.Home]):
        self.name, self.blist = name, blist
        self.sites = {feeds.site(h.url) for h in homes}
        self.order = feeds.home_order(homes, seed=blist.seed or name)
        self.next = 0

    def take(self, db: TaskDB, now: float) -> Task | None:
        while self.next < len(self.order):
            home = self.order[self.next]
            self.next += 1
            t = new_task(home.url, "benign", self.name, "home", now, rank=home.rank, tranco_list=self.blist.tranco_list)
            if not db.exists(t.task_id):
                return t
        return None


class Benign:
    """Homepage tasks from the enabled lists, one list after another in turn."""

    def __init__(self, lists: dict[str, feeds.BenignList]):
        self.lists = lists
        self.walks: dict[str, _Walk] = {}
        self.turn = 0

    def load(self, folder: Path) -> None:
        """Load each list not loaded yet, in registry order. A crypto list waits for the crypto lists before it,
        because a site they hold drops from it."""
        held: set[str] = set()
        waiting = False
        for name, blist in self.lists.items():
            if name not in self.walks and not (blist.crypto and waiting):
                try:
                    homes = feeds.load_homes(folder / name, blist)
                    self.walks[name] = _Walk(name, blist, feeds.by_site(homes, held) if blist.crypto else homes)
                except Exception as e:
                    log.warning("benign list %s unavailable: %s", name, e)
            if blist.crypto:
                if name in self.walks:
                    held |= self.walks[name].sites
                else:
                    waiting = True

    def take(self, db: TaskDB, n: int) -> list[Task]:
        """Up to n homepage tasks. The turn moves over every enabled list, so a list that is used up or not loaded
        keeps its place in the rotation and the others keep their order."""
        out: list[Task] = []
        now = now_ms()
        names = list(self.lists)
        idle = 0
        while len(out) < n and idle < len(names):
            walk = self.walks.get(names[self.turn % len(names)])
            self.turn += 1
            task = walk.take(db, now) if walk else None
            if task is None:
                idle += 1
            else:
                idle = 0
                out.append(task)
        return out


def poll(db: TaskDB, paths: Paths, source: str, feed: feeds.Feed) -> None:
    at = now_ms()
    try:
        content = feed.download(feeds.fetch) if feed.download else feeds.fetch(feed.url)
        urls = feed.parse(content.decode("utf-8", "replace"))
        if not urls:
            raise ValueError("lists no URL")  # such as an error page served with status 200, which must not be the baseline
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


def serve(
    data: Path, *, phish_feeds: dict[str, feeds.Feed], benign_lists: dict[str, feeds.BenignList], benign_queue=BENIGN_QUEUE,
    holdings: str = "empty",
) -> int:
    paths = Paths(data)
    db = TaskDB(paths.db)
    db.reconcile(paths.captures)
    version = code_version()
    stop = threading.Event()
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    benign = Benign(benign_lists)
    browser: crawl.Browser | None = None
    last_label = None
    log.info("serving %s at %s", data, version)
    try:
        while not stop.is_set():
            for source, feed in phish_feeds.items():
                last = db.last_poll(source)
                if last is None or now_ms() - last >= feed.poll_s * 1000:
                    poll(db, paths, source, feed)
            if (need := benign_queue - db.queued("benign")) > 0:
                benign.load(paths.feeds)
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
                cap, record = process(db, browser, task, paths, version, stop=stop.is_set, holdings=holdings)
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


def once(data: Path, url: str, label: str, holdings: str = "empty") -> Path | None:
    paths = Paths(data)
    db = TaskDB(paths.db)
    at = now_ms()
    task = new_task(url, label, "manual", "feed" if label == "phish" else "home", at)
    db.enqueue([task], seen_at=at)
    task = db.claim(task.task_id)
    with crawl.Browser() as browser:
        _, record = process(db, browser, task, paths, code_version(), final=True, holdings=holdings)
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
