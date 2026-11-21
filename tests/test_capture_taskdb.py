import gzip
import json

from livecapture.taskdb import TaskDB, new_task, next_state


def db_at(tmp_path) -> TaskDB:
    return TaskDB(tmp_path / "state" / "tasks.sqlite")


def phish(url, listed_at):
    return new_task(url, "phish", "openphish", "feed", listed_at)


def benign(url, listed_at):
    return new_task(url, "benign", "tranco", "home", listed_at, rank=7, tranco_list="GQ9JK")


def test_enqueue_is_idempotent_and_records_sightings(tmp_path):
    db = db_at(tmp_path)
    assert db.enqueue([phish("https://a.test/x", 1000)], seen_at=1000) == 1
    assert db.enqueue([phish("https://a.test/x", 2000)], seen_at=2000) == 0
    assert db.enqueue([new_task("https://a.test/x", "phish", "phishunt", "feed", 3000)], seen_at=3000) == 0
    row = db.state(phish("https://a.test/x", 0).task_id)
    assert (row["listed_at"], row["source"], row["state"]) == (1000, "openphish", "queued")
    assert db.sources("https://a.test/x", before=2500) == ["openphish"]
    assert db.sources("https://a.test/x", before=3000) == ["openphish", "phishunt"]


def test_claim_order_newest_phish_then_oldest_benign(tmp_path):
    db = db_at(tmp_path)
    db.enqueue([benign("https://b1.test/", 100), benign("https://b2.test/", 50)], seen_at=100)
    db.enqueue([phish("https://old.test/", 1000), phish("https://new.test/", 2000)], seen_at=2000)
    order = []
    while (t := db.claim()) is not None:
        order.append(t.url)
    assert order == ["https://new.test/", "https://old.test/", "https://b2.test/", "https://b1.test/"]


def test_feeds_take_turns_within_a_poll_round(tmp_path):
    db = db_at(tmp_path)
    db.enqueue([phish(f"https://o{i}.test/", 10_000) for i in range(3)], seen_at=10_000)
    db.enqueue([new_task(f"https://h{i}.test/", "phish", "phishunt", "feed", 11_000) for i in range(2)], seen_at=11_000)
    db.enqueue([phish("https://next-round.test/", 400_000)], seen_at=400_000)
    order = []
    while (t := db.claim()) is not None:
        order.append(t.url)
    assert order == ["https://next-round.test/", "https://h0.test/", "https://o0.test/", "https://h1.test/",
                     "https://o1.test/", "https://o2.test/"]


def test_claim_takes_the_first_label_while_it_has_tasks(tmp_path):
    db = db_at(tmp_path)
    db.enqueue([phish("https://p.test/", 2000), benign("https://b1.test/", 100), benign("https://b2.test/", 50)], seen_at=2000)
    order = [db.claim(first="benign").url, db.claim(first="phish").url, db.claim(first="phish").url]
    assert order == ["https://b2.test/", "https://p.test/", "https://b1.test/"]


def test_crash_retries_once_then_fails(tmp_path):
    db = db_at(tmp_path)
    db.enqueue([phish("https://a.test/", 1)], seen_at=1)
    first = db.claim()
    db = db_at(tmp_path)  # the process died mid-capture
    db.reconcile(tmp_path / "captures")
    assert db.state(first.task_id)["state"] == "queued"
    second = db.claim()
    assert second.attempts == 2
    db = db_at(tmp_path)
    db.reconcile(tmp_path / "captures")
    assert db.state(first.task_id)["state"] == "failed"
    assert db.claim() is None


def test_running_task_with_record_reconciles_to_done(tmp_path):
    db = db_at(tmp_path)
    db.enqueue([phish("https://a.test/", 1)], seen_at=1)
    task = db.claim()
    day = tmp_path / "captures" / "2026-11-21"
    day.mkdir(parents=True)
    record = {"outcome": "nav_error", "started_at": 5.0, "finished_at": 9.0}
    (day / f"{task.task_id}.json.gz").write_bytes(gzip.compress(json.dumps(record).encode()))
    db = db_at(tmp_path)
    db.reconcile(tmp_path / "captures")
    row = db.state(task.task_id)
    assert (row["state"], row["outcome"], row["record"]) == ("done", "nav_error", f"2026-11-21/{task.task_id}.json.gz")


def test_only_crashes_retry():
    assert [next_state(1, o) for o in ("loaded", "nav_error", "timeout", "crashed")] == ["done", "done", "done", "queued"]
    assert next_state(2, "crashed") == "failed"


def test_released_task_keeps_its_attempts(tmp_path):
    db = db_at(tmp_path)
    db.enqueue([phish("https://a.test/", 1)], seen_at=1)
    db.release(db.claim())
    assert db.claim().attempts == 1
