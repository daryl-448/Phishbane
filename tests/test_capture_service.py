"""The service loop, the derived benign tasks, and the CLI, against local fixtures."""

import gzip
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from livecapture import service
from livecapture.taskdb import TaskDB, new_task

CAPTURE = Path(__file__).parent.parent / "capture"


def test_serve_captures_feed_tasks_and_exits_zero_on_sigterm(capture_server, tmp_path):
    first, second = f"{capture_server.url}/login.html", f"{capture_server.url}/late_field.html"
    feed = tmp_path / "feed.txt"
    feed.write_text(f"{first}\nnot a url\n{second}\n{first}\n")
    data = tmp_path / "data"
    db_path = data / "state" / "tasks.sqlite"
    code = (
        "import logging, sys; from pathlib import Path; from livecapture import service; logging.basicConfig(level=20); "
        f"sys.exit(service.serve(Path({str(data)!r}), phish_feeds={{'fixture': service.feeds.Feed({feed.as_uri()!r})}}, benign_queue=0))"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code], env=os.environ | {"PYTHONPATH": str(CAPTURE)}, stderr=subprocess.PIPE, text=True
    )
    try:
        deadline = time.monotonic() + 60
        while not (db_path.exists() and TaskDB(db_path).summary()["by_state"].get("done") == 1):
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(0.2)
        time.sleep(1)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=60) == 0
    finally:
        proc.kill()
    log = proc.stderr.read()

    db = TaskDB(db_path)
    done, queued = db.state(new_task(first, "phish", "", "", 0).task_id), db.state(new_task(second, "phish", "", "", 0).task_id)
    assert (done["state"], done["outcome"]) == ("done", "loaded")
    assert (queued["state"], queued["attempts"]) == ("queued", 0)
    assert f"{queued['task_id']} abandoned on shutdown" in log and "stopped" in log
    record = json.loads(gzip.decompress((data / "captures" / done["record"]).read_bytes()))
    assert record["task"]["label"] == "phish" and record["task"]["sources"] == ["fixture"]
    assert [p.name.endswith(".txt.gz") for p in (data / "feeds" / "fixture").iterdir()] == [True]
    assert db.summary()["feeds"]["fixture"]["urls"] == 2


def test_loaded_home_queues_same_site_benign_tasks(browser, capture_server, tmp_path):
    paths = service.Paths(tmp_path)
    db = TaskDB(paths.db)
    home = new_task(f"{capture_server.url}/home.html", "benign", "tranco", "home", 1.0, rank=42, tranco_list="GQ9JK")
    db.enqueue([home], seen_at=1.0)
    cap, record = service.process(db, browser, db.claim(), paths, "test")
    derived = {t.kind: t for t in service.derived_tasks(home, cap, 2.0)}
    assert set(derived) == {"deep", "login", "notfound"}
    assert derived["login"].url == f"{capture_server.url}/login.html"
    assert derived["deep"].url == f"{capture_server.url}/apis.html"
    assert derived["notfound"].url.startswith(capture_server.url + "/") and len(derived["notfound"].url.rsplit("/", 1)[1]) == 16
    assert {(t.parent, t.rank, t.tranco_list, t.label) for t in derived.values()} == {(home.task_id, 42, "GQ9JK", "benign")}
    assert record.exists() and db.state(home.task_id)["state"] == "done"


def test_once_then_status_from_the_cli(capture_server, tmp_path):
    env = os.environ | {"PYTHONPATH": str(CAPTURE)}
    url = f"{capture_server.url}/login.html"
    run = lambda *args: subprocess.run(
        [sys.executable, "-m", "livecapture", *args, "--data", str(tmp_path)], env=env, capture_output=True, text=True, timeout=120
    )
    once = run("once", url, "--label", "phish")
    assert once.returncode == 0, once.stderr
    record = Path(once.stdout.strip())
    assert record.is_file() and record.parent.parent == tmp_path / "captures"
    status = run("status")
    assert status.returncode == 0, status.stderr
    out = json.loads(status.stdout)
    assert out["by_state"] == {"done": 1} and out["by_outcome"] == {"loaded": 1}
    assert list(out["captures_per_day"].values()) == [{"phish": 1}]
    assert out["queue"]["total"] == 0 and out["last_capture_at"] and out["free_disk_gb"] > 0



def test_a_feed_body_that_does_not_parse_is_a_failed_poll(tmp_path):
    body = tmp_path / "feed.txt"
    body.write_text("rate limited")
    paths = service.Paths(tmp_path / "data")
    db = TaskDB(paths.db)
    service.poll(db, paths, "bad", service.feeds.Feed(body.as_uri(), parse=int))
    poll = db.summary()["feeds"]["bad"]
    assert poll["ok"] is False and "invalid literal" in poll["error"]
    assert db.summary()["queue"]["total"] == 0 and not (paths.feeds / "bad").exists()


def test_a_growing_list_queues_only_its_new_entries(tmp_path):
    body = tmp_path / "domains.txt"
    paths = service.Paths(tmp_path / "data")
    db = TaskDB(paths.db)
    feed = service.feeds.Feed(body.as_uri(), parse=service.feeds.parse_domains, new_only=True)
    body.write_text("old-1.test\nold-2.test\n")
    service.poll(db, paths, "certpl", feed)
    assert db.summary()["queue"]["total"] == 0 and len(list((paths.feeds / "certpl").iterdir())) == 1
    assert db.summary()["feeds"]["certpl"]["urls"] == 2
    body.write_text("old-1.test\nnew.test\nold-2.test\n")
    service.poll(db, paths, "certpl", feed)
    service.poll(db, paths, "certpl", feed)
    task = db.claim()
    assert (task.url, task.source, task.label) == ("https://new.test/", "certpl", "phish") and db.claim() is None
