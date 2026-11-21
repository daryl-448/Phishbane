"""The capture protocol end to end through crawl.py on a fixture login page."""

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from livecapture.crawl import capture, pick_fields, write_capture
from livecapture.taskdb import new_task


def test_capture_types_into_the_identifier_and_never_records_the_value(browser, capture_server, tmp_path):
    url = f"{capture_server.url}/echo_login.html"
    task = new_task(url, "phish", "openphish", "feed", 1.0)
    start = len(capture_server.log)
    cap = capture(browser, task, sources=["openphish"], code_version="test")
    path = write_capture(tmp_path, cap)
    requests = capture_server.log[start:]

    exfil = [parse_qs(urlsplit(p).query)["v"][0] for m, p in requests if urlsplit(p).path == "/log"]
    typed = exfil[-1]
    assert typed.endswith("@example.com") and len(typed) == 22
    assert not any(m == "POST" for m, _ in requests)

    text = gzip.decompress(path.read_bytes()).decode()
    rec = json.loads(text)
    assert typed not in text and quote(typed, safe="") not in text and typed[:10] not in text
    assert rec["outcome"] == "loaded" and rec["task"]["sources"] == ["openphish"]
    assert [s["trigger"] for s in rec["snapshots"]] == ["loaded", "focus", "typed"]
    shots = [s["screenshot"] for s in rec["snapshots"] if s["screenshot"]]
    assert shots == [f"{task.task_id}-loaded.jpg", f"{task.task_id}-focus.jpg"]
    assert all((path.parent / name).read_bytes()[:2] == b"\xff\xd8" for name in shots)
    assert sorted(p.name for p in path.parent.iterdir()) == sorted([path.name, *shots])

    events = rec["events"]
    click = next(i for i, e in enumerate(events) if e["src"] == "crawler" and e["type"] == "click")
    inputs = [i for i, e in enumerate(events) if e["src"] == "page" and e["type"] == "input"]
    assert events[click]["kind"] == "identifier" and "error" not in events[click]
    assert inputs and click < inputs[0]
    assert [events[i]["length"] for i in inputs] == list(range(1, len(typed) + 1))
    assert all(set(events[i]) == {"t", "src", "doc", "type", "path", "kind", "length"} for i in inputs)
    assert rec["response"]["status"] == 200 and rec["navigations"][-1]["url"] == url


def test_pick_fields_puts_identifiers_then_top_document_first():
    starts = [
        {"src": "page", "type": "doc_start", "doc": "top", "top": True},
        {"src": "page", "type": "doc_start", "doc": "frame", "top": False},
    ]
    field = lambda doc, path, kind, visible=True: {
        "src": "page", "type": "credential_field", "doc": doc, "path": path, "kind": kind, "visible": visible,
    }
    events = starts + [
        field("top", "p1", "password"),
        field("frame", "f1", "identifier"),
        field("top", "i1", "identifier", visible=False),
        field("top", "i2", "identifier"),
        field("top", "i1", "identifier"),
        field("gone", "g1", "identifier"),
    ]
    picked = [(e["doc"], e["path"]) for e in pick_fields(events, {"top": [], "frame": []})]
    assert picked == [("top", "i1"), ("top", "i2"), ("frame", "f1"), ("top", "p1")]


def test_hung_renderer_ends_as_timeout(capture_server):
    """A page that loops forever blocks page.content(), which has no timeout. The watchdog kills the browser."""
    code = f"""
from livecapture import crawl
from livecapture.taskdb import new_task
crawl.CAPTURE_S, crawl.WATCHDOG_GRACE_S = 8, 3
with crawl.Browser() as b:
    cap = crawl.capture(b, new_task({capture_server.url + "/hang.html"!r}, "phish", "x", "feed", 1.0), sources=[], code_version="t")
    print(cap.outcome, b.dead, cap.record["error"], cap.record["finished_at"] - cap.record["started_at"])
"""
    env = os.environ | {"PYTHONPATH": str(Path(__file__).parent.parent / "capture")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    outcome, dead, *error, ms = out.stdout.split()
    assert (outcome, dead) == ("timeout", "True"), out.stderr
    assert " ".join(error).startswith("watchdog killed the browser") and 10_000 < float(ms) < 20_000


def test_click_finds_a_field_whose_path_went_stale(browser, capture_server):
    task = new_task(f"{capture_server.url}/stale_path.html", "benign", "tranco", "home", 1.0)
    rec = capture(browser, task, sources=[], code_version="test").record
    field = next(e for e in rec["events"] if e["type"] == "credential_field")
    click = next(e for e in rec["events"] if e["type"] == "click")
    assert field["via"] == "parse" and click["selector"] == 'css=input[id="contact-email"]' and "error" not in click
    assert any(e["type"] == "input" for e in rec["events"])
    assert [s["trigger"] for s in rec["snapshots"]] == ["loaded", "focus", "typed"]
