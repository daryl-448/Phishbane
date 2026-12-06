import copy
import math
import re
from pathlib import Path

import pyarrow as pa

from antiphish import timeline as tl

HTML = "<html><head><title>Sign in</title></head><body><form><input type=password></form></body></html>"
TRAIN_START = tl.SPLITS["train"][0]
URL = "https://login.example.com/x"


def page(t, type_, doc="d1", **kw):
    return {"t": t, "src": "page", "doc": doc, "type": type_, **kw}


def crawler(t, type_, **kw):
    return {"t": t, "src": "crawler", "doc": None, "type": type_, **kw}


def record(events, started=TRAIN_START + 1000.0, requests=(), url=URL):
    """A phish capture whose snapshots take the t of their crawler `snapshot` events, each with its own HTML."""
    snaps = [{"t": e["t"], "trigger": e["trigger"], "url": url, "html_sha256": e["trigger"], "screenshot": None}
             for e in events if e["src"] == "crawler" and e["type"] == "snapshot"]
    return {
        "schema": 1,
        "task": {"task_id": "t1", "url": url, "label": "phish", "source": "openphish", "kind": "feed",
                 "listed_at": started - 60_000, "rank": None, "parent": None, "sources": []},
        "started_at": started,
        "finished_at": started + 20_000,
        "outcome": "loaded",
        "error": None,
        "response": {"status": 200, "url": url},
        "navigations": [{"t": e["t"], "url": e["url"]} for e in events if e["type"] == "nav"],
        "requests": list(requests),
        "events": events,
        "snapshots": snaps,
        "html": {s["trigger"]: HTML.replace("Sign in", s["trigger"]) for s in snaps},
    }


def timeline(s=TRAIN_START + 1000.0):
    """goto, load, `loaded` at +10, click, `focus` at +40, type at +50, `typed` at +60, end at +70."""
    return record([
        crawler(s + 1, "goto", url=URL),
        crawler(s + 2, "response", status=200, url=URL),
        crawler(s + 2, "nav", url=URL),
        page(s + 3, "doc_start", url=URL, top=True, referrer=""),
        page(s + 5, "dom_ready"),
        page(s + 7, "load"),
        page(s + 8, "credential_field", path="p", kind="password", visible=True, via="parse"),
        crawler(s + 10, "snapshot", trigger="loaded"),
        crawler(s + 30, "click", path="p"),
        page(s + 31, "focus", path="p", credential=True, kind="password"),
        page(s + 32, "mutations", added=1, removed=0, attributes=2, forms=0, inputs=0, iframes=0, scripts=0),
        crawler(s + 40, "snapshot", trigger="focus"),
        crawler(s + 50, "type", kind="password", length=10),
        page(s + 51, "input", path="p", kind="password", length=1),
        crawler(s + 60, "snapshot", trigger="typed"),
        crawler(s + 70, "end", outcome="loaded"),
    ], started=s)


def index(rec, type_, trigger=None):
    return next(i for i, e in enumerate(rec["events"])
                if e["type"] == type_ and (trigger is None or e.get("trigger") == trigger))


def test_cutoff_is_the_first_type_event_or_else_the_end_event():
    s = TRAIN_START + 1000.0
    rec = timeline()
    assert tl.cutoff(rec) == s + 50 and tl.pre_cutoff_inputs(rec) == 0
    rec["events"].insert(index(rec, "snapshot", "focus"), page(s + 35, "input", path="p", kind="password", length=0))
    assert tl.cutoff(rec) == s + 50 and tl.pre_cutoff_inputs(rec) == 1
    untyped = timeline()
    del untyped["events"][index(untyped, "type")]
    assert tl.cutoff(untyped) == s + 70 and tl.pre_cutoff_inputs(untyped) == 1


def test_two_points_and_last_reads_the_latest_snapshot_before_the_cutoff():
    rec = timeline()
    loaded, last = tl.points(rec)
    assert (loaded.name, loaded.stop, loaded.snapshot["trigger"]) == ("loaded", index(rec, "snapshot", "loaded"),
                                                                      "loaded")
    assert (last.name, last.stop, last.t, last.snapshot["trigger"]) == ("last", index(rec, "type"), tl.cutoff(rec),
                                                                        "focus")

    # A focus marker that arrives after the type event is past the cutoff, so last falls back to loaded.
    focus = rec["events"].pop(index(rec, "snapshot", "focus"))
    rec["events"].insert(index(rec, "type") + 1, focus)
    assert [p.snapshot["trigger"] for p in tl.points(rec)] == ["loaded", "loaded"]

    # A later snapshot without HTML is skipped too.
    rec = timeline()
    rec["snapshots"][1]["html_sha256"] = None
    assert tl.points(rec)[1].snapshot["trigger"] == "loaded"


def test_last_without_typing_reads_everything_before_the_end_event():
    s = TRAIN_START + 1000.0
    rec = timeline()
    del rec["events"][index(rec, "type")]
    submit = page(s + 65, "submit", action="https://x.test/", method="post", via="event")
    rec["events"].insert(index(rec, "end"), submit)
    last = tl.points(rec)[1]
    assert rec["events"][last.stop]["type"] == "end" and last.t == s + 70
    assert tl.event_features(rec, last.stop)["submit"] == 1
    assert tl.event_features(rec, tl.points(rec)[0].stop)["submit"] == 0


def test_no_points_unless_the_loaded_snapshot_has_html():
    rec = timeline()
    rec["snapshots"] = [s for s in rec["snapshots"] if s["trigger"] != "loaded"]
    assert tl.points(rec) == [] and tl.replay(rec, rec["started_at"]) == []
    for broken in (None, "missing"):
        rec = timeline()
        rec["snapshots"][0]["html_sha256"] = broken
        assert tl.replay(rec, rec["started_at"]) == []
    rec = record([crawler(TRAIN_START + 2, "goto", url=URL), crawler(TRAIN_START + 3, "end", outcome="nav_error")])
    assert tl.replay(rec, rec["started_at"]) == []


def test_events_that_arrive_after_a_point_do_not_change_it():
    s = TRAIN_START + 1000.0
    rec = timeline()
    stop = tl.points(rec)[0].stop
    before = tl.event_features(rec, stop)
    late = [
        page(s + 4, "submit", action="https://x.test/", method="post", via="event"),  # early t, late arrival
        page(s + 4, "doc_start", doc="d2", url="https://other.test/", top=True, referrer=""),
        page(s + 4, "mutations", added=50, removed=0, attributes=0, forms=1, inputs=1, iframes=0, scripts=0),
        page(s + 4, "api_first", api="eval", category="code"),
        page(s + 4, "counts", counts={"eval": 9}),
        crawler(s + 4, "nav", url="https://other.test/"),
    ]
    rec["events"][stop + 1:stop + 1] = late
    rec["requests"].append({"t": s + 11, "url": "https://cdn.test/a.js", "method": "GET", "type": "script",
                            "status": 200})
    assert tl.event_features(rec, tl.points(rec)[0].stop) == before

    # The same events arriving before the marker do count.
    rec["events"][stop:stop] = late
    moved = tl.event_features(rec, tl.points(rec)[0].stop)
    assert moved["submit"] == 1 and moved["mut_added"] == 50 and moved["api_code"] == 1 and moved["docs_top"] == 2
    assert moved["calls_code"] == math.log1p(9) and moved["offsite"] == 1


def test_event_features_ignore_banned_inputs():
    s = TRAIN_START + 1000.0
    rec = timeline()
    rec["requests"] = [{"t": s + 2.5, "url": "https://cdn.test/a.js?u=1", "method": "GET", "type": "script",
                        "status": 200}]
    base = [tl.event_features(rec, p.stop) for p in tl.points(rec)]

    changed = copy.deepcopy(rec)
    shift = 86_400_000.0  # absolute time moves a day
    for item in changed["events"] + changed["requests"]:
        item["t"] += shift
    changed["started_at"] += shift
    changed["requests"][0].update(url="https://cdn.test/other/path.js?q=2", status=404)
    changed["response"] = {"status": 404, "url": "https://elsewhere.test/"}
    changed["outcome"] = "timeout"
    changed["task"].update(kind="notfound", source="tranco", rank=5)
    loaded = index(changed, "snapshot", "loaded")
    changed["events"][loaded:loaded] = [
        page(s + shift + 9, "focus", path="p", credential=True, kind="password"),
        page(s + shift + 9, "input", path="p", kind="password", length=0),
        crawler(s + shift + 9, "response", status=404, url=URL),
        crawler(s + shift + 9, "mouse", action="move"),
        crawler(s + shift + 9, "settled", load=True),
    ]
    for e in changed["events"]:
        if e["type"] == "focus":
            e["credential"] = False
    assert [tl.event_features(changed, p.stop) for p in tl.points(changed)] == base
    assert not {"focus", "input"} & set(tl.Seen.of(changed, tl.points(changed)[1].stop).page)


def test_features_on_a_hand_built_prefix():
    s = TRAIN_START + 1000.0
    events = [
        crawler(s + 1, "nav", url="https://short.test/r"),
        crawler(s + 2, "nav", url="https://kit.test/login"),
        crawler(s + 3, "nav", url="chrome-error://chromewebdata/"),
        page(s + 100, "doc_start", url="https://short.test/r", top=True, referrer=""),
        page(s + 110, "doc_start", doc="d2", url="https://kit.test/login", top=True, referrer=""),
        page(s + 111, "doc_start", doc="f1", url="about:blank", top=False, referrer=""),
        page(s + 140, "dom_ready", doc="d2"),
        page(s + 120, "credential_field", path="a", kind="identifier", visible=False, via="parse"),
        page(s + 121, "credential_field", path="a", kind="identifier", visible=True, via="mutation"),
        page(s + 122, "credential_field", path="b", kind="password", visible=True, via="mutation"),
        page(s + 123, "credential_field", path="c", kind="otp", visible=False, via="parse"),
        page(s + 130, "counts", counts={"setTimeout": 5, "setTimeout:string": 2, "atob": 1}),
        page(s + 131, "counts", counts={"setTimeout": 7, "setTimeout:string": 2, "atob": 1}),
        page(s + 132, "counts", doc="f1", counts={"navigator.webdriver": 3}),
        page(s + 133, "mutations", added="many", removed=2),
        page("late", "submit"),
        crawler(s + 10, "snapshot", trigger="loaded"),
    ]
    requests = [
        {"t": s + 0.5, "url": "https://short.test/r", "method": "GET", "type": "document", "status": 301},
        {"t": s + 2.5, "url": "https://kit.test/a.css", "method": "GET", "type": "stylesheet", "status": 200},
        {"t": s + 2.6, "url": "https://cdn.test/a.js", "method": "POST", "type": "script", "status": None},
        {"t": s + 2.7, "url": "data:image/png;base64,xx", "method": "GET", "type": "eventsource", "status": 200},
        {"t": s + 10, "url": "https://kit.test/late", "method": "GET", "type": "fetch", "status": 200},
    ]
    rec = record(events, requests=requests, url="https://short.test/r")
    f = tl.event_features(rec, tl.points(rec)[0].stop)
    assert f["docs"] == 3 and f["docs_top"] == 2
    assert f["nav_domains"] == 2 and f["offsite"] == 1
    assert f["requests"] == 4 and f["req_document"] == 1 and f["req_other"] == 1 and f["req_fetch"] == 0
    assert f["req_post"] == 1 and f["req_first_party"] == 2 and f["req_third_party"] == 1
    assert f["calls_code"] == math.log1p(8) and f["calls_fingerprint"] == math.log1p(3) and f["api_code"] == 0
    assert f["cred_identifier"] == 2 and f["cred_password"] == f["cred_otp"] == 1
    assert f["cred_parse"] == f["cred_mutation"] == 2 and f["cred_visible"] == 2
    assert f["mut_added"] == 0 and f["mut_removed"] == 2 and f["submit"] == 0
    assert f["ms_dom_ready"] == 40 and math.isnan(f["ms_load"])


def test_split_bounds_and_a_benign_child_takes_its_homepages_split():
    lo, hi = tl.SPLITS["val"]
    assert tl.split_of(lo) == "val" and tl.split_of(hi) == "test" and tl.split_of(hi - 1) == "val"
    assert tl.split_of(tl.SPLITS["test"][1]) == "test2"
    assert tl.split_of(tl.SPLITS["train"][0] - 1) is None and tl.split_of(tl.SPLITS["test2"][1]) is None
    child = timeline(s=lo + 60_000)
    child["task"].update(label="benign", kind="login", source="tranco", parent="home1")
    rows = tl.replay(child, home_started_at=lo - 60_000)
    assert [r["split"] for r in rows] == ["train", "train"] and {r["site"] for r in rows} == {"home1"}
    assert {r["y"] for r in rows} == {0}


def test_replay_rows():
    rec = timeline()
    rec["snapshots"][0]["url"] = "chrome-error://chromewebdata/"
    rec["events"].insert(index(rec, "doc_start"), crawler(rec["started_at"] + 2, "nav", url="chrome-error://x/"))
    rec["events"].insert(index(rec, "click"), crawler(rec["started_at"] + 20, "response", status=404, url=URL))
    rec["response"]["status"] = 404
    rows = tl.replay(rec, rec["started_at"])
    pa.Table.from_pylist(rows, schema=tl.SCHEMA)
    assert set(tl.SCHEMA.names) == set(rows[0])
    assert [(r["point"], r["sha256"], r["point_t"], r["title"]) for r in rows] == [
        ("loaded", "t1:loaded", 10, "loaded"), ("last", "t1:last", 50, "focus")]
    for r in rows:
        assert r["y"] == 1 and r["site"] == "t1" and r["cutoff_t"] == 50 and r["last_trigger"] == "focus"
        assert r["loaded_status"] == 200 and r["loaded_title"] == "loaded" and r["loaded_html_length"] == len(HTML) - 1
        assert r["loaded_reg_domain"] == r["task_reg_domain"] == "example.com"
    assert rows[0]["url"] == URL and rows[0]["n_password_inputs"] == 1
    assert rows[0]["ev_mut_attributes"] == 0 and rows[1]["ev_mut_attributes"] == 2


def test_api_categories_match_the_instrument_registry():
    source = (Path(__file__).parent.parent / "capture" / "instrument.js").read_text()
    rows = re.findall(r"\['([^']+)', '[^']+', '[^']+', '(?:method|getter|setter|ctor)', '([a-z]+)'", source)
    registry: dict[str, list[str]] = {}
    for api, category in rows:
        registry.setdefault(category, []).append(api)
    assert len(rows) > 40
    assert {c: list(apis) for c, apis in tl.API_CATEGORIES.items()} == registry
