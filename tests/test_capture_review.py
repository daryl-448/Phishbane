import csv
import gzip
import json

import capture_review as cr

HTML = "<html><head><title>Sign in</title></head><body><form><input type=password></form></body></html>"


def record(task_id, label, events, typed_html=HTML, started=1_000_000.0):
    return {
        "schema": 1,
        "task": {"task_id": task_id, "url": f"https://{task_id}.test/", "label": label, "source": "openphish",
                 "kind": "feed" if label == "phish" else "home", "listed_at": started - 60_000, "rank": None,
                 "parent": None, "sources": ["openphish"]},
        "started_at": started,
        "finished_at": started + 20_000,
        "outcome": "loaded",
        "error": None,
        "response": {"status": 200, "url": f"https://{task_id}.test/"},
        "events": events,
        "snapshots": [{"t": started + 1, "trigger": "loaded", "url": "", "html_sha256": "a", "screenshot": None},
                      {"t": started + 2, "trigger": "typed", "url": "", "html_sha256": "b", "screenshot": None}],
        "html": {"a": HTML, "b": typed_html},
    }


def page(t, type_, **kw):
    return {"t": t, "src": "page", "doc": "d1", "type": type_, **kw}


def crawler(t, type_, **kw):
    return {"t": t, "src": "crawler", "doc": None, "type": type_, **kw}


def write(root, rec):
    day = root / "captures" / "2026-11-21"
    day.mkdir(parents=True, exist_ok=True)
    (day / f"{rec['task']['task_id']}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))


def test_auto_checks_pass_on_a_clean_capture():
    rec = record("x", "phish", [page(1, "doc_start"), crawler(5, "click", path="p"), page(6, "input", length=3)])
    assert cr.auto_checks(rec) == {"click_before_input": True, "no_value_in_instrument_events": True,
                                   "page_times_ordered": True, "value_seen_in": ""}


def test_auto_checks_flag_a_typed_value_input_before_click_and_disorder():
    events = [page(9, "input", length=3, value="[typed]"), page(2, "doc_start", url="https://x.test/?e=[typed]"),
              crawler(10, "type", length=3)]
    rec = record("x", "phish", events, typed_html=HTML + "[typed]")
    assert cr.auto_checks(rec) == {"click_before_input": False, "no_value_in_instrument_events": False,
                                   "page_times_ordered": False, "value_seen_in": "doc_start html"}


def test_auto_checks_have_nothing_to_check_without_input():
    assert cr.auto_checks(record("x", "benign", [page(1, "doc_start")]))["click_before_input"] is None


def test_summary_counts_days_and_gaps(tmp_path):
    write(tmp_path, record("a", "phish", [], started=1_763_700_000_000.0))
    write(tmp_path, record("b", "benign", [], started=1_763_700_000_000.0 + 3_600_000))
    s = cr.summary(tmp_path)
    assert s["captures"] == 2
    assert s["by_label_kind_outcome"] == {"benign home loaded": 1, "phish feed loaded": 1}
    assert s["longest_gap_s"] == 3600
    assert s["phish_listing_to_capture_s"]["median"] == 60


def test_sample_is_seeded_and_checks_roll_up(tmp_path):
    for i in range(6):
        write(tmp_path, record(f"p{i}", "phish", [page(1, "doc_start")]))
        write(tmp_path, record(f"b{i}", "benign", [page(1, "doc_start")]))
    first = cr.sample(tmp_path, seed=3, n=2, out=tmp_path / "out")
    rows = list(csv.DictReader((first / "checks.tsv").open(), delimiter="\t"))
    again = cr.sample(tmp_path, seed=3, n=2, out=tmp_path / "again")
    assert [r["id"] for r in rows] == [r["id"] for r in csv.DictReader((again / "checks.tsv").open(), delimiter="\t")]
    assert [r["label"] for r in rows] == ["phish", "phish", "benign", "benign"]
    assert "Sign in" in (first / "sheet.html").read_text()
    for r, live in zip(rows, ["y", "n", "", ""]):
        r.update(screenshot_matches_html="y", visible_fields_have_events="y", live_phish=live)
    rows[3]["note"] = "field hidden behind a modal"
    with (first / "checks.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    report = cr.checks(first / "checks.tsv")
    assert report["live_phish"]["live"] == 1 and report["live_phish"]["checked"] == 2
    lo, hi = report["live_phish"]["wilson95"]
    assert 0.09 < lo < 0.10 and 0.90 < hi < 0.91
    assert report["mismatches"] == [{"id": rows[3]["id"], "note": "field hidden behind a modal"}]


def test_since_drops_captures_that_started_earlier(tmp_path):
    write(tmp_path, record("early", "phish", [], started=1_763_700_000_000.0))
    write(tmp_path, record("late", "phish", [], started=1_763_700_000_000.0 + 60_000))
    since = cr.epoch_ms("2025-11-21T04:40:30Z")
    assert since == 1_763_700_030_000.0
    assert [p.name for p in cr.capture_paths(tmp_path, since)] == ["late.json.gz"]
    assert cr.summary(tmp_path, since)["captures"] == 1


def test_until_drops_captures_that_started_at_or_after_it_on_any_day(tmp_path):
    noon = cr.epoch_ms("2026-11-21T12:00:00Z")  # write() files captures under 2026-11-21, their UTC start date
    for task_id, started in [("in", noon), ("edge", noon + 60_000)]:
        write(tmp_path, record(task_id, "benign", [], started=started))
    later = record("next-day", "benign", [], started=noon + 86_400_000)
    day = tmp_path / "captures" / "2026-11-22"
    day.mkdir(parents=True)
    (day / "next-day.json.gz").write_bytes(gzip.compress(json.dumps(later).encode()))

    assert [p.name for p in cr.capture_paths(tmp_path, until=noon + 60_000)] == ["in.json.gz"]
    assert [p.name for p in cr.capture_paths(tmp_path, noon, noon + 86_400_000)] == ["edge.json.gz", "in.json.gz"]
    assert len(cr.capture_paths(tmp_path, since=noon)) == 3
