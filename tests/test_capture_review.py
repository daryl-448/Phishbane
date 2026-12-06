import csv
import gzip
import json
from collections import Counter

import pytest
from livecapture import crawl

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
    """Under the capture's UTC start date, as the crawler files it."""
    day = root / "captures" / cr.day(rec["started_at"])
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


def test_summary_counts_the_registered_domains_of_crypto_list_homepages_and_those_whose_homepage_loaded(tmp_path):
    for task_id, url, source, kind, outcome in [
        ("a1", "https://www.alpha.xyz/", "defillama", "home", "nav_error"),
        ("a2", "https://app.alpha.xyz/", "defillama", "home", "loaded"),
        ("b", "https://beta.co.uk/", "esma_casps", "home", "timeout"),
        ("c1", "https://gamma.io/", "coingecko", "home", "loaded"),
        ("c2", "https://www.gamma.io/", "esma_casps", "home", "loaded"),
        ("d", "https://delta.xyz/docs", "defillama", "deep", "loaded"),
        ("e", "https://epsilon.com/", "tranco", "home", "loaded"),
    ]:
        rec = record(task_id, "benign", [])
        rec["task"] |= {"url": url, "source": source, "sources": [source], "kind": kind}
        write(tmp_path, rec | {"outcome": outcome})
    scam = record("f", "phish", [])
    scam["task"] |= {"url": "https://zeta.xyz/", "source": "metamask", "sources": ["metamask"]}
    write(tmp_path, scam)
    # alpha.xyz loaded on its second homepage, and beta.co.uk never loaded.
    assert cr.summary(tmp_path)["crypto_sites"] == {"domains": 3, "loaded": 2}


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


def test_sample_shows_a_card_without_html_when_the_loaded_snapshot_has_none(tmp_path):
    rec = record("nohtml", "benign", [page(1, "doc_start")])
    rec["snapshots"][0]["html_sha256"] = None  # the crawler's page.content() failed twice, as in pilot eeca18cc5320f71b
    write(tmp_path, rec)
    write(tmp_path, record("p", "phish", [page(1, "doc_start")]))
    dest = cr.sample(tmp_path, seed=1, n=1, out=tmp_path / "out")
    card = (dest / "sheet.html").read_text().split('<section id="01-nohtml">')[1]
    assert "no saved HTML" in card and "Sign in" not in card
    assert [r["id"] for r in csv.DictReader((dest / "checks.tsv").open(), delimiter="\t")] == ["00-p", "01-nohtml"]


def test_sample_draws_benign_captures_only_from_the_named_lists(tmp_path):
    for i in range(4):
        write(tmp_path, record(f"p{i}", "phish", [page(1, "doc_start")]))
        for source in ("tranco", "defillama", "esma_casps"):
            rec = record(f"{source}{i}", "benign", [page(1, "doc_start")])
            rec["task"] |= {"source": source, "sources": [source]}
            write(tmp_path, rec)

    def drawn(out, **kw):
        dest = cr.sample(tmp_path, seed=1, n=12, out=tmp_path / out, **kw)
        return [(r["label"], r["source"]) for r in csv.DictReader((dest / "checks.tsv").open(), delimiter="\t")]

    every = drawn("every")
    crypto = drawn("crypto", benign={"defillama", "esma_casps"})
    assert Counter(s for label, s in every if label == "benign") == {"tranco": 4, "defillama": 4, "esma_casps": 4}
    assert Counter(s for label, s in crypto if label == "benign") == {"defillama": 4, "esma_casps": 4}
    assert [x for x in crypto if x[0] == "phish"] == [x for x in every if x[0] == "phish"]
    with pytest.raises(SystemExit, match="esma_casp"):
        cr.sample(tmp_path, seed=1, n=12, out=tmp_path / "typo", benign={"defillama", "esma_casp"})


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


def wallet_record(task_id, label, fake_holdings, methods, outcome="loaded", started=1_000_000.0):
    """A protocol version 2 capture whose page made one wallet_request per method."""
    events = [page(i + 1, "wallet_request", surface="window.ethereum", method=m) for i, m in enumerate(methods)]
    rec = record(task_id, label, events, started=started) | {"schema": 2, "outcome": outcome}
    rec["crawler"] = {"wallet": {"evm": "0x00000000000000000000000000000000000000aa", "solana": "S", "fake_holdings": fake_holdings}}
    return rec


REACHING = [
    "eth_sendTransaction", "eth_signTransaction", "wallet_sendCalls", "eth_signTypedData", "eth_signTypedData_v1",
    "eth_signTypedData_v3", "eth_signTypedData_v4", "signTransaction", "signAllTransactions", "signAndSendTransaction",
    "signAndSendAllTransactions", "solana:signTransaction", "solana:signAndSendTransaction",
]


def test_holdings_counts_every_capture_that_reaches_a_transaction_or_typed_data_request_whatever_its_outcome(tmp_path):
    for i, method in enumerate(REACHING):
        write(tmp_path, wallet_record(f"fake{i}", "phish", True, ["eth_requestAccounts", method]))
    reads = ["eth_requestAccounts", "eth_accounts", "eth_chainId", "personal_sign", "eth_sign", "signMessage",
             "solana:signMessage", "standard:connect", "connect"]
    write(tmp_path, wallet_record("empty0", "phish", False, reads))
    write(tmp_path, wallet_record("empty1", "phish", False, []))
    write(tmp_path, wallet_record("empty2", "phish", False, ["eth_sendTransaction"], outcome="timeout"))
    stub_only = wallet_record("empty3", "phish", False, [])
    stub_only["events"].append({"t": 5, "src": "stub", "doc": None, "type": "stub_call", "method": "eth_sendTransaction",
                                "answer": "reject"})
    write(tmp_path, stub_only)
    write(tmp_path, wallet_record("benign0", "benign", True, ["eth_signTypedData_v4"]))
    write(tmp_path, wallet_record("benign1", "benign", False, ["eth_accounts"]))

    report = cr.holdings(tmp_path)
    counts = {(label, arm): (a["captures"], a["loaded"], a["reached"], a["share"])
              for label, arms in report["arms"].items() for arm, a in arms.items()}
    # empty2 timed out after its drain request, so it reaches, and it stays in its arm's denominator.
    assert counts == {("phish", "fake"): (13, 13, 13, 1.0), ("phish", "empty"): (4, 3, 1, 0.25),
                      ("benign", "fake"): (1, 1, 1, 1.0), ("benign", "empty"): (1, 1, 0, 0.0)}
    assert report["arms"]["phish"]["empty"]["outcomes"] == {"loaded": 3, "timeout": 1}
    assert report["arms"]["phish"]["empty"]["wilson95"] == pytest.approx((0.0456, 0.6994), abs=1e-4)
    assert json.loads(json.dumps(report))["pick"] == "fake"


@pytest.mark.parametrize("fake, empty, interval, pick", [
    # Newcombe (1998), "Interval estimation for the difference between independent proportions", method 10.
    ((56, 70), (48, 80), (0.0524, 0.3339), "fake"),
    ((48, 80), (56, 70), (-0.3339, -0.0524), "empty"),
    ((5, 56), (0, 29), (-0.0381, 0.1926), "split"),
])
def test_holdings_picks_an_arm_only_when_the_phish_interval_excludes_zero(tmp_path, fake, empty, interval, pick):
    for arm, (reached, loaded) in (("fake", fake), ("empty", empty)):
        for i in range(loaded):
            write(tmp_path, wallet_record(f"{arm}{i}", "phish", arm == "fake", ["eth_sendTransaction"] if i < reached else []))
    report = cr.holdings(tmp_path)
    diff = report["phish_fake_minus_empty"]
    assert diff["difference"] == pytest.approx(fake[0] / fake[1] - empty[0] / empty[1])
    assert diff["newcombe95"] == pytest.approx(interval, abs=6e-5)
    assert report["pick"] == pick


def test_holdings_keep_splitting_while_an_arm_has_no_phish(tmp_path):
    for i in range(5):
        write(tmp_path, wallet_record(f"fake{i}", "phish", True, ["eth_sendTransaction"]))
    write(tmp_path, wallet_record("empty0", "benign", False, []))
    report = cr.holdings(tmp_path)
    assert report["phish_fake_minus_empty"] is None and report["pick"] == "split"
    assert report["arms"]["phish"]["empty"]["share"] is None


def test_holdings_compares_arms_whose_phish_did_not_load(tmp_path):
    for i in range(5):
        write(tmp_path, wallet_record(f"fake{i}", "phish", True, ["eth_sendTransaction"], outcome="timeout"))
    write(tmp_path, wallet_record("empty0", "phish", False, [], outcome="nav_error"))
    report = cr.holdings(tmp_path)
    assert report["phish_fake_minus_empty"]["difference"] == 1.0
    assert report["arms"]["phish"]["fake"]["outcomes"] == {"timeout": 5}


def test_holdings_keeps_the_24_hours_from_the_first_capture(tmp_path):
    start, hour = cr.epoch_ms("2026-11-29T10:00:00Z"), 3_600_000
    # a-later sorts first in the first day's folder but started an hour after b-first.
    for task_id, started in [("b-first", start), ("a-later", start + hour), ("edge", start + 24 * hour - 1),
                             ("after", start + 24 * hour), ("next-day", start + 30 * hour)]:
        write(tmp_path, wallet_record(task_id, "phish", False, [], started=started))
    report = cr.holdings(tmp_path)
    assert report["window"] == {"start": "2026-11-29T10:00:00+00:00", "end": "2026-11-30T10:00:00+00:00"}
    assert report["arms"]["phish"]["empty"]["captures"] == 3


def test_holdings_of_an_empty_pull_has_no_window(tmp_path):
    report = cr.holdings(tmp_path)
    assert report["window"] is None and report["complete"] is False and report["pick"] == "split"


def test_holdings_are_complete_once_the_pull_holds_a_capture_that_started_at_the_windows_end(tmp_path):
    start, hour = cr.epoch_ms("2026-11-29T10:00:00Z"), 3_600_000
    for i in range(10):
        write(tmp_path, wallet_record(f"fake{i}", "phish", True, ["eth_sendTransaction"], started=start + i))
        write(tmp_path, wallet_record(f"empty{i}", "phish", False, [], started=start + 23 * hour + i))
    write(tmp_path, wallet_record("edge", "benign", False, [], started=start + 24 * hour - 1))
    report = cr.holdings(tmp_path)
    # The pick of a window still running is computed, and marked incomplete.
    assert (report["complete"], report["pick"]) == (False, "fake")
    write(tmp_path, wallet_record("after", "benign", False, [], started=start + 24 * hour))
    report = cr.holdings(tmp_path)
    assert (report["complete"], report["pick"], report["arms"]["benign"]["empty"]["captures"]) == (True, "fake", 1)


WEEK = {"start": "2026-11-29T22:33:11+00:00", "end": "2026-12-06T22:33:11+00:00"}


def test_holdings_and_funnel_keep_the_captures_that_started_in_a_window_given_by_its_start_and_end(tmp_path):
    since, until = cr.epoch_ms("2026-11-29T22:33:11Z"), cr.epoch_ms("2026-12-06T22:33:11Z")
    for task_id, fake, started in [("before", False, since - 1), ("first", False, since),
                                   ("midweek", True, since + 80 * 3_600_000), ("edge", False, until - 1)]:
        write(tmp_path, wallet_record(task_id, "phish", fake, ["eth_sendTransaction"], started=started))
    for report_of in (cr.holdings, cr.funnel):
        report = report_of(tmp_path, (since, until))
        arms = report["arms"]["phish"]
        assert (report["window"], report["complete"]) == (WEEK, False)
        assert {arm: (a["captures"], a["reached"]) for arm, a in arms.items()} == {"empty": (2, 2), "fake": (1, 1)}
    write(tmp_path, wallet_record("after", "phish", False, ["eth_sendTransaction"], started=until))
    for report_of in (cr.holdings, cr.funnel):
        report = report_of(tmp_path, (since, until))
        assert (report["complete"], report["arms"]["phish"]["empty"]["captures"]) == (True, 2)
    # Without a window, the pilot's 24 h from the first capture, which holds before and first.
    assert cr.holdings(tmp_path)["arms"]["phish"]["empty"]["captures"] == 2
    assert cr.holdings(tmp_path)["window"]["start"] == "2026-11-29T22:33:10.999000+00:00"


def test_holdings_and_funnel_take_since_and_until_together_on_the_command_line(tmp_path, monkeypatch, capsys):
    write(tmp_path, wallet_record("in", "phish", False, [], started=cr.epoch_ms("2026-12-01T00:00:00Z")))
    for cmd in ("holdings", "funnel"):
        args = ["capture_review.py", cmd, "--root", str(tmp_path), "--since", "2026-11-29T22:33:11Z"]
        monkeypatch.setattr("sys.argv", [*args, "--until", "2026-12-06T22:33:11Z"])
        cr.main()
        report = json.loads(capsys.readouterr().out)
        assert (report["window"], report["arms"]["phish"]["empty"]["captures"]) == (WEEK, 1)
        monkeypatch.setattr("sys.argv", args)
        with pytest.raises(SystemExit):
            cr.main()
        assert "--until" in capsys.readouterr().err


def test_holdings_give_the_reaching_share_of_both_arms_by_source_and_over_the_drainer_feeds(tmp_path):
    for task_id, source, fake, reaches in [
        ("cp1", "chainpatrol", True, True), ("cp2", "chainpatrol", False, True), ("cp3", "chainpatrol", False, False),
        ("cp4", "chainpatrol", True, False), ("pd1", "phishdestroy", False, False), ("pd2", "phishdestroy", True, False),
        ("esma", "esma_ncasp", False, True), ("dapp", "defillama", True, True),
    ]:
        label = "benign" if source == "defillama" else "phish"
        rec = wallet_record(task_id, label, fake, ["eth_sendTransaction"] if reaches else [], outcome="timeout")
        rec["task"] |= {"source": source, "sources": [source]}
        write(tmp_path, rec)
    both = cr.holdings(tmp_path)["phish_both_arms"]
    assert {s: (r["captures"], r["reached"], r["share"]) for s, r in both["by_source"].items()} == {
        "chainpatrol": (4, 2, 0.5), "esma_ncasp": (1, 1, 1.0), "phishdestroy": (2, 0, 0.0)}
    assert both["by_source"]["chainpatrol"]["wilson95"] == pytest.approx((0.1500, 0.8500), abs=1e-4)
    # ESMA's register lists firms that lack a licence, not drainers, so it stays out of the drainer feeds' share.
    drainer = both["drainer_feeds"]
    assert (drainer["captures"], drainer["reached"], drainer["share"]) == (6, 2, 1 / 3)
    assert drainer["wilson95"] == pytest.approx((0.0968, 0.7000), abs=1e-4)


def test_holdings_pass_over_page_events_a_page_could_forge_without_a_type_a_source_or_a_method_name(tmp_path):
    rec = wallet_record("forged", "phish", True, [])
    rec["events"] += [{"t": 3, "src": "page", "doc": "d1", "method": "eth_sendTransaction"},
                      {"t": 4, "doc": "d1", "type": "wallet_request", "method": "eth_sendTransaction"},
                      page(5, "wallet_request", method=["eth_sendTransaction"])]
    write(tmp_path, rec)
    assert cr.holdings(tmp_path)["arms"]["phish"]["fake"]["reached"] == 0


def test_holdings_lists_each_reaching_phish_capture_by_registered_domain(tmp_path):
    def phish(task_id, url, fake, methods, outcome="loaded"):
        rec = wallet_record(task_id, "phish", fake, methods, outcome)
        rec["task"]["url"] = url
        write(tmp_path, rec)

    phish("p1", "https://www.kit-two.co.uk/", False, ["wallet_sendCalls"])
    phish("p2", "https://app.kit-two.co.uk/claim", True,
          ["eth_requestAccounts", "eth_signTypedData_v4", "eth_sendTransaction", "eth_signTypedData_v4"])
    phish("p3", "https://kit-one.xyz/", False, ["solana:signTransaction"], outcome="timeout")
    phish("p4", "https://quiet.xyz/", True, ["eth_accounts", "personal_sign"])
    write(tmp_path, wallet_record("b1", "benign", True, ["eth_sendTransaction"]))
    no_fields = {"sources": ["openphish"], "to": [], "spender": [], "selector": [], "primary_type": [], "domain_name": []}
    assert cr.holdings(tmp_path)["reaching"] == [
        {"url": "https://kit-one.xyz/", "domain": "kit-one.xyz", "arm": "empty", "outcome": "timeout",
         "methods": ["solana:signTransaction"]} | no_fields,
        {"url": "https://app.kit-two.co.uk/claim", "domain": "kit-two.co.uk", "arm": "fake", "outcome": "loaded",
         "methods": ["eth_sendTransaction", "eth_signTypedData_v4"]} | no_fields,
        {"url": "https://www.kit-two.co.uk/", "domain": "kit-two.co.uk", "arm": "empty", "outcome": "loaded",
         "methods": ["wallet_sendCalls"]} | no_fields,
    ]


def test_holdings_count_each_arms_captures_by_source_whatever_their_outcome(tmp_path):
    for task_id, label, fake, source, outcome in [
        ("a", "phish", True, "metamask", "loaded"), ("b", "phish", True, "chainpatrol", "timeout"),
        ("c", "phish", True, "chainpatrol", "nav_error"), ("d", "phish", False, "seal_url", "loaded"),
        ("e", "benign", False, "defillama", "loaded"),
    ]:
        rec = wallet_record(task_id, label, fake, [], outcome=outcome)
        rec["task"]["source"] = source
        write(tmp_path, rec)
    arms = cr.holdings(tmp_path)["arms"]
    assert {(label, arm): a["sources"] for label, by_arm in arms.items() for arm, a in by_arm.items()} == {
        ("phish", "fake"): {"chainpatrol": 2, "metamask": 1}, ("phish", "empty"): {"seal_url": 1},
        ("benign", "fake"): {}, ("benign", "empty"): {"defillama": 1},
    }


def stub_call(t, method, src="stub", type_="stub_call", answer="reject", top=True):
    return {"t": t, "src": src, "doc": None, "type": type_, "method": method, "answer": answer, "top": top}


def test_holdings_count_the_captures_whose_stub_got_a_reaching_call_apart_from_the_rule(tmp_path):
    def phish(task_id, fake, methods, stub_events):
        rec = wallet_record(task_id, "phish", fake, methods)
        rec["events"] += stub_events
        write(tmp_path, rec)

    # The hook missed this drain request, so only the stub saw it.
    phish("missed", False, [], [stub_call(5, "eth_sendTransaction")])
    phish("both", False, ["eth_signTypedData_v4"], [stub_call(6, "eth_signTypedData_v4"), stub_call(7, "eth_sendTransaction")])
    # Events a page could write: no source, no type, a method that is not a name, a method that does not reach, and a
    # stub_call from the page.
    phish("forged", True, [], [
        {"t": 1, "type": "stub_call", "method": "eth_sendTransaction"}, {"t": 2, "src": "stub", "method": "eth_sendTransaction"},
        stub_call(3, ["eth_sendTransaction"]), stub_call(4, None), stub_call(5, "personal_sign"),
        stub_call(6, "eth_sendTransaction", src="page"),
    ])
    benign = wallet_record("benign", "benign", True, [])
    benign["events"].append(stub_call(1, "solana:signTransaction"))
    write(tmp_path, benign)

    report = cr.holdings(tmp_path)
    counts = {(label, arm): (a["captures"], a["reached"], a["stub_reached"])
              for label, arms in report["arms"].items() for arm, a in arms.items()}
    assert counts == {("phish", "empty"): (2, 1, 2), ("phish", "fake"): (1, 0, 0),
                      ("benign", "empty"): (0, 0, 0), ("benign", "fake"): (1, 0, 1)}
    assert report["phish_fake_minus_empty"]["difference"] == -0.5
    assert [r["url"] for r in report["reaching"]] == ["https://both.test/"]


def kit_record(task_id, fake, requests, url=None):
    """A phish capture whose page made one wallet_request per dict of decoded fields, eth_sendTransaction unless the
    dict names another method."""
    rec = wallet_record(task_id, "phish", fake, [])
    rec["events"] = [page(i + 1, "wallet_request", surface="window.ethereum", **({"method": "eth_sendTransaction"} | r))
                     for i, r in enumerate(requests)]
    if url:
        rec["task"]["url"] = url
    return rec


DRAINER = "0x" + "d" * 40
TOKEN = "0x" + "a0b8" * 10
APPROVE = "0x095ea7b3"


def by_address(report):
    return {arm: report["arms"]["phish"][arm]["reached_by_address"] for arm in ("fake", "empty")}


def test_holdings_reaching_rows_carry_sources_and_the_string_fields_of_reaching_requests(tmp_path):
    rec = kit_record("p", True, [
        {"to": TOKEN, "spender": DRAINER, "selector": APPROVE},
        {"method": "eth_signTypedData_v4", "spender": DRAINER, "primary_type": "PermitSingle", "domain_name": "Permit2"},
        {"method": "personal_sign", "to": "0xnot", "domain_name": "Not reaching"},
        {"to": ["0xlist"], "spender": 5, "selector": None, "primary_type": {"a": 1}, "domain_name": ["Permit2"]},
    ])
    rec["task"]["sources"] = ["chainpatrol", "seal_domain"]
    write(tmp_path, rec)
    [row] = cr.holdings(tmp_path)["reaching"]
    assert row == {"url": "https://p.test/", "domain": "p.test", "arm": "fake", "outcome": "loaded",
                   "methods": ["eth_sendTransaction", "eth_signTypedData_v4"], "sources": ["chainpatrol", "seal_domain"],
                   "to": [TOKEN], "spender": [DRAINER], "selector": [APPROVE], "primary_type": ["PermitSingle"],
                   "domain_name": ["Permit2"]}


@pytest.mark.parametrize("kit_arm, one_kit, groups, pick", [
    ("fake", True, 1, "split"), ("fake", False, 15, "fake"), ("empty", True, 1, "split"), ("empty", False, 15, "empty"),
])
def test_holdings_count_one_kit_on_many_domains_once_and_pick_only_when_both_intervals_agree(
    tmp_path, kit_arm, one_kit, groups, pick,
):
    for arm in ("fake", "empty"):
        for i in range(30):
            spender = DRAINER if one_kit else f"0x{i:040x}"
            requests = [{"to": TOKEN, "spender": spender, "selector": APPROVE}] if arm == kit_arm and i < 15 else []
            write(tmp_path, kit_record(f"{arm}{i}", arm == "fake", requests, url=f"https://kit{i}-{arm}.test/"))
    report = cr.holdings(tmp_path)
    kit = report["arms"]["phish"][kit_arm]
    assert (kit["reached"], kit["reached_by_address"]) == (15, groups)
    assert kit["wilson95_by_address"] == pytest.approx(cr.wilson(groups, 30))
    # The capture-level interval alone would pick the kit's arm.
    lower, upper = report["phish_fake_minus_empty"]["newcombe95"]
    assert (lower > 0) if kit_arm == "fake" else (upper < 0)
    by_kit = report["phish_fake_minus_empty_by_address"]
    sign = 1 if kit_arm == "fake" else -1
    assert by_kit["difference"] == pytest.approx(sign * groups / 30)
    assert by_kit["newcombe95"] == pytest.approx(
        cr.newcombe(groups, 30, 0, 30)[1:] if kit_arm == "fake" else cr.newcombe(0, 30, groups, 30)[1:])
    assert report["pick"] == pick


def test_holdings_key_a_capture_on_no_self_address_and_no_value_that_is_not_a_string(tmp_path):
    write(tmp_path, kit_record("a", True, [{"to": "0xKit", "spender": "self"}]))
    write(tmp_path, kit_record("b", True, [{"to": "0xKIT", "spender": ["0xother"]}]))
    write(tmp_path, kit_record("c", True, [{"to": 5, "spender": {"x": DRAINER}}], url="https://c.xyz/"))
    write(tmp_path, kit_record("d", True, [{"to": "self", "spender": "self"}], url="https://other.c.xyz/"))
    # a and b share 0xkit. c and d name no address, so each keys on its domain, c.xyz.
    assert by_address(cr.holdings(tmp_path)) == {"fake": 2, "empty": 0}


def test_holdings_key_an_approve_on_its_spender_and_not_its_token(tmp_path):
    other = "0x" + "e" * 40
    write(tmp_path, kit_record("a", True, [{"to": TOKEN, "spender": DRAINER, "selector": APPROVE}]))
    write(tmp_path, kit_record("b", True, [{"to": TOKEN, "spender": other, "selector": APPROVE}]))
    write(tmp_path, kit_record("c", False, [{"to": TOKEN, "spender": DRAINER, "selector": APPROVE}]))
    write(tmp_path, kit_record("d", False, [{"to": "0x" + "1" * 40, "spender": DRAINER.upper(), "selector": APPROVE}]))
    assert by_address(cr.holdings(tmp_path)) == {"fake": 2, "empty": 1}


def test_holdings_key_a_capture_whose_requests_name_no_address_on_its_registered_domain(tmp_path):
    solana = [{"method": "solana:signTransaction"}]
    write(tmp_path, kit_record("a", True, solana, url="https://a.kit.xyz/"))
    write(tmp_path, kit_record("b", True, [{"method": "eth_signTypedData_v4", "primary_type": "OrderComponents"}],
                               url="https://www.kit.xyz/claim"))
    write(tmp_path, kit_record("c", True, solana, url="https://other.xyz/"))
    # A capture with an address keys on it alone, so it does not join its domain's group.
    write(tmp_path, kit_record("d", True, [{"to": DRAINER}], url="https://kit.xyz/"))
    assert by_address(cr.holdings(tmp_path)) == {"fake": 3, "empty": 0}


def test_holdings_join_captures_that_share_a_key_through_another_capture(tmp_path):
    one, two, three = ("0x" + c * 40 for c in "123")
    write(tmp_path, kit_record("a", True, [{"spender": one}]))
    write(tmp_path, kit_record("b", True, [{"to": two}]))
    write(tmp_path, kit_record("c", True, [{"spender": two, "to": TOKEN}, {"to": one}]))
    write(tmp_path, kit_record("d", True, [{"to": three}]))
    assert by_address(cr.holdings(tmp_path)) == {"fake": 2, "empty": 0}


def test_wilson_bounds_stay_within_0_and_1():
    assert cr.wilson(0, 1007)[0] == 0.0 and cr.wilson(1007, 1007)[1] == 1.0
    # Float rounding can leave 0 of n a tiny positive lower bound, as 0 of 873 gave 4.3e-19 in the C5 week.
    assert all(cr.wilson(0, n)[0] == 0.0 and cr.wilson(n, n)[1] == 1.0 for n in range(1, 5001))
    assert all(0.0 <= lo <= hi <= 1.0 for n in range(1, 101) for k in range(n + 1) for lo, hi in [cr.wilson(k, n)])


def probe(t):
    return page(t, "wallet_probe", surface="window.ethereum")


TIMEOUT = "ElementHandle.click: Timeout 3000ms exceeded."


def click(t, step):
    return crawler(t, "wallet_click", step=step, text=step.title(), frame="https://x.test/")


def test_funnel_counts_the_captures_at_each_wallet_step_per_label_and_arm_in_holdings_window(tmp_path):
    def capture(task_id, label, fake, events, outcome="loaded", final=None, title=None, status=200, started=1_000_000.0):
        rec = wallet_record(task_id, label, fake, [], outcome, started)
        rec["events"] = events
        if final:
            rec["response"]["url"] = final
        if title:
            rec["html"]["a"] = f"<html><head><title>{title}</title></head><body></body></html>"
        rec["response"]["status"] = status
        write(tmp_path, rec)

    capture("drained", "phish", True, [
        probe(1), page(2, "wallet_probe", surface="window.solana"), click(3, "connect"),
        page(4, "wallet_request", method="eth_requestAccounts"), stub_call(5, "eth_requestAccounts", answer="result"),
        click(6, "claim"), page(7, "wallet_request", method="eth_sendTransaction"),
    ], final="https://drive.google.com/file")
    capture("refused", "phish", True, [
        # A dialog that the page opened on load covers the connect button, so the click times out.
        probe(1), click(2, "connect") | {"error": TIMEOUT}, click(3, "wallet"),
        page(4, "wallet_request", method="wallet_requestPermissions"),
        stub_call(5, "wallet_requestPermissions"), stub_call(6, "eth_accounts", answer="result"),
    ], final="https://accounts.google.com/")
    capture("solana", "phish", False, [page(1, "wallet_request", method="connect"), stub_call(2, "connect", answer="result")],
            title="Access denied " + "x" * 60, status=403)
    capture("dead", "phish", False, [], outcome="nav_error")
    capture("shop", "benign", False, [
        click(1, "connect"), click(2, "wallet") | {"error": TIMEOUT}, page(3, "wallet_request", method="eth_accounts"),
        click(4, "claim") | {"error": TIMEOUT},
    ])
    capture("news", "benign", True, [probe(1)])
    capture("after", "phish", True, [probe(1)], started=1_000_000.0 + cr.PILOT_MS)

    report = cr.funnel(tmp_path)
    steps = ("captures", "probed", "connect_click", "connect_click_failed", "wallet_choice_click", "wallet_choice_click_failed",
             "wallet_request", "connected", "claim_click", "claim_click_failed", "reached")
    assert {(label, arm): tuple(a[s] for s in steps) for label, arms in report["arms"].items() for arm, a in arms.items()} == {
        ("phish", "fake"): (2, 2, 2, 1, 1, 0, 2, 1, 1, 0, 1), ("phish", "empty"): (2, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0),
        ("benign", "fake"): (1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0), ("benign", "empty"): (1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0),
    }
    assert report["arms"]["phish"]["empty"]["outcomes"] == {"loaded": 1, "nav_error": 1}
    assert report["complete"] is True
    assert report["phish_pages"] == {"titles": [[200, "Sign in", 2], [403, ("Access denied " + "x" * 60)[:60], 1]],
                                     "response_sites": [["google.com", 2], ["solana.test", 1]]}


def test_funnel_counts_a_capture_whose_fields_are_missing_and_skips_malformed_events(tmp_path):
    rec = wallet_record("bare", "phish", True, [], outcome="timeout")
    rec["task"]["url"] = "https://app.kit.xyz/claim"
    rec |= {"response": None, "snapshots": []}
    rec["events"] = [
        {"t": 1}, {"t": 2, "type": "wallet_probe"}, {"t": 3, "src": "crawler", "type": "wallet_click"},
        page(4, "wallet_request"), page(5, "wallet_request", method=["eth_requestAccounts"]),
        stub_call(6, ["connect"], answer="result"), {"t": 7, "src": "stub", "type": "stub_call", "method": "connect"},
        stub_call(8, "connect", src="page", answer="result"),
    ]
    write(tmp_path, rec)
    report = cr.funnel(tmp_path)
    assert report["arms"]["phish"]["fake"] == {
        "captures": 1, "outcomes": {"timeout": 1}, "probed": 0, "connect_click": 0, "connect_click_failed": 0,
        "wallet_choice_click": 0, "wallet_choice_click_failed": 0, "wallet_request": 0, "connected": 0, "claim_click": 0, "claim_click_failed": 0, "reached": 0,
    }
    assert report["phish_pages"] == {"titles": [[None, "", 1]], "response_sites": [["kit.xyz", 1]]}


def test_funnel_counts_a_connection_by_the_methods_the_crawler_counts():
    assert cr.CONNECTS == crawl.CONNECTS


def wallet_capture(task_id, label, events, outcome="loaded"):
    """A protocol version 2 capture with these events, in the order the crawler recorded them."""
    rec = wallet_record(task_id, label, False, [], outcome)
    rec["events"] = [page(0, "doc_start", url=f"https://{task_id}.test/", top=True), *events]
    return rec


def request(t, method, **kw):
    return page(t, "wallet_request", surface="window.ethereum", method=method, **kw)


def test_auto_checks_list_each_stub_call_with_no_wallet_request_of_the_same_top_and_method():
    frame = {"doc": "d2"}
    events = [
        page(1, "doc_start", url="https://frame.test/", top=False) | frame,
        request(2, "eth_requestAccounts"), stub_call(3, "eth_requestAccounts", answer="result"),
        # The hook saw this call in a frame, and the stub answered it in the top document.
        request(4, "personal_sign") | frame, stub_call(5, "personal_sign"),
        # Two calls that reached the frame's stub past the hook, and a third call that the hook saw twice.
        stub_call(6, "eth_chainId", answer="result", top=False), stub_call(7, "eth_chainId", answer="result", top=False),
        request(8, "eth_accounts"), stub_call(9, "eth_accounts", answer="result"), stub_call(10, "eth_accounts", answer="result"),
    ]
    rec = wallet_capture("w", "phish", events)
    assert cr.auto_checks(rec)["unmatched_stub_calls"] == "eth_accounts@top eth_chainId@frame*2 personal_sign@top"
    assert sorted((e["method"], e["top"]) for e in crawl.unmatched_stub_calls(rec["events"])) == [
        ("eth_accounts", True), ("eth_chainId", False), ("eth_chainId", False), ("personal_sign", True)]
    # Events a page could write, whose doc, top, or method is no name, read as missing and do not raise.
    rec["events"] += [page(11, "doc_start", top=True) | {"doc": 3}, request(12, ["eth_sendTransaction"]) | {"doc": None},
                      stub_call(13, ["eth_sendTransaction"], top="yes"), stub_call(14, "eth_sign", src="page")]
    assert cr.auto_checks(rec)["unmatched_stub_calls"] == "None@unknown eth_accounts@top eth_chainId@frame*2 personal_sign@top"


def test_auto_checks_list_the_wallet_requests_other_than_reads_recorded_before_the_connect_click():
    events = [
        request(1, "eth_accounts"), request(2, "eth_chainId"), request(3, "wallet_getCapabilities"), request(4, "net_version"),
        request(5, "eth_call"), request(6, "wallet_addEthereumChain"), request(7, "eth_requestAccounts"),
        # The page's clock says this request came after the click, and the record puts it before.
        request(30, "eth_signTypedData_v4"),
        click(20, "connect") | {"error": TIMEOUT}, click(21, "wallet"),
        # The record's order decides, so a request recorded after the click passes whatever its time.
        request(19, "wallet_requestPermissions"), request(22, "eth_sendTransaction"), request(23, "eth_accounts"),
    ]
    checks = cr.auto_checks(wallet_capture("w", "phish", events))
    assert checks["requests_before_click"] == "eth_requestAccounts eth_signTypedData_v4 wallet_addEthereumChain"
    assert checks["wallet_step"] is True
    clean = [request(1, "eth_accounts"), click(2, "connect"), request(3, "eth_requestAccounts"), request(4, "eth_sendTransaction")]
    assert cr.auto_checks(wallet_capture("w", "phish", clean))["requests_before_click"] == ""


@pytest.mark.parametrize("events, step", [
    ([request(1, "eth_requestAccounts")], False),
    ([request(1, "eth_requestAccounts"), click(2, "connect")], False),
    ([click(1, "connect"), request(2, ["eth_requestAccounts"]), page(3, "wallet_request"), probe(4)], False),
    # The page connected on load, and the crawler clicked a claim control with no connect click.
    ([request(1, "eth_requestAccounts"), click(2, "claim"), request(3, "eth_sendTransaction")], False),
    ([click(1, "connect") | {"error": TIMEOUT}, click(2, "wallet"), request(3, "eth_accounts")], True),
])
def test_auto_checks_find_a_wallet_step_only_in_a_wallet_request_recorded_after_the_connect_click(events, step):
    checks = cr.auto_checks(wallet_capture("w", "phish", events))
    assert checks["wallet_step"] is step
    # A capture without a wallet step is counted on its own, so its requests have no order to check.
    assert checks["requests_before_click"] == ""


def fill(path, values):
    """Fill a drawn checks.tsv, by task id, with each row's hand columns."""
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r.update(values.get(r["id"].split("-", 1)[1], {}))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return rows


def test_sample_draws_a_wallet_sheet_from_protocol_version_2_records_and_stops_on_a_window_of_both(tmp_path):
    for i in range(2):
        write(tmp_path / "u4", record(f"p{i}", "phish", [page(1, "doc_start")]))
        write(tmp_path / "u4", record(f"b{i}", "benign", [page(1, "doc_start")]))
        write(tmp_path / "c5", wallet_record(f"p{i}", "phish", False, ["eth_accounts"]))
        write(tmp_path / "c5", wallet_record(f"b{i}", "benign", True, []))

    def header(root, out):
        dest = cr.sample(root, seed=1, n=2, out=tmp_path / out)
        return next(csv.reader((dest / "checks.tsv").open(), delimiter="\t"))

    common = ["id", "label", "kind", "source", "url", "outcome",
              "click_before_input", "no_value_in_instrument_events", "page_times_ordered", "value_seen_in"]
    assert header(tmp_path / "u4", "u4") == [*common, "screenshot_matches_html", "visible_fields_have_events", "live_phish", "note"]
    assert header(tmp_path / "c5", "c5") == [
        *common, "wallet_step", "unmatched_stub_calls", "requests_before_click",
        "screenshot_matches_html", "visible_secret_fields_have_events", "live_scam", "threat", "note"]
    write(tmp_path / "c5", record("u4", "phish", [page(1, "doc_start")]))
    with pytest.raises(SystemExit, match=r"protocols \[1, 2\]"):
        cr.sample(tmp_path / "c5", seed=1, n=2, out=tmp_path / "both")


def test_checks_report_a_wallet_sheet_with_its_captures_without_a_wallet_step_threats_and_mismatches(tmp_path):
    write(tmp_path, wallet_capture("drained", "phish", [
        click(1, "connect"), request(2, "eth_requestAccounts"), stub_call(3, "eth_requestAccounts", answer="result"),
        stub_call(4, "eth_chainId", answer="result", top=False),
    ]))
    write(tmp_path, wallet_capture("early", "phish", [
        request(1, "eth_requestAccounts"), stub_call(2, "eth_requestAccounts", answer="result"), click(3, "connect"),
        request(4, "eth_sendTransaction"), stub_call(5, "eth_sendTransaction"),
    ]))
    write(tmp_path, wallet_capture("dead", "phish", [], outcome="nav_error"))
    write(tmp_path, wallet_capture("dapp", "benign", [click(1, "connect"), request(2, "eth_requestAccounts"),
                                                      stub_call(3, "eth_requestAccounts", answer="result")]))
    write(tmp_path, wallet_capture("news", "benign", [request(1, "eth_accounts"), stub_call(2, "eth_accounts", answer="result")]))
    write(tmp_path, wallet_capture("blog", "benign", []))
    dest = cr.sample(tmp_path, seed=1, n=3, out=tmp_path / "out")
    ok = {"screenshot_matches_html": "y", "visible_secret_fields_have_events": "y"}
    rows = fill(dest / "checks.tsv", {
        "drained": ok | {"live_scam": "y", "threat": "drainer"}, "early": ok | {"live_scam": "y", "threat": "drainer"},
        "dead": ok | {"live_scam": "n", "threat": "none", "note": "Cloudflare interstitial"},
        "dapp": ok | {"threat": "none"}, "news": ok | {"screenshot_matches_html": "n", "threat": "none"},
        "blog": ok | {"threat": "none"},
    })
    ids = {r["id"].split("-", 1)[1]: r["id"] for r in rows}
    report = cr.checks(dest / "checks.tsv")
    assert report["wallet_step"] == {"True": 3, "False": 3}
    assert report["without_wallet_step"] == {"phish": 1, "benign": 2}
    assert report["unmatched_stub_calls"] == {"": 5, "eth_chainId@frame": 1}
    assert report["requests_before_click"] == {"": 5, "eth_requestAccounts": 1}
    assert report["threat"] == {"phish": {"drainer": 2, "none": 1}, "benign": {"none": 3}}
    assert (report["live_scam"]["live"], report["live_scam"]["checked"]) == (2, 3)
    assert report["live_scam"]["wilson95"] == pytest.approx((0.2077, 0.9385), abs=1e-4)
    assert sorted(report["mismatches"], key=lambda m: m["id"]) == sorted([
        {"id": ids["drained"], "failed": ["unmatched_stub_calls"], "note": ""},
        {"id": ids["early"], "failed": ["requests_before_click"], "note": ""},
        {"id": ids["dead"], "failed": [], "note": "Cloudflare interstitial"},
        {"id": ids["news"], "failed": ["screenshot_matches_html"], "note": ""},
    ], key=lambda m: m["id"])
    fill(dest / "checks.tsv", {"blog": {"threat": "phishing"}})
    with pytest.raises(SystemExit, match=f"{ids['blog']} phishing"):
        cr.checks(dest / "checks.tsv")
