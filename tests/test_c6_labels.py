import csv
import gzip
import html
import json
import re
import shutil
from datetime import UTC, datetime
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import c6_labels
from antiphish import c6
from test_timeline import crawler, page

START = c6.SPLITS["train"][0] + 60_000.0
FILLER = " ".join(["Lorem ipsum dolor sit amet."] * 60)
TRIGGERS = ("loaded", "focus", "typed")


def capture(i, task_id, label, source, status=200, task_url=None, landed=None, html_chars=None):
    """A C5 record with three snapshots on three URLs; the last has no screenshot. The page's title and text name the
    task id, and its text ends with a marker past the sheet's 1,500 characters."""
    s = START + i * 1000
    task_url = task_url or f"https://www.{task_id}-site.com/go?ref={i}"
    host = urlsplit(landed or task_url).netloc
    urls = [landed or f"https://{host}/start", f"https://{host}/step-2", f"https://next-{task_id}.org/final"]
    doc = (f"<html><head><title>Welcome {task_id}</title></head><body><p>Opening of {task_id}.</p><p>{FILLER}</p>"
           f"<p>zzend{task_id}zz</p></body></html>")[:html_chars]
    events = [
        crawler(s + 1, "goto", url=task_url),
        crawler(s + 2, "response", status=status, url=urls[0]),
        crawler(s + 2, "nav", url=urls[0]),
        page(s + 3, "doc_start", url=urls[0], top=True, referrer=""),
        *(crawler(s + 10 * k, "snapshot", trigger=t) for k, t in enumerate(TRIGGERS, 1)),
        crawler(s + 40, "end", outcome="loaded"),
    ]
    return {
        "schema": 2,
        "task": {"task_id": task_id, "url": task_url, "label": label, "source": source,
                 "kind": "feed" if label == "phish" else "home", "listed_at": s - 60_000, "rank": None,
                 "parent": None, "tranco_list": None, "sources": [source]},
        "started_at": s, "finished_at": s + 40_000, "outcome": "loaded", "error": None,
        "response": {"status": status, "url": urls[0]}, "navigations": [{"t": s + 2, "url": urls[0]}],
        "requests": [], "events": events,
        "snapshots": [{"t": s + 10 * k, "trigger": t, "url": u, "html_sha256": t,
                       "screenshot": None if t == "typed" else f"{task_id}-{t}.jpg"}
                      for k, (t, u) in enumerate(zip(TRIGGERS, urls), 1)],
        "crawler": {"wallet": {"evm": "0x0", "solana": "s", "fake_holdings": i % 2 == 0}},
        "html": {t: doc for t in TRIGGERS},
    }


# s*: population scam, d*: dropped scam, l*: population list homepage, t*: population Tranco homepage. t4 and l4 are
# dropped benign captures. d1 is a Google Sites task that lands on Google's sign-in page, which only C6's rule drops.
FIXTURE = (
    [capture(i, f"s{i}", "phish", src)
     for i, src in enumerate(["seal_url", "chainpatrol", "metamask", "phishdestroy", "seal_url", "chainpatrol"])]
    + [capture(6, "d0", "phish", "seal_url", status=404),
       capture(7, "d1", "phish", "chainpatrol", task_url="https://sites.google.com/view/d1-kit/home",
               landed="https://accounts.google.com/signin?continue=d1"),
       capture(8, "d2", "phish", "metamask", html_chars=300)]
    + [capture(9 + k, f"l{k}", "benign", src) for k, src in enumerate(["defillama", "esma_casps"] * 2)]
    + [capture(13 + k, f"t{k}", "benign", "tranco") for k in range(4)]
    + [capture(17, "t4", "benign", "tranco", html_chars=300), capture(18, "l4", "benign", "defillama", status=404)]
)
RECORDS = {r["task"]["task_id"]: r for r in FIXTURE}
POOLS = {"scam_population": {f"s{i}" for i in range(6)}, "scam_dropped": {"d0", "d1", "d2"},
         "benign_list": {f"l{i}" for i in range(4)}, "benign_tranco": {f"t{i}" for i in range(4)}}
SIZES = ["--scam-population", "4", "--scam-dropped", "5", "--benign-list", "2", "--benign-tranco", "9"]
LEAKS = ("seal_url", "chainpatrol", "metamask", "phishdestroy", "defillama", "esma_casps", "tranco", "benign",
         "scam_population", "scam_dropped", "loaded", "focus", "typed", "status", "shared_host", "short", "holdings")


@pytest.fixture
def data(tmp_path):
    """Capture files and screenshots, their timeline rows in <tmp>/timelines/train.parquet, and a Tranco list."""
    rows = []
    for rec in FIXTURE:
        day = tmp_path / "captures" / "captures" / datetime.fromtimestamp(rec["started_at"] / 1000, UTC).strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        (day / f"{rec['task']['task_id']}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))
        for snap in rec["snapshots"]:
            if snap["screenshot"]:
                (day / snap["screenshot"]).write_bytes(f"jpeg of {snap['screenshot']}".encode())
        rows += c6.replay(rec, "train")
    (tmp_path / "timelines").mkdir()
    pq.write_table(pa.Table.from_pylist(rows, schema=c6.SCHEMA), tmp_path / "timelines" / "train.parquet")
    with gzip.open(tmp_path / "tranco.gz", "wt") as f:
        f.write("1,google.com\n")
    return tmp_path


def sample(data, out, *extra, seed=1, split="train"):
    c6_labels.main(["sample", "--split", split, "--seed", str(seed), "--out", str(data / out),
                    "--timelines", str(data / "timelines"), "--captures", str(data / "captures"),
                    "--tranco", str(data / "tranco.gz"), *extra])
    return data / out


def tsv(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_labels(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["card", "label", "crypto", "note"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def test_each_sample_draws_from_its_own_pool_at_its_size_and_the_draw_repeats_for_a_seed(data, capsys):
    a, b = sample(data, "a", *SIZES), sample(data, "b", *SIZES)
    sample(data, "c", *SIZES, seed=2)
    key = tsv(data / "a-key.tsv")
    drawn = {s: {r["task_id"] for r in key if r["samples"] == s} for s in POOLS}
    assert {s: len(t) for s, t in drawn.items()} == {"scam_population": 4, "scam_dropped": 3, "benign_list": 2,
                                                     "benign_tranco": 4}
    assert drawn["scam_population"] < POOLS["scam_population"] and drawn["benign_list"] < POOLS["benign_list"]
    # A short pool gives every capture it holds, and only those.
    assert drawn["scam_dropped"] == POOLS["scam_dropped"] and drawn["benign_tranco"] == POOLS["benign_tranco"]
    assert "scam_dropped: the pool holds 3 captures, fewer than 5" in capsys.readouterr().err
    assert all(r["class"] == ("scam" if r["samples"].startswith("scam") else "benign") for r in key)
    for name in ("sheet.html", "labels.tsv"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    assert (data / "a-key.tsv").read_bytes() == (data / "b-key.tsv").read_bytes()
    assert tsv(data / "a-key.tsv") != tsv(data / "c-key.tsv")
    with pytest.raises(SystemExit, match="written once"):
        sample(data, "a", *SIZES)


def test_default_sizes_follow_the_split_and_test_needs_allow_test(data, capsys):
    sample(data, "train-defaults")
    err = capsys.readouterr().err
    assert all(f"{name}: the pool holds {len(POOLS[name])} captures, fewer than {n}" in err
               for name, n in [("scam_population", 200), ("scam_dropped", 25), ("benign_list", 25),
                               ("benign_tranco", 25)])
    with pytest.raises(SystemExit, match="allow-test"):
        sample(data, "refused", split="test")
    assert not (data / "refused").exists()
    shutil.copyfile(data / "timelines" / "train.parquet", data / "timelines" / "test.parquet")
    sample(data, "test-defaults", "--allow-test", split="test")
    sample(data, "test-wide", "--allow-test", "--scam-population", "1200", split="test")
    err = capsys.readouterr().err
    assert all(f"fewer than {n}" in err for n in (800, 50, 100, 1200))


def test_a_card_shows_its_screenshots_urls_title_and_text_and_nothing_of_the_feed(data):
    out = sample(data, "sheet", *SIZES)
    doc = (out / "sheet.html").read_text()
    sections = dict(re.findall(r'<section id="c([^"]+)">(.*?)</section>', doc, flags=re.S))
    key = tsv(data / "sheet-key.tsv")
    assert len(sections) == len(key) == 13
    for r in key:
        card, rec = sections[r["card"]], RECORDS[r["task_id"]]
        for url in [rec["task"]["url"], *(s["url"] for s in rec["snapshots"])]:
            assert html.escape(url) in card
        assert f"Welcome {r['task_id']}" in card and f"Opening of {r['task_id']}." in card
        assert f"zzend{r['task_id']}zz" not in card
        # Every screenshot of the capture, and only those, in snapshot order.
        assert [(out / f"{r['card']}-{i}.jpg").read_bytes() for i in range(2)] == [
            f"jpeg of {r['task_id']}-{t}.jpg".encode() for t in ("loaded", "focus")]
    assert len(list(out.glob("*.jpg"))) == 2 * len(key)
    assert not [leak for leak in LEAKS if leak in doc.lower()]
    assert all(f"<b>{label}</b>" in doc for label in c6_labels.LABELS)


def fill(out, data, values_of):
    key = {r["card"]: r for r in tsv(data / f"{out.name}-key.tsv")}
    write_labels(out / "labels.tsv", [{**r, **values_of(key[r["card"]])} for r in tsv(out / "labels.tsv")])


def join(data, out):
    c6_labels.main(["join", "--labels", str(out / "labels.tsv"), "--key", str(data / f"{out.name}-key.tsv"),
                    "--out", str(data / "joined.tsv")])


def test_join_writes_the_scam_population_labels_and_a_row_per_other_card_and_sample(data):
    out = sample(data, "j", *SIZES)
    fill(out, data, lambda r: {"label": "drainer", "crypto": "y"} if r["samples"] == "scam_population"
         else {"label": "not", "crypto": "n"})
    join(data, out)
    key = tsv(data / "j-key.tsv")
    population = sorted(r["task_id"] for r in key if r["samples"] == "scam_population")
    assert tsv(data / "joined.tsv") == [{"task_id": t, "label": "drainer", "crypto": "y"} for t in population]
    rows = tsv(data / "joined-samples.tsv")
    assert sorted((r["sample"], r["task_id"], r["label"], r["crypto"]) for r in rows) == sorted(
        (r["samples"], r["task_id"], "not", "n") for r in key if r["samples"] != "scam_population")


def test_join_refuses_a_label_or_crypto_mark_outside_the_sets_and_a_card_the_key_lacks(data):
    out = sample(data, "u", *SIZES)
    for values, refusal in [({"label": "scam", "crypto": "y"}, "label values"),
                            ({"label": "", "crypto": "y"}, "label values"),
                            ({"label": "not", "crypto": "yes"}, "crypto values"),
                            ({"label": "not", "crypto": ""}, "crypto values")]:
        fill(out, data, lambda r, values=values: values)
        with pytest.raises(SystemExit, match=refusal):
            join(data, out)
    fill(out, data, lambda r: {"label": "not", "crypto": "n"})
    rows = tsv(out / "labels.tsv")
    write_labels(out / "labels.tsv", [*rows, {**rows[0], "card": "f00000000000"}])
    with pytest.raises(SystemExit, match="1 are not in the key"):
        join(data, out)


def test_flagged_benign_cards_are_added_once_and_keep_the_draw(data):
    sample(data, "plain", *SIZES)
    plain = tsv(data / "plain-key.tsv")
    drawn = next(r["task_id"] for r in plain if r["samples"] == "benign_list")
    extra = next(t for t in sorted(POOLS["benign_list"]) if t not in {r["task_id"] for r in plain})
    (data / "flagged.txt").write_text(f"{drawn}\n{extra}\n{extra}\n")
    sample(data, "flagged", *SIZES, "--flagged", str(data / "flagged.txt"))
    key = {r["task_id"]: r for r in tsv(data / "flagged-key.tsv")}
    assert len(key) == len(plain) + 1
    assert key[drawn]["samples"] == "benign_list,benign_flagged" and key[extra]["samples"] == "benign_flagged"
    assert all(key[r["task_id"]]["card"] == r["card"] for r in plain)
    (data / "bad.txt").write_text("t4\n")
    with pytest.raises(SystemExit, match="not population benign"):
        sample(data, "bad", *SIZES, "--flagged", str(data / "bad.txt"))


def test_gate_takes_wallet_drainer_and_investment_pages_and_credential_pages_that_name_crypto():
    assert {(label, crypto): c6_labels.gate(label, crypto) for label in c6_labels.LABELS for crypto in "yn"} == {
        ("credential", "y"): True, ("credential", "n"): False,
        ("wallet_secret", "y"): True, ("wallet_secret", "n"): True,
        ("drainer", "y"): True, ("drainer", "n"): True,
        ("investment", "y"): True, ("investment", "n"): True,
        ("other_scam", "y"): False, ("other_scam", "n"): False,
        ("not", "y"): False, ("not", "n"): False,
        ("unsure", "y"): False, ("unsure", "n"): False,
    }


def labels_file(path, rows):
    write_labels(path, [{"card": c, "label": label, "crypto": crypto, "note": ""} for c, label, crypto in rows])
    return str(path)


def test_agree_over_the_cards_both_filled_gives_shares_kappas_and_the_table(tmp_path, capsys):
    # c1-c10 are filled in both. c11 is empty in the first file, and c12 is only in the second.
    first = labels_file(tmp_path / "a.tsv", [
        *[(f"c{i}", "credential", "y") for i in (1, 2, 3, 4)], *[(f"c{i}", "drainer", "y") for i in (5, 6, 7)],
        ("c8", "not", "y"), ("c9", "not", "n"), ("c10", "not", "n"), ("c11", "", "")])
    second = labels_file(tmp_path / "b.tsv", [
        ("c1", "credential", "y"), ("c2", "credential", "y"), ("c3", "credential", "y"), ("c4", "drainer", "y"),
        ("c5", "drainer", "y"), ("c6", "drainer", "n"), ("c7", "not", "y"), ("c8", "not", "n"), ("c9", "not", "n"),
        ("c10", "not", "n"), ("c11", "not", "n"), ("c12", "drainer", "y")])
    c6_labels.main(["agree", first, second, "--out", str(tmp_path / "agree.json")])
    report = json.loads((tmp_path / "agree.json").read_text())
    assert report["cards"] == 10
    # Label: 8 of 10 the same; chance (4*3 + 3*3 + 3*4) / 100. Gate: 9 of 10; chance (7*6 + 3*4) / 100.
    # Crypto: 8 of 10; chance (8*6 + 2*4) / 100.
    assert report["label"]["same"] == pytest.approx(0.8) and report["label"]["kappa"] == pytest.approx(47 / 67)
    assert report["gate"]["same"] == pytest.approx(0.9) and report["gate"]["kappa"] == pytest.approx(18 / 23)
    assert report["crypto"]["same"] == pytest.approx(0.8) and report["crypto"]["kappa"] == pytest.approx(6 / 11)
    table = report["label"]["table"]
    assert list(table) == list(c6_labels.LABELS) and all(list(row) == list(c6_labels.LABELS) for row in table.values())
    assert {(u, v): n for u, row in table.items() for v, n in row.items() if n} == {
        ("credential", "credential"): 3, ("credential", "drainer"): 1, ("drainer", "drainer"): 2,
        ("drainer", "not"): 1, ("not", "not"): 3}
    assert report["gate"]["table"] == {"True": {"True": 6, "False": 1}, "False": {"True": 0, "False": 3}}
    printed = capsys.readouterr().out
    assert "10 cards labelled in both files" in printed and "label: the same on 0.800, kappa 0.701" in printed


def test_agree_refuses_files_that_share_no_card_and_a_bad_mark(tmp_path):
    first = labels_file(tmp_path / "a.tsv", [("c1", "not", "n")])
    with pytest.raises(SystemExit, match="share no"):
        c6_labels.main(["agree", first, labels_file(tmp_path / "b.tsv", [("c2", "not", "n")])])
    with pytest.raises(SystemExit, match="crypto values"):
        c6_labels.main(["agree", first, labels_file(tmp_path / "c.tsv", [("c1", "not", "")])])


def test_agree_reads_a_sheet_whose_cards_are_partly_filled(data, capsys):
    out = sample(data, "partly", *SIZES)
    rows = tsv(out / "labels.tsv")
    full = labels_file(data / "full.tsv", [(r["card"], "not", "n") for r in rows])
    with pytest.raises(SystemExit, match="share no"):
        c6_labels.main(["agree", full, str(out / "labels.tsv")])
    lines = (out / "labels.tsv").read_text().splitlines()
    lines[1:4] = [f"{r['card']}\tnot\tn\t" for r in rows[:3]]
    (out / "labels.tsv").write_text("\n".join(lines) + "\n")
    c6_labels.main(["agree", full, str(out / "labels.tsv")])
    assert "3 cards labelled in both files" in capsys.readouterr().out


def test_split_parts_cover_the_sheet_and_merge_restores_its_order(data):
    out = sample(data, "s", *SIZES)
    cards = [r["card"] for r in tsv(out / "labels.tsv")]
    c6_labels.main(["split", "--sheet", str(out), "--size", "5"])
    assert [len(tsv(out / f"labels-part-{k}.tsv")) for k in (1, 2, 3)] == [5, 5, 3]
    c6_labels.main(["split", "--sheet", str(out), "--parts", "3"])
    parts = [tsv(out / f"labels-part-{k}.tsv") for k in (1, 2, 3)]
    assert [r["card"] for part in parts for r in part] == cards
    for k, part in enumerate(parts, 1):
        doc = (out / f"part-{k}.html").read_text()
        assert f"part {k} of 3, {len(part)} cards" in doc and "wallet_secret" in doc
        assert sorted(doc.count(f'id="c{c}"') for c in cards) == [0] * (len(cards) - len(part)) + [1] * len(part)
    # Each labeller fills its own part, and one returns its rows reordered.
    for k, part in enumerate(parts, 1):
        write_labels(out / f"labels-part-{k}.tsv", [{**r, "label": "not", "crypto": "n", "note": f"part {k}"}
                                                    for r in (reversed(part) if k == 2 else part)])
    c6_labels.main(["merge", "--sheet", str(out)])
    merged = tsv(out / "labels.tsv")
    assert [r["card"] for r in merged] == cards and {(r["label"], r["crypto"]) for r in merged} == {("not", "n")}

    write_labels(out / "labels-part-3.tsv", [])
    with pytest.raises(SystemExit, match="each once"):
        c6_labels.main(["merge", "--sheet", str(out)])
