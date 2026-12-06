import csv
import gzip
import json
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import u5_evaluate
import u5_labels
from antiphish import timeline as tl

START = tl.SPLITS["train"][0] + 60_000.0
FILLER = " ".join(["Lorem ipsum dolor sit amet."] * 30)


def capture(task_id, label, status=200, html_chars=None):
    """A capture record whose `loaded` page names its own domain and URL in the title and text."""
    domain = f"{task_id}-secure-login.com" if label == "phish" else f"{task_id}-shop.com"
    host = f"www.{domain}"
    url = f"https://{host}/verify?id=7"
    body = f"<p>Welcome to {host}. Continue at {url} now. (c) {domain.upper()}</p><p>{FILLER}</p>"
    page = f"<html><head><title>Sign in to {host}</title></head><body>{body}</body></html>"
    if html_chars:
        page = page[:html_chars]
    s = START + int(task_id[1:]) * 1000
    events = [
        {"t": s + 1, "src": "crawler", "doc": None, "type": "goto", "url": url},
        {"t": s + 2, "src": "crawler", "doc": None, "type": "response", "status": status, "url": url},
        {"t": s + 2, "src": "crawler", "doc": None, "type": "nav", "url": url},
        {"t": s + 3, "src": "page", "doc": "d1", "type": "doc_start", "url": url, "top": True, "referrer": ""},
        {"t": s + 10, "src": "crawler", "doc": None, "type": "snapshot", "trigger": "loaded"},
        {"t": s + 20, "src": "crawler", "doc": None, "type": "end", "outcome": "loaded"},
    ]
    return {
        "schema": 1,
        "task": {"task_id": task_id, "url": url, "label": label, "source": "openphish" if label == "phish" else "tranco",
                 "kind": "feed" if label == "phish" else "home", "listed_at": s - 60_000, "rank": None,
                 "parent": None, "sources": []},
        "started_at": s, "finished_at": s + 20_000, "outcome": "loaded", "error": None,
        "response": {"status": status, "url": url}, "navigations": [], "requests": [], "events": events,
        "snapshots": [{"t": s + 10, "trigger": "loaded", "url": url, "html_sha256": "h",
                       "screenshot": f"{task_id}-loaded.jpg"}],
        "html": {"h": page},
    }


# p*: phish, b*: benign. 404 or short pages fail the population filter.
FIXTURE = ([capture(f"p{i}", "phish") for i in range(8)] + [capture(f"p{i}", "phish", 404) for i in range(8, 12)]
           + [capture(f"b{i}", "benign") for i in range(12, 20)]
           + [capture(f"b{i}", "benign", html_chars=300) for i in range(20, 23)])
DROPPED = {"p8", "p9", "p10", "p11", "b20", "b21", "b22"}
SIZES = ["--phish-population", "3", "--phish-dropped", "2", "--benign-population", "3"]


@pytest.fixture
def data(tmp_path):
    """Capture files, their timeline rows in <tmp>/timelines/train.parquet, and a Tranco list."""
    rows = []
    for rec in FIXTURE:
        day = tmp_path / "captures" / "captures" / datetime.fromtimestamp(rec["started_at"] / 1000, UTC).strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        (day / f"{rec['task']['task_id']}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))
        (day / rec["snapshots"][0]["screenshot"]).write_bytes(b"\xff\xd8 jpeg of " + rec["task"]["task_id"].encode())
        rows += tl.replay(rec, rec["started_at"])
    (tmp_path / "timelines").mkdir()
    pq.write_table(pa.Table.from_pylist(rows, schema=tl.SCHEMA), tmp_path / "timelines" / "train.parquet")
    with gzip.open(tmp_path / "tranco.gz", "wt") as f:
        f.write("1,google.com\n")
    return tmp_path


def sample(data, out, *extra, seed=1):
    u5_labels.main(["sample", "--split", "train", "--seed", str(seed), "--out", str(data / out),
                    "--timelines", str(data / "timelines"), "--captures", str(data / "captures"),
                    "--tranco", str(data / "tranco.gz"), *SIZES, *extra])
    return data / out


def tsv(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_the_draw_takes_each_sample_from_its_pool_and_repeats_for_a_seed(data):
    a, b = sample(data, "a"), sample(data, "b")
    sample(data, "c", seed=2)
    key = tsv(data / "a-key.tsv")
    drawn = {s: {r["task_id"] for r in key if r["samples"] == s} for s in
             ("phish_population", "phish_dropped", "benign_population")}
    assert {s: len(t) for s, t in drawn.items()} == {"phish_population": 3, "phish_dropped": 2, "benign_population": 3}
    assert all(t.startswith("p") and t not in DROPPED for t in drawn["phish_population"])
    assert drawn["phish_dropped"] <= {"p8", "p9", "p10", "p11"}
    assert all(t.startswith("b") and t not in DROPPED for t in drawn["benign_population"])
    for name in ("sheet.html", "labels.tsv"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    assert (data / "a-key.tsv").read_bytes() == (data / "b-key.tsv").read_bytes()
    assert tsv(data / "a-key.tsv") != tsv(data / "c-key.tsv")
    # The shuffle mixes the classes instead of listing the samples in order.
    assert [r["class"] for r in key] != sorted((r["class"] for r in key), reverse=True)


def test_the_sheet_shows_no_url_domain_feed_or_class(data):
    out = sample(data, "sheet")
    page = (out / "sheet.html").read_text().lower()
    for rec in FIXTURE:
        task = rec["task"]
        host = task["url"].split("/")[2]
        for leak in (task["url"], host, host.removeprefix("www.")):
            assert leak.lower() not in page
    for leak in ("openphish", "tranco", "phish", "benign", "status", "drop"):
        assert leak not in page
    assert page.count("<section") == 8 and page.count("sign in to [redacted]") == 8
    assert "welcome to [redacted]. continue at [redacted] now. (c) [redacted]" in page
    # Images are named by card, and a card's image is its own capture's screenshot.
    for r in tsv(data / "sheet-key.tsv"):
        assert (out / f"{r['card']}-0.jpg").read_bytes().endswith(f"jpeg of {r['task_id']}".encode())
    assert len(list(out.glob("*.jpg"))) == 8


def test_the_key_maps_every_card_of_the_sheet_and_labels(data):
    out = sample(data, "k")
    key, labels = tsv(data / "k-key.tsv"), tsv(out / "labels.tsv")
    assert [r["card"] for r in labels] == [r["card"] for r in key]
    assert all(r["label"] == r["note"] == "" for r in labels)
    page = (out / "sheet.html").read_text()
    assert all(f'id="c{r["card"]}"' in page for r in key)
    assert len({r["task_id"] for r in key}) == len(key)
    assert all(r["class"] == ("phish" if r["task_id"].startswith("p") else "benign") for r in key)


def test_flagged_benign_cards_are_added_once_and_keep_the_draw(data):
    sample(data, "plain")
    plain = tsv(data / "plain-key.tsv")
    drawn = next(r["task_id"] for r in plain if r["samples"] == "benign_population")
    extra = next(f"b{i}" for i in range(12, 20) if f"b{i}" not in {r["task_id"] for r in plain})
    (data / "flagged.json").write_text(json.dumps({"flagged_benign@0.001": [drawn, extra, extra]}))
    sample(data, "flagged", "--flagged", str(data / "flagged.json"))
    key = {r["task_id"]: r for r in tsv(data / "flagged-key.tsv")}
    assert len(key) == len(plain) + 1
    assert key[drawn]["samples"] == "benign_population,benign_flagged" and key[extra]["samples"] == "benign_flagged"
    # The draw and the card ids stay those of the run without --flagged.
    assert all(key[r["task_id"]]["card"] == r["card"] and key[r["task_id"]]["samples"].startswith(r["samples"])
               for r in plain)
    (data / "bad.txt").write_text("b20\n")
    with pytest.raises(SystemExit, match="not population benign"):
        sample(data, "bad", "--flagged", str(data / "bad.txt"))


def fill(out, data, label_of):
    key = {r["card"]: r for r in tsv(data / f"{out.name}-key.tsv")}
    rows = tsv(out / "labels.tsv")
    with (out / "labels.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["card", "label", "note"], delimiter="\t")
        w.writeheader()
        w.writerows({**r, "label": label_of(key[r["card"]])} for r in rows)


def join(data, out):
    u5_labels.main(["join", "--labels", str(out / "labels.tsv"), "--key", str(data / f"{out.name}-key.tsv"),
                    "--out", str(data / "joined.tsv")])


def test_join_writes_the_phish_labels_u5_evaluate_reads_and_the_sample_rows(data):
    out = sample(data, "j")
    fill(out, data, lambda r: {"phish_population": "credential", "phish_dropped": "not"}.get(r["samples"], "scam"))
    join(data, out)
    labels = u5_evaluate.read_labels(data / "joined.tsv")
    assert sorted(labels["label"]) == ["credential"] * 3 + ["not"] * 2
    assert all(t.startswith("p") for t in labels["task_id"])
    rows = tsv(data / "joined-samples.tsv")
    assert sorted((r["sample"], r["label"]) for r in rows) == [("benign_population", "scam")] * 3 + [
        ("phish_dropped", "not")] * 2


def test_join_rejects_an_unknown_or_missing_label(data):
    out = sample(data, "u")
    fill(out, data, lambda r: "phish")
    with pytest.raises(SystemExit, match="not in"):
        join(data, out)
    fill(out, data, lambda r: "")
    with pytest.raises(SystemExit, match="not in"):
        join(data, out)


def test_test_split_needs_allow_test(data):
    with pytest.raises(SystemExit, match="allow-test"):
        u5_labels.main(["sample", "--split", "test", "--seed", "1", "--out", str(data / "t")])


def test_a_sheet_is_written_once(data):
    sample(data, "once")
    with pytest.raises(SystemExit, match="written once"):
        sample(data, "once")


def test_split_parts_cover_the_sheet_and_merge_restores_its_order(data):
    out = sample(data, "s")
    cards = [r["card"] for r in tsv(out / "labels.tsv")]
    u5_labels.main(["split", "--sheet", str(out), "--parts", "3"])
    parts = [tsv(out / f"labels-part-{k}.tsv") for k in (1, 2, 3)]
    assert [r["card"] for part in parts for r in part] == cards
    for k, part in enumerate(parts, 1):
        page = (out / f"part-{k}.html").read_text()
        assert f"part {k} of 3, {len(part)} cards" in page and "credential" in page
        assert sorted(page.count(f'id="c{c}"') for c in cards) == [0] * (len(cards) - len(part)) + [1] * len(part)
    # Each labeller fills its own part, and one returns its rows reordered.
    for k, part in enumerate(parts, 1):
        rows = [{**r, "label": "scam", "note": f"part {k}"} for r in (reversed(part) if k == 2 else part)]
        with (out / f"labels-part-{k}.tsv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["card", "label", "note"], delimiter="\t")
            w.writeheader()
            w.writerows(rows)
    u5_labels.main(["merge", "--sheet", str(out)])
    merged = tsv(out / "labels.tsv")
    assert [r["card"] for r in merged] == cards and {r["label"] for r in merged} == {"scam"}

    (out / "labels-part-3.tsv").write_text("card\tlabel\tnote\n")
    with pytest.raises(SystemExit, match="each once"):
        u5_labels.main(["merge", "--sheet", str(out)])
