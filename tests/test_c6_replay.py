import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from itertools import count

import polars as pl
import pyarrow.parquet as pq
import pytest

import c6_replay
from antiphish import c6
from test_timeline import timeline

TRAIN, VAL, TEST = c6.SPLITS["train"], c6.SPLITS["val"], c6.SPLITS["test"]
HOUR = 3_600_000.0
MINUTE = 60_000.0


def list_id(split: str, prefix: str) -> str:
    return next(f"{prefix}{i}" for i in count() if c6.hash_split(f"{prefix}{i}") == split)


LIST_JOINED, LIST_ALONE = list_id("test", "lj"), list_id("test", "la")


def capture(task_id, start, label="benign", source="tranco", kind="home", parent=None, url=None, points=True):
    rec = timeline(s=start)
    url = url or f"https://{task_id}.test/"
    rec["schema"] = 2
    rec["task"].update(task_id=task_id, url=url, label=label, source=source, kind=kind, parent=parent)
    rec["crawler"] = {"wallet": {"evm": "0x0", "solana": "s", "fake_holdings": task_id.endswith("held")}}
    for snap in rec["snapshots"]:
        snap["url"] = url
    if not points:
        rec["snapshots"], rec["html"], rec["outcome"] = [], {}, "nav_error"
        rec["events"] = [e for e in rec["events"] if e["type"] not in ("snapshot", "click", "type")]
    return rec


def write(root, rec):
    day = root / "captures" / datetime.fromtimestamp(rec["started_at"] / 1000, UTC).strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"{rec['task']['task_id']}.json.gz"
    path.write_bytes(gzip.compress(json.dumps(rec).encode()))
    return path


def pull(root, records):
    for rec in records:
        write(root, rec)
    with closing(sqlite3.connect(root / "tasks.sqlite")) as c, c:
        c.execute("CREATE TABLE IF NOT EXISTS tasks (task_id TEXT, kind TEXT, parent TEXT, started_at REAL)")
        c.executemany("INSERT INTO tasks VALUES (?, ?, ?, ?)", [
            (r["task"]["task_id"], r["task"]["kind"], r["task"]["parent"], r["started_at"]) for r in records])


PULL = [
    capture("t-home", TRAIN[0] + HOUR, url="https://www.dapp.xyz/"),
    capture("t-child", TRAIN[0] + 2 * HOUR, kind="deep", parent="t-home", url="https://www.dapp.xyz/docs"),
    capture("t-late", VAL[0] + HOUR, kind="login", parent="t-home", url="https://www.dapp.xyz/login"),
    capture(LIST_JOINED, TRAIN[0] + 3 * HOUR, source="defillama", url="https://app.dapp.xyz/"),
    capture(LIST_ALONE, TRAIN[0] + 4 * HOUR, source="esma_casps", url="https://only-list.org/"),
    capture("scam-train-held", TRAIN[0] + 5 * HOUR, label="phish", source="metamask", kind="feed"),
    capture("scam-val", VAL[0] + 2 * HOUR, label="phish", source="seal_url", kind="feed"),
    capture("t-val", VAL[0] + 3 * HOUR, url="https://val-site.org/"),
    capture("t-early-test", TEST[0] + 60_000, url="https://early.org/"),
    capture("dead", TRAIN[0] + 6 * HOUR, points=False),
]
SPLITS = {"t-home": "train", "t-child": "train", LIST_JOINED: "train", LIST_ALONE: "test", "scam-train-held": "train",
          "scam-val": "val", "t-val": "val", "t-early-test": "test", "dead": "train"}


def run(*argv, root, out, manifest):
    c6_replay.main([*argv, "--root", str(root), "--out", str(out), "--manifest", str(manifest),
                    "--test-manifest", str(manifest.with_name("manifest-test.tsv")), "--workers", "2"])


@pytest.fixture
def setup(tmp_path):
    root, out, manifest = tmp_path / "pull", tmp_path / "timelines", tmp_path / "runs" / "manifest-pull.tsv"
    pull(root, PULL)
    return root, out, manifest


def read_index(out):
    return {r["task_id"]: r for r in pl.read_parquet(out / "index.parquet").iter_rows(named=True)}


def test_index_holds_each_captures_facts_and_split(setup):
    root, out, manifest = setup
    run("index", root=root, out=out, manifest=manifest)
    rows = read_index(out)
    assert {t: r["split"] for t, r in rows.items() if r["split"]} == SPLITS
    assert rows["t-late"]["drop"] == "late" and rows["t-late"]["candidate"] == "train"
    assert rows[LIST_JOINED]["candidate"] == "test" and rows[LIST_JOINED]["group"] == rows["t-home"]["group"]
    home = rows["t-home"]
    assert (home["label"], home["source"], home["kind"], home["parent"], home["outcome"], home["cutoff_kind"]) == (
        "benign", "tranco", "home", None, "loaded", "type")
    assert (home["task_host"], home["loaded_host"], home["task_reg_domain"], home["loaded_reg_domain"],
            home["kit_key"]) == ("www.dapp.xyz", "www.dapp.xyz", "dapp.xyz", "dapp.xyz", "dapp.xyz")
    path = root / home["path"]
    assert home["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() and path.name == "t-home.json.gz"
    assert rows["dead"]["has_points"] is False and rows["dead"]["loaded_reg_domain"] is None
    assert rows["scam-val"]["group"] is None


def test_the_manifest_lists_every_capture_with_a_split_refuses_to_overwrite_and_checks_the_records(setup, capsys):
    root, out, manifest = setup
    run("index", root=root, out=out, manifest=manifest)
    run("manifest", root=root, out=out, manifest=manifest)
    lines = manifest.read_text().splitlines()
    assert lines[0] == "task_id\tsplit\tsha256"
    index = read_index(out)
    assert lines[1:] == sorted(f"{t}\t{s}\t{index[t]['sha256']}" for t, s in SPLITS.items())
    with pytest.raises(SystemExit, match="overwrite"):
        run("manifest", root=root, out=out, manifest=manifest)
    assert manifest.read_text().splitlines() == lines

    run("manifest", "--check", root=root, out=out, manifest=manifest)
    assert f"all {len(SPLITS)} records match" in capsys.readouterr().out
    changed = capture("t-child", TRAIN[0] + 2 * HOUR, kind="deep", parent="t-home", url="https://www.dapp.xyz/docs2")
    write(root, changed)
    with pytest.raises(SystemExit, match="1 rows missing or changed"):
        run("manifest", "--check", root=root, out=out, manifest=manifest)
    assert "- t-child\ttrain" in capsys.readouterr().out


def test_after_the_manifest_index_keeps_its_splits_and_drops_test_captures_in_a_development_group(setup):
    root, out, manifest = setup
    run("index", root=root, out=out, manifest=manifest)
    run("manifest", root=root, out=out, manifest=manifest)
    later = [
        capture("t-new", TEST[0] + HOUR, url="https://shop.dapp.xyz/"),
        capture("t-new-child", TEST[0] + 2 * HOUR, kind="deep", parent="t-new", url="https://shop.dapp.xyz/a"),
        capture("t-list-site", TEST[0] + HOUR, url="https://www.only-list.org/"),
        capture("scam-test", TEST[0] + HOUR, label="phish", source="chainpatrol", kind="feed",
                url="https://www.dapp.xyz/claim"),
        capture("t-missed", VAL[0] + 4 * HOUR, url="https://missed.org/"),
    ]
    pull(root, later)
    run("index", root=root, out=out, manifest=manifest)
    rows = read_index(out)
    assert {t: rows[t]["split"] for t in SPLITS} == SPLITS
    assert {t: (rows[t]["split"], rows[t]["drop"]) for t in ("t-new", "t-new-child", "t-list-site", "scam-test",
                                                            "t-missed")} == {
        "t-new": (None, "dev_group"), "t-new-child": (None, "dev_group"), "t-list-site": ("test", None),
        "scam-test": ("test", None), "t-missed": (None, "not_in_manifest")}
    run("manifest", "--check", root=root, out=out, manifest=manifest)


def test_replay_writes_the_index_split_and_refuses_a_changed_record(setup, capsys):
    root, out, manifest = setup
    run("index", root=root, out=out, manifest=manifest)
    with pytest.raises(SystemExit, match="before"):
        run("replay", "--split", "train", root=root, out=out, manifest=manifest)
    run("manifest", root=root, out=out, manifest=manifest)
    run("replay", "--split", "train", root=root, out=out, manifest=manifest)

    train = {t for t, s in SPLITS.items() if s == "train"}
    rows = pq.read_table(out / "train.parquet").to_pylist()
    assert sorted((r["task_id"], r["point"]) for r in rows) == sorted(
        (t, p) for t in train - {"dead"} for p in ("loaded", "last"))
    assert {r["split"] for r in rows} == {"train"}
    index = read_index(out)
    for r in rows:
        assert (r["loaded_host"], r["loaded_reg_domain"]) == (index[r["task_id"]]["loaded_host"],
                                                              index[r["task_id"]]["loaded_reg_domain"])
    captures = {c["task_id"]: c for c in pq.read_table(out / "train-captures.parquet").to_pylist()}
    assert set(captures) == train and captures["dead"]["points"] == 0
    assert captures["scam-train-held"]["holdings"] is True and captures["t-home"]["holdings"] is False
    assert {c["cutoff_kind"] for c in captures.values()} == {"type", "end"}
    assert "cutoff kinds" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="allow-test"):
        run("replay", "--split", "test", root=root, out=out, manifest=manifest)
    with pytest.raises(SystemExit, match="manifest-test.tsv"):
        run("replay", "--split", "test", "--allow-test", root=root, out=out, manifest=manifest)
    run("manifest", "--test", "--allow-test", root=root, out=out, manifest=manifest)
    run("replay", "--split", "test", "--allow-test", root=root, out=out, manifest=manifest)
    assert {r["task_id"] for r in pq.read_table(out / "test.parquet").to_pylist()} == {LIST_ALONE, "t-early-test"}

    before = (out / "train.parquet").read_bytes()
    write(root, capture("t-child", TRAIN[0] + 2 * HOUR, kind="deep", parent="t-home", url="https://www.dapp.xyz/x"))
    with pytest.raises(SystemExit, match="1 records differ"):
        run("replay", "--split", "train", root=root, out=out, manifest=manifest)
    assert (out / "train.parquet").read_bytes() == before and not (out / ".train-parts").exists()


def test_the_test_manifest_fixes_the_test_split_and_replay_holds_each_test_record_to_it(setup, capsys):
    root, out, manifest = setup
    run("index", root=root, out=out, manifest=manifest)
    run("manifest", root=root, out=out, manifest=manifest)
    scam = capture("scam-test", TEST[0] + HOUR, label="phish", source="chainpatrol", kind="feed",
                   url="https://claim.example/")
    pull(root, [scam, capture("t-test", TEST[0] + 70 * MINUTE, url="https://new.net/"),
                capture("t-after", TEST[0] + 80 * MINUTE, url="https://later.net/"),
                capture("t-last", TEST[0] + 85 * MINUTE, url="https://last.net/")])
    run("index", "--test-end", "2026-12-06T23:45:00Z", root=root, out=out, manifest=manifest)
    rows = read_index(out)
    assert {t: (rows[t]["split"], rows[t]["drop"]) for t in ("scam-test", "t-test", "t-after", "t-last")} == {
        "scam-test": ("test", None), "t-test": ("test", None), "t-after": (None, "after_test_end"),
        "t-last": (None, "after_test_end")}

    test_manifest = manifest.with_name("manifest-test.tsv")
    with pytest.raises(SystemExit, match="allow-test"):
        run("manifest", "--test", root=root, out=out, manifest=manifest)
    run("manifest", "--test", "--allow-test", root=root, out=out, manifest=manifest)
    assert [line.split("\t")[:2] for line in test_manifest.read_text().splitlines()[1:]] == [
        ["scam-test", "test"], ["t-test", "test"]]
    with pytest.raises(SystemExit, match="overwrite"):
        run("manifest", "--test", "--allow-test", root=root, out=out, manifest=manifest)
    run("manifest", "--check", root=root, out=out, manifest=manifest)

    pull(root, [capture("t-straggler", TEST[0] + 75 * MINUTE, url="https://straggler.net/")])
    write(root, {**scam, "outcome": "changed"})
    run("index", root=root, out=out, manifest=manifest)
    rows = read_index(out)
    assert (rows["t-straggler"]["split"], rows["t-straggler"]["drop"]) == (None, "not_in_manifest")
    assert (rows["t-after"]["split"], rows["scam-test"]["split"]) == (None, "test")
    with pytest.raises(SystemExit, match="1 records differ"):
        run("replay", "--split", "test", "--allow-test", root=root, out=out, manifest=manifest)
    assert not (out / "test.parquet").exists()
    with pytest.raises(SystemExit, match="1 rows missing or changed"):
        run("manifest", "--check", root=root, out=out, manifest=manifest)


def test_the_two_manifests_cannot_disagree_and_replay_needs_every_capture_a_manifest_names(setup):
    root, out, manifest = setup
    test_manifest = manifest.with_name("manifest-test.tsv")
    run("index", root=root, out=out, manifest=manifest)
    with pytest.raises(SystemExit, match="need"):
        run("index", "--test-end", "2026-12-06T23:45:00Z", root=root, out=out, manifest=manifest)
    run("manifest", root=root, out=out, manifest=manifest)
    for bad in ("2026-12-07T07:45:00+08:00", "2026-12-06 23:45:00", "2026-12-06T22:33:11Z"):
        with pytest.raises(SystemExit, match="test-end"):
            run("index", "--test-end", bad, root=root, out=out, manifest=manifest)

    pulled = manifest.read_text().splitlines()
    early = next(line for line in pulled if line.startswith("t-early-test\t"))
    test_manifest.write_text(pulled[0] + "\n" + early.rsplit("\t", 1)[0] + "\t" + "0" * 64 + "\n")
    for command in (["index"], ["manifest", "--check"], ["replay", "--split", "test", "--allow-test"]):
        with pytest.raises(SystemExit, match="already fixes"):
            run(*command, root=root, out=out, manifest=manifest)
    test_manifest.unlink()

    pull(root, [capture("t-test", TEST[0] + 2 * MINUTE, url="https://new.net/"),
                capture("scam-test", TEST[0] + 3 * MINUTE, label="phish", source="chainpatrol", kind="feed")])
    run("index", root=root, out=out, manifest=manifest)
    run("manifest", "--test", "--allow-test", root=root, out=out, manifest=manifest)
    assert len(test_manifest.read_text().splitlines()) == 3
    next(root.glob("captures/*/t-test.json.gz")).unlink()
    run("index", root=root, out=out, manifest=manifest)
    with pytest.raises(SystemExit, match="index lacks 1 captures"):
        run("replay", "--split", "test", "--allow-test", root=root, out=out, manifest=manifest)
    assert not (out / "test.parquet").exists()
