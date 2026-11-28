import gzip
import json
import sqlite3
from datetime import UTC, datetime

import pyarrow.parquet as pq
import pytest

import replay
from antiphish import timeline as tl
from test_timeline import timeline

VAL_START = tl.SPLITS["val"][0]


def write(root, rec, task_id, label="phish", parent=None, outcome="loaded"):
    rec["task"].update(task_id=task_id, label=label, parent=parent, kind="feed" if label == "phish" else
                       ("home" if parent is None else "deep"), source="openphish" if label == "phish" else "tranco")
    rec["outcome"] = outcome
    day = root / "captures" / datetime.fromtimestamp(rec["started_at"] / 1000, UTC).strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    (day / f"{task_id}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))


def test_replay_writes_one_split_with_children_on_their_homepages_split_inside_its_window(tmp_path, capsys):
    root, out = tmp_path / "captures", tmp_path / "timelines"
    write(root, timeline(s=VAL_START - 120_000), "home", label="benign")
    write(root, timeline(s=VAL_START - 60_000), "child", label="benign", parent="home")
    write(root, timeline(s=VAL_START + 60_000), "late-child", label="benign", parent="home")
    write(root, timeline(s=VAL_START - 60_000), "phish")
    write(root, timeline(s=VAL_START + 60_000), "val-phish")
    write(root, timeline(s=VAL_START - 30_000), "orphan", label="benign", parent="unknown")
    dead = timeline(s=VAL_START - 10_000)
    dead["snapshots"] = []
    write(root, dead, "dead", outcome="nav_error")
    with sqlite3.connect(root / "tasks.sqlite") as c:
        c.execute("CREATE TABLE tasks (task_id TEXT, kind TEXT, parent TEXT, started_at REAL)")
        c.execute("INSERT INTO tasks VALUES ('home', 'home', NULL, ?)", (VAL_START - 120_000,))
    c.close()

    replay.main(["--split", "train", "--root", str(root), "--out", str(out), "--workers", "2"])

    rows = pq.read_table(out / "train.parquet").to_pylist()
    assert sorted((r["task_id"], r["point"]) for r in rows) == sorted(
        (t, p) for t in ("home", "child", "phish") for p in ("loaded", "last"))
    assert {r["split"] for r in rows} == {"train"}
    captures = {c["task_id"]: c for c in pq.read_table(out / "train-captures.parquet").to_pylist()}
    assert set(captures) == {"home", "child", "phish", "dead"}
    assert captures["dead"]["points"] == 0 and captures["dead"]["outcome"] == "nav_error"
    printed = capsys.readouterr().out
    assert "phish: 2 captures, 1 with points, 2 points" in printed
    assert "benign: 2 captures, 2 with points, 4 points" in printed
    assert "'homepage start not in tasks.sqlite': 1" in printed and "'split val': 1" in printed
    assert "\"started after its split's window\": 1" in printed
    assert not (out / ".train-parts").exists()


def test_replay_refuses_test_without_allow_test(tmp_path):
    with pytest.raises(SystemExit, match="allow-test"):
        replay.main(["--split", "test", "--root", str(tmp_path), "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="workers"):
        replay.main(["--split", "train", "--root", str(tmp_path), "--workers", "4"])
