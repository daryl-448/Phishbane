import json
import sys
import types

import numpy as np
import polars as pl
import pytest

import c6_evaluate
import c6_fit
from antiphish.c6_models import RISKS
from antiphish.u5 import FPRS
from evaluate import threshold_at_fpr

C3 = 0.0


def protocol_gate(label, crypto):
    """The gate's population as the protocol defines it, standing in for scripts/c6_labels.py's gate."""
    return label in ("wallet_secret", "drainer", "investment") or (label == "credential" and crypto == "y")


def captures(prefix, n, y, source, risk, groups=None, **extra):
    """n rows of a scores file. risk is one array for every model, or a dict of arrays by model."""
    risk = risk if isinstance(risk, dict) else {m: risk for m in RISKS}
    rows = []
    for i in range(n):
        rows.append({
            "task_id": f"{prefix}{i}", "y": y, "source": source, "kind": "feed" if y else "home",
            "group": (groups[i] if groups is not None else f"{'kit' if y else 'site'}:{prefix}{i}"), "drop": None,
            "cutoff_kind": "end", "holdings": i % 2 == 0, "kit_key": f"{prefix}{i}.example", "google_sites": False,
            "wallet_probe": False, "wallet_connect": False, "unseen": True if y else None, "html_length": 20_000,
            **{m: float(np.asarray(r)[i]) for m, r in risk.items()}, **extra})
    return rows


def frame(*parts) -> pl.DataFrame:
    rows = [r for part in parts for r in part]
    return pl.DataFrame(rows, schema={c: dt for c, dt in {
        "task_id": pl.String, "y": pl.Int8, "source": pl.String, "kind": pl.String, "group": pl.String,
        "drop": pl.String, "cutoff_kind": pl.String, "holdings": pl.Boolean, "kit_key": pl.String,
        "google_sites": pl.Boolean, "wallet_probe": pl.Boolean, "wallet_connect": pl.Boolean, "unseen": pl.Boolean,
        "html_length": pl.Int32, **{m: pl.Float64 for m in RISKS}}.items()})


def val_thresholds(t):
    return {m: {f"{f:g}": {"threshold": t} for f in FPRS} for m in RISKS}


def world(seed=0):
    """2,000 Tranco pages with low risks, 500 list pages with higher ones, a not-found and a filtered benign page
    above every population page, and 100 scams."""
    rng = np.random.default_rng(seed)
    return frame(
        captures("tr", 2000, 0, "tranco", rng.random(2000)),
        captures("dl", 500, 0, "defillama", rng.random(500) + 0.5),
        captures("nf", 1, 0, "tranco", [9.0], kind="notfound", drop="notfound"),
        captures("bad", 1, 0, "defillama", [9.0], drop="status"),
        captures("s", 100, 1, "chainpatrol", rng.random(100) + 0.8),
    )


def test_each_threshold_sits_on_the_benign_captures_its_name_says():
    scores = world()
    report = c6_evaluate.evaluate(scores, val_thresholds(0.7), C3, replicates=20)
    risk = {name: scores.filter(where)["event"].to_numpy() for name, where in [
        ("population", (pl.col("y") == 0) & pl.col("drop").is_null()),
        ("tranco", (pl.col("source") == "tranco") & pl.col("drop").is_null()),
        ("list", (pl.col("source") == "defillama") & pl.col("drop").is_null() & (pl.col("y") == 0)),
    ]}
    t = report["thresholds"]
    for f in FPRS:
        assert t[f"population@{f:g}"]["event"] == threshold_at_fpr(risk["population"], f)
        assert t[f"tranco@{f:g}"]["event"] == threshold_at_fpr(risk["tranco"], f)
        assert t[f"val@{f:g}"]["event"] == 0.7
    assert "list@0.001" not in t and t["list@0.01"]["event"] == threshold_at_fpr(risk["list"], 0.01)
    assert t["c3"] == {"union-at-load": C3}
    # The list pages score higher, so the three thresholds differ, and the two pages at 9.0 move none of them.
    assert t["tranco@0.01"]["event"] < t["population@0.01"]["event"] < t["list@0.01"]["event"] < 9.0

    at = report["benign_fpr"]["population@0.001"]["event"]
    assert (at["population"]["benign"], at["tranco"]["benign"], at["list"]["benign"], at["all"]["benign"]) == (
        2500, 2000, 500, 2502)
    above = int((risk["population"] > t["population@0.001"]["event"]).sum())
    assert at["population"]["benign_above"] == above and at["all"]["benign_above"] == above + 2
    assert at["tranco"]["benign_above"] == 0 and at["list"]["benign_above"] == above
    assert at["list"]["ci95"][0] <= at["list"]["fpr"] <= at["list"]["ci95"][1]
    assert report["benign_fpr"]["tranco@0.01"]["event"]["tranco"]["fpr"] <= 0.01
    flagged = report["flagged_benign@0.001"]
    assert len(flagged) == above and all(f.startswith("dl") for f in flagged)


def test_a_model_paired_with_itself_differs_by_exactly_zero():
    report = c6_evaluate.evaluate(world(), val_thresholds(0.7), C3, replicates=30)
    feed = report["scam_sets"]["feed"]
    assert set(feed["paired"]) == {f"{a} - {z}" for a, z in c6_evaluate.PAIRS}
    for pair in feed["paired"].values():
        assert set(pair) == {"population@0.001", "population@0.01", "tranco@0.001", "tranco@0.01", "list@0.01"}
        assert all(d == {"diff": 0.0, "ci95": [0.0, 0.0]} for d in pair.values())


def test_union_at_load_is_also_read_at_c3s_threshold():
    scores = world()
    report = c6_evaluate.evaluate(scores, val_thresholds(0.7), 1.5, replicates=20)
    models = report["scam_sets"]["feed"]["models"]
    scam = scores.filter(pl.col("y") == 1)["union-at-load"].to_numpy()
    assert models["union-at-load"]["c3"] == {"threshold": 1.5, "flagged": int((scam > 1.5).sum()), "captures": 100,
                                             "tpr": float((scam > 1.5).mean())}
    assert all("c3" not in models[m] for m in RISKS if m != "union-at-load")


def labelled_world():
    rng = np.random.default_rng(1)
    cards = [("drainer", "n"), ("investment", "n"), ("wallet_secret", "y"), ("credential", "y"), ("credential", "n"),
             ("unsure", "y"), ("not", "n"), ("other_scam", "y")]
    scams = captures("s", 16, 1, "chainpatrol", rng.random(16) + 0.8)
    scams[3]["google_sites"] = True
    scams[0]["unseen"] = scams[8]["unseen"] = False
    dropped = captures("d", 1, 1, "metamask", [5.0], drop="status")
    labels = pl.DataFrame({"task_id": [f"s{i}" for i in range(16)] + ["d0", "tr0"],
                           "label": [cards[i % 8][0] for i in range(16)] + ["drainer", "not"],
                           "crypto": [cards[i % 8][1] for i in range(16)] + ["y", "n"]})
    scores = frame(captures("tr", 300, 0, "tranco", rng.random(300)), captures("dl", 100, 0, "esma_casps",
                                                                                 rng.random(100)), scams, dropped)
    return scores, labels


def ids(report, name):
    return report["scam_sets"][name]["captures"]


def test_the_gates_population_and_its_readings_follow_gate():
    scores, labels = labelled_world()
    report = c6_evaluate.evaluate(scores, val_thresholds(0.7), C3, labels, protocol_gate, replicates=20)
    # Per eight cards: drainer, investment, wallet_secret and crypto credential pass; s3 is on Google Sites; the kits
    # of the drainers s0 and s8 are in an earlier split; the dropped drainer d0 is outside the population.
    assert {name: ids(report, name) for name in report["scam_sets"]} == {
        "feed": 16, "gate": 8, "gate_unsure_in": 10, "gate_every_credential": 10, "gate_crypto_y": 4,
        "gate_without_google_sites": 7, "gate_unseen_kit": 6}
    assert report["labels"]["scam population:drainer"]["captures"] == 2
    assert report["labels"]["scam dropped:drainer"]["captures"] == 1
    assert report["labels"]["benign population:not"]["captures"] == 1
    gate = report["scam_sets"]["gate"]["slices"]
    assert {k: v["captures"] for k, v in gate.items() if k.startswith("label:")} == {
        "label:credential": 2, "label:drainer": 2, "label:investment": 2, "label:wallet_secret": 2}

    only_not = c6_evaluate.evaluate(scores, val_thresholds(0.7), C3, labels, lambda label, crypto: label == "not",
                                    replicates=20)
    assert ids(only_not, "gate") == 2 and ids(only_not, "gate_unsure_in") == 4


def test_a_second_labeller_adds_two_readings_and_leaves_the_gates_population():
    scores, labels = labelled_world()
    second = pl.DataFrame({"task_id": ["s0", "s1", "s5", "s6"], "label": ["drainer", "not", "investment", "unsure"],
                           "crypto": ["y", "n", "y", "n"]})
    alone = c6_evaluate.evaluate(scores, val_thresholds(0.7), C3, labels, protocol_gate, replicates=20)
    report = c6_evaluate.evaluate(scores, val_thresholds(0.7), C3, labels, protocol_gate, replicates=20,
                                  second=second)
    # The first labeller's gate holds s0 and s1 and not s5; the second's holds s0 and s5.
    assert (ids(report, "gate_second"), ids(report, "gate_both")) == (2, 1)
    assert report["scam_sets"]["gate"] == alone["scam_sets"]["gate"]
    assert report["answer"]["part1"]["gate_second"]["captures"] == 2
    assert report["answer"]["part1"]["captures"] == alone["answer"]["part1"]["captures"] == 8
    assert "second labeller" in c6_evaluate.markdown(report, "t")


@pytest.mark.parametrize("n, kits, verified", [(60, 10, False), (40, 40, False), (60, 30, True)])
def test_part_1_is_not_verified_under_50_captures_or_20_kit_groups(n, kits, verified):
    rng = np.random.default_rng(2)
    risk = {m: rng.random(n) for m in RISKS} | {"event": np.full(n, 5.0)}
    scams = captures("s", n, 1, "chainpatrol", risk, groups=[f"kit:{i % kits}" for i in range(n)])
    scores = frame(captures("tr", 1000, 0, "tranco", rng.random(1000)), captures("dl", 200, 0, "defillama",
                                                                                   rng.random(200)), scams)
    labels = pl.DataFrame({"task_id": [f"s{i}" for i in range(n)], "label": ["drainer"] * n, "crypto": ["y"] * n})
    report = c6_evaluate.evaluate(scores, val_thresholds(0.7), C3, labels, protocol_gate, replicates=50)
    part1 = report["answer"]["part1"]
    assert (part1["scam_set"], part1["captures"], part1["kit_groups"], part1["verified"]) == ("gate", n, kits, verified)
    assert any("fewer than 50" in x for x in part1["limits"]) == (n < 50)
    assert any("fewer than 20" in x for x in part1["limits"]) == (kits < 20)
    # event flags every scam and the others a few, so the gate's difference is above zero.
    assert part1["event - union-at-load"]["ci95"][0] > 0 and "above zero" in part1["reading"]
    md = c6_evaluate.markdown(report, "C6")
    first = md.split("\n## ")[1]
    assert first.startswith("The answer") and ("**Part 1 is verified.**" in first) == verified
    assert ("**Part 1 is not verified**" in first) == (not verified)


def test_without_labels_part_1_is_by_feed_label_and_not_verified():
    report = c6_evaluate.evaluate(world(), val_thresholds(0.7), C3, replicates=20)
    part1 = report["answer"]["part1"]
    assert (part1["scam_set"], part1["verified"]) == ("feed", False) and "no hand labels" in part1["limits"][0]
    assert set(report["answer"]["part2"]["models"]) == set(c6_evaluate.ANSWER_MODELS)


def test_a_tpr_on_fewer_than_30_captures_is_given_as_counts():
    rng = np.random.default_rng(3)
    scores = frame(captures("tr", 1000, 0, "tranco", rng.random(1000)), captures("dl", 100, 0, "defillama",
                                                                                   rng.random(100)),
                   captures("s", 40, 1, "chainpatrol", np.full(40, 2.0)), captures("m", 5, 1, "metamask",
                                                                                   np.array([2.0, 2, 2, 0, 0])))
    md = c6_evaluate.markdown(c6_evaluate.evaluate(scores, val_thresholds(0.7), C3, replicates=20), "C6")
    small = next(line for line in md.splitlines() if line.startswith("| source:metamask | 5 |"))
    assert small.split(" | ")[2:] == ["3/5"] * (len(RISKS) - 1) + ["3/5 |"]
    large = next(line for line in md.splitlines() if line.startswith("| source:chainpatrol | 40 |"))
    assert large.split(" | ")[2].startswith("1.000 [") and large.split(" | ")[2].endswith("(40/40)")


def write_runs(tmp_path):
    runs, c3 = tmp_path / "runs", tmp_path / "c3"
    runs.mkdir()
    c3.mkdir()
    rng = np.random.default_rng(4)
    scores = frame(captures("tr", 300, 0, "tranco", rng.random(300)), captures("dl", 60, 0, "defillama",
                                                                                 rng.random(60)),
                   captures("s", 40, 1, "chainpatrol", rng.random(40) + 0.5))
    assert set(scores.columns) == {*c6_fit.CAPTURE, *RISKS}
    for split in ("val", "test"):
        scores.write_parquet(runs / f"scores-{split}.parquet")
    (runs / "select.json").write_text(json.dumps({"thresholds": val_thresholds(0.9)}))
    (c3 / "select.json").write_text(json.dumps({"pick": "union", "threshold": 0.0}))
    labels = tmp_path / "labels.tsv"
    labels.write_text("task_id\tlabel\tcrypto\n"
                      + "".join(f"s{i}\t{['drainer', 'not'][i % 2]}\ty\n" for i in range(40)))
    return ["--runs", str(runs), "--c3", str(c3)], runs, labels


def test_test_needs_allow_test_and_is_reported_once(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "c6_labels", types.SimpleNamespace(gate=protocol_gate))
    args, runs, labels = write_runs(tmp_path)
    with pytest.raises(SystemExit, match="--split test without --allow-test"):
        c6_evaluate.main(["--split", "test", *args])
    c6_evaluate.main(["--split", "test", "--allow-test", "--labels", str(labels), *args])
    report = json.loads((runs / "report-test.json").read_text())
    assert report["scam_sets"]["gate"]["captures"] == 20
    assert (runs / "report-test.md").read_text().startswith("# C6 on capture test\n\n## The answer")
    first = (runs / "report-test.json").read_bytes()
    with pytest.raises(SystemExit, match="once"):
        c6_evaluate.main(["--split", "test", "--allow-test", *args])
    assert (runs / "report-test.json").read_bytes() == first
    c6_evaluate.main(["--split", "val", *args])
    c6_evaluate.main(["--split", "val", *args])
    assert json.loads((runs / "report-val.json").read_text())["thresholds"]["val@0.001"]["event"] == 0.9


def test_the_label_vocabulary_and_the_stand_in_gate_are_c6_labels():
    c6_labels = pytest.importorskip("c6_labels")
    assert (c6_evaluate.LABELS, c6_evaluate.CRYPTO) == (c6_labels.LABELS, c6_labels.CRYPTO)
    pairs = [(label, crypto) for label in c6_labels.LABELS for crypto in c6_labels.CRYPTO]
    assert [c6_labels.gate(*p) for p in pairs] == [protocol_gate(*p) for p in pairs]
    assert c6_evaluate.load_gate() is c6_labels.gate


def test_labels_outside_the_protocols_fail(tmp_path):
    path = tmp_path / "labels.tsv"
    path.write_text("task_id\tlabel\tcrypto\nt1\tscam\ty\n")
    with pytest.raises(SystemExit, match="labels"):
        c6_evaluate.read_labels(path)
    path.write_text("task_id\tlabel\tcrypto\nt1\tdrainer\tyes\n")
    with pytest.raises(SystemExit, match="crypto"):
        c6_evaluate.read_labels(path)
