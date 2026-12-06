import gzip
import json
import sqlite3
import zlib

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import evaluate
import replay
import score_timelines
import u5_evaluate
import u5_fit
import u5_labels
import u6_refit
from antiphish import timeline as tl
from antiphish import u5, views

HOUR = 3_600_000.0


class FirstColumn:
    def decision_function(self, x):
        return x[:, 0]


def points_of(scores: dict[str, tuple[float, float]], **columns) -> pl.DataFrame:
    """A point table: each capture's (loaded, last) score in every stage-1 run column, and zeros elsewhere."""
    rows = [{"task_id": t, "point": p, "y": 1, **{run: s for run in u5.STAGE1_RUNS}}
            for t, pair in scores.items() for p, s in zip(("loaded", "last"), pair)]
    df = pl.DataFrame(rows)
    return df.with_columns(*(pl.lit(0.0).alias(c) for c in [*u5.BRAND, *u5.EVENTS]), **columns)


def test_a_captures_risk_is_its_largest_score_over_the_models_points():
    run = u5.STAGE1_RUNS[0]
    selection = u5.Selection(run, {name: u5.Fitted(name, run, "logistic", False, FirstColumn())
                                   for name in u5.CAPTURE_MODELS})
    risks = selection.risks(points_of({"a": (0.1, 0.9), "b": (0.5, 0.2)}))
    assert risks.rows_by_key("task_id", named=True, unique=True) == {
        "a": {"stage1-at-load": 0.1, "static-at-load": 0.1, "static-timeline": 0.9, "event": 0.9},
        "b": {"stage1-at-load": 0.5, "static-at-load": 0.5, "static-timeline": 0.5, "event": 0.5},
    }


def synthetic(n: int, seed: int) -> pl.DataFrame:
    """Population points where url_html_dom_trees ranks phish best, brand_p separates them too, and the other two runs
    are noise."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 4), np.zeros(n - n // 4)].astype(np.int8)
    rows = []
    for i, label in enumerate(y):
        for point in ("loaded", "last"):
            rows.append({"task_id": f"c{i}", "point": point, "y": label, "url_html": rng.normal(),
                         "url_html_dom_trees": label * 1.5 + rng.normal(), "url_html_dom_trees_kit": rng.normal(),
                         "no_claim": 0.0, "brand_p": label * 3.0 + rng.normal(), "brand_score": 1.0,
                         "brand_legit": 0.0, "brand_owned": 0.0, "brand_p_signin": rng.random()})
    return pl.DataFrame(rows).with_columns(*(pl.lit(rng.random()).alias(c) for c in u5.EVENTS))


def test_selection_shares_the_best_stage1_run_and_keeps_a_brand_block_that_separates():
    selection, info = u5.select(synthetic(400, 0), synthetic(400, 1))
    assert selection.stage1_run == info["stage1_run"] == "url_html_dom_trees"
    assert {m.stage1_run for m in selection.models.values()} == {"url_html_dom_trees"}
    assert all(m.brand for m in selection.models.values())
    assert [len(info["models"][name]["candidates"]) for name in u5.CAPTURE_MODELS] == [4, 4, 4]


def scores_frame(benign, phish, benign_groups=None, phish_groups=None, **extra):
    n_b, n_p = len(benign), len(phish)
    return pl.DataFrame({
        "task_id": [f"b{i}" for i in range(n_b)] + [f"p{i}" for i in range(n_p)],
        "y": [0] * n_b + [1] * n_p,
        "source": ["tranco"] * n_b + ["openphish"] * n_p,
        "kind": ["home"] * n_b + ["feed"] * n_p,
        "group": list(benign_groups or [f"site:{i}" for i in range(n_b)]) + list(phish_groups or [f"kit:{i}" for i in range(n_p)]),
        "drop": [None] * (n_b + n_p),
        "cred_visible": [False] * (n_b + n_p),
        "html_length": [20_000] * (n_b + n_p),
        "unseen": [None] * n_b + [True] * n_p,
        "phreshphish_kit": [False] * (n_b + n_p),
        **{m: list(benign) + list(phish) for m in u5.MODELS},
        **extra,
    }, schema_overrides={"drop": pl.String, "y": pl.Int8})


def shipped_thresholds(t):
    return {m: {f"{fpr:g}": {"threshold": t} for fpr in u5.FPRS} for m in u5.MODELS}


def test_thresholds_flag_strictly_above_and_at_most_the_fraction_as_evaluate_does():
    benign = np.r_[np.zeros(995), np.ones(5)]
    report = u5_evaluate.evaluate(scores_frame(benign, [0.0, 1.0, 2.0]), shipped_thresholds(0.5), replicates=20)
    fixed = report["phish_sets"]["feed"]["models"]["event"]
    assert report["thresholds"]["fixed"]["event"] == {f"{f:g}": evaluate.threshold_at_fpr(benign, f) for f in u5.FPRS}
    # At 1e-3 one benign capture may be above, and the 5 tied at 1.0 cannot all be, so the threshold is 1.0.
    assert (fixed["fixed@0.001"]["threshold"], fixed["fixed@0.001"]["benign_above"], fixed["fixed@0.001"]["tpr"]) == (1.0, 0, 1 / 3)
    assert (fixed["fixed@0.01"]["threshold"], fixed["fixed@0.01"]["fpr"], fixed["fixed@0.01"]["tpr"]) == (0.0, 0.005, 2 / 3)
    shipped = fixed["shipped@0.01"]
    assert (shipped["threshold"], shipped["benign_above"], shipped["tpr"]) == (0.5, 5, 2 / 3)


def test_u5_fit_thresholds_use_the_same_rule_on_population_benign_captures():
    scored = scores_frame(np.r_[np.zeros(995), np.ones(5)], [3.0]).with_columns(
        drop=pl.when(pl.col("task_id") == "b999").then(pl.lit("status")).otherwise(pl.col("drop")))
    t = u5_fit.thresholds(scored)["event"]["0.01"]
    assert (t["threshold"], t["benign_above"]) == (0.0, 4)


def test_the_bootstrap_resamples_benign_site_groups_and_resets_the_threshold_in_each_replicate():
    # One site group of 50 captures scores 1.0 and 950 singleton groups score 0.0. A replicate that draws the big group
    # (about 63% do) keeps the threshold at 1.0, and the phish at 0.5 is missed; one that does not sets it at 0.0.
    benign = np.r_[np.ones(50), np.zeros(950)]
    benign_groups = np.r_[np.zeros(50), np.arange(1, 951)].astype(str)
    reps = u5_evaluate.bootstrap({"m": benign}, benign_groups, {"m": np.array([0.5])}, np.array(["k"]), replicates=2000)
    assert reps["m"].shape == (2000, len(u5.FPRS))
    assert 0.30 < reps["m"].mean() < 0.45
    # Drawn page by page, the 50 high pages almost never all miss a replicate, so the TPR would stay near 0.
    assert set(np.unique(reps["m"])) == {0.0, 1.0}


def test_the_bootstrap_draws_whole_kit_groups_of_phish():
    benign = np.zeros(200)
    phish_groups = np.array(["big"] * 9 + ["small"])
    reps = u5_evaluate.bootstrap({"m": benign}, np.arange(200).astype(str), {"m": np.r_[np.ones(9), -np.ones(1)]},
                                 phish_groups, replicates=400)
    # Two kit groups: a replicate holds the big group twice, once, or not at all, so its TPR is 1, 0.9 or 0.
    assert set(np.round(np.unique(reps["m"]), 6)) == {0.0, 0.9, 1.0}


def test_identical_models_differ_by_exactly_zero():
    rng = np.random.default_rng(0)
    report = u5_evaluate.evaluate(scores_frame(rng.random(500), rng.random(50) + 0.5), shipped_thresholds(0.9), replicates=50)
    for pair in report["phish_sets"]["feed"]["paired"].values():
        assert all(d == {"diff": 0.0, "ci95": [0.0, 0.0]} for d in pair.values())


# An end-to-end fixture: timeline, stage-1, brand, tasks.sqlite, Tranco and PhreshPhish files for train and val.


def timeline_row(task_id, point, y, kind, site, loaded_domain, task_domain, score, cred=0.0, html=20_000, status=200):
    row = {f.name: None for f in tl.SCHEMA}
    row |= {
        "task_id": task_id, "point": point, "y": y, "source": "openphish" if y else "tranco", "kind": kind,
        "site": site, "split": "train", "outcome": "loaded", "pre_cutoff_inputs": 0, "last_trigger": "loaded",
        "loaded_status": status, "loaded_html_length": html, "loaded_title": "Welcome", "loaded_reg_domain": loaded_domain,
        "task_reg_domain": task_domain, "sha256": f"{task_id}:{point}", "url": f"https://{loaded_domain}/",
        "host": loaded_domain, "reg_domain": loaded_domain, "title": "Welcome", "text": "Hello " * 100,
        "dom_keys": [zlib.crc32(task_id.encode()) % 1000, 2000 + zlib.crc32(task_domain.encode()) % 1000], "dom_counts": [1, 1],
        **{n: 1 for n in views.NUMERIC}, "html_length": html,
    }
    row |= {f"ev_{name}": 0.0 for name in tl.FEATURES} | {"ev_cred_visible": cred}
    return row, score


def write_world(tmp_path, rng, splits=("train", "val"), dropped=False):
    """Timelines of splits with stage-1 and brand files. Phish score higher; each later split's homepage <split>-20
    loads train-20's domain, so its site is late and leaves the split. With dropped, each split also holds a benign
    homepage and a phish that the population filter drops for a 503 status."""
    timelines, captures = tmp_path / "timelines", tmp_path / "captures"
    timelines.mkdir()
    captures.mkdir()
    starts = {}
    for split in splits:
        lo = tl.SPLITS[split][0]
        rows, scores = [], []
        for i in range(60):
            y = int(i < 15)
            task_id = f"{split}-{i}"
            kind, site = ("feed", task_id) if y else ("home", task_id)
            domain = "shared.example" if (not y and i == 20) else f"{task_id}.example"
            starts[task_id] = lo + HOUR + i * 1000
            base = 2.0 * y + rng.normal()
            for point, bump in (("loaded", 0.0), ("last", rng.normal() * 0.1)):
                row, score = timeline_row(task_id, point, y, kind, site, domain, domain, base + bump, cred=float(y and i % 2))
                rows.append(row)
                scores.append(score)
        for task_id, y in [(f"{split}-503", 0), (f"{split}-p503", 1)] if dropped else []:
            starts[task_id] = lo + 3 * HOUR
            for point in ("loaded", "last"):
                row, score = timeline_row(task_id, point, y, ("home", "feed")[y], task_id, f"{task_id}.example",
                                          f"{task_id}.example", 2.0 * y + rng.normal(), status=503)
                rows.append(row)
                scores.append(score)
        not_found = f"{split}-nf"
        starts[not_found] = lo + 2 * HOUR
        for point in ("loaded", "last"):
            row, score = timeline_row(not_found, point, 0, "notfound", f"{split}-30", f"{split}-30.example",
                                      f"{split}-30.example", rng.normal())
            rows.append(row)
            scores.append(score)
        pq.write_table(pa.Table.from_pylist(rows, schema=tl.SCHEMA), timelines / f"{split}.parquet")
        shas = [r["sha256"] for r in rows]
        pl.DataFrame({"sha256": shas, **{run: scores for run in u5.STAGE1_RUNS}}).write_parquet(
            timelines / f"stage1-{split}.parquet")
        claimed = [i % 3 == 0 for i in range(len(shas))]
        pl.DataFrame({
            "sha256": shas,
            "brand": ["Q1" if c else None for c in claimed],
            "score": [2.0 if c else None for c in claimed],
            "legit": [False if c else None for c in claimed],
            "owned": [False if c else None for c in claimed],
            "p": [0.7 if c else None for c in claimed],
            "p_signin": rng.random(len(shas)),
        }, schema_overrides={"brand": pl.String, "score": pl.Float64, "legit": pl.Boolean, "owned": pl.Boolean,
                             "p": pl.Float64}).write_parquet(timelines / f"brand-{split}.parquet")
    with sqlite3.connect(captures / "tasks.sqlite") as c:
        c.execute("CREATE TABLE tasks (task_id TEXT, started_at REAL)")
        c.executemany("INSERT INTO tasks VALUES (?, ?)", starts.items())
    c.close()
    tranco = tmp_path / "tranco.gz"
    tranco.write_bytes(gzip.compress(b"1,google.com\n"))
    features = tmp_path / "features"
    features.mkdir()
    pl.DataFrame({"html_length": [20_000], "n_links": [1], "n_scripts": [1], "n_inputs": [1], "n_forms": [1],
                  "dom_keys": [[1]]}, schema_overrides={c: pl.Int32 for c in ["html_length", "n_links", "n_scripts",
                  "n_inputs", "n_forms"]} | {"dom_keys": pl.List(pl.UInt32)}).write_parquet(features / "train-000.parquet")
    args = ["--timelines", str(timelines), "--captures", str(captures), "--tranco", str(tranco),
            "--features", str(features), "--out", str(tmp_path / "u5")]
    return timelines, args


def shared_val_homepage(timelines):
    rows = pl.read_parquet(timelines / "val.parquet", columns=["task_id", "loaded_reg_domain"])
    return rows.filter(pl.col("loaded_reg_domain") == "shared.example")["task_id"][0]


def test_u5_fit_and_evaluate_run_end_to_end_on_fixture_files(tmp_path, capsys):
    timelines, args = write_world(tmp_path, np.random.default_rng(0))
    u5_fit.main(args)
    out = tmp_path / "u5"
    select = json.loads((out / "select.json").read_text())
    assert select["stage1_run"] in u5.STAGE1_RUNS and set(select["thresholds"]) == set(u5.MODELS)
    train, val = (pl.read_parquet(out / f"scores-{s}.parquet") for s in ("train", "val"))
    assert train.columns == [*u5_fit.CAPTURE, *u5.MODELS]
    # The val homepage on a train homepage's domain is late; every other capture has one row, the not-found one too.
    assert (train.height, val.height) == (61, 60) and shared_val_homepage(timelines) not in val["task_id"].to_list()
    assert val.filter(pl.col("kind") == "notfound")["drop"].to_list() == ["notfound"]
    assert val.filter(pl.col("y") == 1)["unseen"].all()
    assert val.select(pl.col(u5.MODELS).is_null().any()).row(0) == (False,) * len(u5.MODELS)

    val_phish = val.filter(pl.col("y") == 1)["task_id"].to_list()
    labels = tmp_path / "labels.tsv"
    labels.write_text("task_id\tlabel\n" + "".join(f"{t}\t{['credential', 'unsure', 'not'][i % 3]}\n"
                                                   for i, t in enumerate(val_phish)))
    u5_evaluate.main(["--split", "val", "--runs", str(out), "--labels", str(labels)])
    report = json.loads((out / "report-val.json").read_text())
    sets = report["phish_sets"]
    assert (sets["feed"]["phish"], sets["credential"]["phish"], sets["credential_or_unsure"]["phish"]) == (15, 5, 10)
    assert report["labels"] == {"population:credential": 5, "population:not": 5, "population:unsure": 5}
    assert set(sets["feed"]["paired"]) == {"event - static-timeline", "static-timeline - static-at-load",
                                           "event - stage1-at-load"}
    assert sets["feed"]["slices"]["credential_field"]["phish"] + sets["feed"]["slices"]["no_credential_field"]["phish"] == 15
    assert report["models"] == list(u5.MODELS)
    assert (report["benign_slices"]["notfound"]["benign"], report["benign_slices"]["dropped"]["benign"]) == (1, 0)
    assert "| event |" in (out / "report-val.md").read_text()


def test_u5_fit_needs_a_brand_row_for_every_decision_point(tmp_path):
    timelines, args = write_world(tmp_path, np.random.default_rng(0))
    brand = pl.read_parquet(timelines / "brand-val.parquet")
    brand.slice(1).write_parquet(timelines / "brand-val.parquet")
    with pytest.raises(SystemExit, match="brand-val"):
        u5_fit.main(args)


def test_labels_outside_the_four_fail(tmp_path):
    path = tmp_path / "labels.tsv"
    path.write_text("task_id\tlabel\nt1\tphish\n")
    with pytest.raises(SystemExit):
        u5_evaluate.read_labels(path)


HELD_OUT_CLIS = {
    "replay": lambda split, missing: replay.main(["--split", split, "--root", missing, "--out", missing]),
    "score_timelines": lambda split, missing: score_timelines.main(["--split", split, "--timelines", missing]),
    "u5_labels": lambda split, missing: u5_labels.main(["sample", "--split", split, "--seed", "1", "--out", missing,
                                                        "--timelines", missing]),
    "u5_evaluate": lambda split, missing: u5_evaluate.main(["--split", split, "--runs", missing]),
    "u6_refit report": lambda split, missing: u6_refit.main(["report", "--split", split, "--out", missing, "--u5", missing]),
}


@pytest.mark.parametrize("split", sorted(tl.HELD_OUT))
@pytest.mark.parametrize("cli", sorted(HELD_OUT_CLIS))
def test_a_held_out_split_needs_allow_test_everywhere(tmp_path, cli, split):
    with pytest.raises(SystemExit, match=f"--split {split} without --allow-test"):
        HELD_OUT_CLIS[cli](split, str(tmp_path / "nowhere"))


def test_u5_fit_scores_test_only_with_allow_test(tmp_path):
    with pytest.raises(SystemExit, match="allow-test"):
        u5_fit.main(["--split", "test", "--out", str(tmp_path / "nowhere")])


def test_u5_fit_scores_test_only_with_frozen_picks(tmp_path):
    with pytest.raises(SystemExit, match="select.json"):
        u5_fit.main(["--split", "test", "--allow-test", "--out", str(tmp_path / "u5")])


def test_u5_fit_refuses_models_that_are_not_the_frozen_picks(tmp_path):
    _, args = write_world(tmp_path, np.random.default_rng(0))
    u5_fit.main(args)
    select = tmp_path / "u5" / "select.json"
    info = json.loads(select.read_text())
    info["stage1_run"] = next(r for r in u5.STAGE1_RUNS if r != info["stage1_run"])
    select.write_text(json.dumps(info))
    with pytest.raises(SystemExit, match="picks"):
        u5_fit.main([*args, "--split", "test", "--allow-test"])
