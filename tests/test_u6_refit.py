import json
import pickle

import numpy as np
import polars as pl
import pytest

import u5_fit
import u6_refit
from antiphish import u5
from evaluate import threshold_at_fpr
from test_u5 import write_world


def world(tmp_path, splits=("train", "val", "test")):
    """The fixture world of tests/test_u5.py with dropped captures, U5 fitted on it, and the refit's path flags and
    run flags."""
    timelines, args = write_world(tmp_path, np.random.default_rng(0), splits=splits, dropped=True)
    u5_fit.main(args)
    run = ["--u5", str(tmp_path / "u5"), "--out", str(tmp_path / "refit")]
    return timelines, args[:-2], run


def test_the_fit_set_is_every_benign_fit_capture_and_the_population_phish(tmp_path):
    _, paths, run = world(tmp_path)
    u6_refit.main(["fit", *paths, *run])
    select = json.loads((tmp_path / "refit" / "select.json").read_text())
    # Train holds 45 population homepages, val 44 (val-20 is late), and each a not-found page, a benign 503 page,
    # and 15 population phish and a 503 phish. Test holds as many again and is not fit on.
    assert select["fit_captures"] == {"benign": 93, "phish": 30,
                                      "benign_by_drop": {"notfound": 2, "population": 89, "status": 2}}
    assert (select["fit"], select["calib"]) == (["train", "val"], "test")
    u5_select = json.loads((tmp_path / "u5" / "select.json").read_text())
    assert select["stage1_run"] == u5_select["stage1_run"]
    assert select["models"]["event"] == {k: u5_select["models"]["event"][k] for k in ("family", "brand")}


def test_thresholds_sit_on_calib_population_benign_so_a_notfound_page_does_not_move_them(tmp_path):
    timelines, paths, run = world(tmp_path)
    stage1 = pl.read_parquet(timelines / "stage1-test.parquet")
    stage1.with_columns(pl.when(pl.col("sha256").str.starts_with("test-nf:")).then(50.0).otherwise(pl.col(r)).alias(r)
                        for r in u5.STAGE1_RUNS).write_parquet(timelines / "stage1-test.parquet")
    u6_refit.main(["fit", *paths, *run])
    out = tmp_path / "refit"
    select = json.loads((out / "select.json").read_text())
    scores = pl.read_parquet(out / "scores-test.parquet")
    assert scores.columns == [*u5_fit.CAPTURE, *u6_refit.COMPARED]
    benign = scores.filter((pl.col("y") == 0) & pl.col("drop").is_null())["refit"].to_numpy()
    assert select["calib_population"] == {"benign_captures": 44, "benign_groups": 44} and len(benign) == 44
    assert {f: t["threshold"] for f, t in select["thresholds"]["event"].items()} == {
        f"{f:g}": threshold_at_fpr(benign, f) for f in u5.FPRS}
    # The not-found page scores above every population benign page, so counting it would have raised the threshold.
    not_found = scores.filter(pl.col("kind") == "notfound")["refit"].item()
    assert not_found > select["thresholds"]["event"]["0.001"]["threshold"] == benign.max()


def test_score_refuses_test2_without_allow_test_select_json_or_the_frozen_models(tmp_path):
    _, paths, run = world(tmp_path, ("train", "val", "test", "test2"))
    out = tmp_path / "refit"
    score = ["score", "--split", "test2", *paths]
    with pytest.raises(SystemExit, match="select.json"):
        u6_refit.main([*score, "--allow-test", *run])
    u6_refit.main(["fit", *paths, *run])
    with pytest.raises(SystemExit, match="allow-test"):
        u6_refit.main([*score, *run])
    frozen = (out / "models.pkl").read_bytes()
    with (tmp_path / "u5" / "models.pkl").open("rb") as f:
        other = pickle.load(f)
    with (out / "models.pkl").open("wb") as f:
        pickle.dump(u5.Selection(other.stage1_run, {"event": other.models["event"]}), f)
    with pytest.raises(SystemExit, match="SHA-256"):
        u6_refit.main([*score, "--allow-test", *run])
    assert not (out / "scores-test2.parquet").exists()

    (out / "models.pkl").write_bytes(frozen)
    u6_refit.main([*score, "--allow-test", *run])
    scores = pl.read_parquet(out / "scores-test2.parquet")
    assert scores.columns == [*u5_fit.CAPTURE, *u6_refit.COMPARED] and scores.height == 62
    assert scores.select(pl.col(u6_refit.COMPARED).is_null().any()).row(0) == (False,) * 3
    with pytest.raises(SystemExit, match="once"):
        u6_refit.main([*score, "--allow-test", *run])
    report = ["report", "--split", "test2", "--allow-test", *run]
    u6_refit.main(report)
    with pytest.raises(SystemExit, match="once"):
        u6_refit.main(report)


def test_report_compares_the_refit_with_u5_on_calib(tmp_path):
    _, paths, run = world(tmp_path)
    u6_refit.main(["fit", *paths, *run])
    out = tmp_path / "refit"
    phish = pl.read_parquet(out / "scores-test.parquet").filter((pl.col("y") == 1) & pl.col("drop").is_null())
    labels = tmp_path / "labels.tsv"
    labels.write_text("task_id\tlabel\n" + "".join(f"{t}\t{['credential', 'unsure', 'not'][i % 3]}\n"
                                                   for i, t in enumerate(phish["task_id"].to_list())))
    u6_refit.main(["report", "--split", "test", "--allow-test", "--labels", str(labels), *run])
    report = json.loads((out / "report-test.json").read_text())
    assert report["models"] == ["stage1-at-load", "u5-event", "refit"]
    credential = report["phish_sets"]["credential"]
    assert (report["phish_sets"]["feed"]["phish"], credential["phish"]) == (15, 5)
    assert set(credential["models"]) == {"stage1-at-load", "u5-event", "refit"}
    assert set(credential["paired"]) == {"refit - u5-event", "refit - stage1-at-load", "u5-event - stage1-at-load"}
    assert {name: s["benign"] for name, s in report["benign_slices"].items()} == {
        "notfound": 1, "dropped": 1, "under_11000": 0}
    u5_thresholds = json.loads((tmp_path / "u5" / "select.json").read_text())["thresholds"]
    refit_thresholds = json.loads((out / "select.json").read_text())["thresholds"]
    assert report["thresholds"]["shipped"] == {
        "stage1-at-load": {f: t["threshold"] for f, t in u5_thresholds["stage1-at-load"].items()},
        "u5-event": {f: t["threshold"] for f, t in u5_thresholds["event"].items()},
        "refit": {f: t["threshold"] for f, t in refit_thresholds["event"].items()},
    }
    assert "| refit |" in (out / "report-test.md").read_text()
