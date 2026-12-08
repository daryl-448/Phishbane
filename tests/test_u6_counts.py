import json
import pickle

import polars as pl
import pytest

import u6_counts
import u6_refit
from antiphish import u5, views
from evaluate import threshold_at_fpr
from test_u6_refit import world


def fitted(tmp_path, splits=("train", "val", "test")):
    """The refit's fixture world with the refit and the counts model fitted, and the counts run flags."""
    timelines, paths, run = world(tmp_path, splits)
    u6_refit.main(["fit", *paths, *run])
    counts = ["--u5", str(tmp_path / "u5"), "--refit", str(tmp_path / "refit"), "--out", str(tmp_path / "counts")]
    u6_counts.main(["fit", *paths, *counts])
    return timelines, paths, counts


def labels_for(tmp_path, scores: pl.DataFrame, kinds=("credential", "scam", "not")):
    phish = scores.filter((pl.col("y") == 1) & pl.col("drop").is_null())["task_id"].to_list()
    path = tmp_path / "labels.tsv"
    path.write_text("task_id\tlabel\n" + "".join(f"{t}\t{kinds[i % len(kinds)]}\n" for i, t in enumerate(phish)))
    return path


def test_the_model_reads_the_refits_columns_and_the_static_counts_and_thresholds_sit_on_calib(tmp_path):
    fitted(tmp_path)
    out = tmp_path / "counts"
    select = json.loads((out / "select.json").read_text())
    refit = json.loads((tmp_path / "refit" / "select.json").read_text())
    assert select["columns"] == [*u5.columns(refit["stage1_run"], u5.CAPTURE_MODELS["event"],
                                             refit["models"]["event"]["brand"]), *views.NUMERIC]
    with (out / "models.pkl").open("rb") as f:
        assert pickle.load(f)["columns"] == select["columns"]
    assert select["models_sha256"] == u6_counts.sha256(out / "models.pkl")
    # The refit's fit set: 93 benign and 30 phish captures, two points each.
    assert select["fit_points"] == 2 * (93 + 30)
    refit_scores = pl.read_parquet(tmp_path / "refit" / "scores-test.parquet")
    mine = refit_scores.join(pl.read_parquet(out / "scores-test.parquet"), on="task_id")
    benign = mine.filter((pl.col("y") == 0) & pl.col("drop").is_null())["counts"].to_numpy()
    assert mine.height == refit_scores.height
    assert {f: t["threshold"] for f, t in select["thresholds"].items()} == {
        f"{f:g}": threshold_at_fpr(benign, f) for f in u5.FPRS}


def test_score_refuses_without_the_frozen_model_and_scores_test2_once(tmp_path):
    _, paths, counts = fitted(tmp_path, ("train", "val", "test", "test2"))
    out = tmp_path / "counts"
    score = ["score", "--split", "test2", *paths, *counts]
    with pytest.raises(SystemExit, match="allow-test"):
        u6_counts.main(score)
    frozen = (out / "models.pkl").read_bytes()
    (out / "models.pkl").write_bytes(frozen + b"\0")
    with pytest.raises(SystemExit, match="SHA-256"):
        u6_counts.main([*score, "--allow-test"])
    (out / "models.pkl").write_bytes(frozen)
    u6_counts.main([*score, "--allow-test"])
    scores = pl.read_parquet(out / "scores-test2.parquet")
    assert scores.columns == ["task_id", "counts"] and scores.height == 62 and not scores["counts"].null_count()
    with pytest.raises(SystemExit, match="once"):
        u6_counts.main([*score, "--allow-test"])


def test_the_test2_report_waits_for_the_refits_report_and_adds_scam_pages_and_the_gate(tmp_path):
    _, paths, counts = fitted(tmp_path, ("train", "val", "test", "test2"))
    refit_run = ["--u5", str(tmp_path / "u5"), "--out", str(tmp_path / "refit")]
    u6_refit.main(["score", "--split", "test2", "--allow-test", *paths, *refit_run])
    u6_counts.main(["score", "--split", "test2", "--allow-test", *paths, *counts])
    labels = labels_for(tmp_path, pl.read_parquet(tmp_path / "refit" / "scores-test2.parquet"))
    report = ["report", "--split", "test2", "--allow-test", "--labels", str(labels), *counts]
    with pytest.raises(SystemExit, match="U6's own gate"):
        u6_counts.main(report)
    u6_refit.main(["report", "--split", "test2", "--allow-test", "--labels", str(labels), *refit_run])
    u6_counts.main(report)
    out = json.loads((tmp_path / "counts" / "report-test2.json").read_text())
    assert out["models"] == list(u6_counts.COMPARED)
    assert {name: s["phish"] for name, s in out["phish_sets"].items() if name != "credential_or_unsure"} == {
        "feed": 15, "credential": 5, "scam": 5, "not": 5}
    assert set(out["phish_sets"]["scam"]["paired"]) == {"counts - refit", "counts - stage1-at-load",
                                                        "refit - stage1-at-load"}
    # Five credential captures are fewer than the protocol's 30, so the gate cannot verify.
    assert out["gate"]["checks"]["credential"]["holds"] is False and out["gate"]["verified"] is False
    assert "## Gate" in (tmp_path / "counts" / "report-test2.md").read_text()
    with pytest.raises(SystemExit, match="once"):
        u6_counts.main(report)
