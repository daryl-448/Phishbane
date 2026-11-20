import datetime
import json

import polars as pl
import pytest

import evaluate

DATE = datetime.date(2025, 9, 1)


def features(rows):
    """rows: (sha256, y, target)."""
    return pl.DataFrame(rows, schema={"sha256": pl.String, "y": pl.Int8, "target": pl.String}, orient="row").with_columns(
        date=pl.lit(DATE)
    )


def scores(pairs):
    return pl.DataFrame(pairs, schema={"sha256": pl.String, "score": pl.Float64}, orient="row")


@pytest.fixture
def world(tmp_path):
    """Val benign scores 0..999, so val FPR 1e-2 gives threshold 989 and 1e-3 gives 998.

    Test benign: 98 at score 0, one at 990, one at 999. Test phish p0-p3 (seen brand) at 1000, p4-p7 (unseen brand)
    at 995, p8 (other) at 1000, p9 (other) at 500.
    """
    feats, bench, run = tmp_path / "features", tmp_path / "benchmark", tmp_path / "run"
    for d in (feats, bench / "benchmark-005", run):
        d.mkdir(parents=True)

    val = [(f"v{i}", 0, None) for i in range(1000)] + [("vp", 1, "seenbrand")]
    features(val).write_parquet(feats / "train-000.parquet")
    phish_targets = ["seenbrand"] * 4 + ["newbrand"] * 4 + ["other"] * 2
    test = [(f"b{i}", 0, None) for i in range(100)] + [(f"p{i}", 1, t) for i, t in enumerate(phish_targets)]
    features(test).write_parquet(feats / "test-000.parquet")

    scores([(f"v{i}", float(i)) for i in range(1000)] + [("vp", 2000.0)]).write_parquet(run / "scores-val.parquet")
    benign = [(f"b{i}", 0.0) for i in range(98)] + [("b98", 990.0), ("b99", 999.0)]
    phish = [(f"p{i}", s) for i, s in enumerate([1000.0] * 4 + [995.0] * 4 + [1000.0, 500.0])]
    scores(benign + phish).write_parquet(run / "scores-test.parquet")

    (bench / "benign.txt").write_text("\n".join(f"b{i}" for i in range(100)))
    (bench / "phish.txt").write_text("\n".join(f"p{i}" for i in range(10)))
    (bench / "benchmark-005" / "0.txt").write_text("p0\np4")
    (bench / "benchmark-005" / "1.txt").write_text("p8\np9")
    return run, ["--features", str(feats), "--benchmark", str(bench), "--out", str(tmp_path / "report.md")]


def test_known_scores_give_known_rates(world):
    run, args = world
    evaluate.main([str(run), *args])
    report = json.loads((run / "report.json").read_text())

    transfer = {t["val_fpr_target"]: t for t in report["thresholds"]}
    assert transfer[0.01]["val_fpr"] == pytest.approx(0.01)
    assert transfer[0.01]["test_fpr"] == pytest.approx(0.02)
    assert transfer[0.001]["val_fpr"] == pytest.approx(0.001)
    assert transfer[0.001]["test_fpr"] == pytest.approx(0.01)

    # List 0 (p0, p4): flags both at 1e-2 next to 2 benign, only p0 at 1e-3 next to 1 benign.
    # List 1 (p8, p9): flags p8 only at both thresholds.
    low = report["base_rates"]["0.05%"]
    assert low["benchmarks"] == 2
    assert low["tpr@0.01"]["mean"] == pytest.approx((1.0 + 0.5) / 2)
    assert low["precision@0.01"]["mean"] == pytest.approx((2 / 4 + 1 / 3) / 2)
    assert low["fpr@0.01"]["mean"] == pytest.approx(0.02)
    assert low["tpr@0.001"]["mean"] == pytest.approx(0.5)
    assert low["precision@0.001"]["mean"] == pytest.approx(0.5)
    # Ranked lists: p0 b99 p4 ... gives AP (1 + 2/3) / 2; p8 b99 b98 p9 ... gives AP (1 + 2/4) / 2.
    assert low["ap"]["mean"] == pytest.approx(((1 + 2 / 3) / 2 + (1 + 2 / 4) / 2) / 2)
    assert low["p_at_r90"]["mean"] == pytest.approx((2 / 3 + 2 / 4) / 2)

    full = report["base_rates"]["full"]
    assert full["tpr@0.01"]["mean"] == pytest.approx(0.9)
    assert full["precision@0.01"]["mean"] == pytest.approx(9 / 11)
    assert full["tpr@0.001"]["mean"] == pytest.approx(0.5)
    assert full["precision@0.001"]["mean"] == pytest.approx(5 / 6)

    # Test benign has 100 pages, so test FPR 1e-3 and 1e-4 both allow none: the threshold is the top benign, 999.
    assert report["slices"] == {
        "seen-brand": {"n": 4, "tpr@0.01": 1.0, "tpr@0.001": 1.0, "tpr@test0.001": 1.0, "tpr@test0.0001": 1.0},
        "unseen-brand": {"n": 4, "tpr@0.01": 1.0, "tpr@0.001": 0.0, "tpr@test0.001": 0.0, "tpr@test0.0001": 0.0},
        "other": {"n": 2, "tpr@0.01": 0.5, "tpr@0.001": 0.5, "tpr@test0.001": 0.5, "tpr@test0.0001": 0.5},
    }


def test_benchmark_row_without_score_fails(world):
    run, args = world
    scores_test = pl.read_parquet(run / "scores-test.parquet")
    scores_test.filter(pl.col("sha256") != "p9").write_parquet(run / "scores-test.parquet")

    with pytest.raises(SystemExit, match="1 benchmark rows have no test score"):
        evaluate.main([str(run), *args])


def test_val_scores_must_match_the_current_val_split(world):
    run, args = world
    scores_val = pl.read_parquet(run / "scores-val.parquet")
    scores_val.filter(pl.col("sha256") != "v0").write_parquet(run / "scores-val.parquet")

    with pytest.raises(SystemExit, match="exactly one score per row of the current val split"):
        evaluate.main([str(run), *args])


def test_duplicate_val_scores_fail(world):
    run, args = world
    scores_val = pl.read_parquet(run / "scores-val.parquet")
    pl.concat([scores_val, scores_val.head(1)]).write_parquet(run / "scores-val.parquet")

    with pytest.raises(SystemExit, match="exactly one score per row of the current val split"):
        evaluate.main([str(run), *args])


def test_benchmark_phish_without_label_fails(world, tmp_path):
    run, args = world
    test_feats = tmp_path / "features" / "test-000.parquet"
    pl.read_parquet(test_feats).filter(pl.col("sha256") != "p9").write_parquet(test_feats)

    with pytest.raises(SystemExit, match="1 benchmark phish have no label"):
        evaluate.main([str(run), *args])


def test_threshold_that_flags_nothing_writes_null_precision(world):
    run, args = world
    scores_val = pl.read_parquet(run / "scores-val.parquet")
    # Val benign scores far above every test score: both thresholds flag no test page.
    scores_val.with_columns(score=pl.col("score") + 10_000).write_parquet(run / "scores-val.parquet")
    evaluate.main([str(run), *args])
    text = (run / "report.json").read_text()
    report = json.loads(text)

    assert "NaN" not in text
    low = report["base_rates"]["0.05%"]
    assert low["precision@0.01"]["mean"] is None
    assert low["precision@0.01"]["n_undefined"] == 2
    assert low["tpr@0.01"]["mean"] == 0.0


def test_fixed_test_fpr_thresholds_come_from_test_benign_scores(world, monkeypatch):
    # Test benign scores are 98 x 0, 990, 999. FPR 0.02 allows 2 benign above the threshold, so the threshold is 0:
    # b98 and b99 are flagged, and every phish (lowest 500) is flagged. FPR 0.001 allows none, so the threshold is 999
    # and only the phish at 1000 (p0-p3, p8) are flagged.
    monkeypatch.setattr(evaluate, "TEST_FPRS", (0.02, 0.001))
    run, args = world
    evaluate.main([str(run), *args])
    full = json.loads((run / "report.json").read_text())["base_rates"]["full"]

    assert full["fpr@test0.02"]["mean"] == pytest.approx(0.02)
    assert full["tpr@test0.02"]["mean"] == pytest.approx(1.0)
    assert full["precision@test0.02"]["mean"] == pytest.approx(10 / 12)
    assert full["fpr@test0.001"]["mean"] == 0.0
    assert full["tpr@test0.001"]["mean"] == pytest.approx(0.5)
    assert full["precision@test0.001"]["mean"] == 1.0


def test_brand_slices_report_tpr_at_test_fpr_thresholds(world, monkeypatch):
    # Test FPR 0.02 puts the threshold at 0, under every phish. Test FPR 0.001 puts it at 999: the seen-brand phish
    # (1000) pass, the unseen-brand phish (995) do not, and one of the two other phish (1000, 500) passes.
    monkeypatch.setattr(evaluate, "TEST_FPRS", (0.02, 0.001))
    run, args = world
    evaluate.main([str(run), *args])
    slices = json.loads((run / "report.json").read_text())["slices"]

    assert {name: (s["tpr@test0.02"], s["tpr@test0.001"]) for name, s in slices.items()} == {
        "seen-brand": (1.0, 1.0),
        "unseen-brand": (1.0, 0.0),
        "other": (1.0, 0.5),
    }
    report = (run.parent / "report.md").read_text()
    assert "| run | slice | phish | TPR@0.01 | TPR@0.001 | TPR@test 0.02 | TPR@test 0.001 |" in report
    assert "| run | unseen-brand | 4 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |" in report
