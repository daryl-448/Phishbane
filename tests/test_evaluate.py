import datetime
import json
import shutil

import numpy as np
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


BENCHMARK_ROWS = [f"b{i}" for i in range(100)] + [f"p{i}" for i in range(10)]


def write_tags(path, crypto=None, rows=BENCHMARK_ROWS):
    """One tag per row: crypto when the row is a key of crypto, with its value as the ask."""
    crypto = crypto or {}
    pl.DataFrame(
        {"sha256": rows, "crypto": [s in crypto for s in rows], "ask": [crypto.get(s) for s in rows]},
        schema={"sha256": pl.String, "crypto": pl.Boolean, "ask": pl.String},
    ).write_parquet(path)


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
    write_tags(tmp_path / "tags.parquet")
    args = ["--features", str(feats), "--benchmark", str(bench), "--out", str(tmp_path / "report.md")]
    return run, [*args, "--crypto-tags", str(tmp_path / "tags.parquet")]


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


REPORT_BEFORE_REF = """\
# Run comparison

Mean over the benchmarks at each base rate, with a 95% bootstrap interval. TPR@x and P@x use the threshold picked at val FPR x. P@R=0.90 is the best precision at recall of at least 0.90.

| base rate | run | AP | AP min-max | P@R=0.90 | TPR@0.01 | P@0.01 | TPR@0.001 | P@0.001 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05% | run | 0.7917 [0.7500, 0.8333] | 0.7500-0.8333 | 0.5833 [0.5000, 0.6667] | 0.7500 [0.5000, 1.0000] | 0.4167 [0.3333, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] |
| full | run | 0.9433 | 0.9433-0.9433 | 0.9000 | 0.9000 | 0.8182 | 0.5000 | 0.8333 |

## At a fixed test FPR

The threshold is set on the scores of benign.txt so that the test FPR is x, the same for every run. Use these columns to compare models. The val-threshold columns above add the noise of picking a threshold on val.

| base rate | run | TPR@test 0.001 | P@test 0.001 | TPR@test 0.0001 | P@test 0.0001 |
| --- | --- | --- | --- | --- | --- |
| 0.05% | run | 0.5000 [0.5000, 0.5000] | 1.0000 [1.0000, 1.0000] | 0.5000 [0.5000, 0.5000] | 1.0000 [1.0000, 1.0000] |
| full | run | 0.5000 | 1.0000 | 0.5000 | 1.0000 |

## Threshold transfer

| run | val FPR target | val benign | val FPR | test FPR on benign.txt |
| --- | --- | --- | --- | --- |
| run | 0.01 | 1000 | 0.01000 | 0.02000 |
| run | 0.001 | 1000 | 0.00100 | 0.01000 |

## Brand slices of the full benchmark phish

TPR@x uses the threshold picked at val FPR x. TPR@test x uses the threshold at test FPR x on benign.txt.

| run | slice | phish | TPR@0.01 | TPR@0.001 | TPR@test 0.001 | TPR@test 0.0001 |
| --- | --- | --- | --- | --- | --- | --- |
| run | seen-brand | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| run | unseen-brand | 4 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| run | other | 2 | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
"""

# The world tags no page as crypto, so not-crypto is all 10 phish: 9 pass the val threshold at 1e-2 and 5 pass each
# other threshold. The Wilson cells follow from those counts; the test-FPR intervals come from the seeded bootstrap.
CRYPTO_SECTION = """\

## Crypto slices of the full benchmark (C1)

A page is crypto by the frozen rule in antiphish/crypto.py, which also splits the crypto phish by their saved HTML: wallet_secret when its title, its text outside script, style, noscript, and template elements, or a field's placeholder, name, id, aria-label, or label names a seed, recovery, or secret phrase, a mnemonic, or a private key, even to warn about one, else password when it has a password input, else neither. A rate at a val threshold has a 95% Wilson interval, and a rate at a test FPR has a 95% percentile interval from 2,000 bootstrap replicates that each redraw benign.txt, set the threshold on the drawn pages, and redraw the slice's phish.

| run | slice | phish | TPR@0.01 | TPR@0.001 | TPR@test 0.001 | TPR@test 0.0001 |
| --- | --- | --- | --- | --- | --- | --- |
| run | crypto | 0 | undefined | undefined | undefined | undefined |
| run | crypto/wallet_secret | 0 | undefined | undefined | undefined | undefined |
| run | crypto/password | 0 | undefined | undefined | undefined | undefined |
| run | crypto/neither | 0 | undefined | undefined | undefined | undefined |
| run | not-crypto | 10 | 0.9000 [0.5958, 0.9821] | 0.5000 [0.2366, 0.7634] | 0.5000 [0.2000, 1.0000] | 0.5000 [0.2000, 1.0000] |

| run | crypto benign pages | flagged@0.01 | FPR@0.01 | flagged@0.001 | FPR@0.001 |
| --- | --- | --- | --- | --- | --- |
| run | 0 | 0 | undefined | 0 | undefined |
"""


def test_report_without_ref_is_unchanged(world, tmp_path):
    run, args = world
    evaluate.main([str(run), *args])

    assert (tmp_path / "report.md").read_text() == REPORT_BEFORE_REF + CRYPTO_SECTION
    assert "paired" not in json.loads((run / "report.json").read_text())


def rescored(run, name, changes):
    """A copy of run named name, with the test scores in changes replaced."""
    other = run.parent / name
    shutil.copytree(run, other)
    test = pl.read_parquet(other / "scores-test.parquet")
    test.with_columns(score=pl.col("sha256").replace_strict(changes, default=pl.col("score"))).write_parquet(
        other / "scores-test.parquet"
    )
    return other


def test_run_identical_to_ref_differs_by_exactly_zero(world, tmp_path):
    run, args = world
    twin = rescored(run, "twin", {})
    evaluate.main([str(run), str(twin), *args, "--ref", "run"])

    paired = json.loads((twin / "report.json").read_text())["paired"]
    assert paired["ref"] == "run"
    assert paired["replicates"] == evaluate.PAIRED_BOOTSTRAP
    assert {k: v for k, v in paired.items() if k not in ("ref", "replicates")} == {
        k: {"diff": 0.0, "ci95": [0.0, 0.0]} for k in ("tpr@test0.001", "tpr@test0.0001", "ap@0.05%")
    }
    assert "paired" not in json.loads((run / "report.json").read_text())
    report = (tmp_path / "report.md").read_text()
    assert "## Paired difference to run" in report
    assert "| twin | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |" in report


def test_paired_point_difference_is_the_difference_of_the_tables(world):
    # p4 ties b99 at 999, and p8, p9 tie each other at 995 under b99. Both test thresholds sit at 999, which only
    # p0-p3 pass: TPR 0.4 against the reference's 0.5. AP on list 0 (p0 1000, p4 999) stays (1 + 2/3) / 2. On list 1
    # each phish has both phish and b99 at or above it, so AP is 2/3 against the reference's (1 + 2/4) / 2.
    run, args = world
    tied = rescored(run, "tied", {"p4": 999.0, "p8": 995.0, "p9": 995.0})
    evaluate.main([str(run), str(tied), *args, "--ref", "run"])

    reports = {r.name: json.loads((r / "report.json").read_text()) for r in (run, tied)}
    paired = reports["tied"]["paired"]
    assert paired["tpr@test0.001"]["diff"] == pytest.approx(-0.1)
    assert paired["tpr@test0.0001"]["diff"] == pytest.approx(-0.1)
    assert paired["ap@0.05%"]["diff"] == pytest.approx((2 / 3 - 3 / 4) / 2)

    def table(name, rate, key):
        return reports[name]["base_rates"][rate][key]["mean"]

    assert paired["tpr@test0.001"]["diff"] == pytest.approx(table("tied", "full", "tpr@test0.001") - table("run", "full", "tpr@test0.001"))
    assert paired["ap@0.05%"]["diff"] == pytest.approx(table("tied", "0.05%", "ap") - table("run", "0.05%", "ap"))


def test_better_ranking_gives_a_positive_difference_and_the_same_result_twice(monkeypatch):
    monkeypatch.setattr(evaluate, "PAIRED_BOOTSTRAP", 300)
    rng = np.random.default_rng(1)
    benign, phish = rng.normal(0, 1, 5000), rng.normal(2.5, 1, 1000)
    better = phish + 1.0
    scores = {
        "ref": (benign, phish, phish[:500].reshape(50, 10)),
        "better": (benign, better, better[:500].reshape(50, 10)),
    }
    first = evaluate.paired_differences(scores, "ref", "0.05%")

    assert first.keys() == {"better"}
    for key in ("tpr@test0.001", "tpr@test0.0001", "ap@0.05%"):
        lo, hi = first["better"][key]["ci95"]
        assert 0 < lo <= first["better"][key]["diff"] <= hi
    assert evaluate.paired_differences(scores, "ref", "0.05%") == first


def test_ref_must_name_a_run(world):
    run, args = world
    with pytest.raises(SystemExit):
        evaluate.main([str(run), *args, "--ref", "nope"])


WORLD_CRYPTO = {  # sha256: ask, None for a benign page
    "p0": "wallet_secret", "p1": "wallet_secret", "p4": "password", "p8": "neither", "p9": "neither",
    "b97": None, "b98": None, "b99": None,
}


def test_crypto_slices_give_known_rates_and_intervals(world, tmp_path):
    # Thresholds as in the world: 989 at val FPR 1e-2, 998 at 1e-3, and 999 (the top test benign) at both test FPRs.
    # crypto: p0 p1 p8 at 1000, p4 at 995, p9 at 500, so 4/5 pass 989 and 3/5 pass 998 and 999.
    # wallet_secret: p0 p1 at 1000, above every benign page, so every replicate's TPR is 1.
    # password: p4 at 995 passes 989 only. neither: p8 passes everything and p9 nothing.
    # not-crypto: p2 p3 at 1000 and p5 p6 p7 at 995, so 5/5 pass 989 and 2/5 pass 998 and 999.
    # Crypto benign: b97 at 0, b98 at 990, b99 at 999, so 2 are above 989 and 1 above 998.
    run, args = world
    write_tags(tmp_path / "tags.parquet", WORLD_CRYPTO)
    evaluate.main([str(run), *args])
    report = json.loads((run / "report.json").read_text())
    slices = report["crypto_slices"]

    assert list(slices) == ["crypto", "crypto/wallet_secret", "crypto/password", "crypto/neither", "not-crypto"]
    rates = {name: [s["n"]] + [s[k]["rate"] for k in ("tpr@0.01", "tpr@0.001", "tpr@test0.001", "tpr@test0.0001")]
             for name, s in slices.items()}
    assert rates == {
        "crypto": [5, 0.8, 0.6, 0.6, 0.6],
        "crypto/wallet_secret": [2, 1.0, 1.0, 1.0, 1.0],
        "crypto/password": [1, 1.0, 0.0, 0.0, 0.0],
        "crypto/neither": [2, 0.5, 0.5, 0.5, 0.5],
        "not-crypto": [5, 1.0, 0.4, 0.4, 0.4],
    }
    # Wilson, k = 4, n = 5, z = 1.96: centre (0.8 + 3.8416 / 10) / (1 + 3.8416 / 5) = 0.6696526, half-width
    # 1.96 * sqrt(0.8 * 0.2 / 5 + 3.8416 / 100) / (1 + 3.8416 / 5) = 0.2941243.
    assert slices["crypto"]["tpr@0.01"]["ci95"] == pytest.approx([0.3755283, 0.9637768], abs=1e-6)
    assert slices["crypto/wallet_secret"]["tpr@test0.001"]["ci95"] == [1.0, 1.0]
    assert slices["crypto/wallet_secret"]["tpr@test0.0001"]["ci95"] == [1.0, 1.0]
    # Wilson's upper bound for 5 of 5 is 1.0000000000000002 before it is clipped.
    assert slices["not-crypto"]["tpr@0.01"]["ci95"][1] == 1.0

    benign = report["crypto_benign"]
    assert benign["n"] == 3
    assert (benign["fpr@0.01"]["flagged"], benign["fpr@0.01"]["rate"]) == (2, pytest.approx(2 / 3))
    # Wilson, k = 2, n = 3, z = 1.96: centre 0.5730823 and half-width 0.3654274.
    assert benign["fpr@0.01"]["ci95"] == pytest.approx([0.207655, 0.9385097], abs=1e-6)
    assert (benign["fpr@0.001"]["flagged"], benign["fpr@0.001"]["rate"]) == (1, pytest.approx(1 / 3))
    assert "| run | crypto/wallet_secret | 2 | 1.0000 [" in (tmp_path / "report.md").read_text()


def test_crypto_intervals_redraw_each_slices_phish_at_a_fixed_threshold():
    mixed, passing = np.array([1.0] * 50 + [-1.0] * 50), np.ones(100)
    intervals = evaluate.crypto_bootstrap(np.zeros(1000), {"crypto/neither": mixed, "crypto/password": passing})

    lo, hi = intervals["crypto/neither"]
    assert (lo < 0.45).all() and (hi > 0.55).all()
    assert (intervals["crypto/password"] == 1.0).all()


def test_each_test_fpr_gets_the_interval_of_its_own_threshold(world, tmp_path, monkeypatch):
    # Test benign b_i scores i, so test FPR 0.5 sets the threshold near 49 and 0.01 near 98 in every replicate.
    # The wallet_secret phish p0 and p1 score 80: always above the first threshold, never above the second.
    monkeypatch.setattr(evaluate, "TEST_FPRS", (0.5, 0.01))
    run, args = world
    test = pl.read_parquet(run / "scores-test.parquet")
    spread = {f"b{i}": float(i) for i in range(100)} | {"p0": 80.0, "p1": 80.0}
    test.with_columns(score=pl.col("sha256").replace_strict(spread, default=pl.col("score"))).write_parquet(
        run / "scores-test.parquet"
    )
    write_tags(tmp_path / "tags.parquet", WORLD_CRYPTO)
    evaluate.main([str(run), *args])
    wallet = json.loads((run / "report.json").read_text())["crypto_slices"]["crypto/wallet_secret"]

    assert wallet["tpr@test0.5"] == {"rate": 1.0, "ci95": [1.0, 1.0]}
    assert wallet["tpr@test0.01"] == {"rate": 0.0, "ci95": [0.0, 0.0]}


def test_duplicate_or_null_crypto_tags_fail(world, tmp_path):
    run, args = world
    rows = BENCHMARK_ROWS + ["p9"]
    write_tags(tmp_path / "tags.parquet", rows=rows)
    with pytest.raises(SystemExit, match="want one non-null crypto tag per sha256"):
        evaluate.main([str(run), *args])

    tags = pl.read_parquet(tmp_path / "tags.parquet").head(len(BENCHMARK_ROWS))
    tags.with_columns(crypto=pl.when(pl.col("sha256") == "p9").then(None).otherwise(pl.col("crypto"))).write_parquet(
        tmp_path / "tags.parquet"
    )
    with pytest.raises(SystemExit, match="want one non-null crypto tag per sha256"):
        evaluate.main([str(run), *args])


def test_crypto_phish_without_an_ask_fails(world, tmp_path):
    run, args = world
    write_tags(tmp_path / "tags.parquet", {"p0": None})

    with pytest.raises(SystemExit, match="1 crypto phish have no ask"):
        evaluate.main([str(run), *args])


def test_crypto_tags_leave_every_earlier_number_unchanged(world, tmp_path):
    run, args = world
    earlier = ("run", "val_rows", "benchmark_rows", "thresholds", "base_rates", "slices")

    def outputs():
        evaluate.main([str(run), *args])
        report = json.loads((run / "report.json").read_text())
        return json.dumps({k: report[k] for k in earlier}), (tmp_path / "report.md").read_text().split("\n## Crypto")[0]

    without = outputs()
    write_tags(tmp_path / "tags.parquet", WORLD_CRYPTO)
    assert outputs() == without


def test_benchmark_row_without_crypto_tag_fails(world, tmp_path):
    run, args = world
    write_tags(tmp_path / "tags.parquet", rows=BENCHMARK_ROWS[:-1])

    with pytest.raises(SystemExit, match="1 benchmark rows have no crypto tag, rerun scripts/crypto_tags.py"):
        evaluate.main([str(run), *args])


def test_missing_crypto_tags_fail(world, tmp_path):
    run, args = world
    (tmp_path / "tags.parquet").unlink()

    with pytest.raises(SystemExit, match="write it with scripts/crypto_tags.py"):
        evaluate.main([str(run), *args])
