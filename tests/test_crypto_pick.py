import datetime
import json

import numpy as np
import polars as pl
import pytest

import crypto_pick
from antiphish.crypto_model import MODEL_FILES

HIGH, LOW = 5.0, -5.0  # above or below every PhreshPhish val benign score, which lies in [-1, 0)
MODELS = tuple(MODEL_FILES)
DATE = datetime.date(2025, 9, 1)


def pages(scam=None, legit=None, phish=None, n_scam=20, n_legit=20, n_benign=2000, n_phish=100, seed=0):
    """Pages as crypto_pick.load_pages returns them. On every model the PhreshPhish val benign pages score -k/n_benign
    for k = 1 to n_benign in a shuffled order, val phish score HIGH, and crypto val pages LOW, each in its own group.
    scam, legit and phish map a model to other scores for that block."""
    rng = np.random.default_rng(seed)
    sizes = {"phish": n_phish, "scam": n_scam, "legit": n_legit}
    other = {"phish": phish or {}, "scam": scam or {}, "legit": legit or {}}
    default = {"phish": HIGH, "scam": LOW, "legit": LOW}
    scores = {
        m: np.concatenate([-(rng.permutation(n_benign) + 1) / n_benign,
                           *(np.asarray(other[b].get(m, [default[b]] * n), float) for b, n in sizes.items())])
        for m in MODELS
    }
    n_phresh, n_crypto = n_benign + n_phish, n_scam + n_legit
    return pl.DataFrame({
        "sha256": [f"p{i:05d}" for i in range(n_phresh + n_crypto)],
        "set": ["phreshphish_val"] * n_phresh + ["crypto_val"] * n_crypto,
        "y": [0] * n_benign + [1] * (n_phish + n_scam) + [0] * n_legit,
        "dataset": ["phreshphish"] * n_phresh + ["scamweb"] * n_crypto,
        "category": [None] * n_phresh + ["cryptocurrency_investment"] * n_scam + ["benign"] * n_legit,
        "group": [None] * n_phresh + [f"g{i}" for i in range(n_crypto)],
        "c1_crypto": [i % 50 == 0 for i in range(n_phresh)] + [None] * n_crypto,
        **scores,
    })


def step(result, name):
    return next(s for s in result["bootstrap"]["steps"] if s["candidate"] == name)


ALL_SCAMS = {"retrain": [HIGH] * 20}


def test_a_candidate_that_fails_the_guard_is_skipped_however_well_it_does_on_the_crypto_val():
    result = crypto_pick.decide(pages(scam=ALL_SCAMS, phish={"retrain": [HIGH] * 98 + [LOW] * 2}), 1e-3)

    retrain = result["candidates"]["retrain"]
    assert (retrain["metric"], retrain["val_phish"], retrain["passes_guard"]) == (1.0, 0.98, False)
    assert step(result, "retrain") == {"candidate": "retrain", "current": "stage1", "counts": False, "replaces": False}
    assert result["pick"] == "stage1"


def test_a_candidate_one_point_under_stage1_on_val_phish_still_counts():
    result = crypto_pick.decide(pages(scam=ALL_SCAMS, phish={"retrain": [HIGH] * 99 + [LOW]}), 1e-3)
    assert result["candidates"]["retrain"]["passes_guard"] and result["pick"] == "retrain"


def test_a_candidate_that_clearly_beats_the_current_pick_replaces_it():
    result = crypto_pick.decide(pages(scam=ALL_SCAMS), 1e-3)

    s = step(result, "retrain")
    assert s["diff"] == 1.0 and s["ci95"][0] > 0 and s["replaces"]
    # The unions flag no crypto val page, so they fall short of retrain and the pick stays.
    assert [step(result, n)["current"] for n in ("union", "union_brand")] == ["retrain", "retrain"]
    assert result["pick"] == "retrain"


def test_a_candidate_whose_interval_straddles_zero_does_not_replace():
    # retrain catches 2 of the 20 scams and flags 1 of the 20 legitimate pages, 0.05 up on the point estimate.
    p = pages(scam={"retrain": [HIGH] * 2 + [LOW] * 18}, legit={"retrain": [HIGH] + [LOW] * 19})
    result = crypto_pick.decide(p, 1e-3)

    s = step(result, "retrain")
    assert s["diff"] == pytest.approx(0.05)
    assert s["ci95"][0] < 0 < s["ci95"][1]
    assert not s["replaces"] and result["pick"] == "stage1"


def test_a_union_takes_the_best_j_and_the_larger_j_on_a_tie():
    # FPR 0.01 of 700 benign pages allows 7. Stage 1's benign scores are -1/700, -2/700, ..., so at j its threshold is
    # -(j + 1)/700. One scam scores between the 3rd and 4th benign scores and one legitimate page between the 5th and
    # 6th: the union flags the scam from j = 3 and the legitimate page from j = 5.
    n = 700
    p = pages(scam={"url_html": [-3.5 / n] + [LOW] * 19}, legit={"url_html": [-5.5 / n] + [LOW] * 19}, n_benign=n)
    result = crypto_pick.decide(p, 1e-2)

    union = result["union_j"]["union"]
    assert [pt["metric"] for pt in union] == pytest.approx([0, 0, 0, 0.05, 0.05, 0, 0, 0])
    assert all(pt["val_benign_flagged"] <= 7 for pt in union)
    assert result["candidates"]["union"]["j"] == result["candidates"]["union_brand"]["j"] == 4


def test_the_bootstrap_is_deterministic_for_a_seed():
    p = pages(scam={"retrain": [HIGH] * 2 + [LOW] * 18}, legit={"retrain": [HIGH] + [LOW] * 19})
    scores = {m: p[m].to_numpy() for m in ("url_html", "retrain")}

    first, again, other = (crypto_pick.bootstrap(p, scores, 1e-3, seed, replicates=200) for seed in (0, 0, 1))
    assert all((first[m] == again[m]).all() for m in scores)
    assert not (first["retrain"] == other["retrain"]).all()


TRAIN_JSON = {
    "cost": {"pages": 1000, "passes": 3, "mean_ms": 0.2, "median_ms": 0.1, "p99_ms": 0.9, "max_ms": 2.0},
    "stopped_crypto_keys": {"title": 0, "form": 0, "text": 1},
    "models": {"crypto": {"C": 100.0, "fit_secs": 1, "rows": {"phreshphish": {"benign": 10}}}},
}


def write_inputs(tmp_path, p, extra_split=(), extra_scores=()):
    """The files crypto_pick.main reads, for the pages p: a train shard with p's PhreshPhish pages as val and older
    pages as train, the split with p's crypto val pages as val, the long scores, and train.json."""
    phresh = p.filter(pl.col("set") == "phreshphish_val")
    shard = pl.concat([
        phresh.select("sha256", pl.col("y").cast(pl.Int8), date=pl.lit(DATE), crypto=pl.col("c1_crypto")),
        pl.DataFrame({"sha256": ["old0", "old1"], "y": pl.Series([0, 1], dtype=pl.Int8),
                      "date": [DATE - datetime.timedelta(days=60)] * 2, "crypto": [False, False]}),
    ])
    shard.write_parquet(tmp_path / "train-000.parquet")
    split = p.filter(pl.col("set") == "crypto_val").select(
        "sha256", "dataset", "category", "group", label=pl.when(pl.col("y") == 1).then(pl.lit("phish")).otherwise(
            pl.lit("benign")), part=pl.lit("val"))
    pl.concat([split, pl.DataFrame(list(extra_split), schema=split.schema, orient="row")]).write_parquet(
        tmp_path / "split.parquet")
    scores = p.unpivot(index=["sha256", "set"], on=list(MODELS), variable_name="model", value_name="score")
    pl.concat([scores, pl.DataFrame(list(extra_scores), schema=scores.schema, orient="row")]).write_parquet(
        tmp_path / "scores.parquet")
    (tmp_path / "train.json").write_text(json.dumps(TRAIN_JSON))
    (tmp_path / "models").mkdir()
    for name in MODEL_FILES.values():
        (tmp_path / "models" / name).write_bytes(name.encode())
    return ["--scores", str(tmp_path / "scores.parquet"), "--train-json", str(tmp_path / "train.json"),
            "--split", str(tmp_path / "split.parquet"), "--train-features", str(tmp_path),
            "--models", str(tmp_path / "models"), "--out", str(tmp_path / "out")]


def test_main_writes_the_report_and_the_pick(tmp_path):
    crypto_pick.main(write_inputs(tmp_path, pages(scam=ALL_SCAMS)))

    out = tmp_path / "out"
    select = json.loads((out / "select.json").read_text())
    assert (select["pick"], select["fpr"]) == ("retrain", 1e-3)
    assert select["models"] == {"retrain": "data/models/c3-retrain.pkl"}
    report = json.loads((out / "report.json").read_text())
    assert report["pick"] == "retrain" and report["train"] == TRAIN_JSON
    assert [r["decides"] for r in report["by_fpr"].values()] == [True, False]
    phish = next(s for s in report["by_fpr"]["0.001"]["slices"] if s["side"] == "phish" and s["category"] == "crypto")
    assert phish["n"] == 2 and phish["candidates"]["stage1"]["k"] == 2  # val phish 2000 and 2050 carry C1's tag
    assert "**The pick at total FPR 0.001 is retrain.**" in (out / "report.md").read_text()


def test_main_refuses_scores_of_an_imported_page_outside_the_crypto_val(tmp_path):
    p = pages()
    train_page = ("t0", "scamweb", "benign", "g-t0", "benign", "train")
    extra = [("t0", "crypto_val", m, 0.0) for m in MODELS]
    with pytest.raises(SystemExit, match="crypto_val"):
        crypto_pick.main(write_inputs(tmp_path, p, extra_split=[train_page], extra_scores=extra))
