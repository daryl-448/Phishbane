"""Fit C3's three new models, and score PhreshPhish val and the crypto val with them and with stage 1 (docs/PLAN.md,
C3, Protocol).

    .venv/bin/python scripts/train_crypto.py

Reads the PhreshPhish train shards, never test, the StaticView rows of the imported pages, the C3 split, U2's brand
table, the crypto brand rows, data/models/url_html.pkl, and runs/url_html/scores-val.parquet. PhreshPhish train means
train less val (split_val). An imported page trains when its split part is train and is scored when it is val; the
other imported rows drop at the join.

`retrain` is stage1.fit's url_html on PhreshPhish train and the imported train pages, C chosen on PhreshPhish val.
`crypto` fits CRYPTO_BLOCKS with C = CRYPTO_C on the imported train pages and PhreshPhish train without the phish that
C1's rule leaves unmarked. `crypto_brand` fits CRYPTO_BRAND_BLOCKS on the same rows. Before anything is fitted,
url_html.pkl must reproduce runs/url_html/scores-val.parquet within STAGE1_TOLERANCE.

Writes data/models/c3-<model>.pkl, runs/crypto_c3/scores.parquet (sha256, set, model, score, for every model on both
sets), and runs/crypto_c3/train.json: each model's fit, the stopped crypto keys per field, the per-page cost that C3
adds to stage 1 (n_addresses and one claim, on the first COST_PAGES PhreshPhish val pages by sha256), and the sha256 of
every input. It prints nothing computed from crypto val labels; scripts/crypto_pick.py reads the scores.
"""

import os

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import argparse
import hashlib
import json
import pickle
import statistics
import sys
import time
from pathlib import Path

import polars as pl

from antiphish.brands import FIELDS
from antiphish.crypto_model import (ADDRESS_COLUMN, CRYPTO_BLOCKS, CRYPTO_BRAND_BLOCKS, CRYPTO_C, MODEL_FILES, VIEW,
                                    brand_inputs, crypto_matcher, fit_crypto, n_addresses, require_val)
from antiphish.splits import split_val
from antiphish.stage1 import fit
from brand_check import PICK_MAX_RANK
from train_stage1 import save, scores

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features"
IMPORTED = ROOT / "data" / "crypto" / "features.parquet"
SPLIT = ROOT / "data" / "crypto" / "c3-split.parquet"
BRANDS = ROOT / "data" / "brands" / "brands.parquet"
CRYPTO_BRANDS = ROOT / "data" / "brands" / "crypto.parquet"
MODELS_DIR = ROOT / "data" / "models"
STAGE1_SCORES = ROOT / "runs" / "url_html" / "scores-val.parquet"
OUT = ROOT / "runs" / "crypto_c3"
STAGE1_TOLERANCE = 1e-9
COST_PAGES = 1_000
COST_PASSES = 3


def imported_rows(features: pl.DataFrame, split: pl.DataFrame, columns: list[str]) -> dict[str, pl.DataFrame]:
    """The imported pages of split parts train and val, by part: the given StaticView columns and source, the
    dataset, sorted by sha256."""
    rows = (split.filter(pl.col("part").is_in(["train", "val"])).select("sha256", "dataset", "label", "part")
            .join(features, on="sha256", how="left", validate="1:1"))
    if missing := rows["y"].null_count():
        sys.exit(f"{IMPORTED}: {missing} pages of the C3 split have no StaticView row")
    if rows.filter(pl.col("y") != (pl.col("label") == "phish").cast(pl.Int8)).height:
        sys.exit(f"{IMPORTED}: y disagrees with the C3 split's label")
    rows = rows.sort("sha256").with_columns(source=pl.col("dataset"))
    return {part: rows.filter(pl.col("part") == part).select(*columns, "source") for part in ("train", "val")}


def check_stage1(model, val: pl.DataFrame) -> float:
    """The largest gap between url_html.pkl's val scores and runs/url_html/scores-val.parquet; exits above
    STAGE1_TOLERANCE."""
    ref = pl.read_parquet(STAGE1_SCORES)
    both = scores(model, val).join(ref, on="sha256", suffix="_ref", validate="1:1")
    if both.height != val.height or ref.height != val.height:
        sys.exit(f"{STAGE1_SCORES} holds {ref.height} rows, {both.height} of the {val.height} val rows")
    gap = float((both["score"] - both["score_ref"]).abs().max())
    if gap > STAGE1_TOLERANCE:
        sys.exit(f"url_html.pkl differs from {STAGE1_SCORES} by up to {gap:g} on val")
    return gap


def counts(rows: pl.DataFrame) -> dict:
    """Rows by source and class."""
    out = {}
    for source, y, n in rows.group_by("source", "y").len().sort("source", "y").iter_rows():
        out.setdefault(source, {})["phish" if y else "benign"] = n
    return out


def cost(matcher, rows: pl.DataFrame) -> dict:
    """Wall-clock ms per page of what C3 adds to stage 1, n_addresses and one claim, over COST_PASSES passes."""
    views = list(rows.select(VIEW).iter_rows(named=True))
    ms = []
    for _ in range(COST_PASSES):
        for view in views:
            t0 = time.perf_counter_ns()
            n_addresses(view["text"])
            matcher.claim(view)
            ms.append((time.perf_counter_ns() - t0) / 1e6)
    passes = [ms[i:i + len(views)] for i in range(0, len(ms), len(views))]
    return {"pages": len(views), "passes": COST_PASSES, "mean_ms": statistics.fmean(ms),
            "median_ms": statistics.median(ms), "p99_ms": statistics.quantiles(ms, n=100)[-1], "max_ms": max(ms),
            "by_pass": [{"mean_ms": statistics.fmean(p), "median_ms": statistics.median(p)} for p in passes]}


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    t_start = time.perf_counter()
    shards = sorted(FEATURES.glob("train-*.parquet"))
    inputs = [*shards, IMPORTED, SPLIT, BRANDS, CRYPTO_BRANDS, MODELS_DIR / MODEL_FILES["url_html"], STAGE1_SCORES]
    train, val = split_val(pl.read_parquet(shards))
    split = pl.read_parquet(SPLIT)
    imported = imported_rows(pl.read_parquet(IMPORTED), split, train.columns)
    train = train.with_columns(source=pl.lit("phreshphish"))
    print(f"PhreshPhish train {train.height} rows, val {val.height}; imported train {imported['train'].height}, "
          f"crypto val {imported['val'].height}", flush=True)

    models = {"url_html": pickle.loads((MODELS_DIR / MODEL_FILES["url_html"]).read_bytes())}
    gap = check_stage1(models["url_html"], val)
    print(f"url_html.pkl reproduces runs/url_html val scores, max gap {gap:g}", flush=True)

    fits = {}
    retrain_rows = pl.concat([train, imported["train"]])
    t0 = time.perf_counter()
    models["retrain"], info = fit("url_html", retrain_rows, val)
    fits["retrain"] = info | {"fit_secs": round(time.perf_counter() - t0), "rows": counts(retrain_rows)}
    print("retrain", json.dumps(fits["retrain"]), flush=True)
    del retrain_rows

    main_table = pl.read_parquet(BRANDS).filter(pl.col("rank") <= PICK_MAX_RANK)
    t0 = time.perf_counter()
    matcher, stops = crypto_matcher(main_table, pl.read_parquet(CRYPTO_BRANDS), train.filter(pl.col("y") == 0))
    stopped = {f: stops.filter(pl.col("field") == f).height for f in FIELDS}
    print(f"crypto matcher over {main_table.height} U2 rows and the crypto rows, stopped keys {stopped}, "
          f"{time.perf_counter() - t0:.0f} s", flush=True)
    t0 = time.perf_counter()
    crypto_rows = brand_inputs(matcher, pl.concat([train.filter((pl.col("y") == 0) | pl.col("crypto")),
                                                   imported["train"]]))  # CRYPTO_BLOCKS reads none of the added columns
    brand_secs = round(time.perf_counter() - t0)
    for name, blocks in (("crypto", CRYPTO_BLOCKS), ("crypto_brand", CRYPTO_BRAND_BLOCKS)):
        t0 = time.perf_counter()
        models[name] = fit_crypto(blocks, crypto_rows)
        fits[name] = {"C": CRYPTO_C, "n_features": int(models[name]["lr"].coef_.shape[1]),
                      "fit_secs": round(time.perf_counter() - t0), "rows": counts(crypto_rows)}
        print(name, json.dumps(fits[name]), flush=True)
    by_class = crypto_rows.group_by("y").agg(claim=1 - pl.col("no_claim").mean(),
                                             address=(pl.col(ADDRESS_COLUMN) > 0).mean())
    fits["crypto_brand"] |= {"brand_inputs_secs": brand_secs, "share_with_claim_or_address": {
        ("phish" if y else "benign"): {"claim": c, "address": a} for y, c, a in by_class.sort("y").iter_rows()}}
    print("crypto_brand inputs", json.dumps(fits["crypto_brand"]["share_with_claim_or_address"]), flush=True)
    del crypto_rows
    for name in ("retrain", "crypto", "crypto_brand"):
        save(models[name], MODELS_DIR / MODEL_FILES[name])

    sets = {"phreshphish_val": val, "crypto_val": imported["val"]}
    require_val(sets["crypto_val"]["sha256"], split)
    out = []
    for set_name, rows in sets.items():
        x = brand_inputs(matcher, rows)
        for name, model in models.items():
            s = scores(model, x)
            out.append(s.select("sha256", set=pl.lit(set_name), model=pl.lit(name), score=pl.col("score")))
    OUT.mkdir(parents=True, exist_ok=True)
    pl.concat(out).write_parquet(OUT / "scores.parquet")

    page_cost = cost(matcher, val.sort("sha256").head(COST_PAGES))
    print("cost", json.dumps(page_cost), flush=True)
    info = {
        "stage1_check": {"val_rows": val.height, "max_abs_diff": gap, "tolerance": STAGE1_TOLERANCE},
        "models": fits,
        "stopped_crypto_keys": stopped,
        "cost": page_cost,
        "scored": {name: rows.height for name, rows in sets.items()},
        "total_secs": round(time.perf_counter() - t_start),
        "inputs": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    }
    (OUT / "train.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {OUT / 'scores.parquet'}, {OUT / 'train.json'}, and data/models/c3-*.pkl")


if __name__ == "__main__":
    main()
