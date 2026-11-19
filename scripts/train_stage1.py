"""Fit the stage-1 models on loaded train rows minus val and write runs/<model>/scores-{val,test}.parquet."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from antiphish.splits import split_val
from antiphish.stage1 import MODELS, fit

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features"
RUNS = ROOT / "runs"
TEST_CHUNK = 20_000


def scores(model, rows: pl.DataFrame) -> pl.DataFrame:
    score = np.concatenate([model.decision_function(chunk) for chunk in rows.iter_slices(TEST_CHUNK)])
    return pl.DataFrame({"sha256": rows["sha256"], "score": score})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="*", default=list(MODELS))
    args = ap.parse_args()

    train, val = split_val(pl.read_parquet(FEATURES / "train-*.parquet"))
    test = pl.read_parquet(FEATURES / "test-*.parquet")
    print(f"train {train.height} rows, val {val.height} rows from {val['date'].min()}, test {test.height} rows")
    for name in args.models:
        t0 = time.perf_counter()
        model, info = fit(name, train, val)
        fit_secs = time.perf_counter() - t0
        run = RUNS / name
        run.mkdir(parents=True, exist_ok=True)
        scores(model, val).write_parquet(run / "scores-val.parquet")
        scores(model, test).write_parquet(run / "scores-test.parquet")
        info |= {"fit_secs": round(fit_secs), "total_secs": round(time.perf_counter() - t0), "train_rows": train.height}
        (run / "train.json").write_text(json.dumps(info, indent=2))
        print(name, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
