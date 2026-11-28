"""Fit the stage-1 models on loaded train rows minus val, write runs/<model>/scores-{val,test}.parquet, and pickle each
fitted model to data/models/<model>.pkl. --runs puts the scores and train.json in another folder.

A stacked run (STACKED) puts boosted trees on a linear model in MODELS, its base. Each base is fitted once per process,
whether it is requested as a run, as the base of a stacked run, or both.
"""

import argparse
import json
import os
import pickle
import time
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from antiphish.splits import split_val
from antiphish.stage1 import MODELS, STACKED, fit, stack

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features"
RUNS = ROOT / "runs"
MODELS_DIR = ROOT / "data" / "models"
TEST_CHUNK = 20_000


def scores(model, rows: pl.DataFrame) -> pl.DataFrame:
    score = np.concatenate([model.decision_function(chunk) for chunk in rows.iter_slices(TEST_CHUNK)])
    return pl.DataFrame({"sha256": rows["sha256"], "score": score})


def save(model, path: Path) -> None:
    """Pickle model to path through a temp file and a rename, so path never holds a partial model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="*", default=[*MODELS, *STACKED])
    ap.add_argument("--runs", type=Path, default=RUNS, help="folder for each run's scores and train.json")
    args = ap.parse_args()

    train, val = split_val(pl.read_parquet(FEATURES / "train-*.parquet"))
    test = pl.read_parquet(FEATURES / "test-*.parquet")
    print(f"train {train.height} rows, val {val.height} rows from {val['date'].min()}, test {test.height} rows")

    @cache
    def base(name: str) -> tuple:
        t0 = time.perf_counter()
        model, info = fit(name, train, val)
        return model, info | {"fit_secs": round(time.perf_counter() - t0)}

    for name in args.models:
        t0 = time.perf_counter()
        if name in STACKED:
            linear, linear_info = base(STACKED[name].base)
            t1 = time.perf_counter()
            model, info = stack(linear, train, val, STACKED[name].kit_folds)
            info = {"base": STACKED[name].base, **info, "base_fit_secs": linear_info["fit_secs"]}
            info["fit_secs"] = round(time.perf_counter() - t1)
        else:
            model, info = base(name)
        save(model, MODELS_DIR / f"{name}.pkl")
        run = args.runs / name
        run.mkdir(parents=True, exist_ok=True)
        scores(model, val).write_parquet(run / "scores-val.parquet")
        scores(model, test).write_parquet(run / "scores-test.parquet")
        info = info | {"total_secs": round(time.perf_counter() - t0), "train_rows": train.height}
        (run / "train.json").write_text(json.dumps(info, indent=2))
        print(name, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
