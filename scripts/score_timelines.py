"""Score U5's decision-point rows with each saved stage-1 run (docs/PLAN.md, U5, Protocol).

    uv run python scripts/score_timelines.py --split train [--timelines data/timelines] [--models data/models]

Reads the StaticView columns of <timelines>/<split>.parquet and data/models/<run>.pkl for each run in u5.STAGE1_RUNS.
Writes <timelines>/stage1-<split>.parquet: sha256 (`<task_id>:<point>`) and one score column per run, one row per
decision point. A split in timeline.HELD_OUT (test, test2) needs `--allow-test`, because the protocol scores it once.
"""

import argparse
import pickle
import sys
from pathlib import Path

import polars as pl

from antiphish import timeline, views
from antiphish.u5 import STAGE1_RUNS
from train_stage1 import scores

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=list(timeline.SPLITS))
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--timelines", type=Path, default=ROOT / "data" / "timelines")
    ap.add_argument("--models", type=Path, default=ROOT / "data" / "models")
    args = ap.parse_args(argv)
    if args.split in timeline.HELD_OUT and not args.allow_test:
        sys.exit(f"refusing --split {args.split} without --allow-test: {args.split} is held out")

    rows = pl.read_parquet(args.timelines / f"{args.split}.parquet", columns=[f.name for f in views.SCHEMA if f.name != "y"])
    out = rows.select("sha256")
    for run in STAGE1_RUNS:
        with (args.models / f"{run}.pkl").open("rb") as f:
            model = pickle.load(f)
        out = out.with_columns(scores(model, rows)["score"].alias(run))
        del model
        print(f"{run}: scored {rows.height} points", flush=True)
    path = args.timelines / f"stage1-{args.split}.parquet"
    tmp = path.with_name(path.name + ".tmp")
    out.write_parquet(tmp)
    tmp.replace(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
