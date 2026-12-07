"""Score C6's decision points with the frozen static models (docs/PLAN.md, C6, Protocol, Models).

    uv run python scripts/c6_score.py --split train [--timelines data/timelines-c6] [--models data/models]
    uv run python scripts/c6_score.py --split test --allow-test

Reads the StaticView columns of <timelines>/<split>.parquet from scripts/c6_replay.py. Writes
<timelines>/stage1-<split>.parquet, keyed by sha256 (`<task_id>:<point>`) as scripts/score_timelines.py keys its output,
with one score column per pickle in <models>, named by its file's stem, and `union`, one row per decision point. The
pickles are U5's stage-1 run, the one <u5>/select.json names, which `u5-event` reads; C3's crypto and retrain models
(crypto_model.MODEL_FILES); and the two models of the union that <c3>/select.json picked. Each scores a page by
train_stage1.scores, the call that C3 and scripts/c6_static.py score pages with. `union` is crypto_model.union_score of
the union's two scores with the offsets t1 and t2 of <c3>/select.json, read from that file, so it is positive exactly
where C3's pick flags the page at C3's threshold of 0. With C3's and U5's picks the columns are c6_models.SCORES.

`test` needs --allow-test, because the protocol scores it once, and the script never overwrites stage1-test.parquet.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import polars as pl

from antiphish import c6, views
from antiphish.crypto_model import CANDIDATES, MODEL_FILES, union_score
from train_stage1 import scores

ROOT = Path(__file__).resolve().parent.parent


def frozen(u5_dir: Path, c3_dir: Path) -> tuple[list[str], tuple[str, str], tuple[float, float]]:
    """The pickle files to score, the union's two of them, stage 1 first, and its offsets t1 and t2."""
    run = json.loads((u5_dir / "select.json").read_text())["stage1_run"]
    select = json.loads((c3_dir / "select.json").read_text())
    if select["pick"] != "union":
        sys.exit(f"{c3_dir / 'select.json'}: the pick is {select['pick']}, not union")
    pair = tuple(Path(select["models"][m]).name for m in CANDIDATES["union"].models)
    files = list(dict.fromkeys([f"{run}.pkl", MODEL_FILES["crypto"], MODEL_FILES["retrain"], *pair]))
    return files, pair, (select["t1"], select["t2"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=list(c6.SPLITS))
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--timelines", type=Path, default=ROOT / "data" / "timelines-c6")
    ap.add_argument("--models", type=Path, default=ROOT / "data" / "models")
    ap.add_argument("--u5", type=Path, default=ROOT / "runs" / "u5", help="U5's select.json, for its stage-1 run")
    ap.add_argument("--c3", type=Path, default=ROOT / "runs" / "crypto_c3", help="C3's select.json, for the union")
    args = ap.parse_args(argv)
    if args.split in c6.HELD_OUT and not args.allow_test:
        sys.exit(f"refusing --split {args.split} without --allow-test: {args.split} is held out")
    path = args.timelines / f"stage1-{args.split}.parquet"
    if args.split in c6.HELD_OUT and path.exists():
        sys.exit(f"refusing --split {args.split}: {path} exists, and the protocol scores {args.split} once")

    files, pair, offsets = frozen(args.u5, args.c3)
    rows = pl.read_parquet(args.timelines / f"{args.split}.parquet",
                           columns=[f.name for f in views.SCHEMA if f.name != "y"])
    out = rows.select("sha256")
    for file in files:
        with (args.models / file).open("rb") as f:
            model = pickle.load(f)
        out = out.with_columns(scores(model, rows)["score"].alias(Path(file).stem))
        del model
        print(f"{file}: scored {rows.height} points", flush=True)
    a, b = (Path(f).stem for f in pair)
    out = out.with_columns(union=pl.Series(union_score(out[a].to_numpy(), out[b].to_numpy(), *offsets)))
    tmp = path.with_name(path.name + ".tmp")
    out.write_parquet(tmp)
    tmp.replace(path)
    print(f"wrote {path} with union offsets t1 {offsets[0]!r} and t2 {offsets[1]!r}")


if __name__ == "__main__":
    main()
