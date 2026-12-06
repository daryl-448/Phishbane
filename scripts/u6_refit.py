"""Fit U5's `event` model again with every benign capture on its benign side, set its thresholds on U5's spent test
week, and score and report a held-out week with it (docs/PLAN.md, U6).

    uv run python scripts/u6_refit.py fit [--out runs/u6/refit] [--u5 runs/u5]
    uv run python scripts/u6_refit.py score --split test2 --allow-test
    uv run python scripts/u6_refit.py report --split test --allow-test [--labels runs/u5/labels-test.tsv]

U5's `event` fit on population captures only, so it never saw a not-found page, and its thresholds sat on val's 5,605
population benign captures. The refit keeps U5's picks, the stage-1 run and `event`'s family and brand flag from
<u5>/select.json, and fits with u5.fit on the points of TRAINING: the population phish and every benign capture with
decision points of FIT, not-found and other filter-dropped pages included. Its thresholds at u5.FPRS sit on the
population benign captures of CALIB, U5's test week, by scripts/u5_fit.py's rule.

`fit` reads the timeline, stage-1 and brand files of FIT and CALIB, with groups over all of them (scripts/u5_fit.py).
It writes <out>/models.pkl, a u5.Selection that holds the refit `event`, which scripts/export_extension.py reads; then
<out>/select.json, with the picks, the thresholds, the counts of the fit set and of CALIB's population benign side,
and the SHA-256 of this models.pkl and of U5's; then <out>/scores-test.parquet. `score` scores a later held-out week
with groups over FIT, CALIB and that week, and writes <out>/scores-<split>.parquet. It refuses before select.json
exists, and when either models.pkl is not the file select.json names. A scores file holds u5_fit.CAPTURE, then
`stage1-at-load` and `u5-event` from U5's frozen models, then `refit`.

`report` compares COMPARED on one split with scripts/u5_evaluate.py, each model at the thresholds it ships with (U5's
from val, the refit's from CALIB), and writes <out>/report-<split>.json and <out>/report-<split>.md. `score` and
`report` take only splits in timeline.HELD_OUT, so both need --allow-test. The protocol scores a held-out week once, so
neither overwrites that week's scores or report.
"""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import polars as pl

import u5_evaluate
import u5_fit
from antiphish import groups, timeline, u5
from antiphish.population import tranco_top
from evaluate import json_safe

ROOT = Path(__file__).resolve().parent.parent
FIT = ("train", "val")
CALIB = "test"
TRAINING = pl.col("split").is_in(FIT) & (pl.col("drop").is_null() | (pl.col("y") == 0))
COMPARED = (u5.STAGE1, "u5-event", "refit")
PAIRS = (("refit", "u5-event"), ("refit", u5.STAGE1), ("u5-event", u5.STAGE1))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_u5(u5_dir: Path) -> tuple[u5.Selection, dict]:
    """U5's models.pkl and select.json. Exits when they disagree on the stage-1 run or on `event`'s pick."""
    with (u5_dir / "models.pkl").open("rb") as f:
        selection: u5.Selection = pickle.load(f)
    info = json.loads((u5_dir / "select.json").read_text())
    event, pick = selection.models["event"], info["models"]["event"]
    if (selection.stage1_run, event.family, event.brand) != (info["stage1_run"], pick["family"], pick["brand"]):
        sys.exit(f"{u5_dir / 'models.pkl'} does not hold the picks of {u5_dir / 'select.json'}")
    return selection, info


def read(args, grouped_over: list[str], files: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The captures and points of files, with groups over the `loaded` rows of grouped_over."""
    groups_ = u5_fit.grouped(args.timelines, grouped_over, groups.task_starts(args.captures / "tasks.sqlite"),
                             timeline.SPLITS)
    tranco, kits = tranco_top(args.tranco), u5_fit.phreshphish_keys(args.features)
    loaded = [u5_fit.load(args.timelines, f, groups_, tranco, kits) for f in files]
    return pl.concat([c for c, _ in loaded]), pl.concat([p for _, p in loaded])


def scores(frozen: u5.Selection, refit: u5.Fitted, points: pl.DataFrame, captures: pl.DataFrame,
           split: str) -> pl.DataFrame:
    """u5_fit.CAPTURE, `stage1-at-load` and `u5-event` from U5's frozen models, and `refit`, per capture of split."""
    mine = u5_fit.scores(frozen, points, captures, split)
    risk = refit.risk(points.join(mine.select("task_id"), on="task_id", how="semi")).rename({"risk": "refit"})
    return mine.select(*u5_fit.CAPTURE, u5.STAGE1, pl.col("event").alias("u5-event")).join(
        risk, on="task_id", how="left", maintain_order="left")


def fit(args) -> None:
    frozen, info = frozen_u5(args.u5)
    run, pick = info["stage1_run"], info["models"]["event"]
    captures, points = read(args, [*FIT, CALIB], [*FIT, CALIB])
    training = captures.filter(TRAINING)
    refit = u5.fit("event", run, pick["family"], pick["brand"],
                   points.join(training.select("task_id"), on="task_id", how="semi"))
    args.out.mkdir(parents=True, exist_ok=True)
    models = args.out / "models.pkl"
    with models.open("wb") as f:
        pickle.dump(u5.Selection(run, {"event": refit}), f, protocol=pickle.HIGHEST_PROTOCOL)

    calib = scores(frozen, refit, points, captures, CALIB)
    benign = training.filter(pl.col("y") == 0)
    by_drop = benign.group_by(pl.col("drop").fill_null("population")).len().sort("drop")
    calib_benign = calib.filter((pl.col("y") == 0) & pl.col("drop").is_null())
    select = {
        "fit": list(FIT),
        "calib": CALIB,
        "training_set": "The population phish and every benign capture with decision points of the fit splits, "
                        "not-found and other filter-dropped pages included.",
        "stage1_run": run,
        "models": {"event": {"family": pick["family"], "brand": pick["brand"]}},
        "thresholds": {"event": u5_fit.thresholds(calib, ("refit",))["refit"]},
        "fit_captures": {"benign": benign.height, "phish": training.height - benign.height,
                         "benign_by_drop": dict(by_drop.iter_rows())},
        "calib_population": {"benign_captures": calib_benign.height,
                             "benign_groups": calib_benign["group"].n_unique()},
        "u5_models_sha256": sha256(args.u5 / "models.pkl"),
        "models_sha256": sha256(models),
    }
    (args.out / "select.json").write_text(json.dumps(json_safe(select), indent=2, allow_nan=False))
    u5_fit.write(calib, args.out / f"scores-{CALIB}.parquet")
    print(json.dumps({k: select[k] for k in ("models", "thresholds", "fit_captures", "calib_population")}, indent=2))
    print(f"wrote {models}, {args.out / 'select.json'} and {args.out / f'scores-{CALIB}.parquet'}")


def score(args) -> None:
    path = args.out / "select.json"
    if not path.exists():
        sys.exit(f"refusing --split {args.split}: {path} does not exist, so no refit is frozen")
    info = json.loads(path.read_text())
    for models, key in [(args.out / "models.pkl", "models_sha256"), (args.u5 / "models.pkl", "u5_models_sha256")]:
        if sha256(models) != info[key]:
            sys.exit(f"refusing --split {args.split}: the SHA-256 of {models} is not {path}'s {key}")
    frozen, _ = frozen_u5(args.u5)
    with (args.out / "models.pkl").open("rb") as f:
        refit = pickle.load(f).models["event"]
    out = args.out / f"scores-{args.split}.parquet"
    if out.exists():
        sys.exit(f"refusing --split {args.split}: {out} exists, and the protocol scores {args.split} once")
    captures, points = read(args, [*FIT, CALIB, args.split], [args.split])
    u5_fit.write(scores(frozen, refit, points, captures, args.split), out)
    print(f"wrote {out} with the refit of {path}")


def report(args) -> None:
    if args.split != CALIB and (args.out / f"report-{args.split}.json").exists():
        sys.exit(f"refusing --split {args.split}: {args.out / f'report-{args.split}.json'} exists, and the protocol "
                 f"reports {args.split} once")
    shipped = json.loads((args.u5 / "select.json").read_text())["thresholds"]
    refit = json.loads((args.out / "select.json").read_text())["thresholds"]
    thresholds = {u5.STAGE1: shipped[u5.STAGE1], "u5-event": shipped["event"], "refit": refit["event"]}
    scored = pl.read_parquet(args.out / f"scores-{args.split}.parquet")
    labels = u5_evaluate.read_labels(args.labels) if args.labels else None
    out = u5_evaluate.evaluate(scored, thresholds, labels, models=COMPARED, pairs=PAIRS)
    (args.out / f"report-{args.split}.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    md = u5_evaluate.markdown(out, f"U6's refit event on capture {args.split}")
    (args.out / f"report-{args.split}.md").write_text(md)
    print(md)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=ROOT / "runs" / "u6" / "refit")
    common.add_argument("--u5", type=Path, default=ROOT / "runs" / "u5")
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--timelines", type=Path, default=ROOT / "data" / "timelines")
    paths.add_argument("--captures", type=Path, default=ROOT / "data" / "captures")
    paths.add_argument("--features", type=Path, default=ROOT / "data" / "features")
    paths.add_argument("--tranco", type=Path, default=u5_fit.TRANCO)
    held_out = argparse.ArgumentParser(add_help=False)
    held_out.add_argument("--allow-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fit", parents=[common, paths])
    sub.add_parser("score", parents=[common, paths, held_out]).add_argument("--split", required=True, choices=["test2"])
    r = sub.add_parser("report", parents=[common, held_out])
    r.add_argument("--split", required=True, choices=[CALIB, "test2"])
    r.add_argument("--labels", type=Path, help="tab-separated task_id and label, with a header")
    args = ap.parse_args(argv)
    if args.cmd != "fit" and args.split in timeline.HELD_OUT and not args.allow_test:
        sys.exit(f"refusing --split {args.split} without --allow-test: {args.split} is held out")
    {"fit": fit, "score": score, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
