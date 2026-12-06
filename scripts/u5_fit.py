"""Fit U5's capture models on capture train, pick on val, and write each split's capture risks (docs/PLAN.md, U5).

    uv run python scripts/u5_fit.py [--timelines data/timelines] [--out runs/u5]
    uv run python scripts/u5_fit.py --split test --allow-test

The first form reads train and val: <timelines>/<split>.parquet, stage1-<split>.parquet from scripts/score_timelines.py,
and brand-<split>.parquet from scripts/brand_check.py. It fits on train population captures and picks on val
(antiphish/u5.py). It writes <out>/select.json with the picks and each model's thresholds at u5.FPRS on val population
benign captures, <out>/models.pkl with the fitted picks, and <out>/scores-{train,val}.parquet. The second form scores
test with the frozen picks in <out>/models.pkl and writes <out>/scores-test.parquet. It refuses to run before
select.json exists.

Groups and the split rule (antiphish/groups.py) read the `loaded` rows of every split the run reads, with start times
from <captures>/tasks.sqlite. A late capture is in no output. The population filter is antiphish/population.py's.

A scores file has one row per capture of its split that has decision points: task_id, y, source, kind, group, drop
(population.drop_reason, null in the population), cred_visible (a visible credential field before the cutoff),
html_length (of the `loaded` page), unseen (the kit group holds no phish of an earlier split), phreshphish_kit (the
`loaded` page shares a stage1.kit_keys key with a PhreshPhish train page), then one risk column per name in u5.MODELS.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import polars as pl

from antiphish import groups, timeline, u5
from antiphish.population import drop_reason, tranco_top
from antiphish.stage1 import KIT_COUNTS, kit_keys
from evaluate import json_safe, threshold_at_fpr

ROOT = Path(__file__).resolve().parent.parent
TRANCO = ROOT / "data" / "brands" / "raw" / "tranco-5eb0b33de1e2.gz"  # list GQ9JK, the crawler's homepages
CAPTURE = ["task_id", "y", "source", "kind", "group", "drop", "cred_visible", "html_length", "unseen", "phreshphish_kit"]
POPULATION = ["kind", "loaded_status", "loaded_reg_domain", "task_reg_domain", "loaded_html_length", "title", "text"]


def grouped(timelines: Path, files: list[str], starts: dict[str, float], splits: dict) -> pl.DataFrame:
    loaded = pl.concat([pl.scan_parquet(timelines / f"{f}.parquet").filter(pl.col("point") == "loaded")
                        .select(groups.COLUMNS).collect() for f in files])
    return groups.assign(loaded, starts, splits)


def phreshphish_keys(features: Path) -> list[set]:
    """The values of each stage1.kit_keys key over PhreshPhish train rows, val included."""
    return [set(k.to_list()) for k in kit_keys(pl.read_parquet(features / "train-*.parquet", columns=[*KIT_COUNTS, "dom_keys"]))]


def load(timelines: Path, file: str, groups_: pl.DataFrame, tranco: frozenset[str], kits: list[set]):
    """The captures (CAPTURE plus split) and the u5 point table of one timeline file, less late captures. Exits when
    the stage-1 or brand file does not cover every decision point."""
    rows = pl.read_parquet(timelines / f"{file}.parquet",
                           columns=["sha256", "task_id", "point", "y", "source", *POPULATION, *KIT_COUNTS, "dom_keys",
                                    *u5.EVENTS])
    stage1 = pl.read_parquet(timelines / f"stage1-{file}.parquet", columns=["sha256", *u5.STAGE1_RUNS])
    brand = u5.brand_features(pl.read_parquet(timelines / f"brand-{file}.parquet"))
    for name, scored in [(f"stage1-{file}", stage1), (f"brand-{file}", brand)]:
        if scored["sha256"].n_unique() != scored.height or rows.join(scored, on="sha256", how="anti").height:
            sys.exit(f"{name}.parquet must hold exactly one row for each decision point of {file}.parquet")
    keep = groups_.filter(~pl.col("late")).select("task_id", "group", "split", "unseen")
    loaded = rows.filter(pl.col("point") == "loaded").join(keep, on="task_id")
    counts, dom = kit_keys(loaded)
    captures = loaded.select(
        "task_id", "y", "source", "kind", "group", "split", "unseen",
        drop=pl.Series([drop_reason(r, tranco) for r in loaded.select(POPULATION).iter_rows(named=True)], dtype=pl.String),
        html_length="loaded_html_length",
        phreshphish_kit=counts.is_in(list(kits[0])) | dom.is_in(list(kits[1])),
    ).join(rows.filter(pl.col("point") == "last").select("task_id", cred_visible=pl.col("ev_cred_visible") > 0),
           on="task_id")
    points = (rows.join(keep.select("task_id"), on="task_id").select("sha256", "task_id", "point", "y", *u5.EVENTS)
              .join(stage1, on="sha256").join(brand, on="sha256"))
    return captures.select(*CAPTURE, "split"), points


def population(points: pl.DataFrame, captures: pl.DataFrame, split: str) -> pl.DataFrame:
    kept = captures.filter((pl.col("split") == split) & pl.col("drop").is_null())
    return points.join(kept.select("task_id"), on="task_id", how="semi")


def scores(selection: u5.Selection, points: pl.DataFrame, captures: pl.DataFrame, split: str) -> pl.DataFrame:
    mine = captures.filter(pl.col("split") == split).select(CAPTURE)
    return mine.join(selection.risks(points.join(mine, on="task_id", how="semi")), on="task_id", maintain_order="left")


def thresholds(scored: pl.DataFrame, models: tuple[str, ...] = u5.MODELS) -> dict:
    """Each model's threshold at each of u5.FPRS on the population benign captures of scored, as
    scripts/evaluate.py sets it."""
    benign = scored.filter((pl.col("y") == 0) & pl.col("drop").is_null())
    out = {}
    for model in models:
        risk = benign[model].to_numpy()
        out[model] = {}
        for fpr in u5.FPRS:
            t = threshold_at_fpr(risk, fpr)
            out[model][f"{fpr:g}"] = {"threshold": t, "fpr": float((risk > t).mean()), "benign_above": int((risk > t).sum())}
    return out


def fit(captures: pl.DataFrame, points: pl.DataFrame, fit_split: str, pick_split: str) -> tuple[u5.Selection, dict, dict]:
    """The selection, select.json's contents, and the scores of both splits."""
    train, val = population(points, captures, fit_split), population(points, captures, pick_split)
    selection, info = u5.select(train, val)
    scored = {s: scores(selection, points, captures, s) for s in (fit_split, pick_split)}

    def counts(split: str) -> dict:
        pop = captures.filter((pl.col("split") == split) & pl.col("drop").is_null())
        return {f"{label}_{what}": n for label, y in [("benign", 0), ("phish", 1)]
                for what, n in [("captures", pop.filter(pl.col("y") == y).height),
                                ("groups", pop.filter(pl.col("y") == y)["group"].n_unique())]}

    info = {"fit": fit_split, "pick": pick_split, **info, "thresholds": thresholds(scored[pick_split]),
            "population": {fit_split: counts(fit_split), pick_split: counts(pick_split)}}
    return selection, json_safe(info), scored


def write(df: pl.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["test"], help="score test with the frozen picks instead of fitting")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--timelines", type=Path, default=ROOT / "data" / "timelines")
    ap.add_argument("--captures", type=Path, default=ROOT / "data" / "captures")
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "features")
    ap.add_argument("--tranco", type=Path, default=TRANCO)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "u5")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        sys.exit("refusing --split test without --allow-test: the protocol scores test once")
    if args.split == "test":
        if not (args.out / "select.json").exists():
            sys.exit(f"refusing --split test: {args.out / 'select.json'} does not exist, so no picks are frozen")
        with (args.out / "models.pkl").open("rb") as f:
            selection = pickle.load(f)
        frozen = json.loads((args.out / "select.json").read_text())
        picks = {name: {"family": m.family, "brand": m.brand} for name, m in selection.models.items()}
        if selection.stage1_run != frozen["stage1_run"] or any(
                {k: frozen["models"][name][k] for k in ("family", "brand")} != pick for name, pick in picks.items()):
            sys.exit(f"{args.out / 'models.pkl'} does not hold the picks of {args.out / 'select.json'}")

    files = ["train", "val", "test"] if args.split == "test" else ["train", "val"]
    groups_ = grouped(args.timelines, files, groups.task_starts(args.captures / "tasks.sqlite"), timeline.SPLITS)
    tranco, kits = tranco_top(args.tranco), phreshphish_keys(args.features)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.split == "test":
        captures, points = load(args.timelines, "test", groups_, tranco, kits)
        write(scores(selection, points, captures, "test"), args.out / "scores-test.parquet")
        print(f"wrote {args.out / 'scores-test.parquet'} with the picks of {args.out / 'select.json'}")
        return

    loaded = [load(args.timelines, f, groups_, tranco, kits) for f in files]
    captures, points = pl.concat([c for c, _ in loaded]), pl.concat([p for _, p in loaded])
    selection, info, scored = fit(captures, points, "train", "val")
    for split, df in scored.items():
        write(df, args.out / f"scores-{split}.parquet")
    with (args.out / "models.pkl").open("wb") as f:
        pickle.dump(selection, f, protocol=pickle.HIGHEST_PROTOCOL)
    (args.out / "select.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print(json.dumps({k: info[k] for k in ("stage1_run", "stage1_val_pauc", "models")}, indent=2))
    print(f"wrote {args.out}/select.json, models.pkl, scores-train.parquet and scores-val.parquet")


if __name__ == "__main__":
    main()
