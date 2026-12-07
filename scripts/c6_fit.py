"""Fit C6's capture models on C5 train, pick on val, and write each split's capture risks (docs/PLAN.md, C6, Protocol,
Models; Choices made on val only).

    uv run python scripts/c6_fit.py [--timelines data/timelines-c6] [--out runs/c6] [--u5 runs/u5]
    uv run python scripts/c6_fit.py --split test --allow-test

The first form reads train and val: <timelines>/<split>.parquet from scripts/c6_replay.py, stage1-<split>.parquet from
scripts/c6_score.py, brand-<split>.parquet from scripts/brand_check.py, and <timelines>/index.parquet for each benign
capture's site group. It fits on TRAINING, the train population's scam captures by feed label and every train benign
capture with decision points, the not-found and filtered pages included, and picks on the val population
(antiphish/c6_models.py). `u5-event` is U5's `event` from <u5>/models.pkl. It writes <out>/models.pkl, a
c6_models.Selection; <out>/select.json with the picks, each candidate's val score, each model's thresholds at u5.FPRS on
the val population's benign captures (scripts/u5_fit.py's rule), the counts of the fit set and of val's two sides, and
the SHA-256 of <out>/models.pkl and of <u5>/models.pkl; and <out>/scores-{train,val}.parquet.

The second form scores test with the frozen picks into <out>/scores-test.parquet. It refuses before select.json exists,
when <out>/models.pkl is not the file select.json names, and when scores-test.parquet exists.

The population filter is c6.drop_reason. A benign capture's group is the index's site group. A scam kit group joins the
scam captures of every split the run reads that share c6.kit_key, or whose `loaded` pages are near-duplicates by
groups.near_duplicates, transitively. The splits are the timeline files', which scripts/c6_replay.py wrote from the
index.

A scores file has one row per capture of its split that has decision points: task_id, y, source, kind, group, drop
(c6.drop_reason, null in the population), cutoff_kind, holdings, kit_key, google_sites (the task host is
sites.google.com), wallet_probe (a wallet probe at the `last` point), wallet_connect (a connect request before the
cutoff), unseen (a scam capture whose kit group holds no scam capture of an earlier split, null for benign),
html_length (of the `loaded` page), then one risk column per name in c6_models.RISKS.
"""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import polars as pl

import u5_fit
import u6_refit
from antiphish import c6, c6_models, groups, u5
from antiphish.population import tranco_top
from evaluate import json_safe

ROOT = Path(__file__).resolve().parent.parent
CAPTURE = ["task_id", "y", "source", "kind", "group", "drop", "cutoff_kind", "holdings", "kit_key", "google_sites",
           "wallet_probe", "wallet_connect", "unseen", "html_length"]
POPULATION = [*u5_fit.POPULATION, "task_host", "loaded_host"]  # what c6.drop_reason reads of the `loaded` row
PROBES = [f"ev_wallet_probe_{surface}" for surface in c6.SURFACES]
TRAINING = (pl.col("split") == "train") & (pl.col("drop").is_null() | (pl.col("y") == 0))
TRAINING_SET = ("The train population's scam captures by feed label and every train benign capture with decision "
                "points, the not-found and filtered pages included.")
FIT, PICK = "train", "val"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kit_groups(timelines: Path, splits: list[str]) -> pl.DataFrame:
    """task_id, group and unseen of every scam capture of splits, from their `loaded` rows."""
    scam = pl.concat([
        pl.scan_parquet(timelines / f"{s}.parquet").filter((pl.col("point") == "loaded") & (pl.col("y") == 1))
        .select("task_id", "kit_key", "dom_keys", "dom_counts", split=pl.lit(s)).collect() for s in splits])
    component = groups.components([scam["kit_key"]], groups.near_duplicates(scam.select("dom_keys", "dom_counts")))
    order = pl.col("split").replace_strict({s: i for i, s in enumerate(c6.SPLITS)})
    return scam.select("task_id", "split", group=groups._named(scam["task_id"], component, "kit:")).select(
        "task_id", "group", unseen=order.min().over("group") >= order)


def load(timelines: Path, split: str, tranco: frozenset[str], stage1_run: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The captures (CAPTURE less group and unseen, plus split) and the point table of one timeline file. Exits when
    the stage-1 or brand file does not cover every decision point."""
    path = timelines / f"{split}.parquet"
    rows = pl.read_parquet(path, columns=["sha256", "task_id", "point", "y", "source", "cutoff_kind", "holdings",
                                          "kit_key", *u5.EVENTS, *c6_models.WALLET])
    loaded = pl.scan_parquet(path).filter(pl.col("point") == "loaded").select("task_id", *POPULATION).collect()
    stage1 = pl.read_parquet(timelines / f"stage1-{split}.parquet",
                             columns=["sha256", *dict.fromkeys([*c6_models.SCORES, stage1_run])])
    brand = u5.brand_features(pl.read_parquet(timelines / f"brand-{split}.parquet"))
    for name, scored in [(f"stage1-{split}", stage1), (f"brand-{split}", brand)]:
        if scored["sha256"].n_unique() != scored.height or rows.join(scored, on="sha256", how="anti").height:
            sys.exit(f"{name}.parquet must hold exactly one row for each decision point of {split}.parquet")
    caps = rows.filter(pl.col("point") == "loaded").join(loaded, on="task_id", maintain_order="left")
    drop = [c6.drop_reason(r, tranco) for r in caps.select(POPULATION).iter_rows(named=True)]
    last = rows.filter(pl.col("point") == "last").select(
        "task_id", wallet_probe=pl.any_horizontal(pl.col(PROBES) > 0), wallet_connect=pl.col("ev_wallet_connect") > 0)
    captures = caps.select(
        "task_id", "y", "source", "kind", pl.Series("drop", drop, dtype=pl.String), "cutoff_kind", "holdings",
        "kit_key", google_sites=pl.col("task_host") == "sites.google.com", html_length="loaded_html_length",
        split=pl.lit(split),
    ).join(last, on="task_id", maintain_order="left")
    points = (rows.select("sha256", "task_id", "point", "y", *u5.EVENTS, *c6_models.WALLET)
              .join(stage1, on="sha256").join(brand, on="sha256"))
    return captures, points


def read(timelines: Path, files: list[str], grouped_over: list[str], tranco: frozenset[str],
         stage1_run: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The captures (CAPTURE plus split) and points of files, with kit groups over the scam captures of grouped_over."""
    loaded = [load(timelines, f, tranco, stage1_run) for f in files]
    captures, points = pl.concat([c for c, _ in loaded]), pl.concat([p for _, p in loaded])
    sites = pl.read_parquet(timelines / "index.parquet", columns=["task_id", "group"]).rename({"group": "site"})
    captures = captures.join(kit_groups(timelines, grouped_over), on="task_id", how="left").join(
        sites, on="task_id", how="left").with_columns(group=pl.when(pl.col("y") == 1).then("group").otherwise("site"))
    if missing := captures.filter(pl.col("group").is_null())["task_id"].to_list():
        sys.exit(f"{len(missing)} captures have no group, such as {missing[:5]}: a benign capture must have a site "
                 "group in index.parquet")
    return captures.select(*CAPTURE, "split"), points


def training(captures: pl.DataFrame) -> pl.DataFrame:
    """The captures the fitted models train on (TRAINING)."""
    return captures.filter(TRAINING)


def population(points: pl.DataFrame, captures: pl.DataFrame, split: str) -> pl.DataFrame:
    kept = captures.filter((pl.col("split") == split) & pl.col("drop").is_null())
    return points.join(kept.select("task_id"), on="task_id", how="semi")


def scores(selection: c6_models.Selection, points: pl.DataFrame, captures: pl.DataFrame, split: str) -> pl.DataFrame:
    mine = captures.filter(pl.col("split") == split).select(CAPTURE)
    risks = selection.risks(points.join(mine.select("task_id"), on="task_id", how="semi"))
    return mine.join(risks, on="task_id", how="left", maintain_order="left")


def _sides(captures: pl.DataFrame) -> dict:
    out = {}
    for label, y in [("benign", 0), ("scam", 1)]:
        side = captures.filter(pl.col("y") == y)
        out |= {label: side.height, f"{label}_groups": side["group"].n_unique()}
    return out


def fit(captures: pl.DataFrame, points: pl.DataFrame,
        u5_event: u5.Fitted) -> tuple[c6_models.Selection, dict, dict[str, pl.DataFrame]]:
    """The selection, select.json's contents less the hashes, and the scores of FIT and PICK."""
    fit_set = training(captures)
    picks, report = c6_models.select(points.join(fit_set.select("task_id"), on="task_id", how="semi"),
                                     population(points, captures, PICK))
    selection = c6_models.Selection(picks, u5_event)
    scored = {s: scores(selection, points, captures, s) for s in (FIT, PICK)}
    by_drop = fit_set.filter(pl.col("y") == 0).group_by(pl.col("drop").fill_null("population")).len().sort("drop")
    val_pop = captures.filter((pl.col("split") == PICK) & pl.col("drop").is_null())
    val_benign = val_pop.filter(pl.col("y") == 0)
    info = {
        "fit": FIT,
        "pick": PICK,
        "training_set": TRAINING_SET,
        "frozen": {**{name: f"{col} at loaded" for name, col in c6_models.FROZEN.items()},
                   c6_models.U5_EVENT: "U5's event, the largest score over loaded and last"},
        "models": report,
        "thresholds": u5_fit.thresholds(scored[PICK], c6_models.RISKS),
        "fit_captures": _sides(fit_set) | {"benign_by_drop": dict(by_drop.iter_rows())},
        "val_population": _sides(val_pop) | {
            "benign_tranco": val_benign.filter(pl.col("source") == "tranco").height,
            "benign_list": val_benign.filter(pl.col("source").is_in(list(c6.LISTS))).height},
    }
    return selection, info, scored


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["test"], help="score test with the frozen picks instead of fitting")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--timelines", type=Path, default=ROOT / "data" / "timelines-c6")
    ap.add_argument("--tranco", type=Path, default=u5_fit.TRANCO)
    ap.add_argument("--u5", type=Path, default=ROOT / "runs" / "u5")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "c6")
    args = ap.parse_args(argv)
    models = args.out / "models.pkl"
    if args.split == "test":
        if not args.allow_test:
            sys.exit("refusing --split test without --allow-test: test is held out")
        path = args.out / "select.json"
        if not path.exists():
            sys.exit(f"refusing --split test: {path} does not exist, so no picks are frozen")
        if not models.exists() or sha256(models) != json.loads(path.read_text())["models_sha256"]:
            sys.exit(f"refusing --split test: the SHA-256 of {models} is not {path}'s models_sha256")
        out = args.out / "scores-test.parquet"
        if out.exists():
            sys.exit(f"refusing --split test: {out} exists, and the protocol scores test once")
        with models.open("rb") as f:
            selection: c6_models.Selection = pickle.load(f)
        captures, points = read(args.timelines, ["test"], [FIT, PICK, "test"], tranco_top(args.tranco),
                                selection.u5_event.stage1_run)
        u5_fit.write(scores(selection, points, captures, "test"), out)
        print(f"wrote {out} with the picks of {path}")
        return

    frozen, _ = u6_refit.frozen_u5(args.u5)
    u5_event = frozen.models["event"]
    captures, points = read(args.timelines, [FIT, PICK], [FIT, PICK], tranco_top(args.tranco), u5_event.stage1_run)
    selection, info, scored = fit(captures, points, u5_event)
    args.out.mkdir(parents=True, exist_ok=True)
    with models.open("wb") as f:
        pickle.dump(selection, f, protocol=pickle.HIGHEST_PROTOCOL)
    info |= {"u5_models_sha256": sha256(args.u5 / "models.pkl"), "models_sha256": sha256(models)}
    (args.out / "select.json").write_text(json.dumps(json_safe(info), indent=2, allow_nan=False))
    for split, df in scored.items():
        u5_fit.write(df, args.out / f"scores-{split}.parquet")
    print(json.dumps({k: info[k] for k in ("models", "fit_captures", "val_population")}, indent=2))
    print(f"wrote {models}, {args.out / 'select.json'} and scores-{FIT}.parquet and scores-{PICK}.parquet")


if __name__ == "__main__":
    main()
