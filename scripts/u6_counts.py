"""U6's refit plus the StaticView counts of each point's snapshot, pre-registered on `test2` for a gate on scam pages
(docs/PLAN.md, U6, "The refit with StaticView counts").

    uv run python scripts/u6_counts.py fit [--out runs/u6/counts] [--refit runs/u6/refit]
    uv run python scripts/u6_counts.py report --split test --allow-test --labels runs/u5/labels-test.tsv
    uv run python scripts/u6_counts.py score --split test2 --allow-test
    uv run python scripts/u6_counts.py report --split test2 --allow-test --labels runs/u6/refit/labels-test2.tsv

`fit` reads the refit's picks from <refit>/select.json and fits its family on its columns plus views.NUMERIC at each
point, on the refit's training set (u6_refit.TRAINING over u6_refit.FIT), with groups over FIT and CALIB as the refit
had them. It sets thresholds at u5.FPRS on CALIB's population benign captures, and writes <out>/models.pkl (the
columns and the estimator), <out>/select.json with the thresholds and the SHA-256 of models.pkl, and
<out>/scores-test.parquet. A scores file holds task_id and `counts`.

`score` scores a later held-out week. `report` joins the scores to the refit's scores file of the same split and
compares COMPARED with scripts/u5_evaluate.py, each model at the thresholds it ships with. With labels it adds the
`scam` and `not` phish sets and the gate's verdict, which is in-sample on CALIB, where the thresholds sit. On test2 both
refuse before the refit's report-test2.json exists, so U6's own gate reads test2 first, and both refuse to overwrite
their output. `score` also refuses when models.pkl is not the file select.json names, and `report` without labels.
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
import u6_refit
from antiphish import timeline, u5, views
from evaluate import PAIRED_BOOTSTRAP, json_safe

ROOT = Path(__file__).resolve().parent.parent
NAME = "counts"
COMPARED = (u5.STAGE1, "u5-event", "refit", NAME)
PAIRS = ((NAME, "refit"), (NAME, u5.STAGE1), ("refit", u5.STAGE1))
# Frozen before any test2 capture was scored (docs/PLAN.md). Each holds on report-test2.json at full precision.
MIN_CREDENTIAL = 30
CREDENTIAL_LOSS = -0.10  # the lower end of counts minus refit on credential captures must sit above this
NOTFOUND_SHARE = 0.005
SHIPPED_FPR = 0.00183


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def with_counts(points: pl.DataFrame, timelines: Path, files: list[str]) -> pl.DataFrame:
    """points with views.NUMERIC of each point's snapshot, in points' row order."""
    counts = pl.concat([pl.read_parquet(timelines / f"{f}.parquet", columns=["sha256", *views.NUMERIC]) for f in files])
    return points.join(counts, on="sha256", how="left", maintain_order="left")


def risk(saved: dict, points: pl.DataFrame) -> pl.DataFrame:
    """task_id and `counts`, the largest score over each capture's `loaded` and `last` points."""
    score = saved["model"].decision_function(u5._matrix(points, saved["columns"]))
    return u5.capture_risk(points["task_id"], score).rename({"risk": NAME})


def scores(saved: dict, points: pl.DataFrame, captures: pl.DataFrame, split: str) -> pl.DataFrame:
    mine = captures.filter(pl.col("split") == split).select("task_id")
    return mine.join(risk(saved, points.join(mine, on="task_id", how="semi")), on="task_id", how="left",
                     maintain_order="left")


def fit(args) -> None:
    refit = json.loads((args.refit / "select.json").read_text())
    run, pick = refit["stage1_run"], refit["models"]["event"]
    columns = [*u5.columns(run, u5.CAPTURE_MODELS["event"], pick["brand"]), *views.NUMERIC]
    splits = [*u6_refit.FIT, u6_refit.CALIB]
    captures, points = u6_refit.read(args, splits, splits)
    points = with_counts(points, args.timelines, splits)
    rows = points.join(captures.filter(u6_refit.TRAINING).select("task_id"), on="task_id", how="semi")
    saved = {"columns": columns,
             "model": u5.estimator(pick["family"], columns).fit(u5._matrix(rows, columns), rows["y"].to_numpy())}
    args.out.mkdir(parents=True, exist_ok=True)
    models = args.out / "models.pkl"
    with models.open("wb") as f:
        pickle.dump(saved, f, protocol=pickle.HIGHEST_PROTOCOL)
    calib = scores(saved, points, captures, u6_refit.CALIB)
    capture = captures.filter(pl.col("split") == u6_refit.CALIB).select(u5_fit.CAPTURE).join(calib, on="task_id")
    select = {
        "fit": list(u6_refit.FIT),
        "calib": u6_refit.CALIB,
        "family": pick["family"],
        "columns": columns,
        "thresholds": u5_fit.thresholds(capture, (NAME,))[NAME],
        "fit_points": rows.height,
        "refit_models_sha256": refit["models_sha256"],
        "models_sha256": sha256(models),
    }
    (args.out / "select.json").write_text(json.dumps(json_safe(select), indent=2, allow_nan=False))
    u5_fit.write(calib, args.out / f"scores-{u6_refit.CALIB}.parquet")
    print(json.dumps({k: select[k] for k in ("thresholds", "fit_points", "models_sha256")}, indent=2))
    print(f"wrote {models}, {args.out / 'select.json'} and {args.out / f'scores-{u6_refit.CALIB}.parquet'}")


def after_u6(args) -> None:
    """Exits on test2 before the refit's report-test2.json exists, so U6's own gate reads test2 first."""
    if args.split == "test2" and not (args.refit / "report-test2.json").exists():
        sys.exit(f"refusing --split test2: {args.refit / 'report-test2.json'} does not exist, and U6's own gate reads "
                 "test2 first")


def score(args) -> None:
    after_u6(args)
    path = args.out / "select.json"
    if not path.exists():
        sys.exit(f"refusing --split {args.split}: {path} does not exist, so no model is frozen")
    if sha256(args.out / "models.pkl") != json.loads(path.read_text())["models_sha256"]:
        sys.exit(f"refusing --split {args.split}: the SHA-256 of {args.out / 'models.pkl'} is not {path}'s")
    out = args.out / f"scores-{args.split}.parquet"
    if out.exists():
        sys.exit(f"refusing --split {args.split}: {out} exists, and the protocol scores {args.split} once")
    with (args.out / "models.pkl").open("rb") as f:
        saved = pickle.load(f)
    captures, points = u6_refit.read(args, [*u6_refit.FIT, u6_refit.CALIB, args.split], [args.split])
    u5_fit.write(scores(saved, with_counts(points, args.timelines, [args.split]), captures, args.split), out)
    print(f"wrote {out} with the model of {path}")


def gate(report: dict) -> dict:
    """The protocol's three checks on a test2 report, each with the numbers it read and whether it holds."""
    sets, at = report["phish_sets"], "0.001"
    scam = sets["scam"].get("paired", {}).get(f"{NAME} - refit", {}).get(at)
    credential = sets["credential"]
    loss = credential["paired"][f"{NAME} - refit"][at] if "paired" in credential else None
    gain = credential["paired"][f"{NAME} - {u5.STAGE1}"][at] if "paired" in credential else None
    notfound = report["benign_slices"]["notfound"]
    flagged = notfound[NAME][f"shipped@{at}"]["benign_above"]
    fpr = sets["feed"]["models"][NAME][f"shipped@{at}"]["fpr"]
    checks = {
        "scam": {"captures": sets["scam"]["phish"], "minus_refit": scam,
                 "holds": scam is not None and scam["ci95"][0] > 0},
        "credential": {"captures": credential["phish"], "minus_refit": loss, "minus_stage1": gain,
                       "holds": credential["phish"] >= MIN_CREDENTIAL and loss is not None
                       and loss["ci95"][0] > CREDENTIAL_LOSS and gain["ci95"][0] > 0},
        "shipped": {"notfound_flagged": flagged, "notfound": notfound["benign"], "population_fpr": fpr,
                    "holds": flagged <= NOTFOUND_SHARE * notfound["benign"] and fpr <= SHIPPED_FPR},
    }
    return {"verified": all(c["holds"] for c in checks.values()), "checks": checks}


def report(args) -> None:
    after_u6(args)
    if args.split == "test2" and not args.labels:
        sys.exit("refusing --split test2 without --labels: the gate reads the hand labels")
    if args.split != u6_refit.CALIB and (args.out / f"report-{args.split}.json").exists():
        sys.exit(f"refusing --split {args.split}: {args.out / f'report-{args.split}.json'} exists, and the protocol "
                 f"reports {args.split} once")
    refit = pl.read_parquet(args.refit / f"scores-{args.split}.parquet")
    scored = refit.join(pl.read_parquet(args.out / f"scores-{args.split}.parquet"), on="task_id", how="left",
                        maintain_order="left")
    if scored[NAME].null_count():
        sys.exit(f"{scored[NAME].null_count()} captures of the refit's {args.split} scores have no {NAME} score")
    shipped = json.loads((args.u5 / "select.json").read_text())["thresholds"]
    thresholds = {u5.STAGE1: shipped[u5.STAGE1], "u5-event": shipped["event"],
                  "refit": json.loads((args.refit / "select.json").read_text())["thresholds"]["event"],
                  NAME: json.loads((args.out / "select.json").read_text())["thresholds"]}
    labels = u5_evaluate.read_labels(args.labels) if args.labels else None
    out = u5_evaluate.evaluate(scored, thresholds, labels, models=COMPARED, pairs=PAIRS)
    if labels is not None:
        pop = scored.filter(pl.col("drop").is_null())
        fixed = {kind: {m: {fpr: ts[m][f"{fpr:g}"] for fpr in u5.FPRS} for m in COMPARED}
                 for kind, ts in out["thresholds"].items()}
        for label in ("scam", "not"):
            phish = pop.filter((pl.col("y") == 1) & pl.col("task_id").is_in(
                labels.filter(pl.col("label") == label)["task_id"].implode()))
            out["phish_sets"][label] = json_safe(u5_evaluate._phish_set(
                pop.filter(pl.col("y") == 0), phish, fixed, PAIRED_BOOTSTRAP, COMPARED, PAIRS))
        out["gate"] = gate(out)
    (args.out / f"report-{args.split}.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    md = u5_evaluate.markdown(out, f"U6's refit with StaticView counts on capture {args.split}")
    if "gate" in out:
        md += "\n## Gate\n\n" + "\n".join(f"- {name}: {'holds' if c['holds'] else 'fails'}"
                                          for name, c in out["gate"]["checks"].items())
        md += f"\n\nVerified: {out['gate']['verified']}\n"
    (args.out / f"report-{args.split}.md").write_text(md)
    print(md)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=ROOT / "runs" / "u6" / "counts")
    common.add_argument("--refit", type=Path, default=ROOT / "runs" / "u6" / "refit")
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
    r.add_argument("--split", required=True, choices=[u6_refit.CALIB, "test2"])
    r.add_argument("--labels", type=Path, help="tab-separated task_id and label, with a header")
    args = ap.parse_args(argv)
    if args.cmd != "fit" and args.split in timeline.HELD_OUT and not args.allow_test:
        sys.exit(f"refusing --split {args.split} without --allow-test: {args.split} is held out")
    {"fit": fit, "score": score, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
