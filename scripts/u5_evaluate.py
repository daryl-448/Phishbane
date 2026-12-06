"""Report U5's four models on one split's capture risks (docs/PLAN.md, U5, Protocol, Metrics and Slices).

    uv run python scripts/u5_evaluate.py --split val [--labels labels.tsv] [--runs runs/u5]

Reads <runs>/scores-<split>.parquet and the val thresholds in <runs>/select.json, both from scripts/u5_fit.py. The
benign side is the split's population benign captures. The phish side is every population phish by feed label
(`feed`). With --labels, a tab-separated file of task_id and label (one of LABELS) adds the population phish labelled
credential (`credential`) and the bound with unsure counted as credential (`credential_or_unsure`). Unsure counted as
not gives the `credential` number, because a page labelled not leaves the phish side and the benign side reads no
hand labels.

For each model and each FPR in u5.FPRS, the threshold is set on this split's benign captures by
evaluate.threshold_at_fpr: a capture is flagged when its risk is strictly above it, and at most that fraction of
benign captures is. The report gives the TPR with a 95% interval, the achieved FPR, and the benign captures and site
groups above the threshold, then the same at the shipped threshold held fixed, select.json's from val. The TPR
intervals and the paired differences (PAIRS) come from PAIRED_BOOTSTRAP replicates that draw benign site groups and
phish kit groups with replacement and recompute every model's threshold in each. Slice rates have Wilson intervals at
both thresholds. The benign slices count the benign captures above each threshold among not-found pages, the other
pages the population filter dropped, and population pages under SHORT_HTML characters.

evaluate() takes other models and pairs, with the thresholds they ship with; scripts/u6_refit.py reports with it.

Writes <runs>/report-<split>.json and <runs>/report-<split>.md. A split in timeline.HELD_OUT needs --allow-test.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from antiphish import timeline
from antiphish.u5 import FPRS, MODELS
from evaluate import PAIRED_BOOTSTRAP, json_safe, share, threshold_at_fpr

ROOT = Path(__file__).resolve().parent.parent
PAIRS = (("event", "static-timeline"), ("static-timeline", "static-at-load"), ("event", "stage1-at-load"))
LABELS = ("credential", "scam", "not", "unsure")
SHORT_HTML = 11_000  # html_length rests on a gap in PhreshPhish's benign set below this (U3)
PHISH_SLICES = {
    "credential_field": pl.col("cred_visible"),
    "no_credential_field": ~pl.col("cred_visible"),
    "unseen_kit": pl.col("unseen"),
    "phreshphish_kit": pl.col("phreshphish_kit"),
    "under_11000": pl.col("html_length") < SHORT_HTML,
}


def bootstrap(benign: dict[str, np.ndarray], benign_groups: np.ndarray, phish: dict[str, np.ndarray],
              phish_groups: np.ndarray, replicates: int = PAIRED_BOOTSTRAP, seed: int = 0) -> dict[str, np.ndarray]:
    """Each model's TPR at each of FPRS in each replicate, a (replicates, len(FPRS)) array per model.

    A replicate draws benign site groups and phish kit groups with replacement, the same draws for every model, and
    counts each capture as often as its group was drawn. Each model's threshold is set on its drawn benign risks with
    threshold_at_fpr, so a replicate's threshold moves with the benign groups it drew."""
    b_codes, p_codes = (np.unique(g, return_inverse=True)[1] for g in (benign_groups, phish_groups))
    nb, npg = b_codes.max() + 1, p_codes.max() + 1
    out = {m: np.empty((replicates, len(FPRS))) for m in benign}
    rng = np.random.default_rng(seed)
    for i in range(replicates):
        wb = np.bincount(rng.integers(0, nb, nb), minlength=nb)[b_codes]
        wp = np.bincount(rng.integers(0, npg, npg), minlength=npg)[p_codes]
        for m in benign:
            drawn = np.repeat(benign[m], wb)
            out[m][i] = [wp @ (phish[m] > threshold_at_fpr(drawn, fpr)) / wp.sum() for fpr in FPRS]
    return out


def _above(risk: np.ndarray, groups: np.ndarray, t: float) -> dict:
    hit = risk > t
    return {"fpr": float(hit.mean()) if len(hit) else None, "benign_above": int(hit.sum()),
            "groups_above": len(set(groups[hit]))}


def _phish_set(benign: pl.DataFrame, phish: pl.DataFrame, thresholds: dict, replicates: int, models: tuple[str, ...],
               pairs: tuple[tuple[str, str], ...]) -> dict:
    """TPR, achieved FPR and benign counts per model and threshold, the paired differences, and the phish slices."""
    out = {"phish": phish.height, "kit_groups": phish["group"].n_unique()}
    if not phish.height:
        return out
    b, p = ({m: df[m].to_numpy() for m in models} for df in (benign, phish))
    b_groups = benign["group"].to_numpy()
    reps = bootstrap(b, b_groups, p, phish["group"].to_numpy(), replicates)
    out["models"] = {m: {} for m in models}
    for m in models:
        for kind, ts in thresholds.items():
            for j, fpr in enumerate(FPRS):
                t = ts[m][fpr]
                entry = {"threshold": t, "tpr": float((p[m] > t).mean()), **_above(b[m], b_groups, t)}
                if kind == "fixed":
                    entry["tpr_ci95"] = np.percentile(reps[m][:, j], [2.5, 97.5]).tolist()
                out["models"][m][f"{kind}@{fpr:g}"] = entry
    out["paired"] = {
        f"{a} - {z}": {
            f"{fpr:g}": {
                "diff": out["models"][a][f"fixed@{fpr:g}"]["tpr"] - out["models"][z][f"fixed@{fpr:g}"]["tpr"],
                "ci95": np.percentile(reps[a][:, j] - reps[z][:, j], [2.5, 97.5]).tolist(),
            }
            for j, fpr in enumerate(FPRS)
        }
        for a, z in pairs
    }
    slices = {f"feed:{s}": pl.col("source") == s for s in sorted(phish["source"].unique())} | PHISH_SLICES
    out["slices"] = {}
    for name, where in slices.items():
        rows = phish.filter(where)
        out["slices"][name] = {"phish": rows.height} | {
            m: {f"{kind}@{fpr:g}": share(rows[m].to_numpy() > ts[m][fpr]) for kind, ts in thresholds.items() for fpr in FPRS}
            for m in models
        }
    return out


def read_labels(path: Path) -> pl.DataFrame:
    labels = pl.read_csv(path, separator="\t", schema={"task_id": pl.String, "label": pl.String})
    if bad := set(labels["label"].to_list()) - set(LABELS):
        sys.exit(f"{path}: labels {sorted(map(str, bad))} are not in {LABELS}")
    if labels["task_id"].n_unique() != labels.height:
        sys.exit(f"{path}: a task_id has more than one label")
    return labels


def evaluate(scores: pl.DataFrame, shipped: dict, labels: pl.DataFrame | None = None,
             replicates: int = PAIRED_BOOTSTRAP, models: tuple[str, ...] = MODELS,
             pairs: tuple[tuple[str, str], ...] = PAIRS) -> dict:
    """The report of one split on the risk columns models. shipped holds each model's thresholds in the shape of
    select.json's `thresholds`."""
    pop = scores.filter(pl.col("drop").is_null())
    benign = pop.filter(pl.col("y") == 0)
    thresholds = {
        "fixed": {m: {fpr: threshold_at_fpr(benign[m].to_numpy(), fpr) for fpr in FPRS} for m in models},
        "shipped": {m: {fpr: shipped[m][f"{fpr:g}"]["threshold"] for fpr in FPRS} for m in models},
    }
    sets = {"feed": pop.filter(pl.col("y") == 1)}
    dropped = scores.filter(pl.col("drop").is_not_null()).group_by("y", "drop").len().sort("y", "drop")
    report = {"models": list(models), "benign": benign.height, "site_groups": benign["group"].n_unique(),
              "dropped": {f"{('benign', 'phish')[y]}:{d}": n for y, d, n in dropped.iter_rows()}}
    if labels is not None:
        known = labels.join(scores.select("task_id", "y", "drop"), on="task_id", how="left")
        if known.filter(pl.col("y") == 0).height:
            sys.exit("the labels name benign captures; they label phish only")
        where = pl.when(pl.col("y").is_null()).then(pl.lit("unscored")).when(pl.col("drop").is_null()).then(
            pl.lit("population")).otherwise(pl.lit("dropped"))
        report["labels"] = {f"{w}:{label}": n for w, label, n in
                            known.group_by(where.alias("w"), "label").len().sort("w", "label").iter_rows()}
        for name, wanted in [("credential", ["credential"]), ("credential_or_unsure", ["credential", "unsure"])]:
            ids = labels.filter(pl.col("label").is_in(wanted))["task_id"]
            sets[name] = sets["feed"].filter(pl.col("task_id").is_in(ids.implode()))
    report["thresholds"] = {kind: {m: {f"{fpr:g}": t for fpr, t in ts[m].items()} for m in models}
                            for kind, ts in thresholds.items()}
    all_benign = scores.filter(pl.col("y") == 0)
    benign_slices = {
        "notfound": all_benign.filter(pl.col("kind") == "notfound"),
        "dropped": all_benign.filter(pl.col("drop").is_not_null() & (pl.col("kind") != "notfound")),
        "under_11000": benign.filter(pl.col("html_length") < SHORT_HTML),
    }
    report["benign_slices"] = {
        name: {"benign": rows.height, "site_groups": rows["group"].n_unique()} | {
            m: {f"{kind}@{fpr:g}": _above(rows[m].to_numpy(), rows["group"].to_numpy(), ts[m][fpr])
                for kind, ts in thresholds.items() for fpr in FPRS}
            for m in models
        }
        for name, rows in benign_slices.items()
    }
    low = FPRS[0]
    report[f"flagged_benign@{low:g}"] = sorted(benign.filter(pl.any_horizontal(
        pl.col(m) > thresholds["fixed"][m][low] for m in models))["task_id"].to_list())
    report["phish_sets"] = {name: _phish_set(benign, phish, thresholds, replicates, models, pairs)
                            for name, phish in sets.items()}
    return json_safe(report)


def _ci(x: dict) -> str:
    return f"{x['tpr']:.3f} [{x['tpr_ci95'][0]:.3f}, {x['tpr_ci95'][1]:.3f}]"


def markdown(report: dict, title: str) -> str:
    fprs = [f"{f:g}" for f in FPRS]
    models = report["models"]
    lines = [f"# {title}", "",
             f"{report['benign']} population benign captures in {report['site_groups']} site groups set each "
             "threshold. TPR intervals and differences come from a bootstrap over benign site groups and phish kit "
             "groups that resets the threshold in each replicate. Above: benign captures (site groups) above the "
             "threshold. Shipped: the threshold the model ships with, held fixed.", ""]
    for name, s in report["phish_sets"].items():
        lines += [f"## Phish: {name} ({s['phish']} captures, {s['kit_groups']} kit groups)", ""]
        if "models" not in s:
            continue
        head = ["model"] + [f"{h}@{f}" for f in fprs for h in ("TPR", "FPR", "above")] + [f"shipped {f}: TPR, FPR" for f in fprs]
        lines += ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
        for m, r in s["models"].items():
            cells = [m]
            for f in fprs:
                x = r[f"fixed@{f}"]
                cells += [_ci(x), f"{x['fpr']:.5f}", f"{x['benign_above']} ({x['groups_above']})"]
            cells += [f"{r[f'shipped@{f}']['tpr']:.3f}, {r[f'shipped@{f}']['fpr']:.5f}" for f in fprs]
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "| difference | " + " | ".join(f"TPR@{f}" for f in fprs) + " |", "|" + " --- |" * (1 + len(fprs))]
        for pair, d in s["paired"].items():
            lines.append(f"| {pair} | " + " | ".join(
                f"{d[f]['diff']:+.3f} [{d[f]['ci95'][0]:+.3f}, {d[f]['ci95'][1]:+.3f}]" for f in fprs) + " |")
        lines += ["", "| slice | phish | " + " | ".join(f"{m} TPR@{'/'.join(fprs)}" for m in models) + " |",
                  "|" + " --- |" * (2 + len(models))]
        for slice_, r in s["slices"].items():
            rates = ["/".join("-" if r[m][f"fixed@{f}"]["rate"] is None else f"{r[m][f'fixed@{f}']['rate']:.3f}"
                              for f in fprs) for m in models]
            lines.append(f"| {slice_} | {r['phish']} | " + " | ".join(rates) + " |")
        lines.append("")
    lines += ["## Benign slices at the population thresholds", "",
              "| slice | benign (groups) | " + " | ".join(f"{m} above@{'/'.join(fprs)}" for m in models) + " |",
              "|" + " --- |" * (2 + len(models))]
    for slice_, r in report["benign_slices"].items():
        counts = ["/".join(str(r[m][f"fixed@{f}"]["benign_above"]) for f in fprs) for m in models]
        lines.append(f"| {slice_} | {r['benign']} ({r['site_groups']}) | " + " | ".join(counts) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=list(timeline.SPLITS))
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "u5")
    ap.add_argument("--labels", type=Path, help="tab-separated task_id and label, with a header")
    args = ap.parse_args(argv)
    if args.split in timeline.HELD_OUT and not args.allow_test:
        sys.exit(f"refusing --split {args.split} without --allow-test: {args.split} is held out")

    select = json.loads((args.runs / "select.json").read_text())
    scores = pl.read_parquet(args.runs / f"scores-{args.split}.parquet")
    report = evaluate(scores, select["thresholds"], read_labels(args.labels) if args.labels else None)
    (args.runs / f"report-{args.split}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    md = markdown(report, f"U5 on capture {args.split}")
    (args.runs / f"report-{args.split}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
