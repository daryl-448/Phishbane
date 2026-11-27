"""Score the development parts of the imported crypto scam datasets with the saved stage-1 models (C2).

Reads data/crypto/pages.parquet without its html, the StaticView rows of the imported pages in
data/crypto/features.parquet, data/models/<run>.pkl, and runs/<run>/scores-val.parquet with the val labels of the
PhreshPhish train shards. Scores only the kept pages of the development parts, part dev with a null drop. A page is
flagged when its score is above the run's val threshold for a val FPR in evaluate.VAL_FPRS, as in scripts/evaluate.py.
Writes runs/crypto_zs/<run>/scores-dev.parquet, runs/crypto_zs/report.md and runs/crypto_zs/report.json, and prints
the go or no-go verdict for C3.
"""

import argparse
import json
import pickle
import sys
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

from antiphish.splits import split_val
from antiphish.views import THREATS
from evaluate import VAL_FPRS, interval, json_safe, share, threshold_at_fpr
from train_stage1 import scores

ROOT = Path(__file__).resolve().parent.parent
RUNS = ("url_html", "url_html_dom_trees")
DATASETS = ("scamferret", "scamweb")
ARCHIVES = ("live", "wayback")
ASKS = ("wallet_secret", "password", "neither")
SCAM_THREATS = tuple(t for t in THREATS if t != "none")
SIDES = {"scam": 1, "legit": 0}
PAGE_COLUMNS = ["sha256", "dataset", "part", "category", "label", "archive", "ask", "drop"]
GO_FPR = 1e-3
GO_MIN_PAGES = 30
GO_MISS = Fraction(1, 3)


class Slice(NamedTuple):
    """The scored pages of one side and dataset whose column `by` holds `value`."""

    side: str
    dataset: str
    by: str
    value: str | bool

    @property
    def where(self) -> pl.Expr:
        return (pl.col("y") == SIDES[self.side]) & (pl.col("dataset") == self.dataset) & (pl.col(self.by) == self.value)


def slices(pages: pl.DataFrame) -> list[Slice]:
    """Every slice the report lists, in report order. Categories come from all rows of pages.parquet, so a category
    whose development pages were all dropped still gets a row, with n = 0."""

    def categories(label: str):
        return pages.filter(pl.col("label") == label).select("dataset", "category").unique().sort(pl.all()).iter_rows()

    return [
        *(Slice("scam", d, "category", c) for d, c in categories("phish")),
        *(Slice("scam", d, "threat", t) for d in DATASETS for t in SCAM_THREATS),
        *(Slice("scam", "scamweb", "archive", a) for a in ARCHIVES),
        *(Slice("scam", d, "ask", a) for d in DATASETS for a in ASKS),
        *(Slice("legit", d, "category", c) for d, c in categories("benign")),
        *(Slice("legit", d, "crypto", True) for d in DATASETS),
    ]


def val_thresholds(val_scores: pl.DataFrame, val: pl.DataFrame) -> dict[str, dict]:
    """The threshold at each of VAL_FPRS on the val benign scores, as scripts/evaluate.py sets it, keyed by the FPR."""
    if val_scores["sha256"].n_unique() != val_scores.height or set(val_scores["sha256"]) != set(val["sha256"]):
        sys.exit("scores-val.parquet must hold exactly one score per row of the current val split")
    benign = val_scores.join(val, on="sha256").filter(pl.col("y") == 0)["score"].to_numpy()
    out = {}
    for fpr in VAL_FPRS:
        t = threshold_at_fpr(benign, fpr)
        out[f"{fpr:g}"] = {"threshold": t, "val_benign": len(benign), "val_fpr": float((benign > t).mean())}
    return out


def dev_rows(pages: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    """The kept development pages joined with their StaticView rows."""
    for name, df in (("pages", pages), ("features", features)):
        if df["sha256"].n_unique() != df.height:
            sys.exit(f"{name}: want one row per sha256")
    kept = pages.filter((pl.col("part") == "dev") & pl.col("drop").is_null())
    rows = kept.join(features, on="sha256")
    if rows.height != kept.height:
        sys.exit(f"features: {kept.height - rows.height} kept development pages have no StaticView row")
    if mislabeled := rows.filter(pl.col("y") != (pl.col("label") == "phish").cast(pl.Int8)).height:
        sys.exit(f"features: {mislabeled} pages have a y that disagrees with their label in pages")
    return rows


def flagged(score: np.ndarray, threshold: float) -> dict:
    """The k pages scored above threshold, with their share and its Wilson interval."""
    flags = score > threshold
    return {"k": int(flags.sum())} | share(flags)


def go_no_go(records: list[dict]) -> dict:
    """C3 starts (go) when either run misses at least GO_MISS of one (dataset, threat) row's scam pages at the val
    threshold for FPR GO_FPR. A row counts when its threat is not unknown and it holds at least GO_MIN_PAGES pages.
    Returns the verdict and every counted row, with each run's miss rate and whether the row meets the bar."""
    key, rows = f"{GO_FPR:g}", []
    for r in records:
        if r["side"] != "scam" or r["by"] != "threat" or r["value"] == "unknown" or r["n"] < GO_MIN_PAGES:
            continue
        misses = {run: Fraction(r["n"] - counts[key]["k"], r["n"]) for run, counts in r["runs"].items()}
        rows.append(
            {
                "dataset": r["dataset"],
                "threat": r["value"],
                "n": r["n"],
                "miss": {run: float(m) for run, m in misses.items()},
                "meets": any(m >= GO_MISS for m in misses.values()),
            }
        )
    return {"verdict": "go" if any(row["meets"] for row in rows) else "no-go", "rows": rows}


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows]]


def count_cell(c: dict) -> str:
    return interval(c) if c["rate"] is None else f"{c['k']}, {interval(c)}"


def go_section(go: dict, runs: list[str]) -> list[str]:
    lines = [
        "## Go or no-go for C3",
        "",
        f"**{go['verdict']}.** C3 starts when, at the val threshold for FPR {GO_FPR:g}, either run misses at least "
        f"{GO_MISS} of the scam pages of one (dataset, threat) row whose threat is not unknown and that holds at least "
        f"{GO_MIN_PAGES} pages.",
        "",
    ]
    if not go["rows"]:
        return lines + [f"No (dataset, threat) row has a threat other than unknown and at least {GO_MIN_PAGES} pages."]
    head = ["dataset", "threat", "pages", *(f"miss {run}" for run in runs), f"misses >= {GO_MISS}"]
    rows = [
        [r["dataset"], r["threat"], r["n"], *(f"{r['miss'][run]:.4f}" for run in runs), "yes" if r["meets"] else "no"]
        for r in go["rows"]
    ]
    return lines + ["The rows that decide it:", "", *table(head, rows)]


def markdown(report: dict) -> str:
    runs, fprs = report["runs"], [f"{f:g}" for f in VAL_FPRS]
    keys = [(run, f) for run in runs for f in fprs]
    lines = [
        "# Unchanged stage 1 on the crypto scam datasets (C2)",
        "",
        "Scores the kept pages of each dataset's development part with the refit stage-1 models. A page is flagged "
        "when its score is above the run's val threshold for FPR x. Each cell gives the pages flagged, then their "
        "share with a 95% Wilson interval. A slice with no pages is undefined.",
        "",
        "## Val thresholds",
        "",
    ]
    thresholds = [
        [run, f, f"{t['threshold']:.4f}", t["val_benign"], f"{t['val_fpr']:.5f}"]
        for run in runs
        for f, t in report["thresholds"][run].items()
    ]
    lines += table(["run", "val FPR target", "threshold", "val benign", "val FPR"], thresholds)
    lines += ["", "## Pages by drop reason", "", "Every row of pages.parquet. A kept page has no drop reason.", ""]
    head = ["dataset", "part", "category", "drop", "pages"]
    lines += table(head, [[d[k] for k in head] for d in report["drops"]])
    for side, title in (("scam", "Scam pages caught"), ("legit", "Legitimate pages flagged")):
        rows = [
            [s["dataset"], s["by"] if s["value"] is True else f"{s['by']}={s['value']}", s["n"]]
            + [count_cell(s["runs"][run][f]) for run, f in keys]
            for s in report["slices"]
            if s["side"] == side
        ]
        head = ["dataset", "slice", "pages", *(f"{run} @{f}" for run, f in keys)]
        lines += ["", f"## {title}", "", *table(head, rows)]
    return "\n".join(lines + [""] + go_section(report["go"], runs)) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pages", type=Path, default=ROOT / "data" / "crypto" / "pages.parquet")
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "crypto" / "features.parquet")
    ap.add_argument("--train-features", type=Path, default=ROOT / "data" / "features", help="for the val labels")
    ap.add_argument("--models", type=Path, default=ROOT / "data" / "models")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs", help="folder of runs/<run>/scores-val.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "crypto_zs")
    args = ap.parse_args(argv)

    pages = pl.read_parquet(args.pages, columns=PAGE_COLUMNS)
    rows = dev_rows(pages, pl.read_parquet(args.features))
    _, val = split_val(pl.read_parquet(args.train_features / "train-*.parquet", columns=["sha256", "y", "date"]))
    thresholds = {}
    for run in RUNS:
        thresholds[run] = val_thresholds(pl.read_parquet(args.runs / run / "scores-val.parquet"), val)
        model = pickle.loads((args.models / f"{run}.pkl").read_bytes())
        run_scores = scores(model, rows)
        (args.out / run).mkdir(parents=True, exist_ok=True)
        run_scores.write_parquet(args.out / run / "scores-dev.parquet")
        rows = rows.with_columns(run_scores["score"].alias(run))

    records = []
    for s in slices(pages):
        r = rows.filter(s.where)
        counts = {
            run: {f: flagged(r[run].to_numpy(), t["threshold"]) for f, t in ts.items()}
            for run, ts in thresholds.items()
        }
        records.append(s._asdict() | {"n": r.height, "runs": counts})
    drops = pages.group_by("dataset", "part", "category", pl.col("drop").fill_null("kept")).len("pages")
    report = json_safe(
        {
            "runs": list(RUNS),
            "scored_pages": rows.height,
            "thresholds": thresholds,
            "drops": drops.sort("dataset", "part", "category", "drop").to_dicts(),
            "slices": records,
            "go": go_no_go(records),
        }
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (args.out / "report.md").write_text(markdown(report))
    print("\n".join(go_section(report["go"], report["runs"])))
    print(f"\nwrote {args.out / 'report.md'} and {args.out / 'report.json'}")


if __name__ == "__main__":
    main()
