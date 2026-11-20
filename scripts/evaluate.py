"""Compare runs on the PhreshPhish benchmarks.

Reads only runs/<model>/scores-{val,test}.parquet, labels and targets from the feature shards, and the benchmark
lists. A row is flagged as phish when its score is above a threshold. Thresholds picked on val show what a deployed
model would do. Thresholds picked on the test benign list compare models at the same test FPR, free of val noise.
Writes runs/<model>/report.json for each run and one comparison across runs to runs/report.md.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import precision_recall_curve

from antiphish.splits import split_val

ROOT = Path(__file__).resolve().parent.parent
VAL_FPRS = (1e-2, 1e-3)
TEST_FPRS = (1e-3, 1e-4)
RECALL = 0.90
BOOTSTRAP = 10_000


def threshold_at_fpr(benign: np.ndarray, fpr: float) -> float:
    """Lowest threshold t at which at most a fraction fpr of benign scores is above t."""
    allowed = int(fpr * len(benign))
    return float(np.sort(benign)[::-1][allowed]) if allowed < len(benign) else -np.inf


def at_threshold(benign: np.ndarray, phish: np.ndarray, t: float) -> dict:
    tp, fp = int((phish > t).sum()), int((benign > t).sum())
    return {"tpr": tp / len(phish), "fpr": fp / len(benign), "precision": tp / (tp + fp) if tp + fp else float("nan")}


def threshold_free(benign: np.ndarray, phish: np.ndarray) -> dict:
    """Average precision, and the best precision at recall >= RECALL."""
    y = np.r_[np.zeros(len(benign)), np.ones(len(phish))]
    precision, recall, _ = precision_recall_curve(y, np.r_[benign, phish])
    return {"ap": float(-np.sum(np.diff(recall) * precision[:-1])), "p_at_r90": float(precision[recall >= RECALL].max())}


def summarize(values: list[float], rng: np.random.Generator) -> dict:
    """Mean and bootstrap CI over the benchmarks where the metric is defined.

    Precision is undefined when a threshold flags nothing. Those benchmarks are left out and counted in n_undefined.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    out = {"n": len(v), "n_undefined": len(values) - len(v)}
    if not len(v):
        return out | {"mean": None, "ci95": [None, None], "std": None, "min": None, "max": None}
    means = v[rng.integers(0, len(v), (BOOTSTRAP, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return out | {"mean": v.mean(), "ci95": [lo, hi], "std": v.std(), "min": v.min(), "max": v.max()}


def json_safe(x):
    """NaN and infinity become null; strict JSON parsers reject bare NaN tokens."""
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def read_list(path: Path) -> list[str]:
    return path.read_text().split()


def load_benchmarks(bench_dir: Path) -> dict[str, list[list[str]]]:
    """Phish lists keyed by base rate. Folder benchmark-005 holds 0.05% base-rate lists; phish.txt is the full set."""
    out = {}
    for folder in sorted(bench_dir.glob("benchmark-*"), key=lambda p: int(p.name.split("-")[1])):
        rate = int(folder.name.split("-")[1]) / 100
        out[f"{rate:g}%"] = [read_list(p) for p in sorted(folder.glob("*.txt"), key=lambda p: int(p.stem))]
    out["full"] = [read_list(bench_dir / "phish.txt")]
    return out


def lookup(scores: dict[str, float], shas: list[str]) -> np.ndarray:
    return np.array([scores[s] for s in shas])


def evaluate_run(run: Path, labels: pl.DataFrame, val_ids: pl.DataFrame, seen_brands, benign, benchmarks) -> dict:
    val_scores = pl.read_parquet(run / "scores-val.parquet")
    if val_scores["sha256"].n_unique() != val_scores.height or set(val_scores["sha256"]) != set(val_ids["sha256"]):
        sys.exit(f"{run}: scores-val.parquet must hold exactly one score per row of the current val split")
    val = val_scores.join(labels, on="sha256", how="left")
    test = dict(pl.read_parquet(run / "scores-test.parquet").select("sha256", "score").iter_rows())
    wanted = set(benign).union(*(shas for lists in benchmarks.values() for shas in lists))
    missing = len(wanted - test.keys())
    if missing:
        sys.exit(f"{run}: {missing} benchmark rows have no test score")

    val_benign = val.filter(pl.col("y") == 0)["score"].to_numpy()
    thresholds = {fpr: threshold_at_fpr(val_benign, fpr) for fpr in VAL_FPRS}
    benign_scores = lookup(test, benign)
    test_thresholds = {fpr: threshold_at_fpr(benign_scores, fpr) for fpr in TEST_FPRS}
    rng = np.random.default_rng(0)

    by_rate = {}
    for rate, lists in benchmarks.items():
        rows = []
        for shas in lists:
            phish = lookup(test, shas)
            row = threshold_free(benign_scores, phish)
            for fpr, t in thresholds.items():
                row |= {f"{k}@{fpr:g}": v for k, v in at_threshold(benign_scores, phish, t).items()}
            for fpr, t in test_thresholds.items():
                row |= {f"{k}@test{fpr:g}": v for k, v in at_threshold(benign_scores, phish, t).items()}
            rows.append(row)
        by_rate[rate] = {"benchmarks": len(lists), "phish_each": len(lists[0])} | {
            k: summarize([r[k] for r in rows], rng) for k in rows[0]
        }

    targets = labels.filter(pl.col("sha256").is_in(benchmarks["full"][0]))
    if targets.height != len(set(benchmarks["full"][0])):
        sys.exit(f"{run}: {len(set(benchmarks['full'][0])) - targets.height} benchmark phish have no label in the features")
    slice_of = pl.when(pl.col("target") == "other").then(pl.lit("other"))
    slice_of = slice_of.when(pl.col("target").is_in(list(seen_brands))).then(pl.lit("seen-brand"))
    targets = targets.with_columns(slice=slice_of.otherwise(pl.lit("unseen-brand")))
    slices = {}
    for name in ("seen-brand", "unseen-brand", "other"):
        phish = lookup(test, targets.filter(pl.col("slice") == name)["sha256"].to_list())
        slices[name] = {"n": len(phish)} | {f"tpr@{fpr:g}": float((phish > t).mean()) for fpr, t in thresholds.items()}
        slices[name] |= {f"tpr@test{fpr:g}": float((phish > t).mean()) for fpr, t in test_thresholds.items()}

    transfer = [
        {
            "val_fpr_target": fpr,
            "threshold": t,
            "val_benign": len(val_benign),
            "val_fpr": float((val_benign > t).mean()),
            "test_fpr": float((benign_scores > t).mean()),
        }
        for fpr, t in thresholds.items()
    ]
    return {
        "run": run.name,
        "val_rows": val.height,
        "benchmark_rows": len(wanted),
        "thresholds": transfer,
        "base_rates": by_rate,
        "slices": slices,
    }


def cell(s: dict) -> str:
    if s["mean"] is None:
        return "undefined"
    if s["n"] == 1:
        return f"{s['mean']:.4f}"
    return f"{s['mean']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]"


def markdown(reports: list[dict]) -> str:
    fprs = [f"{f:g}" for f in VAL_FPRS]
    head = ["base rate", "run", "AP", "AP min-max", "P@R=0.90"] + [f"{m}@{f}" for f in fprs for m in ("TPR", "P")]
    lines = [
        "# Run comparison",
        "",
        "Mean over the benchmarks at each base rate, with a 95% bootstrap interval. TPR@x and P@x use the threshold "
        "picked at val FPR x. P@R=0.90 is the best precision at recall of at least 0.90.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + " --- |" * len(head),
    ]
    for rate in reports[0]["base_rates"]:
        for r in reports:
            b = r["base_rates"][rate]
            cells = [rate, r["run"], cell(b["ap"]), f"{b['ap']['min']:.4f}-{b['ap']['max']:.4f}", cell(b["p_at_r90"])]
            cells += [cell(b[f"{m}@{f}"]) for f in fprs for m in ("tpr", "precision")]
            lines.append("| " + " | ".join(cells) + " |")

    tfprs = [f"{f:g}" for f in TEST_FPRS]
    head = ["base rate", "run"] + [f"{m}@test {f}" for f in tfprs for m in ("TPR", "P")]
    lines += [
        "",
        "## At a fixed test FPR",
        "",
        "The threshold is set on the scores of benign.txt so that the test FPR is x, the same for every run. Use these "
        "columns to compare models. The val-threshold columns above add the noise of picking a threshold on val.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + " --- |" * len(head),
    ]
    for rate in reports[0]["base_rates"]:
        for r in reports:
            b = r["base_rates"][rate]
            lines.append("| " + " | ".join([rate, r["run"]] + [cell(b[f"{m}@test{f}"]) for f in tfprs for m in ("tpr", "precision")]) + " |")

    lines += ["", "## Threshold transfer", "", "| run | val FPR target | val benign | val FPR | test FPR on benign.txt |"]
    lines.append("| --- | --- | --- | --- | --- |")
    for r in reports:
        for t in r["thresholds"]:
            row = [r["run"], f"{t['val_fpr_target']:g}", str(t["val_benign"]), f"{t['val_fpr']:.5f}", f"{t['test_fpr']:.5f}"]
            lines.append("| " + " | ".join(row) + " |")

    keys = [f"tpr@{f}" for f in fprs] + [f"tpr@test{f}" for f in tfprs]
    lines += [
        "",
        "## Brand slices of the full benchmark phish",
        "",
        "TPR@x uses the threshold picked at val FPR x. TPR@test x uses the threshold at test FPR x on benign.txt.",
        "",
        "| run | slice | phish | " + " | ".join(f"TPR@{f}" for f in fprs) + " | " + " | ".join(f"TPR@test {f}" for f in tfprs) + " |",
        "|" + " --- |" * (3 + len(keys)),
    ]
    for r in reports:
        for name, s in r["slices"].items():
            lines.append("| " + " | ".join([r["run"], name, str(s["n"])] + ["undefined" if s[k] is None else f"{s[k]:.4f}" for k in keys]) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "features")
    ap.add_argument("--benchmark", type=Path, default=ROOT / "data" / "raw" / "benchmark")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "report.md")
    args = ap.parse_args(argv)

    columns = ["sha256", "y", "target"]
    train = pl.read_parquet(args.features / "train-*.parquet", columns=[*columns, "date"])
    _, val_ids = split_val(train.select("sha256", "date"))
    train = train.select(columns)
    labels = pl.concat([train, pl.read_parquet(args.features / "test-*.parquet", columns=columns)])
    seen_brands = set(train.filter(pl.col("y") == 1)["target"].drop_nulls().to_list()) - {"other"}
    benign, benchmarks = read_list(args.benchmark / "benign.txt"), load_benchmarks(args.benchmark)

    reports = []
    for run in args.runs:
        report = json_safe(evaluate_run(run, labels, val_ids, seen_brands, benign, benchmarks))
        (run / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        reports.append(report)
    args.out.write_text(markdown(reports))
    print(args.out.read_text())


if __name__ == "__main__":
    main()
