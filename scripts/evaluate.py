"""Compare runs on the PhreshPhish benchmarks.

Reads only runs/<model>/scores-{val,test}.parquet, labels and targets from the feature shards, the benchmark lists,
and the crypto tags that scripts/crypto_tags.py writes. A row is flagged as phish when its score is above a threshold.
Thresholds picked on val show what a deployed model would do. Thresholds picked on the test benign list compare models
at the same test FPR, free of val noise. Writes runs/<model>/report.json for each run and one comparison across runs
to runs/report.md.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import precision_recall_curve

from antiphish.splits import split_val
from capture_review import wilson

ROOT = Path(__file__).resolve().parent.parent
VAL_FPRS = (1e-2, 1e-3)
TEST_FPRS = (1e-3, 1e-4)
RECALL = 0.90
BOOTSTRAP = 10_000
PAIRED_BOOTSTRAP = 2_000
CRYPTO_SLICES = ("crypto", "crypto/wallet_secret", "crypto/password", "crypto/neither", "not-crypto")
CRYPTO_SEED = 1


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


def paired_differences(scores: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], ref: str, rate: str) -> dict:
    """Each run minus ref, with a 95% interval from PAIRED_BOOTSTRAP paired bootstrap replicates.

    scores maps a run to its benign.txt scores, its phish.txt scores, and a lists-by-pages matrix of the phish lists at
    base rate `rate`, with rows in the same order for every run. A replicate draws benign pages, phish pages and lists
    with replacement, the same draws for every run. TPR at each test FPR is on phish.txt, with the threshold set on the
    run's own resampled benign scores by threshold_at_fpr. AP is the mean over the drawn lists. For each phish page it
    counts the list's phish and benign pages scored at or above it, which handles ties the way threshold_free does.
    """
    prepared = {}
    for name, (benign, phish, lists) in scores.items():
        order = np.argsort(benign)
        phish_at_or_above = (lists[:, None, :] >= lists[:, :, None]).sum(axis=2)
        prepared[name] = (benign[order], order, phish, lists, phish_at_or_above)

    def stats(name: str, w_benign: np.ndarray, w_phish: np.ndarray, w_lists: np.ndarray) -> np.ndarray:
        """TPR at each test FPR, then AP, with each benign page, phish page and list counted as often as its weight."""
        benign_sorted, order, phish, lists, phish_at_or_above = prepared[name]
        benign = np.repeat(benign_sorted, w_benign[order])
        tprs = [w_phish @ (phish > threshold_at_fpr(benign, fpr)) / len(phish) for fpr in TEST_FPRS]
        benign_at_or_above = len(benign) - np.searchsorted(benign, lists, side="left")
        ap = w_lists @ (phish_at_or_above / (phish_at_or_above + benign_at_or_above)).mean(axis=1) / len(lists)
        return np.array([*tprs, ap])

    sizes = [len(a) for a in scores[ref]]
    point = {name: stats(name, *(np.ones(n, dtype=int) for n in sizes)) for name in scores}
    replicates = {name: np.empty((PAIRED_BOOTSTRAP, len(TEST_FPRS) + 1)) for name in scores}
    rng = np.random.default_rng(0)
    for i in range(PAIRED_BOOTSTRAP):
        weights = [np.bincount(rng.integers(0, n, n), minlength=n) for n in sizes]
        for name in scores:
            replicates[name][i] = stats(name, *weights)

    keys = [f"tpr@test{fpr:g}" for fpr in TEST_FPRS] + [f"ap@{rate}"]
    out = {}
    for name in scores:
        if name == ref:
            continue
        diff = point[name] - point[ref]
        lo, hi = np.percentile(replicates[name] - replicates[ref], [2.5, 97.5], axis=0)
        out[name] = {"ref": ref, "replicates": PAIRED_BOOTSTRAP} | {
            k: {"diff": diff[j], "ci95": [lo[j], hi[j]]} for j, k in enumerate(keys)
        }
    return out


def crypto_bootstrap(benign: np.ndarray, slices: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The 2.5 and 97.5 percentiles of each slice's TPR at each test FPR, over PAIRED_BOOTSTRAP replicates.

    A replicate draws benign.txt pages with replacement, sets each threshold on the drawn scores with threshold_at_fpr,
    and draws each slice's phish pages with replacement. Every slice of a replicate shares its benign draw. The
    generator has its own seed, so the draws of evaluate_run's other intervals are unchanged. An empty slice gets NaN.
    """
    order = np.argsort(benign)
    benign_sorted = benign[order]
    replicates = {name: np.full((PAIRED_BOOTSTRAP, len(TEST_FPRS)), np.nan) for name in slices}
    rng = np.random.default_rng(CRYPTO_SEED)
    for i in range(PAIRED_BOOTSTRAP):
        weights = np.bincount(rng.integers(0, len(benign), len(benign)), minlength=len(benign))
        drawn = np.repeat(benign_sorted, weights[order])
        thresholds = [threshold_at_fpr(drawn, fpr) for fpr in TEST_FPRS]
        for name, phish in slices.items():
            if len(phish):
                w = np.bincount(rng.integers(0, len(phish), len(phish)), minlength=len(phish))
                replicates[name][i] = [w @ (phish > t) / len(phish) for t in thresholds]
    return {name: np.percentile(r, [2.5, 97.5], axis=0) for name, r in replicates.items()}


def share(flags: np.ndarray, ci95=None) -> dict:
    """The share of pages flagged, with ci95 as its 95% interval, or Wilson's when ci95 is None. Null for no pages.

    Wilson's bounds can land a rounding step outside [0, 1], as wilson(5, 5) does, so both bounds are clipped.
    """
    if not len(flags):
        return {"rate": None, "ci95": [None, None]}
    lo, hi = wilson(int(flags.sum()), len(flags)) if ci95 is None else ci95
    return {"rate": float(flags.mean()), "ci95": [max(0.0, lo), min(1.0, hi)]}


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


def read_test_scores(run: Path) -> dict[str, float]:
    return dict(pl.read_parquet(run / "scores-test.parquet").select("sha256", "score").iter_rows())


def crypto_pages(path: Path, benign: list[str], phish: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    """The phish.txt pages of each of CRYPTO_SLICES, and the benign.txt pages tagged crypto, from the tags at path."""
    if not path.exists():
        sys.exit(f"{path} is missing: write it with scripts/crypto_tags.py")
    tags = pl.read_parquet(path)
    if tags["sha256"].n_unique() != tags.height or tags["crypto"].null_count():
        sys.exit(f"{path}: want one non-null crypto tag per sha256, rerun scripts/crypto_tags.py")
    crypto, ask = dict(tags.select("sha256", "crypto").iter_rows()), dict(tags.select("sha256", "ask").iter_rows())
    if untagged := len({*benign, *phish} - crypto.keys()):
        sys.exit(f"{path}: {untagged} benchmark rows have no crypto tag, rerun scripts/crypto_tags.py")
    asks = {name.removeprefix("crypto/") for name in CRYPTO_SLICES if name.startswith("crypto/")}
    if unasked := sum(crypto[sha] and ask[sha] not in asks for sha in phish):
        sys.exit(f"{path}: {unasked} crypto phish have no ask in {sorted(asks)}, rerun scripts/crypto_tags.py")
    slices = {name: [] for name in CRYPTO_SLICES}
    for sha in phish:
        for name in ("crypto", f"crypto/{ask[sha]}") if crypto[sha] else ("not-crypto",):
            slices[name].append(sha)
    return slices, [sha for sha in benign if crypto[sha]]


def evaluate_run(
    run: Path, labels: pl.DataFrame, val_ids: pl.DataFrame, seen_brands, benign, benchmarks, crypto_slices, crypto_benign
) -> dict:
    val_scores = pl.read_parquet(run / "scores-val.parquet")
    if val_scores["sha256"].n_unique() != val_scores.height or set(val_scores["sha256"]) != set(val_ids["sha256"]):
        sys.exit(f"{run}: scores-val.parquet must hold exactly one score per row of the current val split")
    val = val_scores.join(labels, on="sha256", how="left")
    test = read_test_scores(run)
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

    crypto_phish = {name: lookup(test, shas) for name, shas in crypto_slices.items()}
    intervals = crypto_bootstrap(benign_scores, crypto_phish)
    crypto = {}
    for name, phish in crypto_phish.items():
        crypto[name] = {"n": len(phish)} | {f"tpr@{fpr:g}": share(phish > t) for fpr, t in thresholds.items()}
        crypto[name] |= {
            f"tpr@test{fpr:g}": share(phish > t, intervals[name][:, j]) for j, (fpr, t) in enumerate(test_thresholds.items())
        }
    crypto_benign_scores = lookup(test, crypto_benign)
    crypto_benign_rates = {"n": len(crypto_benign_scores)} | {
        f"fpr@{fpr:g}": {"flagged": int((crypto_benign_scores > t).sum())} | share(crypto_benign_scores > t)
        for fpr, t in thresholds.items()
    }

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
        "crypto_slices": crypto,
        "crypto_benign": crypto_benign_rates,
    }


def cell(s: dict) -> str:
    if s["mean"] is None:
        return "undefined"
    if s["n"] == 1:
        return f"{s['mean']:.4f}"
    return f"{s['mean']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]"


def interval(c: dict) -> str:
    if c["rate"] is None:
        return "undefined"
    return f"{c['rate']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}]"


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

    paired = [r for r in reports if "paired" in r]
    if paired:
        ref, n, low = paired[0]["paired"]["ref"], paired[0]["paired"]["replicates"], next(iter(reports[0]["base_rates"]))
        keys = [f"tpr@test{f}" for f in tfprs] + [f"ap@{low}"]
        head = ["run"] + [f"TPR@test {f}" for f in tfprs] + [f"AP@{low}"]
        lines += [
            "",
            f"## Paired difference to {ref}",
            "",
            f"Run minus {ref}, with a 95% interval from {n:,} paired bootstrap replicates. Each replicate resamples "
            f"benign.txt together with the full benchmark's phish pages (TPR) or the {low} lists (AP). The intervals "
            "above hold benign.txt fixed, so these are wider: a threshold at a low FPR rests on a few benign pages.",
            "",
            "| " + " | ".join(head) + " |",
            "|" + " --- |" * len(head),
        ]
        for r in paired:
            d = r["paired"]
            lines.append("| " + " | ".join([r["run"]] + [f"{d[k]['diff']:+.4f} [{d[k]['ci95'][0]:+.4f}, {d[k]['ci95'][1]:+.4f}]" for k in keys]) + " |")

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

    lines += [
        "",
        "## Crypto slices of the full benchmark (C1)",
        "",
        "A page is crypto by the frozen rule in antiphish/crypto.py, which also splits the crypto phish by their saved HTML: "
        "wallet_secret when its title, its text outside script, style, noscript, and template elements, or a field's "
        "placeholder, name, id, aria-label, or label names a seed, recovery, or secret phrase, a mnemonic, or a private key, "
        "even to warn about one, else password "
        "when it has a password input, else neither. A rate at a val threshold has a 95% "
        f"Wilson interval, and a rate at a test FPR has a 95% percentile interval from {PAIRED_BOOTSTRAP:,} bootstrap "
        "replicates that each redraw "
        "benign.txt, set the threshold on the drawn pages, and redraw the slice's phish.",
        "",
        "| run | slice | phish | " + " | ".join(f"TPR@{f}" for f in fprs) + " | " + " | ".join(f"TPR@test {f}" for f in tfprs) + " |",
        "|" + " --- |" * (3 + len(keys)),
    ]
    for r in reports:
        for name, s in r["crypto_slices"].items():
            lines.append("| " + " | ".join([r["run"], name, str(s["n"])] + [interval(s[k]) for k in keys]) + " |")
    lines += [
        "",
        "| run | crypto benign pages | " + " | ".join(f"flagged@{f} | FPR@{f}" for f in fprs) + " |",
        "|" + " --- |" * (2 + 2 * len(fprs)),
    ]
    for r in reports:
        b = r["crypto_benign"]
        cells = [x for f in fprs for x in (str(b[f"fpr@{f}"]["flagged"]), interval(b[f"fpr@{f}"]))]
        lines.append("| " + " | ".join([r["run"], str(b["n"])] + cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "features")
    ap.add_argument("--benchmark", type=Path, default=ROOT / "data" / "raw" / "benchmark")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "report.md")
    ap.add_argument("--crypto-tags", type=Path, default=ROOT / "data" / "crypto" / "tags-test.parquet")
    ap.add_argument("--ref", help="folder name of one of the runs; adds each other run's paired difference to it")
    args = ap.parse_args(argv)
    if args.ref is not None and args.ref not in [run.name for run in args.runs]:
        ap.error(f"--ref {args.ref} names none of the runs")

    columns = ["sha256", "y", "target"]
    train = pl.read_parquet(args.features / "train-*.parquet", columns=[*columns, "date"])
    _, val_ids = split_val(train.select("sha256", "date"))
    train = train.select(columns)
    labels = pl.concat([train, pl.read_parquet(args.features / "test-*.parquet", columns=columns)])
    seen_brands = set(train.filter(pl.col("y") == 1)["target"].drop_nulls().to_list()) - {"other"}
    benign, benchmarks = read_list(args.benchmark / "benign.txt"), load_benchmarks(args.benchmark)
    crypto_slices, crypto_benign = crypto_pages(args.crypto_tags, benign, benchmarks["full"][0])

    reports = [
        json_safe(evaluate_run(run, labels, val_ids, seen_brands, benign, benchmarks, crypto_slices, crypto_benign))
        for run in args.runs
    ]
    if args.ref is not None:
        low = next(iter(benchmarks))
        scores = {}
        for run in args.runs:
            test = read_test_scores(run)
            lists = np.array([lookup(test, shas) for shas in benchmarks[low]])
            scores[run.name] = (lookup(test, benign), lookup(test, benchmarks["full"][0]), lists)
        paired = paired_differences(scores, args.ref, low)
        for report in reports:
            if report["run"] in paired:
                report["paired"] = json_safe(paired[report["run"]])
    for run, report in zip(args.runs, reports):
        (run / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    args.out.write_text(markdown(reports))
    print(args.out.read_text())


if __name__ == "__main__":
    main()
