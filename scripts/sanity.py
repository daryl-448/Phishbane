"""Checks to run before trusting any number: row counts, train/test leakage, feature coverage, single-feature AUCs."""

from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from antiphish.splits import split_val
from antiphish.views import NUMERIC

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features"
RAW = ROOT / "data" / "raw"


def counts(name: str, df: pl.DataFrame) -> None:
    by = dict(df.group_by("y").len().iter_rows())
    print(f"{name}: {df.height} rows, {by.get(0, 0)} benign, {by.get(1, 0)} phish, dates {df['date'].min()} to {df['date'].max()}")


def main() -> None:
    cols = ["sha256", "y", "target", "date", "url", "reg_domain", *NUMERIC]
    train = pl.read_parquet(FEATURES / "train-*.parquet", columns=cols)
    test = pl.read_parquet(FEATURES / "test-*.parquet", columns=cols)
    fit, val = split_val(train)
    listed = [s for name in ["benign.txt", "phish.txt"] for s in (RAW / "benchmark" / name).read_text().split()]
    bench = test.filter(pl.col("sha256").is_in(listed))

    print("## Row counts")
    for name, df in [("train (loaded)", train), ("fit (train minus val)", fit), ("val", val), ("test", test), ("benchmark", bench)]:
        counts(name, df)
    for split, df in [("train", train), ("test", test)]:
        raw = sum(pq.ParquetFile(p).metadata.num_rows for p in sorted((RAW / "data").glob(f"{split}-*.parquet")))
        print(f"{split}: {raw} raw rows, {df.height} feature rows, {df['sha256'].n_unique()} distinct sha256")

    print("\n## Coverage")
    have = set(test["sha256"])
    for name in ["benign.txt", "phish.txt"]:
        shas = (RAW / "benchmark" / name).read_text().split()
        print(f"{name}: {len(shas)} rows, {sum(s not in have for s in shas)} without features")

    print("\n## Train/benchmark overlap")
    for key in ["sha256", "url"]:
        both = bench.filter(pl.col(key).is_in(train[key].implode()))
        print(f"{key}: {both.height} benchmark rows also in train ({dict(both.group_by('y').len().iter_rows())} by y)")
    for y, name in [(1, "phish"), (0, "benign")]:
        domains = train.filter(pl.col("y") == y)["reg_domain"].implode()
        rows = bench.filter(pl.col("y") == y)
        shared = rows.filter(pl.col("reg_domain").is_in(domains)).height
        print(f"benchmark {name} whose registered domain hosts a train {name}: {shared} of {rows.height}")
    empty = dict(bench.filter(pl.col("html_length") < 100).group_by("y").len().iter_rows())
    print(f"benchmark rows with under 100 characters of HTML, by y: {empty}")

    print("\n## Brands")
    for name, df in [("train", train), ("benchmark", bench)]:
        phish = df.filter(pl.col("y") == 1)
        other = (phish["target"] == "other").sum()
        print(f"{name}: {phish['target'].n_unique()} targets, {other / phish.height:.1%} of phish have target 'other'")
    seen_fit = set(fit.filter(pl.col("y") == 1)["target"].drop_nulls())
    seen_all = set(train.filter(pl.col("y") == 1)["target"].drop_nulls())
    val_only = bench.filter((pl.col("y") == 1) & pl.col("target").is_in(list(seen_all - seen_fit)))
    print(f"benchmark phish whose brand is in val but not in fit rows: {val_only.height}")
    print(f"train benign rows with a target: {train.filter((pl.col('y') == 0) & pl.col('target').is_not_null()).height}")

    print("\n## Single-feature ROC AUC (0.5 is chance; below 0.5 means higher values lean benign)")
    print("| feature | train | benchmark |\n| --- | --- | --- |")
    for f in NUMERIC:
        aucs = [roc_auc_score(df["y"].to_numpy(), df[f].to_numpy()) for df in (train, bench)]
        print(f"| {f} | {aucs[0]:.3f} | {aucs[1]:.3f} |")


if __name__ == "__main__":
    main()
