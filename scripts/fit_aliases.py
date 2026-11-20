"""Measure how generic each matcher key is, per field, on benign pages. Writes data/brands/alias_stats.parquet.

A key's count in a field is the number of train benign pages, val excluded, on which the key hits in that field while
the page's registered domain is legit for none of the brands the key names (Matcher.alias_stats). Phish pages and
targets never enter, so the stoplist does not depend on which brands get phished, and the unseen-brand slice stays
fair.
"""

import time
from pathlib import Path

import polars as pl

from antiphish.brands import Matcher
from antiphish.splits import split_val

ROOT = Path(__file__).resolve().parent.parent
BRANDS = ROOT / "data" / "brands"
FEATURES = ROOT / "data" / "features"
COLUMNS = ["y", "date", "reg_domain", "title", "text", "form_actions"]


def main() -> None:
    t0 = time.perf_counter()
    fit, _ = split_val(pl.read_parquet(FEATURES / "train-*.parquet", columns=COLUMNS))
    benign = fit.filter(pl.col("y") == 0)
    stats = Matcher(pl.read_parquet(BRANDS / "brands.parquet")).alias_stats(benign.iter_rows(named=True))
    tmp = BRANDS / "alias_stats.tmp"
    stats.write_parquet(tmp)
    tmp.replace(BRANDS / "alias_stats.parquet")

    print(f"{benign.height} train benign pages, {stats.height} (key, field) rows, {time.perf_counter() - t0:.0f} s")
    for field, group in stats.group_by("field", maintain_order=True):
        top = ", ".join(f"{k.strip()!r} {n}" for k, n in group.head(15).select("key", "benign").iter_rows())
        print(f"{field[0]}: {group.height} keys, {group.filter(pl.col('benign') >= 5).height} at 5 or more; top: {top}")


if __name__ == "__main__":
    main()
