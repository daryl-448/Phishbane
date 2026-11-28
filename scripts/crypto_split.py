"""Split C3's development pages into train, the crypto val, and drops (docs/PLAN.md, C3).

    .venv/bin/python scripts/crypto_split.py

Reads the kept development pages of data/crypto/pages.parquet (part dev, drop null), never its html column, their
reg_domain, dom_keys and dom_counts from data/crypto/features.parquet, and ScamWeb's own split, sample_to_split in
data/crypto/raw/scamweb/metadata/fixed_split_v1.json. Writes data/crypto/c3-split.parquet and its tracked copy
runs/crypto_c3/split.tsv, one row per kept development page sorted by dataset and page_id, and prints the pages by
dataset, label, category and part, and the groups per part.

The rule, frozen by the operator. A page whose threat is unknown (ScamWeb romance) drops as unknown_threat and joins no
group. The other pages of both datasets form groups at once: two pages are one group when they share a non-empty
reg_domain or are near-duplicates by C2's rule (antiphish.groups.near_duplicates), transitively, and a group is named
by its smallest sha256. A group that holds a ScamWeb validation page is val. Of the other groups that hold a
ScamFerret page, `draw` takes a fifth as val, stratified by label/category over their ScamFerret pages, and every other
group is train. A page takes its group's part, except that a ScamWeb train page in a val group drops as val_group, so
ScamWeb's validation pages stay as published and no train page shares a group with a val page. Last, a page that shares
a non-empty reg_domain with a kept held-out page of either dataset, or whose nearest kept held-out page is a
near-duplicate, drops as heldout_overlap, so no model trains on a copy of a page that C6 scores. C2 removed such pages
within each dataset only. Groups are formed before this drop, so a chain through such a page still joins its group.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

from antiphish.groups import NEAR_DUP, components, near_duplicates
from fetch_crypto import SW_CODE_FILES, SW_DIR, SW_PARTS, split_key
from import_pages import CRYPTO, FEATURES_PATH, PAGES_PATH, nearest

ROOT = Path(__file__).resolve().parent.parent
SPLIT_PATH = CRYPTO / "c3-split.parquet"
TSV_PATH = ROOT / "runs" / "crypto_c3" / "split.tsv"
SW_SPLIT = SW_DIR / SW_CODE_FILES[0]
SEED = 0
N_SPLITS = 5
PAGE = ["sha256", "dataset", "page_id", "label", "category", "threat"]
VIEW = ["reg_domain", "dom_keys", "dom_counts"]
COLUMNS = [*PAGE, "source_split", "group", "part", "reason"]


def draw(groups: pl.Series, strata: pl.Series, seed: int = SEED, n_splits: int = N_SPLITS) -> set[str]:
    """The groups of the first fold's test pages of StratifiedGroupKFold over pages with these groups and strata, so
    about 1/n_splits of the groups, drawn whole. The draw depends on the (group, stratum) pairs, not their order."""
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, test = next(folds.split(np.zeros(len(groups)), strata.to_numpy(), groups.to_numpy()))
    return set(groups.gather(test))


def assign(rows: pl.DataFrame, scamweb_split: dict[str, str], heldout: pl.DataFrame) -> pl.DataFrame:
    """The COLUMNS of each of rows, the PAGE and VIEW columns of the kept development pages. scamweb_split is
    fixed_split_v1.json's sample_to_split; a ScamWeb page outside its train and validation splits raises KeyError.
    heldout holds the sha256 and VIEW columns of the kept held-out pages of both datasets."""
    dev = {key: split for key, split in scamweb_split.items() if SW_PARTS[split] == "dev"}
    scamweb = pl.col("dataset") == "scamweb"
    source = {page_id: dev[split_key(page_id)] for page_id in rows.filter(scamweb)["page_id"]}
    rows = rows.with_columns(source_split=pl.when(scamweb).then(pl.col("page_id").replace_strict(source, default=None)))

    known = rows.filter(pl.col("threat") != "unknown")
    component = components([known["reg_domain"]], near_duplicates(known.select("dom_keys", "dom_counts")))
    known = known.with_columns(c=pl.Series(component)).with_columns(group=pl.col("sha256").min().over("c"))
    val = set(known.filter(pl.col("source_split") == "validation")["group"])
    rest = known.filter((pl.col("dataset") == "scamferret") & ~pl.col("group").is_in(val))
    val |= draw(rest["group"], rest["label"] + "/" + rest["category"])

    domains = heldout["reg_domain"].filter(heldout["reg_domain"] != "").unique().implode()
    close = nearest(rows.select("sha256", "dom_keys", "dom_counts"), heldout)
    rows = rows.join(close.select("sha256", "sim"), on="sha256", how="left", validate="1:1", maintain_order="left")
    overlap = pl.col("reg_domain").is_in(domains) | (pl.col("sim").fill_null(0.0) >= NEAR_DUP)

    in_val = pl.col("group").is_in(val)
    reason = (pl.when(pl.col("threat") == "unknown").then(pl.lit("unknown_threat"))
              .when(in_val & (pl.col("source_split") == "train")).then(pl.lit("val_group"))
              .when(overlap).then(pl.lit("heldout_overlap")))
    part = pl.when(reason.is_not_null()).then(pl.lit("drop")).when(in_val).then(pl.lit("val")).otherwise(pl.lit("train"))
    out = rows.join(known.select("sha256", "group"), on="sha256", how="left", validate="1:1", maintain_order="left")
    return out.select(*PAGE, "source_split", "group", part=part, reason=reason)


def summary(split: pl.DataFrame) -> str:
    lines = ["pages by dataset, label, category and part (train, val, drop):"]
    counts = split.group_by("dataset", "label", "category").agg(
        **{p: (pl.col("part") == p).sum() for p in ("train", "val", "drop")}).sort("dataset", "label", "category")
    lines += [f"  {d} {lab} {c}: {t}, {v}, {dr}" for d, lab, c, t, v, dr in counts.iter_rows()]
    reasons = split.filter(pl.col("part") == "drop").group_by("dataset", "reason").len().sort("dataset", "reason")
    lines += [f"  dropped {d} {r}: {n}" for d, r, n in reasons.iter_rows()]
    groups = split.drop_nulls("group").group_by("group").agg(
        n=pl.len(), part=pl.col("part").filter(pl.col("part") != "drop").first().fill_null("drop"))
    lines.append("groups by part (groups, pages, largest group):")
    by_part = groups.group_by("part").agg(groups=pl.len(), pages=pl.col("n").sum(), largest=pl.col("n").max())
    lines += [f"  {p}: {g}, {n}, {big}" for p, g, n, big in by_part.sort("part").iter_rows()]
    big = groups.sort("n", "group", descending=[True, False]).row(0, named=True)
    lines.append(f"largest group {big['group'][:16]}: {big['n']} pages, part {big['part']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=Path, default=PAGES_PATH)
    ap.add_argument("--features", type=Path, default=FEATURES_PATH)
    ap.add_argument("--scamweb-split", type=Path, default=SW_SPLIT)
    ap.add_argument("--out", type=Path, default=SPLIT_PATH)
    ap.add_argument("--tsv", type=Path, default=TSV_PATH)
    args = ap.parse_args(argv)
    pages = pl.read_parquet(args.pages, columns=[*PAGE, "part", "drop"]).filter(pl.col("drop").is_null())
    views = pl.read_parquet(args.features, columns=["sha256", *VIEW])
    kept = pages.filter(pl.col("part") == "dev").drop("part", "drop")
    rows = kept.join(views, on="sha256", how="left", validate="1:1")
    heldout = pages.filter(pl.col("part") == "heldout").select("sha256").join(views, on="sha256", validate="1:1")
    if rows["reg_domain"].is_null().any():
        sys.exit(f"{rows['reg_domain'].is_null().sum()} kept development pages have no row in {args.features}")
    sw_split = json.loads(args.scamweb_split.read_text())["sample_to_split"]
    split = assign(rows, sw_split, heldout).sort("dataset", "page_id")
    split.write_parquet(args.out)
    args.tsv.parent.mkdir(parents=True, exist_ok=True)
    split.write_csv(args.tsv, separator="\t")
    print(f"wrote {args.out} and {args.tsv}")
    print(summary(split))


if __name__ == "__main__":
    main()
