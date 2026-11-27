"""Tag every benchmark row with C1's crypto rule, and every crypto phish with what it asks for (docs/PLAN.md, C1).

    uv run python scripts/crypto_tags.py [--features data/features] [--raw data/raw/data]
        [--benchmark data/raw/benchmark] [--out data/crypto/tags-test.parquet]

Reads the labels, targets, titles and text of the test feature shards, and the saved HTML of the crypto phish in the
raw test shards. It reads no score. Writes one row per sha256 in benign.txt and phish.txt: `crypto` by
antiphish.crypto.is_crypto, and `ask` by antiphish.crypto.asks_for for crypto phish, null for every other row.
scripts/evaluate.py reads the file for its crypto slices. The output is written to a temp file and renamed.
"""

import os

# Each raw shard holds one row group whose html dictionary page decodes to ~300 MB (see scripts/extract.py).
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import argparse
import sys
from collections import Counter
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from antiphish.crypto import CRYPTO_TARGETS, asks_for, is_crypto, target_key

ROOT = Path(__file__).resolve().parent.parent


def saved_asks(raw: Path, shas: set[str]) -> dict[str, str]:
    """asks_for over the saved HTML of each sha256 in shas, streaming the raw test shards one at a time. A row whose html
    is null counts as missing."""
    out = {}
    for shard in sorted(raw.glob("test-*.parquet")):
        reader = pq.ParquetFile(shard, buffer_size=1 << 20, pre_buffer=False)
        for batch in reader.iter_batches(batch_size=32, columns=["sha256", "html"], use_threads=False):
            for sha, html in zip(batch.column("sha256").to_pylist(), batch.column("html").to_pylist()):
                if sha in shas and html is not None:
                    out[sha] = asks_for(html)
        print(f"{shard.name}: {len(out)} of {len(shas)} crypto phish tagged", flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "features")
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "data")
    ap.add_argument("--benchmark", type=Path, default=ROOT / "data" / "raw" / "benchmark")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "crypto" / "tags-test.parquet")
    args = ap.parse_args(argv)

    bench = {*(args.benchmark / "benign.txt").read_text().split(), *(args.benchmark / "phish.txt").read_text().split()}
    rows = (
        pl.scan_parquet(args.features / "test-*.parquet")
        .select("sha256", "y", "target", "title", "text")
        .filter(pl.col("sha256").is_in(bench))
        .collect()
    )
    if rows.height != len(bench) or rows["sha256"].n_unique() != rows.height:
        sys.exit(f"{args.features}: want exactly one test feature row per benchmark row, found {rows.height} for {len(bench)}")

    crypto = {sha: is_crypto(y, target, title, text) for sha, y, target, title, text in rows.iter_rows()}
    crypto_phish = {sha for sha, y in rows.select("sha256", "y").iter_rows() if y == 1 and crypto[sha]}
    asks = saved_asks(args.raw, crypto_phish)
    if missing := len(crypto_phish - asks.keys()):
        sys.exit(f"{args.raw}: {missing} crypto phish have no saved HTML")

    shas = sorted(crypto)
    tags = pl.DataFrame(
        {"sha256": shas, "crypto": [crypto[s] for s in shas], "ask": [asks.get(s) for s in shas]},
        schema={"sha256": pl.String, "crypto": pl.Boolean, "ask": pl.String},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".parquet.tmp")
    tags.write_parquet(tmp)
    os.replace(tmp, args.out)

    by_target = sum(y == 1 and target_key(t) in CRYPTO_TARGETS for y, t in rows.select("y", "target").iter_rows())
    benign_crypto = sum(y == 0 and crypto[sha] for sha, y in rows.select("sha256", "y").iter_rows())
    print(f"wrote {args.out}: {tags.height} rows")
    print(f"crypto phish {len(crypto_phish)}: by target {by_target}, by text only {len(crypto_phish) - by_target}")
    print(f"crypto phish by ask: {dict(sorted(Counter(asks.values()).items()))}")
    print(f"crypto benign {benign_crypto}")


if __name__ == "__main__":
    main()
