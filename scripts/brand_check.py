"""Stage-2 brand check: each page's alias claim and the verifier's probability that the page is the claimed brand.

For each matcher configuration (cap, max_rank) writes runs/brand/claims/{split}-cap{cap}-rank{max_rank}.parquet with
one row per page: sha256, brand (null without a claim), score, legit, owned, p. val holds the val split; test holds every
benchmark row (benign.txt and every phish list). Thresholds on p are swept later without the model.

Verifier results are cached by (sha256, brand) in runs/brand/verifier-{device}-{VERSION}.parquet, so configurations
that claim the same brand share calls and a rerun after a crash resumes. libmediapipe holds a usage-logging endpoint, so the script
refuses to load the model unless the network is down:

    unshare --map-current-user -n uv run --offline python scripts/brand_check.py val
"""

import argparse
import hashlib
import os
import socket
import statistics
import sys
import time
from pathlib import Path

import polars as pl

from antiphish.brands import Matcher
from antiphish.splits import split_val
from antiphish.verifier import TEXT_CHARS, VERSION, Verifier

ROOT = Path(__file__).resolve().parent.parent
BRANDS = ROOT / "data" / "brands"
FEATURES = ROOT / "data" / "features"
BENCHMARK = ROOT / "data" / "raw" / "benchmark"
MODEL = ROOT / "data" / "models" / "embeddinggemma-2-text-270m.litertlm"
OUT = ROOT / "runs" / "brand"
CAPS = (1, 2, 3, 5, 10, None)
MAX_RANKS = (10_000, 100_000, None)
COLUMNS = ["sha256", "title", "text", "form_actions", "reg_domain"]
FLUSH_CALLS = 1000


def cache_path(device: str) -> Path:
    """Verifier probabilities keyed by (sha256, brand), one file per device and verifier version."""
    return OUT / f"verifier-{device}-{VERSION}.parquet"


CACHE_SCHEMA = {"sha256": pl.String, "brand": pl.String, "inputs": pl.String, "p": pl.Float64, "ms": pl.Float32}


def inputs_digest(title: str, text: str, name: str, description: str) -> str:
    """Fingerprint of what the verifier reads, so a changed page text or brand description is never served from the cache."""
    return hashlib.sha256("\x1f".join((title, text[:TEXT_CHARS], name, description)).encode()).hexdigest()[:16]


def config_path(split: str, cap: int | None, max_rank: int | None) -> Path:
    return OUT / "claims" / f"{split}-cap{cap or 'none'}-rank{max_rank or 'none'}.parquet"


def load_pages(split: str) -> pl.DataFrame:
    if split == "val":
        _, val = split_val(pl.read_parquet(FEATURES / "train-*.parquet", columns=[*COLUMNS, "date"]))
        return val.select(COLUMNS)
    ids = set((BENCHMARK / "benign.txt").read_text().split())
    for path in BENCHMARK.glob("**/*.txt"):
        if path.name != "benign.txt":
            ids.update(path.read_text().split())
    pages = pl.read_parquet(FEATURES / "test-*.parquet", columns=COLUMNS).filter(pl.col("sha256").is_in(list(ids)))
    if pages.height != len(ids):
        sys.exit(f"{len(ids) - pages.height} benchmark rows have no test features")
    return pages


def parse_optional_int(s: str) -> int | None:
    return None if s == "none" else int(s)


def write_atomic(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def require_offline() -> None:
    if up := [name for _, name in socket.if_nameindex() if name != "lo"]:
        sys.exit(f"network interfaces {up} are present; run under unshare --map-current-user -n")


def verify(pending: pl.DataFrame, cache: pl.DataFrame, device: str) -> pl.DataFrame:
    """Run the verifier on pending (sha256, brand, title, text, name, description) rows, flushing to the cache."""
    require_offline()
    done: list[dict] = []
    last = time.perf_counter()
    with Verifier(MODEL, device) as v:
        for i, r in enumerate(pending.sort("brand").iter_rows(named=True), 1):
            t0 = time.perf_counter()
            p = v.p_brand(r["title"], r["text"], r["name"], r["description"])
            done.append({"sha256": r["sha256"], "brand": r["brand"], "inputs": r["inputs"], "p": p,
                         "ms": (time.perf_counter() - t0) * 1000})
            if i % FLUSH_CALLS == 0 or i == pending.height:
                cache = pl.concat([cache, pl.DataFrame(done, schema=CACHE_SCHEMA)])
                write_atomic(cache, cache_path(device))
                ms = statistics.median(d["ms"] for d in done)
                print(f"  {i}/{pending.height} calls, median {ms:.0f} ms, {time.perf_counter() - last:.0f} s", flush=True)
                done, last = [], time.perf_counter()
    return cache


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split", choices=["val", "test"])
    ap.add_argument("--cap", nargs="+", type=parse_optional_int, default=CAPS, help="max_benign values, or none")
    ap.add_argument("--max-rank", nargs="+", type=parse_optional_int, default=MAX_RANKS, help="ranks, or none")
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    table = pl.read_parquet(BRANDS / "brands.parquet", columns=["brand", "name", "description", "aliases", "domains", "rank"])
    stats = pl.read_parquet(BRANDS / "alias_stats.parquet")
    pages = load_pages(args.split)
    views = list(pages.iter_rows(named=True))
    claims = {}
    for max_rank in args.max_rank:
        for cap in args.cap:
            m = Matcher(table, max_rank, stats, cap)
            rows = [(c.brand, c.score, c.legit, c.owned) if (c := m.claim(v)) else (None, None, None, None) for v in views]
            claims[cap, max_rank] = pl.DataFrame(rows, schema={"brand": pl.String, "score": pl.Float64, "legit": pl.Boolean,
                                                         "owned": pl.Boolean},
                                                 orient="row").with_columns(sha256=pages["sha256"])
            print(f"cap {cap}, max_rank {max_rank}: {claims[cap, max_rank]['brand'].is_not_null().sum()} claims "
                  f"of {pages.height} pages", flush=True)
    print(f"claims in {time.perf_counter() - t0:.0f} s", flush=True)

    path = cache_path(args.device)
    cache = pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=CACHE_SCHEMA)
    wanted = (pl.concat([c.select("sha256", "brand") for c in claims.values()]).drop_nulls().unique()
              .join(pages.select("sha256", "title", "text"), on="sha256")
              .join(table.select("brand", "name", "description"), on="brand"))
    digests = [inputs_digest(*r) for r in wanted.select("title", "text", "name", "description").iter_rows()]
    wanted = wanted.with_columns(inputs=pl.Series(digests, dtype=pl.String))
    pending = wanted.join(cache, on=["sha256", "brand", "inputs"], how="anti")
    print(f"{wanted.height} (page, brand) pairs, {pending.height} not in the cache", flush=True)
    if pending.height:
        cache = verify(pending, cache, args.device)

    for (cap, max_rank), c in claims.items():
        p = wanted.select("sha256", "brand", "inputs").join(cache.select("sha256", "brand", "inputs", "p"),
                                                            on=["sha256", "brand", "inputs"])
        out = c.join(p.select("sha256", "brand", "p").unique(["sha256", "brand"]), on=["sha256", "brand"], how="left")
        assert out.height == pages.height and out.filter(pl.col("brand").is_not_null() & pl.col("p").is_null()).is_empty()
        write_atomic(out.select("sha256", "brand", "score", "legit", "owned", "p"), config_path(args.split, cap, max_rank))
    print(f"model calls: {pending.height}; wrote {len(claims)} files of {pages.height} rows; "
          f"{time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
