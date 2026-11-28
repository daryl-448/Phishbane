"""Stage-2 brand check: each page's alias claim, the verifier's probability that the page is the claimed brand, and the
probability that the page asks for a sign-in.

The val and test modes sweep matcher configurations. For each (cap, max_rank) they write
runs/brand/claims/{split}-cap{cap}-rank{max_rank}.parquet with one row per page: sha256, brand (null without a claim),
score, legit, owned, p. val holds the val split; test holds every benchmark row (benign.txt and every phish list).
Thresholds on p are swept later without the model.

The features mode writes U5's brand features at U2's pick (runs/cascade/select.json: cap none, max_rank 10000) for
PhreshPhish val or for any parquet of StaticView rows, such as data/timelines/train.parquet. It writes one row per input
row, in input order: the sweep's columns plus p_signin, the brand-free sign-in question, for every row. The output goes
to brand-{name} beside an input file, or to runs/brand/features-val.parquet for val.

Model answers are cached by a digest of what the model reads, one file per device and question version, in
runs/brand/verifier-{device}-{version}.parquet. So configurations that claim the same brand, and capture points that
hold the same title and text, share calls, and a rerun after a crash resumes. libmediapipe holds a usage-logging
endpoint, so the script refuses to load the model unless the network is down:

    unshare --map-current-user -n uv run --offline python scripts/brand_check.py val
    unshare --map-current-user -n uv run --offline python scripts/brand_check.py features data/timelines/train.parquet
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
from antiphish.verifier import SIGNIN_VERSION, TEXT_CHARS, VERSION, Verifier

ROOT = Path(__file__).resolve().parent.parent
BRANDS = ROOT / "data" / "brands"
FEATURES = ROOT / "data" / "features"
BENCHMARK = ROOT / "data" / "raw" / "benchmark"
MODEL = ROOT / "data" / "models" / "embeddinggemma-2-text-270m.litertlm"
OUT = ROOT / "runs" / "brand"
CAPS = (1, 2, 3, 5, 10, None)
MAX_RANKS = (10_000, 100_000, None)
PICK_CAP, PICK_MAX_RANK = None, 10_000  # U2's pick, runs/cascade/select.json
COLUMNS = ["sha256", "title", "text", "form_actions", "reg_domain"]
CLAIM_SCHEMA = {"brand": pl.String, "score": pl.Float64, "legit": pl.Boolean, "owned": pl.Boolean}
FLUSH_CALLS = 1000
# Each question version: the columns it reads, in the order its Verifier method takes them, and how to ask it.
QUESTIONS = {
    VERSION: (("title", "text", "name", "description"), lambda v, *a: v.p_brand(*a)),
    SIGNIN_VERSION: (("title", "text"), lambda v, *a: v.p_signin(*a)),
}


def cache_path(device: str, version: str = VERSION) -> Path:
    """Answers keyed by inputs digest, one file per device and question version. sha256 and brand name the first row
    that asked; brand is null for a brand-free question."""
    return OUT / f"verifier-{device}-{version}.parquet"


CACHE_SCHEMA = {"sha256": pl.String, "brand": pl.String, "inputs": pl.String, "p": pl.Float64, "ms": pl.Float32}


def inputs_digest(title: str, text: str, *question: str) -> str:
    """Fingerprint of what a question reads, so a changed page text or brand description is never served from the cache."""
    return hashlib.sha256("\x1f".join((title, text[:TEXT_CHARS], *question)).encode()).hexdigest()[:16]


def config_path(split: str, cap: int | None, max_rank: int | None) -> Path:
    return OUT / "claims" / f"{split}-cap{cap or 'none'}-rank{max_rank or 'none'}.parquet"


def load_table() -> pl.DataFrame:
    return pl.read_parquet(BRANDS / "brands.parquet", columns=["brand", "name", "description", "aliases", "domains", "rank"])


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


def verify(pending: pl.DataFrame, cache: pl.DataFrame, version: str, device: str) -> pl.DataFrame:
    """Ask the question on each pending row, one per inputs digest, flushing the answers to the cache."""
    require_offline()
    reads, ask_one = QUESTIONS[version]
    done: list[dict] = []
    last = time.perf_counter()
    with Verifier(MODEL, device) as v:
        for i, r in enumerate(pending.sort("brand").iter_rows(named=True), 1):
            t0 = time.perf_counter()
            p = ask_one(v, *(r[c] for c in reads))
            done.append({"sha256": r["sha256"], "brand": r["brand"], "inputs": r["inputs"], "p": p,
                         "ms": (time.perf_counter() - t0) * 1000})
            if i % FLUSH_CALLS == 0 or i == pending.height:
                cache = pl.concat([cache, pl.DataFrame(done, schema=CACHE_SCHEMA)])
                write_atomic(cache, cache_path(device, version))
                ms = statistics.median(d["ms"] for d in done)
                print(f"  {i}/{pending.height} calls, median {ms:.0f} ms, {time.perf_counter() - last:.0f} s", flush=True)
                done, last = [], time.perf_counter()
    return cache


def ask(rows: pl.DataFrame, version: str, device: str) -> pl.DataFrame:
    """rows (sha256, brand, and the columns the question reads) with the answer p, from the cache or the model.
    Rows with the same inputs digest share one model call."""
    reads, _ = QUESTIONS[version]
    rows = rows.with_columns(inputs=pl.Series([inputs_digest(*r) for r in rows.select(reads).iter_rows()], dtype=pl.String))
    path = cache_path(device, version)
    cache = pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=CACHE_SCHEMA)
    pending = rows.unique("inputs", keep="first", maintain_order=True).join(cache, on="inputs", how="anti")
    print(f"{version}: {rows.height} asks, {rows['inputs'].n_unique()} distinct inputs, {pending.height} not in the "
          f"cache", flush=True)
    if pending.height:
        cache = verify(pending, cache, version, device)
    return rows.join(cache.select("inputs", "p").unique("inputs"), on="inputs", how="left", maintain_order="left")


def claims_of(matcher: Matcher, pages: pl.DataFrame) -> pl.DataFrame:
    """sha256 and the claim's columns for each page, in page order; null columns without a claim."""
    rows = [(c.brand, c.score, c.legit, c.owned) if (c := matcher.claim(v)) else (None, None, None, None)
            for v in pages.select(COLUMNS).iter_rows(named=True)]
    return pl.DataFrame(rows, schema=CLAIM_SCHEMA, orient="row").with_columns(sha256=pages["sha256"])


def p_brand(claims: pl.DataFrame, pages: pl.DataFrame, table: pl.DataFrame, device: str) -> pl.DataFrame:
    """The verifier's p for each distinct (sha256, brand) claim."""
    rows = (claims.select("sha256", "brand").drop_nulls().unique()
            .join(pages.select("sha256", "title", "text"), on="sha256")
            .join(table.select("brand", "name", "description"), on="brand"))
    return ask(rows, VERSION, device).select("sha256", "brand", "p")


def features(pages: pl.DataFrame, table: pl.DataFrame, device: str) -> pl.DataFrame:
    """U2's pick's claim and p, and p_signin, for each page, in page order."""
    if not pages["sha256"].is_unique().all():
        sys.exit("pages hold a sha256 twice")
    claims = claims_of(Matcher(table, PICK_MAX_RANK, None, PICK_CAP), pages)
    p = p_brand(claims, pages, table, device)
    signin = ask(pages.select("sha256", "title", "text", brand=pl.lit(None, pl.String)), SIGNIN_VERSION, device)
    return (claims.join(p, on=["sha256", "brand"], how="left", maintain_order="left")
            .join(signin.select("sha256", p_signin="p"), on="sha256", how="left", validate="1:1", maintain_order="left")
            .select("sha256", *CLAIM_SCHEMA, "p", "p_signin"))


def sweep(split: str, caps: list[int | None], max_ranks: list[int | None], device: str) -> None:
    t0 = time.perf_counter()
    table = load_table()
    stats = pl.read_parquet(BRANDS / "alias_stats.parquet")
    pages = load_pages(split)
    claims = {}
    for max_rank in max_ranks:
        for cap in caps:
            claims[cap, max_rank] = claims_of(Matcher(table, max_rank, stats, cap), pages)
            print(f"cap {cap}, max_rank {max_rank}: {claims[cap, max_rank]['brand'].is_not_null().sum()} claims "
                  f"of {pages.height} pages", flush=True)
    print(f"claims in {time.perf_counter() - t0:.0f} s", flush=True)

    p = p_brand(pl.concat(claims.values()), pages, table, device)
    for (cap, max_rank), c in claims.items():
        out = c.join(p, on=["sha256", "brand"], how="left", maintain_order="left")
        assert out.height == pages.height and out.filter(pl.col("brand").is_not_null() & pl.col("p").is_null()).is_empty()
        write_atomic(out.select("sha256", *CLAIM_SCHEMA, "p"), config_path(split, cap, max_rank))
    print(f"wrote {len(claims)} files of {pages.height} rows; {time.perf_counter() - t0:.0f} s")


def write_features(source: str, out: Path | None, device: str) -> None:
    t0 = time.perf_counter()
    table = load_table()
    if source == "val":
        pages, out = load_pages("val"), out or OUT / "features-val.parquet"
    else:
        path = Path(source)
        pages, out = pl.read_parquet(path, columns=COLUMNS), out or path.with_name(f"brand-{path.name}")
    rows = features(pages, table, device)
    write_atomic(rows, out)
    print(f"{rows['brand'].is_not_null().sum()} claims of {rows.height} rows; wrote {out}; "
          f"{time.perf_counter() - t0:.0f} s")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    modes = ap.add_subparsers(dest="mode", required=True)
    for split in ("val", "test"):
        sp = modes.add_parser(split, parents=[device], help=f"sweep matcher configurations on {split}")
        sp.add_argument("--cap", nargs="+", type=parse_optional_int, default=CAPS, help="max_benign values, or none")
        sp.add_argument("--max-rank", nargs="+", type=parse_optional_int, default=MAX_RANKS, help="ranks, or none")
    fp = modes.add_parser("features", parents=[device], help="U5's brand features at U2's pick")
    fp.add_argument("source", help="val, or a parquet of StaticView rows")
    fp.add_argument("--out", type=Path, help="default: brand-{name} beside the input, runs/brand/features-val.parquet for val")
    args = ap.parse_args(argv)
    if args.mode == "features":
        write_features(args.source, args.out, args.device)
    else:
        sweep(args.mode, args.cap, args.max_rank, args.device)


if __name__ == "__main__":
    main()
