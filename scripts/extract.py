"""Turn raw shards into view shards: data/raw/data/{split}-{i}.parquet to data/features/{split}-{i}.parquet
(StaticView, --view static) or data/graphs/{split}-{i}.parquet (DomGraph, --view graph).

Safe to rerun: a shard whose output exists with the view's schema is skipped, one with another schema is extracted
again, and each output is written to a temp file and renamed.
"""

import os

# Each raw shard holds one row group whose html dictionary page decodes to ~300 MB. The system allocator returns
# that memory when the reader frees it; Arrow's default mimalloc pool keeps it and doubles per-worker RSS.
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from antiphish import domgraph, views

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "data"
VIEWS = {  # name: (output folder, schema, page row to view row)
    "static": (ROOT / "data" / "features", views.SCHEMA, views.static_view),
    "graph": (ROOT / "data" / "graphs", domgraph.SCHEMA, domgraph.graph_view),
}
PAGE_COLUMNS = ["sha256", "url", "html", "label", "target", "date"]
ROWS_PER_GROUP = 4096


def extract(view: str, src: Path, dst: Path) -> tuple[str, int, float]:
    _, schema, to_row = VIEWS[view]
    t0 = time.perf_counter()
    tmp = dst.with_suffix(".parquet.tmp")
    reader = pq.ParquetFile(src, buffer_size=1 << 20, pre_buffer=False)
    rows = []
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for batch in reader.iter_batches(batch_size=32, columns=PAGE_COLUMNS, use_threads=False):
            rows += [to_row(page) for page in batch.to_pylist()]
            if len(rows) >= ROWS_PER_GROUP:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                rows = []
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    os.replace(tmp, dst)
    return dst.name, pq.ParquetFile(dst).metadata.num_rows, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--view", choices=VIEWS, default="static")
    args = ap.parse_args()

    out, schema, _ = VIEWS[args.view]
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(src, out / src.name) for split in args.splits for src in sorted(RAW.glob(f"{split}-*.parquet"))]
    todo = [(src, dst) for src, dst in jobs if not (dst.exists() and pq.read_schema(dst).equals(schema))]
    print(f"{len(jobs)} raw shards, {len(jobs) - len(todo)} up to date, {len(todo)} to do", flush=True)

    t0, failed = time.perf_counter(), []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(extract, args.view, src, dst): src for src, dst in todo}
        for done in as_completed(futures):
            try:
                name, n, secs = done.result()
            except Exception as e:
                failed.append(futures[done].name)
                traceback.print_exception(e)
                continue
            print(f"{name}: {n} rows in {secs:.0f}s ({time.perf_counter() - t0:.0f}s elapsed)", flush=True)
    if failed:
        sys.exit(f"failed, rerun to retry: {' '.join(failed)}")


if __name__ == "__main__":
    main()
