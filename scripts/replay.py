"""Replay live captures into U5's decision-point rows (docs/PLAN.md, U5, Protocol; antiphish/timeline.py).

    uv run python scripts/replay.py --split train [--root data/captures] [--out data/timelines] [--workers 3]

Writes `<out>/<split>.parquet`, one timeline.SCHEMA row per decision point, and `<out>/<split>-captures.parquet`, one
row per capture in the split, so a capture without points still counts. A benign task takes its homepage's split,
from the homepage's `started_at` in `<root>/tasks.sqlite`, and a capture that starts after that split's window ends
is dropped. A split in timeline.HELD_OUT (test, test2) needs `--allow-test`, because the protocol scores it once. Each
worker writes its own part file, and the parts are joined at the end.
"""

import os

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import argparse
import gzip
import json
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from antiphish import timeline

ROOT = Path(__file__).resolve().parent.parent
MAX_WORKERS = 3  # 16 GB of RAM, no swap, and other jobs use up to 8 GB
BATCH = 256
CAPTURES = pa.schema(
    [
        ("task_id", pa.string()),
        ("y", pa.int8()),
        ("source", pa.string()),
        ("kind", pa.string()),
        ("site", pa.string()),
        ("outcome", pa.string()),
        ("points", pa.int32()),
        ("cutoff_t", pa.float64()),
        ("pre_cutoff_inputs", pa.int32()),
    ]
)


def homepage_starts(db: Path) -> dict[str, float]:
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as c:
        return dict(c.execute("SELECT task_id, started_at FROM tasks WHERE kind = 'home' AND started_at IS NOT NULL"))


def capture_paths(root: Path, split: str) -> list[Path]:
    """Capture files that can be in the split. A capture starts no earlier than its homepage, so a day folder dated
    before the split starts cannot hold one."""
    first = datetime.fromtimestamp(timeline.SPLITS[split][0] / 1000, UTC).strftime("%Y-%m-%d")
    return sorted(p for p in root.glob("captures/*/*.json.gz") if p.parent.name >= first)


def home_start(record: dict, homes: dict[str, float]) -> float | None:
    """The start of the capture whose split this one takes: its own for a homepage or a phish, else its homepage's."""
    parent = record["task"]["parent"]
    return record["started_at"] if parent is None else homes.get(parent)


def skip_reason(record: dict, home: float | None, split: str) -> str | None:
    """Why a capture is not in the split, or None when it is."""
    if home is None:
        return "homepage start not in tasks.sqlite"
    if timeline.split_of(home) != split:
        return f"split {timeline.split_of(home)}"
    if record["started_at"] >= timeline.SPLITS[split][1]:
        return "started after its split's window"
    return None


def replay_shard(paths: list[Path], homes: dict[str, float], split: str, part: Path) -> tuple[list[dict], Counter]:
    """Replay the captures of one split into a part file. Returns one CAPTURES row per capture and the skip counts."""
    captures, skipped = [], Counter()
    batch: list[dict] = []
    with pq.ParquetWriter(part, timeline.SCHEMA, compression="zstd") as writer:
        for path in paths:
            record = json.loads(gzip.decompress(path.read_bytes()))
            task = record["task"]
            home = home_start(record, homes)
            if reason := skip_reason(record, home, split):
                skipped[reason] += 1
                continue
            rows = timeline.replay(record, home)
            cut = timeline.cutoff(record)
            captures.append({
                "task_id": task["task_id"],
                "y": int(task["label"] == "phish"),
                "source": task["source"],
                "kind": task["kind"],
                "site": task["parent"] or task["task_id"],
                "outcome": record["outcome"],
                "points": len(rows),
                "cutoff_t": None if cut is None else cut - record["started_at"],
                "pre_cutoff_inputs": timeline.pre_cutoff_inputs(record),
            })
            batch += rows
            if len(batch) >= BATCH:
                writer.write_table(pa.Table.from_pylist(batch, schema=timeline.SCHEMA))
                batch = []
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=timeline.SCHEMA))
    return captures, skipped


def join(parts: list[Path], out: Path) -> None:
    tmp = out.with_name(out.name + ".tmp")
    with pq.ParquetWriter(tmp, timeline.SCHEMA, compression="zstd") as writer:
        for part in parts:
            f = pq.ParquetFile(part)
            for i in range(f.num_row_groups):
                writer.write_table(f.read_row_group(i))
    tmp.replace(out)


def report(captures: list[dict], points: pa.Table, skipped: Counter) -> str:
    lines = []
    rows = points.to_pylist()
    for y, label in [(1, "phish"), (0, "benign")]:
        mine = [c for c in captures if c["y"] == y]
        scored = [c for c in mine if c["points"]]
        n_points = sum(r["y"] == y for r in rows)
        last = Counter(r["last_trigger"] for r in rows if r["y"] == y and r["point"] == "last")
        lines.append(f"{label}: {len(mine)} captures, {len(scored)} with points, {n_points} points")
        lines.append(f"  outcomes {dict(Counter(c['outcome'] for c in mine).most_common())}")
        lines.append(f"  last point reads the {dict(last.most_common())} snapshot")
    lines.append(f"skipped {dict(skipped.most_common())}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=list(timeline.SPLITS))
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "captures")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "timelines")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args(argv)
    if args.split in timeline.HELD_OUT and not args.allow_test:
        sys.exit(f"refusing --split {args.split} without --allow-test: {args.split} is held out")
    if not 1 <= args.workers <= MAX_WORKERS:
        sys.exit(f"--workers must be 1 to {MAX_WORKERS}")

    start = time.monotonic()
    homes = homepage_starts(args.root / "tasks.sqlite")
    paths = capture_paths(args.root, args.split)
    parts_dir = args.out / f".{args.split}-parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = [parts_dir / f"{i}.parquet" for i in range(args.workers)]
    shards = [paths[i :: args.workers] for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(replay_shard, shards, [homes] * args.workers, [args.split] * args.workers, parts))
    out = args.out / f"{args.split}.parquet"
    join(parts, out)
    for part in parts:
        part.unlink()
    parts_dir.rmdir()
    captures = [c for shard, _ in results for c in shard]
    skipped = sum((s for _, s in results), Counter())
    index = args.out / f"{args.split}-captures.parquet"
    pq.write_table(pa.Table.from_pylist(captures, schema=CAPTURES), index, compression="zstd")
    print(f"read {len(paths)} files, {len(homes)} homepage starts, {args.workers} workers, "
          f"{time.monotonic() - start:.0f} s")
    print(report(captures, pq.read_table(out, columns=["point", "y", "last_trigger"]), skipped))
    print(f"wrote {out} and {index}")


if __name__ == "__main__":
    main()
