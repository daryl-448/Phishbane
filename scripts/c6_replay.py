"""Index the C5 capture pull, fix its splits, and replay C6's timelines (docs/PLAN.md, C6, Protocol; antiphish/c6.py).

    uv run python scripts/c6_replay.py index [--root data/captures-c5/week] [--out data/timelines-c6] [--workers 3]
    uv run python scripts/c6_replay.py manifest [--check]
    uv run python scripts/c6_replay.py replay --split train [--allow-test] [--workers 3]

`index` reads every record once and writes <out>/index.parquet, one row per capture: the task's fields, the start,
the outcome, whether the capture has decision points, the kind of its cutoff, the hosts and registered domains of the
task and of the `loaded` page, the kit key, the record's path under --root and the SHA-256 of its bytes, and then
c6.assign's candidate split, site group, split, and drop reason. It reads no HTML. A homepage's start comes from its
record, or from <root>/tasks.sqlite when it has none. Once the manifest exists, the index keeps its splits.

`manifest` writes the manifest from the index: task_id, split, and sha256, one row for each capture with a split,
sorted by task_id. It refuses to overwrite one. `--check` hashes each record again and exits nonzero when a capture of
the manifest changed, moved split, or left the index, or when a `train` or `val` capture is not in it.

`replay` replays the index's captures of one split into <out>/<split>.parquet, one c6.SCHEMA row per decision point,
and <out>/<split>-captures.parquet, one row per capture. It refuses to read a record whose SHA-256 differs from the
manifest's, or for a capture outside the manifest from the index's, and every `train` and `val` capture must be in
the manifest. `test` needs --allow-test, because the protocol scores it once.
"""

import os

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from antiphish import c6, groups, timeline, views
from replay import BATCH, CAPTURES, MAX_WORKERS, report

ROOT = Path(__file__).resolve().parent.parent
HEADER = "task_id\tsplit\tsha256\n"
FACTS = {
    "task_id": pl.String, "label": pl.String, "source": pl.String, "kind": pl.String, "parent": pl.String,
    "started_at": pl.Float64, "outcome": pl.String, "has_points": pl.Boolean, "cutoff_kind": pl.String,
    "loaded_reg_domain": pl.String, "task_reg_domain": pl.String, "task_host": pl.String, "loaded_host": pl.String,
    "kit_key": pl.String, "path": pl.String, "sha256": pl.String,
}
C6_CAPTURES = pa.schema([*CAPTURES, ("cutoff_kind", pa.string()), ("holdings", pa.bool_())])


def facts(path: Path, root: Path) -> dict:
    """The index's model-free facts about one record."""
    data = path.read_bytes()
    record = json.loads(gzip.decompress(data))
    task = record["task"]
    pts = c6.points(record)
    loaded = views.url_host(c6.loaded_url(record, pts[0])) if pts else None
    return {
        "task_id": task["task_id"],
        "label": task["label"],
        "source": task["source"],
        "kind": task["kind"],
        "parent": task["parent"],
        "started_at": record["started_at"],
        "outcome": record["outcome"],
        "has_points": bool(pts),
        "cutoff_kind": c6.cutoff(record)[1],
        "loaded_reg_domain": None if loaded is None else views.reg_domain(loaded) if loaded else "",
        "task_reg_domain": timeline._domain(views.page_url(task["url"])),
        "task_host": c6.host(task["url"]),
        "loaded_host": loaded,
        "kit_key": c6.kit_key(task["url"]),
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def read_manifest(path: Path) -> dict[str, tuple[str, str]]:
    """task_id to (split, sha256)."""
    lines = path.read_text().splitlines()
    if lines[:1] != [HEADER.rstrip("\n")]:
        sys.exit(f"{path} does not start with the header {HEADER!r}")
    return {task_id: (split, sha) for task_id, split, sha in (line.split("\t") for line in lines[1:])}


def manifest_text(rows) -> str:
    return HEADER + "".join(f"{task_id}\t{split}\t{sha}\n" for task_id, split, sha in sorted(rows))


def index(args) -> None:
    start = time.monotonic()
    paths = sorted(args.root.glob("captures/*/*.json.gz"))
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(facts, paths, repeat(args.root), chunksize=32))
    captures = pl.DataFrame(rows, schema=FACTS)
    if captures["task_id"].n_unique() != captures.height:
        sys.exit("two records share a task_id")
    homes = captures.filter(pl.col("kind") == "home").select("task_id", "started_at")
    home_starts = groups.task_starts(args.root / "tasks.sqlite") | dict(homes.iter_rows())
    fixed = read_manifest(args.manifest) if args.manifest.exists() else None
    out = c6.assign(captures, home_starts, None if fixed is None else {t: s for t, (s, _) in fixed.items()})
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "index.parquet"
    tmp = path.with_name(path.name + ".tmp")
    out.write_parquet(tmp)
    tmp.replace(path)
    print(f"read {len(paths)} records, {args.workers} workers, {time.monotonic() - start:.0f} s, "
          f"manifest {'fixed the splits' if fixed is not None else 'not written yet'}")
    for (label, split), n in sorted(Counter(out.select("label", "split").iter_rows()).items(), key=str):
        print(f"  {label} {split}: {n}")
    print(f"dropped {dict(Counter(out['drop'].drop_nulls()).most_common())}")
    print(f"wrote {path}")


def manifest(args) -> None:
    captures = pl.read_parquet(args.out / "index.parquet", columns=["task_id", "split", "path", "sha256"])
    if not args.check:
        if args.manifest.exists():
            sys.exit(f"refusing to overwrite {args.manifest}")
        rows = captures.filter(pl.col("split").is_not_null()).select("task_id", "split", "sha256").iter_rows()
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        text = manifest_text(rows)
        args.manifest.write_text(text)
        print(f"wrote {text.count(chr(10)) - 1} captures to {args.manifest}")
        return
    fixed = read_manifest(args.manifest)
    mine = captures.filter(pl.col("task_id").is_in(list(fixed)) | pl.col("split").is_in(c6.DEV))
    now = []
    for task_id, split, path in mine.select("task_id", "split", "path").iter_rows():
        file = args.root / path
        now.append((task_id, split, hashlib.sha256(file.read_bytes()).hexdigest() if file.exists() else "missing"))
    old = manifest_text((t, s, h) for t, (s, h) in fixed.items()).splitlines()[1:]
    new = manifest_text(now).splitlines()[1:]
    if old != new:
        gone, added = sorted(set(old) - set(new)), sorted(set(new) - set(old))
        for line in gone[:10]:
            print(f"- {line}")
        for line in added[:10]:
            print(f"+ {line}")
        sys.exit(f"{args.manifest} differs from the records: {len(gone)} rows missing or changed, "
                 f"{len(added)} new or changed")
    print(f"{args.manifest} matches all {len(old)} records")


def replay_shard(jobs: list[tuple[str, str]], root: Path, split: str, part: Path) -> tuple[list[dict], list[str]]:
    """Replay records into a part file. Returns one C6_CAPTURES row per capture, and the paths of records whose
    SHA-256 is not the expected one, which are not replayed."""
    captures, changed, batch = [], [], []
    with pq.ParquetWriter(part, c6.SCHEMA, compression="zstd") as writer:
        for path, sha in jobs:
            data = (root / path).read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                changed.append(path)
                continue
            record = json.loads(gzip.decompress(data))
            task = record["task"]
            rows = c6.replay(record, split)
            cut, kind = c6.cutoff(record)
            events = record["events"]
            captures.append({
                "task_id": task["task_id"],
                "y": int(task["label"] == "phish"),
                "source": task["source"],
                "kind": task["kind"],
                "site": task["parent"] or task["task_id"],
                "outcome": record["outcome"],
                "points": len(rows),
                "cutoff_t": events[cut]["t"] - record["started_at"] if cut < len(events) else None,
                "pre_cutoff_inputs": sum(1 for e in events[:cut] if timeline._is_page(e) and e["type"] == "input"),
                "cutoff_kind": kind,
                "holdings": c6.holdings(record),
            })
            batch += rows
            if len(batch) >= BATCH:
                writer.write_table(pa.Table.from_pylist(batch, schema=c6.SCHEMA))
                batch = []
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=c6.SCHEMA))
    return captures, changed


def join(parts: list[Path], out: Path) -> None:
    """scripts/replay.py's join, for c6.SCHEMA."""
    tmp = out.with_name(out.name + ".tmp")
    with pq.ParquetWriter(tmp, c6.SCHEMA, compression="zstd") as writer:
        for part in parts:
            f = pq.ParquetFile(part)
            for i in range(f.num_row_groups):
                writer.write_table(f.read_row_group(i))
    tmp.replace(out)


def replay(args) -> None:
    if args.split in c6.HELD_OUT and not args.allow_test:
        sys.exit(f"refusing --split {args.split} without --allow-test: {args.split} is held out")
    start = time.monotonic()
    fixed = read_manifest(args.manifest) if args.manifest.exists() else {}
    if args.split in c6.DEV and not fixed:
        sys.exit(f"refusing --split {args.split} before {args.manifest} exists")
    mine = pl.read_parquet(args.out / "index.parquet", columns=["task_id", "split", "path", "sha256"]).filter(
        pl.col("split") == args.split)
    jobs, outside = [], []
    for task_id, path, sha in mine.select("task_id", "path", "sha256").iter_rows():
        if task_id in fixed and fixed[task_id][0] != args.split:
            outside.append(task_id)
        elif task_id not in fixed and args.split in c6.DEV:
            outside.append(task_id)
        jobs.append((path, fixed[task_id][1] if task_id in fixed else sha))
    if outside:
        sys.exit(f"refusing --split {args.split}: {len(outside)} captures of the index are not in {args.manifest} "
                 f"with that split, such as {outside[:5]}")

    parts_dir = args.out / f".{args.split}-parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = [parts_dir / f"{i}.parquet" for i in range(args.workers)]
    shards = [jobs[i :: args.workers] for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(replay_shard, shards, repeat(args.root), repeat(args.split), parts))
    changed = sorted(p for _, shard in results for p in shard)
    if changed:
        for part in parts:
            part.unlink()
        parts_dir.rmdir()
        sys.exit(f"refusing --split {args.split}: {len(changed)} records differ from their SHA-256, such as "
                 f"{changed[:5]}")
    out = args.out / f"{args.split}.parquet"
    join(parts, out)
    for part in parts:
        part.unlink()
    parts_dir.rmdir()
    captures = [c for shard, _ in results for c in shard]
    index_out = args.out / f"{args.split}-captures.parquet"
    pq.write_table(pa.Table.from_pylist(captures, schema=C6_CAPTURES), index_out, compression="zstd")
    print(f"read {len(jobs)} records, {args.workers} workers, {time.monotonic() - start:.0f} s")
    print(report(captures, pq.read_table(out, columns=["point", "y", "last_trigger"]), Counter()))
    kinds = Counter((("phish" if c["y"] else "benign"), c["cutoff_kind"]) for c in captures)
    print(f"cutoff kinds {dict(sorted(kinds.items()))}")
    print(f"wrote {out} and {index_out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["index", "manifest", "replay"])
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "captures-c5" / "week")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "timelines-c6")
    ap.add_argument("--manifest", type=Path, default=ROOT / "runs" / "c6" / "manifest-pull.tsv")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--check", action="store_true", help="manifest: compare the manifest with the records")
    ap.add_argument("--split", choices=list(c6.SPLITS), help="replay: the split to replay")
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        sys.exit(f"--workers must be 1 to {MAX_WORKERS}")
    if args.command == "replay" and args.split is None:
        sys.exit("replay needs --split")
    {"index": index, "manifest": manifest, "replay": replay}[args.command](args)


if __name__ == "__main__":
    main()
