"""Write or check the manifest of one split's capture records (docs/PLAN.md, U5, Protocol, Splits).

    uv run python scripts/u5_manifest.py --split test [--root data/captures] [--out runs/u5/manifest-test.tsv]
    uv run python scripts/u5_manifest.py --split test --check

A capture is in the split by scripts/replay.py's rule, so the manifest lists the captures that `replay.py --split`
reads. The manifest is tab-separated with a header, sorted by task_id: task_id, the record's path under --root, and the
SHA-256 of the record file's bytes. The protocol commits the test manifest before any test capture is scored. --check
recomputes it and exits nonzero on any difference, so each later step can show that it read the same records.
"""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

from antiphish import timeline
from replay import capture_paths, home_start, homepage_starts, skip_reason

ROOT = Path(__file__).resolve().parent.parent
HEADER = "task_id\tpath\tsha256\n"


def manifest(root: Path, split: str) -> str:
    homes = homepage_starts(root / "tasks.sqlite")
    rows = []
    for path in capture_paths(root, split):
        data = path.read_bytes()
        record = json.loads(gzip.decompress(data))
        if skip_reason(record, home_start(record, homes), split) is None:
            rows.append((record["task"]["task_id"], path.relative_to(root).as_posix(), hashlib.sha256(data).hexdigest()))
    return HEADER + "".join("\t".join(r) + "\n" for r in sorted(rows))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=list(timeline.SPLITS))
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "captures")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    out = args.out or ROOT / "runs" / "u5" / f"manifest-{args.split}.tsv"

    text = manifest(args.root, args.split)
    n = text.count("\n") - 1
    if not args.check:
        out.write_text(text)
        print(f"wrote {n} {args.split} records to {out}")
        return
    old = out.read_text().splitlines()[1:]
    new = text.splitlines()[1:]
    if old != new:
        gone, added = sorted(set(old) - set(new)), sorted(set(new) - set(old))
        for line in gone[:10]:
            print(f"- {line}")
        for line in added[:10]:
            print(f"+ {line}")
        sys.exit(f"{out} differs from the records: {len(gone)} rows missing or changed, {len(added)} new or changed")
    print(f"{out} matches all {n} {args.split} records")


if __name__ == "__main__":
    main()
