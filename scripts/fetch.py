"""Download PhreshPhish shards and benchmark lists into data/raw. Safe to rerun: existing files are skipped."""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPO = "phreshphish/phreshphish"
REVISION = "eca603e0ecd4f698f8d4d226c088659e72681239"  # dataset v1.0.1 as downloaded 2026-11-19; every reported number uses it
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
N_SHARDS = {"train": 56, "test": 21}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-shards", type=int, default=12, help="first N train shards (56 total)")
    ap.add_argument("--test-shards", type=int, default=N_SHARDS["test"], help="first N test shards (21 total)")
    args = ap.parse_args()

    snapshot_download(REPO, repo_type="dataset", local_dir=RAW, revision=REVISION, allow_patterns=["benchmark/*"])
    for split, n in (("test", args.test_shards), ("train", args.train_shards)):
        for i in range(min(n, N_SHARDS[split])):
            name = f"data/{split}-{i:03d}.parquet"
            if not (RAW / name).exists():
                hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=RAW)
                print("fetched", name, flush=True)


if __name__ == "__main__":
    main()
