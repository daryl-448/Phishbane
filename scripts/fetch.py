"""Download PhreshPhish shards and benchmark lists into data/raw, and the verifier model into data/models.
Safe to rerun: existing files are skipped."""
import argparse
import hashlib
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPO = "phreshphish/phreshphish"
REVISION = "eca603e0ecd4f698f8d4d226c088659e72681239"  # dataset v1.0.1 as downloaded 2026-11-19; every reported number uses it
DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"
N_SHARDS = {"train": 56, "test": 21}

VERIFIER_MODEL = DATA / "models" / "embeddinggemma-2-text-270m.litertlm"
MODEL_REPO = "litert-community/embeddinggemma-2-text-270m-litert-lm"
MODEL_REVISION = "9be6e8b90982095dc05c2bd162e4b954ee4dbac7"  # the revision U1 measured
MODEL_SHA256 = "2d079ee2f6f066b1f368e8d7c819f55214eaef1d0513b312321901f30ab286fb"


def fetch_model() -> Path:
    if not VERIFIER_MODEL.exists():
        hf_hub_download(MODEL_REPO, VERIFIER_MODEL.name, revision=MODEL_REVISION, local_dir=VERIFIER_MODEL.parent)
    digest = hashlib.sha256(VERIFIER_MODEL.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        sys.exit(f"{VERIFIER_MODEL}: sha256 {digest}, expected {MODEL_SHA256}")
    return VERIFIER_MODEL


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-shards", type=int, default=12, help="first N train shards (56 total)")
    ap.add_argument("--test-shards", type=int, default=N_SHARDS["test"], help="first N test shards (21 total)")
    args = ap.parse_args()

    fetch_model()
    snapshot_download(REPO, repo_type="dataset", local_dir=RAW, revision=REVISION, allow_patterns=["benchmark/*"])
    for split, n in (("test", args.test_shards), ("train", args.train_shards)):
        for i in range(min(n, N_SHARDS[split])):
            # hf_hub_download reuses a local file only when its recorded commit matches REVISION.
            hf_hub_download(REPO, f"data/{split}-{i:03d}.parquet", repo_type="dataset", revision=REVISION, local_dir=RAW)


if __name__ == "__main__":
    main()
