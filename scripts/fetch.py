"""Download PhreshPhish shards and benchmark lists into data/raw, the verifier model into data/models, and the
SpecularNet release into data/specularnet. Safe to rerun: existing files are skipped."""
import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request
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


SPECULARNET = DATA / "specularnet"
SPECULARNET_URL = "https://raw.githubusercontent.com/stlssg/SpecularNet/31ae3ba3f6d81c15de3e1c155cebecb09d0afc81/"
SPECULARNET_FILES = {  # path in the repo at the pinned commit (MIT): sha256
    "data/pretrained_model/SpecularNet_with_domain.ckpt": "ffede1a203bea7463d6dfac9bf24e66305b38f00567830efb03b62f99b284a65",
    "data/pretrained_model/SpecularNet_without_domain.ckpt": "753aa65b00fa36d94dcff0e62892ab9fb34ba6694d73ec22ecba1a7eb346c139",
    "data/Word2Vec_model/word2vec_dom_tree.model": "c70e7324facfbf3723f7706cb368b99ff6131b8f062108f1fb49e7c7194cd517",
    "data/Word2Vec_model/word2vec_domain_name.model": "05222570ab77f26a687fa6e6758640f153949491a0ae85672f602e5148f14ce3",
    "data/utility/tags_html.pickle": "c76dc0496a89bbebb83b9988843c0f991fa37f155ed073eddc46c67b3687e29e",
    "data/utility/attributes_html.pickle": "0f741b6d910cac1d9d974df5f031b260c45d594d32964b843c3d4fc6be97d028",
}
EXPORT_VOCAB = Path(__file__).resolve().parent / "export_specularnet_vocab.py"


def fetch_specularnet() -> Path:
    """The released checkpoints, Word2Vec models and tag lists, then vocab.npz exported from them.

    The export unpickles gensim models, so it runs in a throwaway env and gensim never enters the project deps.
    """
    SPECULARNET.mkdir(parents=True, exist_ok=True)
    for path, expected in SPECULARNET_FILES.items():
        dst = SPECULARNET / Path(path).name
        if not dst.exists():
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            with urllib.request.urlopen(SPECULARNET_URL + path, timeout=60) as r:
                tmp.write_bytes(r.read())
            os.replace(tmp, dst)
        digest = hashlib.sha256(dst.read_bytes()).hexdigest()
        if digest != expected:
            sys.exit(f"{dst}: sha256 {digest}, expected {expected}")
    vocab = SPECULARNET / "vocab.npz"
    if not vocab.exists():
        cmd = ["uv", "run", "--isolated", "--no-project", "--with", "gensim==4.3.3", "python", "-I", str(EXPORT_VOCAB), str(SPECULARNET)]
        subprocess.run(cmd, check=True)
    return vocab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-shards", type=int, default=12, help="first N train shards (56 total)")
    ap.add_argument("--test-shards", type=int, default=N_SHARDS["test"], help="first N test shards (21 total)")
    args = ap.parse_args()

    fetch_model()
    fetch_specularnet()
    snapshot_download(REPO, repo_type="dataset", local_dir=RAW, revision=REVISION, allow_patterns=["benchmark/*"])
    for split, n in (("test", args.test_shards), ("train", args.train_shards)):
        for i in range(min(n, N_SHARDS[split])):
            # hf_hub_download reuses a local file only when its recorded commit matches REVISION.
            hf_hub_download(REPO, f"data/{split}-{i:03d}.parquet", repo_type="dataset", revision=REVISION, local_dir=RAW)


if __name__ == "__main__":
    main()
