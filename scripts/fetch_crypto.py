"""Download pinned copies of the crypto scam page datasets into data/crypto/raw (docs/PLAN.md, C2).

    .venv/bin/python scripts/fetch_crypto.py [--workers 4]
    .venv/bin/python scripts/fetch_crypto.py --images ids.txt

ScamFerret (GPL-3.0): the crypto and investment sets of its train set (dataset_training/, the development part) and
its eval set (dataset/, held out), each a groundtruth_url.txt and 200 gzipped top pages, from raw.githubusercontent.com
at a pinned commit. Each file is checked against the git blob sha1 that the GitHub tree API lists for that commit, and
lands at data/crypto/raw/scamferret/<repo path>. The screenshots are skipped.

ScamWeb (annotations CC BY 4.0): the rows of the samples config whose registry key is in SOURCES, at a pinned
revision. Each source shard becomes data/crypto/raw/scamweb/samples/<shard>, holding only those rows and LOCAL's
columns, so neither the screenshots nor the other subtypes' MHTML are fetched beyond the row groups that hold a wanted
row. The preview, the shard list, and the fixed split and taxonomy from the ScamWeb code repo land beside them.

Safe to rerun: a file that exists and matches its pinned hash is skipped, a local shard counts as complete because it
is written to a temp file and renamed, and a local shard whose MHTML hashes differ from the previous manifest is
fetched again. data/crypto/raw/manifest.json is rewritten from the files on disk at the end of each run. --images
fetches the screenshots of the listed ScamWeb sample_ids to data/crypto/raw/scamweb/images/ and leaves the manifest.

Only github.com, raw.githubusercontent.com, api.github.com and huggingface.co are contacted. No URL listed in a
dataset is ever fetched.
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "crypto" / "raw"
MANIFEST = RAW / "manifest.json"

SF_REPO = "ScamFerret/artifact"
SF_COMMIT = "8cf8dc631edafe584141e2f95f0c0f51855fb7bc"
SF_PARTS = {"dataset_training": "dev", "dataset": "heldout"}
SF_DIR = RAW / "scamferret"
SF_PAGES_PER_LIST = 200

SW_REPO = "kirco567/ScamWeb-Dataset"
SW_REVISION = "ced50276c4da370b08d7902e14be4afb534926e9"
SW_CODE_REPO = "Kirito14IT/ScamWeb"
SW_CODE_COMMIT = "354295d2317573af7403e02c40555a6fe53f5c0a"
SW_HF_FILES = ("shards_manifest.json", "preview/full-00000-of-00001.parquet")
SW_CODE_FILES = ("metadata/fixed_split_v1.json", "metadata/taxonomy_support.csv")
SW_PARTS = {"train": "dev", "validation": "dev", "test": "heldout"}
SW_DIR = RAW / "scamweb"
SW_IMAGES = SW_DIR / "images"


@dataclass(frozen=True)
class Source:
    category: str
    label: str
    threat: str
    subtype: str | None


# One row per source set: (dataset, registry key) to what the import writes. A ScamFerret key is <kind>/<category> of
# its folder names; a ScamWeb key is the exact scam_type, or benign for its benign rows.
SOURCES = {
    ("scamferret", "scam/cryptocurrency"): Source("cryptocurrency", "phish", "investment", None),
    ("scamferret", "scam/investment"): Source("investment", "phish", "investment", None),
    ("scamferret", "legitimate/cryptocurrency"): Source("cryptocurrency", "benign", "none", None),
    ("scamferret", "legitimate/investment"): Source("investment", "benign", "none", None),
    ("scamweb", "Cryptocurrency Investment Scam"): Source("cryptocurrency_investment", "phish", "investment", "crypto_investment"),
    ("scamweb", "Online Investment Scam"): Source("online_investment", "phish", "investment", "online_investment"),
    ("scamweb", "Romance Scam"): Source("romance", "phish", "unknown", "romance"),
    ("scamweb", "benign"): Source("benign", "benign", "none", None),
}

LOCAL = pa.schema(
    [
        ("sample_id", pa.string()),
        ("category", pa.string()),
        ("url", pa.string()),
        ("title", pa.string()),
        ("scam_type", pa.string()),
        ("language", pa.string()),
        ("image_available", pa.bool_()),
        ("mhtml_path", pa.string()),
        ("mhtml_bytes", pa.binary()),
        ("source_row_group", pa.int32()),
        ("source_row", pa.int32()),
    ]
)
SOURCE_COLUMNS = [f.name for f in LOCAL if not f.name.startswith("source_")]


def scamweb_key(category: str, scam_type: str | None) -> str:
    return "benign" if category == "benign" else scam_type or ""


def split_key(sample_id: str) -> str:
    """The key of a sample in fixed_split_v1.json: scam/17 is 17 and benign/17 is benign_17 there."""
    kind, _, n = sample_id.partition("/")
    return n if kind == "scam" else f"{kind}_{n}"


def scamferret_lists() -> list[str]:
    """The folder of each wanted ScamFerret URL list, as <set>/<kind>_websites/<category>."""
    keys = [key for dataset, key in SOURCES if dataset == "scamferret"]
    return [f"{s}/{key.split('/')[0]}_websites/{key.split('/')[1]}" for s in SF_PARTS for key in keys]


class Metered:
    """A remote file that counts the bytes read from it."""

    def __init__(self, f):
        self.f, self.n = f, 0

    def read(self, size=-1):
        data = self.f.read(size)
        self.n += len(data)
        return data

    def __getattr__(self, name):
        return getattr(self.f, name)


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def http_get(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)


def github_tree(repo: str, commit: str) -> dict[str, str]:
    """path: git blob sha1 of every file at the commit."""
    tree = json.loads(http_get(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"))
    if tree.get("truncated") or tree.get("sha") != commit:
        sys.exit(f"{repo}@{commit}: the tree API returned a truncated or other tree")
    return {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}


def write_atomic(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst)


def fetch_github_file(repo: str, commit: str, path: str, sha1: str, dst: Path) -> int:
    """Download one file unless dst already has its blob sha1. Returns the bytes fetched."""
    if dst.exists() and git_blob_sha1(dst.read_bytes()) == sha1:
        return 0
    data = http_get(f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(path)}")
    if git_blob_sha1(data) != sha1:
        raise ValueError(f"{repo}/{path}: blob sha1 {git_blob_sha1(data)}, expected {sha1}")
    write_atomic(dst, data)
    return len(data)


def fetch_scamferret(workers: int) -> tuple[dict, int]:
    tree = github_tree(SF_REPO, SF_COMMIT)
    folders = scamferret_lists()
    files = {
        p: sha
        for p, sha in tree.items()
        for folder in folders
        if p == f"{folder}/groundtruth_url.txt" or (p.startswith(f"{folder}/toppage_html/") and p.endswith(".html.gz"))
    }
    with ThreadPoolExecutor(workers) as pool:
        fetched = sum(pool.map(lambda p: fetch_github_file(SF_REPO, SF_COMMIT, p, files[p], SF_DIR / p), sorted(files)))
    pages = Counter(p.split("/toppage_html/")[0] for p in files if "/toppage_html/" in p)
    for p in files:
        if p.endswith(".gz"):
            gzip.decompress((SF_DIR / p).read_bytes())
    return {"repo": SF_REPO, "commit": SF_COMMIT, "pages": dict(sorted(pages.items())), "files": dict(sorted(files.items()))}, fetched


def fetch_hf_file(fs: HfFileSystem, info, dst: Path) -> int:
    """Download one file of the ScamWeb dataset unless dst already has its LFS sha256 or git blob sha1."""
    def ok(data: bytes) -> bool:
        return hashlib.sha256(data).hexdigest() == info.lfs.sha256 if info.lfs else git_blob_sha1(data) == info.blob_id

    if dst.exists() and ok(dst.read_bytes()):
        return 0
    with fs.open(f"datasets/{SW_REPO}@{SW_REVISION}/{info.path}", "rb") as f:
        data = f.read()
    if not ok(data):
        raise ValueError(f"{SW_REPO}/{info.path}: hash differs from the tree at {SW_REVISION}")
    write_atomic(dst, data)
    return len(data)


def fetch_shard(fs: HfFileSystem, shard: str, wanted: set[str], dst: Path) -> int:
    """Copy the wanted rows of one source shard to dst. Only the sample_id column of each row group is read first, and
    only a row group with a wanted row is read further, in SOURCE_COLUMNS. Returns the bytes read."""
    tmp = dst.with_name(dst.name + ".tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with fs.open(f"datasets/{SW_REPO}@{SW_REVISION}/{shard}", "rb", block_size=1 << 16) as remote:
        f = Metered(remote)
        source = pq.ParquetFile(f)
        with pq.ParquetWriter(tmp, LOCAL, compression="zstd") as writer:
            for g in range(source.metadata.num_row_groups):
                ids = source.read_row_group(g, columns=["sample_id"]).column(0).to_pylist()
                rows = [i for i, s in enumerate(ids) if s in wanted]
                if not rows:
                    continue
                t = source.read_row_group(g, columns=SOURCE_COLUMNS).take(rows)
                t = t.append_column("source_row_group", pa.array([g] * len(rows), pa.int32()))
                t = t.append_column("source_row", pa.array(rows, pa.int32()))
                writer.write_table(t.cast(LOCAL))
    os.replace(tmp, dst)
    return f.n


def local_rows(shard: str, path: Path) -> dict[str, dict]:
    """sample_id: where the row sits in the source shard and the sha256 of its MHTML bytes (null when it has none)."""
    out = {}
    reader = pq.ParquetFile(path)
    cols = ["sample_id", "category", "scam_type", "image_available", "mhtml_bytes", "source_row_group", "source_row"]
    for batch in reader.iter_batches(batch_size=16, columns=cols):
        for r in batch.to_pylist():
            b = r["mhtml_bytes"]
            out[r["sample_id"]] = {
                "shard": shard,
                "row_group": r["source_row_group"],
                "row": r["source_row"],
                "key": scamweb_key(r["category"], r["scam_type"]),
                "image_available": r["image_available"],
                "mhtml_sha256": hashlib.sha256(b).hexdigest() if b is not None else None,
                "mhtml_size": len(b) if b is not None else None,
            }
    return out


def _hashes(rows: dict[str, dict]) -> dict[str, str | None]:
    return {s: r["mhtml_sha256"] for s, r in rows.items()}


def fetch_scamweb(workers: int, previous: dict) -> tuple[dict, int]:
    fs = HfFileSystem()
    infos = {i.path: i for i in HfApi().get_paths_info(SW_REPO, list(SW_HF_FILES), revision=SW_REVISION, repo_type="dataset")}
    fetched = sum(fetch_hf_file(fs, infos[p], SW_DIR / p) for p in SW_HF_FILES)
    tree = github_tree(SW_CODE_REPO, SW_CODE_COMMIT)
    fetched += sum(fetch_github_file(SW_CODE_REPO, SW_CODE_COMMIT, p, tree[p], SW_DIR / p) for p in SW_CODE_FILES)

    preview = pl.read_parquet(SW_DIR / SW_HF_FILES[1], columns=["sample_id", "category", "scam_type"])
    keys = {key for dataset, key in SOURCES if dataset == "scamweb"}
    wanted = {s for s, c, t in preview.iter_rows() if scamweb_key(c, t) in keys}
    shards = [s["path"] for s in json.loads((SW_DIR / SW_HF_FILES[0]).read_text())["shards"] if s["config"] == "samples"]
    before = defaultdict(dict)
    for sample_id, row in previous.get("rows", {}).items():
        before[row["shard"]][sample_id] = row

    def one(shard: str) -> tuple[dict, int]:
        dst = SW_DIR / shard
        if dst.exists():
            rows = local_rows(shard, dst)
            if not before[shard] or _hashes(rows) == _hashes(before[shard]):
                return rows, 0
        n = fetch_shard(fs, shard, wanted, dst)
        print(f"{shard}: {n / 1e6:,.0f} MB read", flush=True)
        return local_rows(shard, dst), n

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, shards))
    rows = {s: r for shard_rows, _ in results for s, r in shard_rows.items()}
    split = json.loads((SW_DIR / SW_CODE_FILES[0]).read_text())["sample_to_split"]
    for sample_id, row in rows.items():
        row["split"] = split.get(split_key(sample_id))
    missing = sorted(wanted - rows.keys())
    if missing or len(rows) != len(wanted):
        sys.exit(f"ScamWeb: {len(missing)} wanted rows missing (first {missing[:5]}), {len(rows)} fetched for {len(wanted)}")
    files = {p: (infos[p].lfs.sha256 if infos[p].lfs else infos[p].blob_id) for p in SW_HF_FILES}
    files |= {p: tree[p] for p in SW_CODE_FILES}
    counts = Counter(r["key"] for r in rows.values())
    return {
        "repo": SW_REPO,
        "revision": SW_REVISION,
        "code_repo": SW_CODE_REPO,
        "code_commit": SW_CODE_COMMIT,
        "files": files,
        "counts": dict(sorted(counts.items())),
        "rows": dict(sorted(rows.items())),
    }, fetched + sum(n for _, n in results)


def check(manifest: dict) -> list[str]:
    """What the fetched copy lacks against the pinned datasets; empty when complete."""
    errors = []
    sf, sw = manifest["scamferret"], manifest["scamweb"]
    lists = scamferret_lists()
    if sorted(sf["pages"]) != sorted(lists) or any(n != SF_PAGES_PER_LIST for n in sf["pages"].values()):
        errors.append(f"ScamFerret pages per list {sf['pages']}, want {SF_PAGES_PER_LIST} in each of {len(lists)}")
    if sum(p.endswith("/groundtruth_url.txt") for p in sf["files"]) != len(lists):
        errors.append("ScamFerret: a URL list is missing")
    if no_split := [s for s, r in sw["rows"].items() if r["split"] not in SW_PARTS]:
        errors.append(f"ScamWeb: {len(no_split)} rows are not in the fixed split, such as {no_split[:5]}")
    split = json.loads((SW_DIR / SW_CODE_FILES[0]).read_text())["stratum_split_counts"]
    for key in sw["counts"]:
        have = Counter(r["split"] for r in sw["rows"].values() if r["key"] == key)
        if have != Counter(split[key]):
            errors.append(f"ScamWeb {key}: split counts {dict(have)}, the fixed split says {split[key]}")
    return errors


def fetch_images(ids_file: Path) -> None:
    """Fetch the screenshot of each listed sample_id, reading only the image column of the row groups that hold one."""
    rows = json.loads(MANIFEST.read_text())["scamweb"]["rows"]
    ids = [s for s in ids_file.read_text().split() if s]
    if unknown := [s for s in ids if s not in rows]:
        sys.exit(f"{ids_file}: {len(unknown)} sample_ids are not fetched rows, such as {unknown[:5]}")
    todo = defaultdict(lambda: defaultdict(list))
    for s in ids:
        if not (SW_IMAGES / f"{s.replace('/', '_')}.png").exists():
            todo[rows[s]["shard"]][rows[s]["row_group"]].append(s)
    fs, n, t0 = HfFileSystem(), 0, time.perf_counter()
    for shard, groups in sorted(todo.items()):
        with fs.open(f"datasets/{SW_REPO}@{SW_REVISION}/{shard}", "rb", block_size=1 << 16) as remote:
            f = Metered(remote)
            source = pq.ParquetFile(f)
            for g, wanted in sorted(groups.items()):
                t = source.read_row_group(g, columns=["sample_id", "image"]).to_pylist()
                for s in wanted:
                    r = t[rows[s]["row"]]
                    if r["sample_id"] != s:
                        sys.exit(f"{shard} row group {g}: row {rows[s]['row']} is {r['sample_id']}, expected {s}")
                    if image := (r["image"] or {}).get("bytes"):
                        write_atomic(SW_IMAGES / f"{s.replace('/', '_')}.png", image)
                    else:
                        print(f"{s}: no screenshot in the dataset")
            n += f.n
    have = sum((SW_IMAGES / f"{s.replace('/', '_')}.png").exists() for s in ids)
    print(f"{have} of {len(ids)} screenshots in {SW_IMAGES}; {n / 1e6:,.0f} MB read in {time.perf_counter() - t0:.0f}s")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--images", type=Path, help="file of ScamWeb sample_ids whose screenshots to fetch")
    args = ap.parse_args(argv)
    if args.images:
        fetch_images(args.images)
        return

    t0 = time.perf_counter()
    previous = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    sf, sf_bytes = fetch_scamferret(2 * args.workers)
    print(f"ScamFerret: {len(sf['files'])} files, {sf_bytes / 1e6:,.1f} MB fetched", flush=True)
    sw, sw_bytes = fetch_scamweb(args.workers, previous.get("scamweb", {}))
    manifest = {"scamferret": sf, "scamweb": sw}
    if errors := check(manifest):
        sys.exit("\n".join(errors))
    write_atomic(MANIFEST, json.dumps(manifest, indent=1).encode())
    parts = Counter((r["key"], SW_PARTS[r["split"]]) for r in sw["rows"].values())
    print(f"ScamFerret pages per list: {sf['pages']}")
    no_mhtml = sorted(s for s, r in sw["rows"].items() if r["mhtml_sha256"] is None)
    print(f"ScamWeb rows: {sw['counts']}, by part: {dict(sorted(parts.items()))}")
    print(f"ScamWeb rows with no MHTML bytes in the dataset: {len(no_mhtml)} {no_mhtml[:10]}")
    print(f"fetched {(sf_bytes + sw_bytes) / 1e9:,.2f} GB in {time.perf_counter() - t0:,.0f}s; wrote {MANIFEST}")


if __name__ == "__main__":
    main()
