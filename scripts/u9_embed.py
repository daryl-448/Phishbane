"""Resumable offline EmbeddingGemma vector cache builder for Unit 9 (all U5/U6 + C5/C6 kept captures).

    uv run --offline python scripts/u9_embed.py [--out data/u9/emb] [--seed-cache data/eg-uses/emb]

Collects every unique page_context(title, text) and host_context(host) across all kept captures (population phish/scam
and all benign captures with decision points) of U5 (train, val, test, test2) and C6 (train, val, test).
Seeds from any existing cache (such as data/eg-uses/emb), L2-normalizes every vector to unit length float32, and
embeds only the missing strings on the local GPU via MediaPipe TextEmbedder. Flushes checkpoints every 2,000 strings.
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from antiphish.u9 import host_context, normalize_rows, page_context, string_digest

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "data" / "models" / "embeddinggemma-2-text-270m.litertlm"

U5_SPLITS = [
    ("train", ROOT / "data/timelines/train.parquet", ROOT / "runs/u5/scores-train.parquet"),
    ("val", ROOT / "data/timelines/val.parquet", ROOT / "runs/u5/scores-val.parquet"),
    ("test", ROOT / "data/timelines/test.parquet", ROOT / "runs/u5/scores-test.parquet"),
    ("test2", ROOT / "data/timelines/test2.parquet", ROOT / "runs/u6/refit/scores-test2.parquet"),
]
C6_SPLITS = [
    ("train", ROOT / "data/timelines-c6/train.parquet", ROOT / "runs/c6/scores-train.parquet"),
    ("val", ROOT / "data/timelines-c6/val.parquet", ROOT / "runs/c6/scores-val.parquet"),
    ("test", ROOT / "data/timelines-c6/test.parquet", ROOT / "runs/c6/scores-test.parquet"),
]


def collect_strings(include_all: bool = False) -> dict[str, str]:
    """Collect unique digest -> string over all U5 and C6 kept captures (or all captures if include_all)."""
    strings: dict[str, str] = {}
    for _split, tl_path, sc_path in [*U5_SPLITS, *C6_SPLITS]:
        if not tl_path.exists():
            continue
        df = pl.read_parquet(tl_path, columns=["task_id", "point", "title", "text", "host"]).filter(
            pl.col("point").is_in(["loaded", "last"])
        )
        if not include_all and sc_path.exists():
            sc = pl.read_parquet(sc_path, columns=["task_id", "y", "drop"])
            keep = sc.filter(pl.col("drop").is_null() | (pl.col("y") == 0)).select("task_id")
            df = df.join(keep, on="task_id", how="semi")
        for title, text, host in df.select("title", "text", "host").iter_rows():
            for s in (page_context(title, text), host_context(host)):
                strings.setdefault(string_digest(s), s)
    return strings


def load_cache(cache_dir: Path) -> tuple[list[str], list[np.ndarray]]:
    keys_path, vec_path = cache_dir / "keys.txt", cache_dir / "vecs.npy"
    if not (keys_path.exists() and vec_path.exists()):
        return [], []
    keys = keys_path.read_text().split()
    vecs = normalize_rows(np.load(vec_path))
    assert len(keys) == len(vecs), (len(keys), len(vecs))
    return keys, list(vecs)


def save_cache(out: Path, keys: list[str], vecs: list[np.ndarray]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tmp_vec = out / "vecs.tmp.npy"
    np.save(tmp_vec, np.stack(vecs).astype(np.float32))
    tmp_vec.replace(out / "vecs.npy")
    tmp_keys = out / "keys.tmp.txt"
    tmp_keys.write_text("\n".join(keys))
    tmp_keys.replace(out / "keys.txt")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "u9" / "emb")
    ap.add_argument("--seed-cache", type=Path, default=ROOT / "data" / "eg-uses" / "emb")
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--include-all", action="store_true", help="embed all points including dropped phish/scam")
    ap.add_argument("--flush-every", type=int, default=2000)
    ap.add_argument("--allow-network", action="store_true", help="skip offline network check")
    args = ap.parse_args(argv)

    if not args.allow_network:
        try:
            socket.create_connection(("1.1.1.1", 53), timeout=1)
            sys.exit("network is up; run offline or under unshare -n")
        except OSError:
            pass

    strings = collect_strings(include_all=args.include_all)
    done_keys, done_vecs = load_cache(args.out)
    have = set(done_keys)

    if args.seed_cache and args.seed_cache.exists() and args.seed_cache.resolve() != args.out.resolve():
        s_keys, s_vecs = load_cache(args.seed_cache)
        seeded = 0
        for k, v in zip(s_keys, s_vecs):
            if k in strings and k not in have:
                done_keys.append(k)
                done_vecs.append(v)
                have.add(k)
                seeded += 1
        if seeded:
            save_cache(args.out, done_keys, done_vecs)
            print(f"seeded {seeded:,} unit-norm vectors from {args.seed_cache}", flush=True)

    todo = [(k, s) for k, s in strings.items() if k not in have]
    print(f"target strings: {len(strings):,} | cached: {len(done_keys):,} | to embed: {len(todo):,}", flush=True)
    if not todo:
        print("all target strings already cached", flush=True)
        return

    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.text import text_embedder as te

    base = BaseOptions(model_asset_path=str(args.model), delegate=BaseOptions.Delegate.GPU)
    embedder = te.TextEmbedder.create_from_options(te.TextEmbedderOptions(base_options=base))
    fmt = te.TextFormatContext(task_type=te.EmbeddingType.CLASSIFICATION, role=te.TextRole.QUERY)

    t0 = time.time()
    halvings = 0
    for i, (k, s) in enumerate(todo):
        cur = s
        while True:
            try:
                v = np.asarray(embedder.embed(cur, fmt).embeddings[0].embedding, dtype=np.float32)
                break
            except ValueError as err:
                if "exceeds maximum" not in str(err) or len(cur) < 50:
                    raise
                cur = cur[: len(cur) // 2]
                halvings += 1
        assert v.shape == (768,) and np.isfinite(v).all(), (k, v.shape)
        norm = float(np.linalg.norm(v))
        if norm > 1e-12:
            v = v / np.float32(norm)
        done_keys.append(k)
        done_vecs.append(v)
        if (i + 1) % args.flush_every == 0:
            save_cache(args.out, done_keys, done_vecs)
            rate_ms = (time.time() - t0) / (i + 1) * 1000
            eta_min = (len(todo) - i - 1) * (rate_ms / 1000) / 60
            print(f"{i + 1:,}/{len(todo):,} ({rate_ms:.1f} ms/str, ETA {eta_min:.1f} min, halvings={halvings})", flush=True)

    embedder.close()
    save_cache(args.out, done_keys, done_vecs)
    print(f"done: {len(done_keys):,} cached vectors, halvings={halvings}, elapsed={(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
