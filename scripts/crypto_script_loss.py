"""How far stage 1's flags move on PhreshPhish val when a page has no <script> elements (docs/PLAN.md, C2).

ScamWeb saved its pages as Blink MHTML snapshots, which hold no <script> elements, so stage 1 sees every ScamWeb page
without its script features. This check reads only val. It streams the raw train shards, keeps the val rows, and
builds three StaticView rows per page: from the raw HTML, from the HTML parsed and serialized again, and from that
HTML with every <script> element removed. It scores each with data/models/<run>.pkl and prints FPR and TPR at each
run's val thresholds, which come from the raw rows and so equal scripts/evaluate.py's, and the score shift on pages
that had scripts. The raw rows must reproduce runs/<run>/scores-val.parquet.

    flock <heavy.lock> .venv/bin/python scripts/crypto_script_loss.py
"""

import os

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import pickle
import re
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from selectolax.lexbor import LexborHTMLParser

from antiphish.splits import split_val
from antiphish.views import SCHEMA, static_view
from capture_review import wilson
from evaluate import VAL_FPRS, threshold_at_fpr
from score_pages import RUNS

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "data"
VARIANTS = ("raw", "serialized", "no_scripts")
_OPTION = re.compile(r"<(/?)(option)\b", re.IGNORECASE)


def variants(page: dict) -> dict[str, dict]:
    """The page's StaticView rows from its raw HTML, its HTML serialized again, and that HTML without <script>
    elements. Options are renamed before the parse, as static_view does, and static_view reads the renamed tags."""
    tree = LexborHTMLParser(_OPTION.sub(r"<\1x-\2", page["html"] or ""))
    serialized = tree.html or ""
    for script in tree.css("script"):
        script.decompose()
    return {
        "raw": static_view(page),
        "serialized": static_view(page | {"html": serialized}),
        "no_scripts": static_view(page | {"html": tree.html or ""}),
    }


def val_views() -> dict[str, pl.DataFrame]:
    _, val = split_val(pl.read_parquet(ROOT / "data" / "features" / "train-*.parquet", columns=["sha256", "y", "date"]))
    want, rows = set(val["sha256"]), {v: [] for v in VARIANTS}
    for shard in sorted(RAW.glob("train-*.parquet")):
        reader = pq.ParquetFile(shard, buffer_size=1 << 20, pre_buffer=False)
        columns = ["sha256", "url", "html", "label", "target", "date"]
        for batch in reader.iter_batches(batch_size=32, columns=columns, use_threads=False):
            for page in batch.to_pylist():
                if page["sha256"] in want:
                    for v, row in variants(page).items():
                        rows[v].append(row)
    if len(rows["raw"]) != len(want):
        raise SystemExit(f"found {len(rows['raw'])} of {len(want)} val rows in {RAW}")
    return {v: pl.from_arrow(pa.Table.from_pylist(r, schema=SCHEMA)) for v, r in rows.items()}


def main() -> None:
    views = val_views()
    for run in RUNS:
        model = pickle.loads((ROOT / "data" / "models" / f"{run}.pkl").read_bytes())
        scored = {v: df.select("sha256", "y", "n_scripts").with_columns(score=model.decision_function(df)) for v, df in views.items()}
        saved = pl.read_parquet(ROOT / "runs" / run / "scores-val.parquet")
        diff = scored["raw"].join(saved, on="sha256", suffix="_saved").select((pl.col("score") - pl.col("score_saved")).abs().max())
        print(f"{run}: raw rows vs runs/{run}/scores-val.parquet, max difference {diff.item()}")
        benign = scored["raw"].filter(pl.col("y") == 0)["score"].to_numpy()
        for fpr in VAL_FPRS:
            t = threshold_at_fpr(benign, fpr)
            print(f"  val threshold for FPR {fpr:g}: {t:.4f}")
            for v, df in scored.items():
                b, p = (df.filter(pl.col("y") == y)["score"].to_numpy() for y in (0, 1))
                fp, tp = int((b > t).sum()), int((p > t).sum())
                lo, hi = wilson(fp, len(b))
                print(f"    {v:10} FPR {fp}/{len(b)} = {fp / len(b):.4f} [{lo:.4f}, {hi:.4f}], TPR {tp}/{len(p)} = {tp / len(p):.3f}")
        shift = scored["no_scripts"]["score"].to_numpy() - scored["raw"]["score"].to_numpy()
        y, had = scored["raw"]["y"].to_numpy(), scored["raw"]["n_scripts"].to_numpy() > 0
        for label, name in ((0, "benign"), (1, "phish")):
            s = shift[(y == label) & had]
            p10, p50, p90 = np.percentile(s, [10, 50, 90])
            print(f"  {name} pages with scripts ({len(s)}): score shift without them, median {p50:+.3f}, p10 {p10:+.3f}, p90 {p90:+.3f}")


if __name__ == "__main__":
    main()
