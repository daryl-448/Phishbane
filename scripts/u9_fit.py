"""Fit, verify, and refit Unit 9's brand-free two-tier text/host + EmbeddingGemma cascade (docs/PLAN.md, U9).

    uv run python scripts/u9_fit.py verify [--emb data/u9/emb] [--out runs/u9/verify]
    uv run python scripts/u9_fit.py refit  [--emb data/u9/emb] [--out runs/u9/refit]

`verify` trains on the earlier weeks — U5 (train, val, test) + C6 (train, val) — and evaluates once on the two
later held-out weeks that the recipe never saw during design:
  - U5 test2 (2026-12-05 to 2026-12-12): vs `stage1-at-load` and `u6-refit` (feed, hand-labelled credential,
    hand-labelled scam, unseen kits, notfound/dropped benign, and shipped-threshold FPR).
  - C6 test (2026-12-06 to 2026-12-13): vs `stage1-at-load`, `union-at-load`, and `c6-event` (feed, Codex & Opus
    hand-labelled crypto gate, non-Google-Sites, unseen kits, DefiLlama/ESMA list FPR, and shipped-threshold FPR).

`refit` fits the exact same winning recipe on ALL current captures — U5 (train, val, test, test2) + C6 (train, val,
test) — sets the 5% gate threshold and the 1e-3 / 1e-2 warning thresholds on the 5-fold cross-corpus group-OOF
population benign captures, and writes `<out>/models.pkl` and `<out>/select.json` for `scripts/export_extension.py`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from antiphish import groups as groups_mod
from antiphish import u5, u9
from evaluate import json_safe, threshold_at_fpr

ROOT = Path(__file__).resolve().parent.parent

U5_SOURCES = {
    "train": (ROOT / "data/timelines/train.parquet", ROOT / "data/timelines/stage1-train.parquet", ROOT / "runs/u5/scores-train.parquet"),
    "val": (ROOT / "data/timelines/val.parquet", ROOT / "data/timelines/stage1-val.parquet", ROOT / "runs/u5/scores-val.parquet"),
    "test": (ROOT / "data/timelines/test.parquet", ROOT / "data/timelines/stage1-test.parquet", ROOT / "runs/u5/scores-test.parquet"),
    "test2": (ROOT / "data/timelines/test2.parquet", ROOT / "data/timelines/stage1-test2.parquet", ROOT / "runs/u6/refit/scores-test2.parquet"),
}
C6_SOURCES = {
    "train": (ROOT / "data/timelines-c6/train.parquet", ROOT / "data/timelines-c6/stage1-train.parquet", ROOT / "runs/c6/scores-train.parquet"),
    "val": (ROOT / "data/timelines-c6/val.parquet", ROOT / "data/timelines-c6/stage1-val.parquet", ROOT / "runs/c6/scores-val.parquet"),
    "test": (ROOT / "data/timelines-c6/test.parquet", ROOT / "data/timelines-c6/stage1-test.parquet", ROOT / "runs/c6/scores-test.parquet"),
}

POINT_COLS = ["sha256", "task_id", "point", "y", "title", "text", "host", "loaded_reg_domain", "task_reg_domain", *u5.EVENTS]
C6_GATE_LABELS = frozenset({"wallet_secret", "drainer", "investment"})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(corpus: str, split: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load (captures, points) for one (corpus, split) with uniform schema."""
    tl_path, s1_path, sc_path = (U5_SOURCES if corpus == "u5" else C6_SOURCES)[split]
    sc = pl.read_parquet(sc_path)
    # Keep uniform capture columns + original baseline scores where present
    base_cols = ["task_id", "y", "source", "kind", "group", "drop", "unseen"]
    extra = [c for c in ("stage1-at-load", "u5-event", "refit", "union-at-load", "event", "google_sites") if c in sc.columns]
    caps = sc.select(*base_cols, *extra).with_columns(
        corpus=pl.lit(corpus),
        split=pl.lit(split),
        capture_key=pl.format("{}:{}", pl.lit(corpus), pl.col("task_id")),
    )
    pts = (
        pl.read_parquet(tl_path, columns=POINT_COLS)
        .filter(pl.col("point").is_in(["loaded", "last"]))
        .join(pl.read_parquet(s1_path, columns=["sha256", u9.STAGE1_RUN]), on="sha256", how="inner")
        .join(caps.select("task_id", "group", "drop", "source", "kind", "corpus", "split", "capture_key"), on="task_id", how="inner")
    )
    return caps, pts


def build_cv_groups(captures: pl.DataFrame, loaded_domains: pl.DataFrame) -> pl.Series:
    """Cross-corpus group IDs so the same benign registered domain or phish kit never crosses CV folds."""
    df = captures.select("capture_key", "corpus", "y", "group").join(loaded_domains, on="capture_key", how="left")
    # Merge corpus-scoped group with loaded_reg_domain for benign (y==0), and corpus-scoped group with loaded_host for phish
    c_grp = df.select(pl.format("{}:{}", pl.col("corpus"), pl.col("group"))).to_series()
    dom_key = df.select(
        pl.when(pl.col("y") == 0)
        .then(pl.when(pl.col("loaded_reg_domain").is_not_null() & (pl.col("loaded_reg_domain") != ""))
              .then(pl.format("ben_dom:{}", pl.col("loaded_reg_domain")))
              .otherwise(pl.lit(None)))
        .otherwise(pl.when(pl.col("host").is_not_null() & (pl.col("host") != ""))
                   .then(pl.format("ph_host:{}", pl.col("host")))
                   .otherwise(pl.lit(None)))
    ).to_series()
    empty = np.empty(0, dtype=np.int64)
    comp = groups_mod.components([c_grp, dom_key], (empty, empty))
    return pl.Series("cv_group", comp)


def load_combined(spec: list[tuple[str, str]]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load and concatenate multiple (corpus, split) pairs with cross-corpus cv_group."""
    cap_list, pt_list = [], []
    for corpus, split in spec:
        c, p = load_split(corpus, split)
        cap_list.append(c)
        pt_list.append(p)
    caps = pl.concat(cap_list, how="diagonal_relaxed")
    pts = pl.concat(pt_list, how="vertical")
    loaded_dom = (
        pts.filter(pl.col("point") == "loaded")
        .select("capture_key", "loaded_reg_domain", "host")
        .unique(subset=["capture_key"], keep="first")
    )
    caps = caps.with_columns(build_cv_groups(caps, loaded_dom))
    pts = pts.join(caps.select("capture_key", "cv_group"), on="capture_key", how="left")
    return caps, pts


def embedding_indices(pts: pl.DataFrame, key_to_idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    p_idx = np.empty(pts.height, dtype=np.int64)
    h_idx = np.empty(pts.height, dtype=np.int64)
    missing = 0
    for i, (t, x, h) in enumerate(pts.select("title", "text", "host").iter_rows()):
        kp = u9.string_digest(u9.page_context(t, x))
        kh = u9.string_digest(u9.host_context(h))
        ip = key_to_idx.get(kp)
        ih = key_to_idx.get(kh)
        if ip is None or ih is None:
            missing += 1
            if missing <= 5:
                print(f"MISSING embedding row {i}: kp={kp} ({ip}) kh={kh} ({ih})", file=sys.stderr)
            continue
        p_idx[i] = ip
        h_idx[i] = ih
    if missing:
        sys.exit(f"missing {missing} embeddings in cache; run scripts/u9_embed.py first")
    return p_idx, h_idx


def fit_cascade(
    train_caps: pl.DataFrame,
    train_pts: pl.DataFrame,
    vecs: np.ndarray,
    key_to_idx: dict[str, int],
    *,
    tag: str,
) -> tuple[u9.CascadeModel, pl.DataFrame, dict]:
    """Fit Unit 9 CascadeModel on kept captures (population phish/scam + all benign w/ points) and calibrate via 5-fold OOF."""
    t0 = time.time()
    keep_caps = train_caps.filter(pl.col("drop").is_null() | (pl.col("y") == 0))
    pts = train_pts.join(keep_caps.select("capture_key"), on="capture_key", how="semi")
    n_ph = keep_caps.filter(pl.col("y") == 1).height
    n_ben = keep_caps.filter(pl.col("y") == 0).height
    n_pop_ben = keep_caps.filter((pl.col("y") == 0) & pl.col("drop").is_null()).height
    print(f"[{tag}] training on {keep_caps.height:,} captures ({n_ph:,} pop phish/scam, {n_ben:,} benign [{n_pop_ben:,} pop]), {pts.height:,} points", flush=True)

    p_idx, h_idx = embedding_indices(pts, key_to_idx)
    folds = u9.make_group_folds(pts["cv_group"].to_numpy(), n_splits=5, seed=0)

    print(f"[{tag}] fitting Tier 1 pruned TF-IDF + OOF heads + 5-fold EG MLP + 16-axis surrogate...", flush=True)
    extractor, oof_t1_cols, mlp_oof = u9.fit_tier1_oof_and_full(pts, vecs, p_idx, h_idx, folds)
    print(f"[{tag}] Tier 1 + OOF EG MLP done in {time.time() - t0:.1f}s (word vocab={len(extractor.word_vec.vocabulary_):,}, host vocab={len(extractor.host_vec.vocabulary_):,})", flush=True)

    print(f"[{tag}] fitting full EG MLP on all {pts.height:,} training points...", flush=True)
    eg_mlp = u9.fit_eg_mlp(vecs, p_idx, h_idx, pts["y"].to_numpy(), seed=0)
    print(f"[{tag}] full EG MLP done in {time.time() - t0:.1f}s", flush=True)

    pts_oof = pts.with_columns(
        eg_mlp=pl.Series(mlp_oof),
        **{k: pl.Series(v) for k, v in oof_t1_cols.items()},
    )
    del oof_t1_cols, mlp_oof
    gc.collect()

    print(f"[{tag}] fitting Tier 1 & Tier 2 HistGradientBoostingClassifier (5-fold OOF + full)...", flush=True)
    t1_oof_pt, t1_trees = u9.oof_tree_scores(pts_oof, u9.TIER1_TREE_COLS, folds)
    t2_oof_pt, t2_trees = u9.oof_tree_scores(pts_oof, u9.TIER2_TREE_COLS, folds)

    # Set 5% selective cascade gate threshold strictly on OOF population benign captures
    oof_t1_cap = (
        pl.DataFrame({"capture_key": pts_oof["capture_key"], "tier1": t1_oof_pt})
        .group_by("capture_key", maintain_order=True)
        .agg(pl.col("tier1").max())
    )
    pop_ben_t1 = keep_caps.filter((pl.col("y") == 0) & pl.col("drop").is_null()).join(oof_t1_cap, on="capture_key")["tier1"].to_numpy()
    gate_threshold = float(threshold_at_fpr(pop_ben_t1, u9.GATE_FPR))

    # Point-level OOF cascade risk using that gate threshold
    cas_oof_pt = u9.cascade_point_risk(t1_oof_pt, t2_oof_pt, gate_threshold)
    inv_oof_pt = t1_oof_pt > gate_threshold

    oof_caps = (
        pl.DataFrame({
            "capture_key": pts_oof["capture_key"],
            "tier1": t1_oof_pt,
            "tier2": t2_oof_pt,
            "cascade": cas_oof_pt,
            "invoked": inv_oof_pt,
        })
        .group_by("capture_key", maintain_order=True)
        .agg(pl.col("tier1").max(), pl.col("tier2").max(), pl.col("cascade").max(), pl.col("invoked").any())
    )
    oof_joined = keep_caps.join(oof_caps, on="capture_key", how="left")
    pop_ben_oof = oof_joined.filter((pl.col("y") == 0) & pl.col("drop").is_null())

    def make_thresholds(col: str) -> dict:
        risk = pop_ben_oof[col].to_numpy()
        out = {}
        for fpr in u5.FPRS:
            t = float(threshold_at_fpr(risk, fpr))
            out[f"{fpr:g}"] = {"threshold": t, "fpr": float((risk > t).mean()), "benign_above": int((risk > t).sum())}
        return out

    tier1_thresholds = make_thresholds("tier1")
    cascade_thresholds = make_thresholds("cascade")
    pop_all_oof = oof_joined.filter(pl.col("drop").is_null())
    y_oof = pop_all_oof["y"].to_numpy()
    oof_diag = {
        "pop_benign_captures": pop_ben_oof.height,
        "pop_benign_cv_groups": int(pop_ben_oof["cv_group"].n_unique()),
        "pop_phish_captures": int(pop_all_oof.filter(pl.col("y") == 1).height),
        "gate_threshold": gate_threshold,
        "gate_oof_benign_invoked": float(pop_ben_oof["invoked"].mean()),
        "gate_oof_phish_invoked": float(pop_all_oof.filter(pl.col("y") == 1)["invoked"].mean()),
        "tier1_oof_pauc_1e2": float(roc_auc_score(y_oof, pop_all_oof["tier1"].to_numpy(), max_fpr=0.01)),
        "cascade_oof_pauc_1e2": float(roc_auc_score(y_oof, pop_all_oof["cascade"].to_numpy(), max_fpr=0.01)),
    }
    print(
        f"[{tag}] done in {time.time() - t0:.1f}s | OOF pAUC@1e-2: tier1={oof_diag['tier1_oof_pauc_1e2']:.4f}, "
        f"cascade={oof_diag['cascade_oof_pauc_1e2']:.4f} | gate={gate_threshold:.4f} "
        f"(ben={oof_diag['gate_oof_benign_invoked']*100:.2f}%, ph={oof_diag['gate_oof_phish_invoked']*100:.1f}%)",
        flush=True,
    )

    model = u9.CascadeModel(
        stage1_run=u9.STAGE1_RUN,
        tier1_extractor=extractor,
        eg_mlp=eg_mlp,
        tier1_trees=t1_trees,
        tier2_trees=t2_trees,
        tier1_columns=list(u9.TIER1_TREE_COLS),
        tier2_columns=list(u9.TIER2_TREE_COLS),
        gate_threshold=gate_threshold,
        tier1_thresholds=tier1_thresholds,
        cascade_thresholds=cascade_thresholds,
    )
    by_corpus = (
        keep_caps.group_by(["corpus", "split", "y"])
        .len()
        .sort(["corpus", "split", "y"])
        .to_dicts()
    )
    meta = {
        "fit_captures": {"total": keep_caps.height, "phish_scam": n_ph, "benign": n_ben, "pop_benign": n_pop_ben, "by_split": by_corpus},
        "word_vocab": len(extractor.word_vec.vocabulary_),
        "host_vocab": len(extractor.host_vec.vocabulary_),
        "oof": oof_diag,
        "gate_threshold": gate_threshold,
        "thresholds": {"tier1": tier1_thresholds, "cascade": cascade_thresholds},
    }
    del pts_oof
    gc.collect()
    return model, oof_joined, meta


def _group_bootstrap(
    ben_groups: np.ndarray,
    pos_groups: np.ndarray,
    ben_scores: dict[str, np.ndarray],
    pos_scores: dict[str, np.ndarray],
    fpr: float,
    pairs: list[tuple[str, str]],
    n_draws: int = 1000,
    seed: int = 0,
) -> tuple[dict, dict]:
    """Paired group-bootstrap over benign site groups and positive kit groups, resetting thresholds per replicate."""
    rng = np.random.default_rng(seed)
    models = list(ben_scores)

    # Point estimates
    pt_t = {m: float(threshold_at_fpr(ben_scores[m], fpr)) for m in models}
    pt_tpr = {m: float((pos_scores[m] > pt_t[m]).mean()) if len(pos_scores[m]) else float("nan") for m in models}
    pt_diff = {f"{a} - {b}": pt_tpr[a] - pt_tpr[b] for a, b in pairs}

    # Index rows by group for fast vector resampling
    _, b_inv = np.unique(ben_groups, return_inverse=True)
    _, p_inv = np.unique(pos_groups, return_inverse=True)
    n_bg, n_pg = int(b_inv.max()) + 1, int(p_inv.max()) + 1
    b_by = [np.flatnonzero(b_inv == g) for g in range(n_bg)]
    p_by = [np.flatnonzero(p_inv == g) for g in range(n_pg)]

    boot_tpr = {m: np.empty(n_draws, dtype=np.float64) for m in models}
    for d in range(n_draws):
        bi = np.concatenate([b_by[g] for g in rng.integers(0, n_bg, size=n_bg)])
        pi = np.concatenate([p_by[g] for g in rng.integers(0, n_pg, size=n_pg)])
        for m in models:
            t = threshold_at_fpr(ben_scores[m][bi], fpr)
            boot_tpr[m][d] = (pos_scores[m][pi] > t).mean()

    tprs = {}
    for m in models:
        lo, hi = np.quantile(boot_tpr[m], [0.025, 0.975])
        tprs[m] = {"tpr": pt_tpr[m], "lo": float(lo), "hi": float(hi), "threshold": pt_t[m],
                   "flagged": int((pos_scores[m] > pt_t[m]).sum())}
    diffs = {}
    for a, b in pairs:
        delta = boot_tpr[a] - boot_tpr[b]
        lo, hi = np.quantile(delta, [0.025, 0.975])
        diffs[f"{a} - {b}"] = {"diff": pt_diff[f"{a} - {b}"], "lo": float(lo), "hi": float(hi)}
    return tprs, diffs


def eval_suite(
    name: str,
    scored: pl.DataFrame,
    models: list[str],
    pairs: list[tuple[str, str]],
    slices: list[tuple[str, pl.DataFrame]],
    shipped_thresholds: dict[str, dict],
) -> dict:
    """Evaluate models across named positive slices against scored's population benign captures."""
    pop_ben = scored.filter((pl.col("y") == 0) & pl.col("drop").is_null())
    ben_g = pop_ben["group"].to_numpy()
    ben_s = {m: pop_ben[m].to_numpy() for m in models}

    out = {
        "name": name,
        "pop_benign_captures": pop_ben.height,
        "pop_benign_groups": int(pop_ben["group"].n_unique()),
        "invoked_pop_benign": float(pop_ben["invoked"].mean()) if "invoked" in pop_ben.columns else None,
        "shipped": {},
        "slices": {},
    }
    for m in models:
        if m in shipped_thresholds:
            out["shipped"][m] = {}
            for fpr_k, info in shipped_thresholds[m].items():
                t = info["threshold"]
                out["shipped"][m][fpr_k] = {
                    "threshold": t,
                    "pop_benign_fpr": float((ben_s[m] > t).mean()),
                    "pop_benign_above": int((ben_s[m] > t).sum()),
                }

    # Special benign slices (notfound, dropped, crypto list)
    for bname, bdf in [
        ("notfound", scored.filter((pl.col("y") == 0) & (pl.col("kind") == "notfound"))),
        ("dropped", scored.filter((pl.col("y") == 0) & pl.col("drop").is_not_null() & (pl.col("kind") != "notfound"))),
        ("crypto_list", scored.filter((pl.col("y") == 0) & pl.col("drop").is_null() & pl.col("source").is_in(["defillama", "esma_casps"]))),
    ]:
        if bdf.height == 0:
            continue
        out.setdefault("benign_slices", {})[bname] = {"captures": bdf.height, "groups": int(bdf["group"].n_unique()), "models": {}}
        for m in models:
            t_pop = float(threshold_at_fpr(ben_s[m], 1e-3))
            arr = bdf[m].to_numpy()
            rec = {"above_at_pop_1e3": int((arr > t_pop).sum()), "fpr_at_pop_1e3": float((arr > t_pop).mean())}
            if m in shipped_thresholds and "0.001" in shipped_thresholds[m]:
                ts = shipped_thresholds[m]["0.001"]["threshold"]
                rec["above_at_shipped_1e3"] = int((arr > ts).sum())
                rec["fpr_at_shipped_1e3"] = float((arr > ts).mean())
            out["benign_slices"][bname]["models"][m] = rec

    for sname, pos_df in slices:
        if pos_df.height == 0:
            continue
        pos_g = pos_df["group"].to_numpy()
        pos_s = {m: pos_df[m].to_numpy() for m in models}
        srec = {
            "captures": pos_df.height,
            "groups": int(pos_df["group"].n_unique()),
            "invoked": float(pos_df["invoked"].mean()) if "invoked" in pos_df.columns else None,
            "pauc_1e2": {
                m: float(roc_auc_score(
                    np.concatenate([np.zeros(len(ben_s[m])), np.ones(len(pos_s[m]))]),
                    np.concatenate([ben_s[m], pos_s[m]]),
                    max_fpr=0.01,
                ))
                for m in models
            },
            "fpr": {},
        }
        for fpr in u5.FPRS:
            tprs, diffs = _group_bootstrap(ben_g, pos_g, ben_s, pos_s, fpr, pairs)
            for m in models:
                if m in shipped_thresholds and f"{fpr:g}" in shipped_thresholds[m]:
                    ts = shipped_thresholds[m][f"{fpr:g}"]["threshold"]
                    tprs[m]["shipped_tpr"] = float((pos_s[m] > ts).mean())
            srec["fpr"][f"{fpr:g}"] = {"models": tprs, "diffs": diffs}
        out["slices"][sname] = srec
    return out


def render_markdown(report: dict) -> str:
    lines = ["# Unit 9 Held-Out Verification Report (`verify`)", ""]
    fit = report["fit"]
    lines.append(
        f"Trained on **U5 (`train+val+test`) + C6 (`train+val`)**: {fit['fit_captures']['total']:,} kept captures "
        f"({fit['fit_captures']['phish_scam']:,} pop phish/scam, {fit['fit_captures']['benign']:,} benign [{fit['fit_captures']['pop_benign']:,} pop]). "
        f"5% OOF gate threshold = `{fit['gate_threshold']:.4f}` (OOF benign invoked: {fit['oof']['gate_oof_benign_invoked']*100:.2f}%, "
        f"phish invoked: {fit['oof']['gate_oof_phish_invoked']*100:.1f}%)."
    )
    lines.append("")
    for key in ("u5_test2", "c6_test"):
        ev = report[key]
        lines.append(f"## {ev['name']}")
        lines.append(
            f"Population benign: {ev['pop_benign_captures']:,} captures ({ev['pop_benign_groups']:,} site groups). "
            f"Tier 2 invoked on **{ev['invoked_pop_benign']*100:.2f}%** of population benign captures."
        )
        lines.append("")
        if ev["shipped"]:
            lines.append("**Shipped-threshold population benign FPR:**")
            lines.append("| Model | Shipped @1e-3 FPR (above) | Shipped @1e-2 FPR (above) |")
            lines.append("| --- | ---: | ---: |")
            for m, d in ev["shipped"].items():
                r3 = d.get("0.001", {})
                r2 = d.get("0.01", {})
                lines.append(
                    f"| `{m}` | {r3.get('pop_benign_fpr', float('nan')):.5f} ({r3.get('pop_benign_above', 0)}) "
                    f"| {r2.get('pop_benign_fpr', float('nan')):.5f} ({r2.get('pop_benign_above', 0)}) |"
                )
            lines.append("")
        if ev.get("benign_slices"):
            lines.append("**Benign slices at population FPR 1e-3 (and shipped 1e-3):**")
            bcols = list(next(iter(ev["benign_slices"].values()))["models"])
            lines.append("| Benign slice | Captures | " + " | ".join(f"`{m}`" for m in bcols) + " |")
            lines.append("| --- | ---: | " + " | ".join(["---:"] * len(bcols)) + " |")
            for bname, brec in ev["benign_slices"].items():
                cells = []
                for m in bcols:
                    bm = brec["models"][m]
                    s = f"{bm['above_at_pop_1e3']} ({bm['fpr_at_pop_1e3']:.4f})"
                    if "above_at_shipped_1e3" in bm:
                        s += f" / ship {bm['above_at_shipped_1e3']}"
                    cells.append(s)
                lines.append(f"| `{bname}` | {brec['captures']:,} | " + " | ".join(cells) + " |")
            lines.append("")

        for sname, srec in ev["slices"].items():
            lines.append(f"### Slice: `{sname}` ({srec['captures']:,} captures, {srec['groups']:,} groups, Tier 2 invoked {srec['invoked']*100:.1f}%)")
            lines.append("| Model | pAUC@1e-2 | TPR@1e-3 [95% CI] | Shipped@1e-3 | TPR@1e-2 [95% CI] |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for m in srec["pauc_1e2"]:
                m3 = srec["fpr"]["0.001"]["models"][m]
                m2 = srec["fpr"]["0.01"]["models"][m]
                sh = f"{m3['shipped_tpr']:.3f}" if "shipped_tpr" in m3 else "—"
                lines.append(
                    f"| `{m}` | {srec['pauc_1e2'][m]:.4f} | {m3['tpr']:.3f} [{m3['lo']:.3f}, {m3['hi']:.3f}] | {sh} "
                    f"| {m2['tpr']:.3f} [{m2['lo']:.3f}, {m2['hi']:.3f}] |"
                )
            lines.append("")
            lines.append("| Paired difference | Δ TPR@1e-3 [95% CI] | Δ TPR@1e-2 [95% CI] |")
            lines.append("| --- | ---: | ---: |")
            for p, d3 in srec["fpr"]["0.001"]["diffs"].items():
                d2 = srec["fpr"]["0.01"]["diffs"][p]
                lines.append(f"| `{p}` | {d3['diff']:+.3f} [{d3['lo']:+.3f}, {d3['hi']:+.3f}] | {d2['diff']:+.3f} [{d2['lo']:+.3f}, {d2['hi']:+.3f}] |")
            lines.append("")
    return "\n".join(lines)


def cmd_verify(args) -> None:
    key_to_idx, vecs = u9.load_embeddings(args.emb)
    train_spec = [("u5", "train"), ("u5", "val"), ("u5", "test"), ("c6", "train"), ("c6", "val")]
    train_caps, train_pts = load_combined(train_spec)
    model, _oof, fit_meta = fit_cascade(train_caps, train_pts, vecs, key_to_idx, tag="verify")
    del train_caps, train_pts
    gc.collect()

    args.out.mkdir(parents=True, exist_ok=True)
    # Score U5 test2
    u5_caps, u5_pts = load_split("u5", "test2")
    u5_keep = u5_caps.filter(pl.col("drop").is_null() | (pl.col("y") == 0))
    u5_pts_k = u5_pts.join(u5_keep.select("task_id"), on="task_id", how="semi")
    u5_risks = model.capture_risks(u5_pts_k, vecs=vecs, key_to_idx=key_to_idx).rename({"tier1": "u9-tier1", "cascade": "u9-cascade"})
    u5_scored = u5_keep.join(u5_risks, on="task_id", how="left")
    u5_scored.write_parquet(args.out / "scores-u5-test2.parquet")

    # U5 test2 labels
    u5_lab = pl.read_csv(ROOT / "runs/u6/refit/labels-test2.tsv", separator="\t")
    u5_labeled = u5_scored.filter((pl.col("y") == 1) & pl.col("drop").is_null()).join(u5_lab, on="task_id", how="inner")
    u5_pop_ph = u5_scored.filter((pl.col("y") == 1) & pl.col("drop").is_null())
    u5_refit_th = json.loads((ROOT / "runs/u6/refit/select.json").read_text())["thresholds"]["event"]
    u5_s1_th = json.loads((ROOT / "runs/u5/select.json").read_text())["thresholds"]["stage1-at-load"]
    u5_shipped = {
        "stage1-at-load": u5_s1_th,
        "refit": u5_refit_th,
        "u9-tier1": model.tier1_thresholds,
        "u9-cascade": model.cascade_thresholds,
    }
    u5_ev = eval_suite(
        "U5 test2 (held-out general phishing week, 2026-12-05 to 2026-12-12)",
        u5_scored,
        models=["stage1-at-load", "refit", "u9-tier1", "u9-cascade"],
        pairs=[("u9-cascade", "refit"), ("u9-tier1", "refit"), ("u9-cascade", "u9-tier1"), ("u9-cascade", "stage1-at-load")],
        slices=[
            ("feed", u5_pop_ph),
            ("credential", u5_labeled.filter(pl.col("label") == "credential")),
            ("scam", u5_labeled.filter(pl.col("label") == "scam")),
            ("unseen_kit", u5_pop_ph.filter(pl.col("unseen").fill_null(False))),
        ],
        shipped_thresholds=u5_shipped,
    )

    # Score C6 test
    c6_caps, c6_pts = load_split("c6", "test")
    c6_keep = c6_caps.filter(pl.col("drop").is_null() | (pl.col("y") == 0))
    c6_pts_k = c6_pts.join(c6_keep.select("task_id"), on="task_id", how="semi")
    c6_risks = model.capture_risks(c6_pts_k, vecs=vecs, key_to_idx=key_to_idx).rename({"tier1": "u9-tier1", "cascade": "u9-cascade"})
    c6_scored = c6_keep.join(c6_risks, on="task_id", how="left")
    c6_scored.write_parquet(args.out / "scores-c6-test.parquet")

    c6_codex = pl.read_csv(ROOT / "runs/c6/labels-test.tsv", separator="\t")
    c6_opus = pl.read_csv(ROOT / "runs/c6/labels-test-claude.tsv", separator="\t")
    c6_pop_sc = c6_scored.filter((pl.col("y") == 1) & pl.col("drop").is_null())
    gate_cond = pl.col("label").is_in(list(C6_GATE_LABELS)) | ((pl.col("label") == "credential") & (pl.col("crypto") == "y"))
    c6_gate_codex = c6_pop_sc.join(c6_codex.filter(gate_cond).select("task_id"), on="task_id", how="semi")
    c6_gate_opus = c6_pop_sc.join(c6_opus.filter(gate_cond).select("task_id"), on="task_id", how="semi")
    c6_sel = json.loads((ROOT / "runs/c6/select.json").read_text())["thresholds"]
    c6_shipped = {
        "stage1-at-load": c6_sel["stage1-at-load"],
        "union-at-load": c6_sel["union-at-load"],
        "event": c6_sel["event"],
        "u9-tier1": model.tier1_thresholds,
        "u9-cascade": model.cascade_thresholds,
    }
    c6_ev = eval_suite(
        "C6 test (held-out crypto scam week, 2026-12-06 to 2026-12-13)",
        c6_scored,
        models=["stage1-at-load", "union-at-load", "event", "u9-tier1", "u9-cascade"],
        pairs=[("u9-cascade", "event"), ("u9-tier1", "event"), ("u9-cascade", "u9-tier1"), ("u9-cascade", "union-at-load")],
        slices=[
            ("gate_codex", c6_gate_codex),
            ("gate_opus", c6_gate_opus),
            ("gate_codex_no_gsites", c6_gate_codex.filter(~pl.col("google_sites"))),
            ("gate_codex_unseen_kit", c6_gate_codex.filter(pl.col("unseen").fill_null(False))),
            ("feed", c6_pop_sc),
        ],
        shipped_thresholds=c6_shipped,
    )

    report = json_safe({"fit": fit_meta, "u5_test2": u5_ev, "c6_test": c6_ev})
    (args.out / "report-verify.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    md = render_markdown(report)
    (args.out / "report-verify.md").write_text(md)
    (args.out / "select.json").write_text(json.dumps(json_safe(fit_meta), indent=2, allow_nan=False))
    print(md)


def cmd_refit(args) -> None:
    key_to_idx, vecs = u9.load_embeddings(args.emb)
    all_spec = [
        ("u5", "train"), ("u5", "val"), ("u5", "test"), ("u5", "test2"),
        ("c6", "train"), ("c6", "val"), ("c6", "test"),
    ]
    all_caps, all_pts = load_combined(all_spec)
    model, oof_joined, meta = fit_cascade(all_caps, all_pts, vecs, key_to_idx, tag="refit-all")

    args.out.mkdir(parents=True, exist_ok=True)
    models_path = args.out / "models.pkl"
    with models_path.open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    oof_joined.write_parquet(args.out / "oof-scores.parquet")

    # Compute per-corpus OOF diagnostic TPR@1e-3 and @1e-2 at the global OOF thresholds
    per_corpus = {}
    for corpus in ("u5", "c6"):
        sub = oof_joined.filter((pl.col("corpus") == corpus) & pl.col("drop").is_null())
        ben = sub.filter(pl.col("y") == 0)
        ph = sub.filter(pl.col("y") == 1)
        t1_3 = model.tier1_thresholds["0.001"]["threshold"]
        cas_3 = model.cascade_thresholds["0.001"]["threshold"]
        t1_2 = model.tier1_thresholds["0.01"]["threshold"]
        cas_2 = model.cascade_thresholds["0.01"]["threshold"]
        per_corpus[corpus] = {
            "pop_benign": ben.height,
            "pop_phish_scam": ph.height,
            "benign_invoked": float(ben["invoked"].mean()),
            "phish_invoked": float(ph["invoked"].mean()),
            "tier1_fpr_at_global_1e3": float((ben["tier1"].to_numpy() > t1_3).mean()),
            "cascade_fpr_at_global_1e3": float((ben["cascade"].to_numpy() > cas_3).mean()),
            "tier1_tpr_at_global_1e3": float((ph["tier1"].to_numpy() > t1_3).mean()),
            "cascade_tpr_at_global_1e3": float((ph["cascade"].to_numpy() > cas_3).mean()),
            "tier1_tpr_at_global_1e2": float((ph["tier1"].to_numpy() > t1_2).mean()),
            "cascade_tpr_at_global_1e2": float((ph["cascade"].to_numpy() > cas_2).mean()),
        }
    notfound = oof_joined.filter((pl.col("y") == 0) & (pl.col("kind") == "notfound"))
    lists = oof_joined.filter((pl.col("y") == 0) & pl.col("drop").is_null() & pl.col("source").is_in(["defillama", "esma_casps"]))
    meta["oof_by_corpus"] = per_corpus
    meta["oof_notfound_above_1e3"] = {
        "captures": notfound.height,
        "tier1": int((notfound["tier1"].to_numpy() > model.tier1_thresholds["0.001"]["threshold"]).sum()),
        "cascade": int((notfound["cascade"].to_numpy() > model.cascade_thresholds["0.001"]["threshold"]).sum()),
    }
    meta["oof_crypto_list_above_1e3"] = {
        "captures": lists.height,
        "tier1": int((lists["tier1"].to_numpy() > model.tier1_thresholds["0.001"]["threshold"]).sum()),
        "cascade": int((lists["cascade"].to_numpy() > model.cascade_thresholds["0.001"]["threshold"]).sum()),
    }
    meta["stage1_run"] = u9.STAGE1_RUN
    meta["splits"] = [f"{c}:{s}" for c, s in all_spec]
    meta["training_set"] = (
        "All population phish/scam captures and all benign captures with decision points (notfound and dropped "
        "included) across U5 (train, val, test, test2) and C6 (train, val, test). Brand block dropped."
    )
    meta["models_sha256"] = sha256(models_path)
    (args.out / "select.json").write_text(json.dumps(json_safe(meta), indent=2, allow_nan=False) + "\n")
    print(json.dumps(json_safe({k: meta[k] for k in ("fit_captures", "oof", "oof_by_corpus", "oof_notfound_above_1e3", "oof_crypto_list_above_1e3", "thresholds")}), indent=2))
    print(f"wrote {models_path} and {args.out / 'select.json'}", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--emb", type=Path, default=ROOT / "data" / "u9" / "emb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", parents=[common])
    v.add_argument("--out", type=Path, default=ROOT / "runs" / "u9" / "verify")
    r = sub.add_parser("refit", parents=[common])
    r.add_argument("--out", type=Path, default=ROOT / "runs" / "u9" / "refit")
    args = ap.parse_args(argv)
    {"verify": cmd_verify, "refit": cmd_refit}[args.cmd](args)


if __name__ == "__main__":
    main()
