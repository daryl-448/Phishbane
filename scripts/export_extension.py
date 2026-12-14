"""Export Unit 9's two-tier cascade models to extension/model/ and vendor @litert-lm/core (docs/PLAN.md, U9).

    uv run python scripts/export_extension.py [--models data/models] [--run runs/u9/refit] [--out extension/model]

--run names the models.pkl (u9.CascadeModel) and select.json from scripts/u9_fit.py. Writes:
- stage1.json and stage1.bin: select.json's stage1_run (`url_html`), as hashed blocks, numeric scaler, intercept,
  and non-zero float32 weights.
- tier1.json and tier1.bin: Tier 1 compact pruned TF-IDF (25k word (1,2)-grams + 15k host char_wb (2,5)-grams)
  plus w_head, h_head, ss_head, and 16-axis EmbeddingGemma PCA surrogate weights (float32).
- eg_mlp.json and eg_mlp.bin: Tier 2 compact 2-layer MLP weights (Linear(2304, 128) -> LayerNorm -> SiLU -> Linear(128, 1),
  float32).
- event_tier1.json: Tier 1 HistGradientBoostingClassifier node arrays, columns, gate_threshold, and thresholds.
- event_tier2.json: Tier 2 HistGradientBoostingClassifier node arrays, columns, and cascade thresholds.
- suffixes.json: tldextract's bundled public suffix list for extension/src/domains.js.
- ../content/instrument.js: capture/instrument.js at INSTRUMENT_COMMIT (protocol version 1).
- embedder.litertlm: hard link to (or copy of) EmbeddingGemma 2 Text 270M.
- ../vendor/litertlm/: MV3-CSP-safe ESM copy of @litert-lm/core/dist + @litertjs/utils/dist/index.js (no importmap).
- manifest.json: SHA-256 of every exported file and its inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import pkgutil
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from tldextract.suffix_list import extract_tlds_from_suffix_list

from antiphish import stage1, u9

ROOT = Path(__file__).resolve().parent.parent
INSTRUMENT_COMMIT = "cb54c75"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hashing_kind(v: HashingVectorizer) -> dict:
    """The analyzer settings extension/src/hashing.js implements; anything else is refused."""
    base = {"n_features": v.n_features}
    checks = dict(
        norm="l2",
        alternate_sign=True,
        binary=False,
        preprocessor=None,
        tokenizer=None,
        strip_accents=None,
        stop_words=None,
        input="content",
        decode_error="strict",
    )
    if any(getattr(v, k) != want for k, want in checks.items()):
        raise SystemExit(f"unsupported HashingVectorizer settings: {v}")
    if v.analyzer == "char" and v.lowercase:
        return {**base, "kind": "char", "ngram_range": list(v.ngram_range)}
    if v.analyzer == "word" and v.lowercase and v.token_pattern == r"(?u)\b\w\w+\b" and v.ngram_range == (1, 1):
        return {**base, "kind": "word"}
    if v.analyzer == "word" and not v.lowercase and v.token_pattern == r"\S+" and v.ngram_range == (1, 1):
        return {**base, "kind": "space"}
    raise SystemExit(f"unsupported HashingVectorizer analyzer: {v}")


def export_stage1(model, out: Path) -> dict:
    features, lr = model["features"], model["lr"]
    blocks, offset = [], 0
    for (name, transformer, columns), sl in zip(features.transformers_, features.output_indices_.values()):
        if name == "remainder":
            continue
        assert sl.start == offset, (name, sl, offset)
        if isinstance(transformer, HashingVectorizer):
            blocks.append({"name": name, "column": columns, "offset": offset, **_hashing_kind(transformer)})
            offset += transformer.n_features
        else:
            log, scaler = transformer.steps[0][1], transformer.steps[1][1]
            assert log.func is np.log1p and scaler.with_mean and scaler.with_std
            blocks.append({
                "name": name,
                "kind": "numeric",
                "columns": list(columns),
                "offset": offset,
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
            })
            offset += len(columns)
    coef = lr.coef_.ravel()
    assert coef.size == offset, (coef.size, offset)
    cols = np.flatnonzero(coef).astype(np.uint32)
    (out / "stage1.bin").write_bytes(cols.tobytes() + coef[cols].astype(np.float32).tobytes())
    spec = {
        "run": "url_html",
        "n_features": int(offset),
        "nonzero": int(cols.size),
        "intercept": float(lr.intercept_[0]),
        "blocks": blocks,
    }
    (out / "stage1.json").write_text(json.dumps(spec))
    return spec


def export_tier1(extractor: u9.Tier1Extractor, out: Path) -> dict:
    wv, hv = extractor.word_vec, extractor.host_vec
    word_vocab = wv.get_feature_names_out().tolist()
    host_vocab = hv.get_feature_names_out().tolist()
    n_w, n_h = len(word_vocab), len(host_vocab)
    n_total = n_w + n_h
    surr_coef = np.asarray(extractor.surr.coef_, dtype=np.float32)  # (n_surr, n_total)
    n_surr = surr_coef.shape[0]
    assert surr_coef.shape == (n_surr, n_total), (surr_coef.shape, n_surr, n_total)

    # Row-major [n_total, n_surr] so JS accumulates all surrogate axes per active feature in one inner loop
    surr_t = np.ascontiguousarray(surr_coef.T, dtype=np.float32)
    blobs = [
        np.asarray(wv.idf_, dtype=np.float32),
        np.asarray(hv.idf_, dtype=np.float32),
        np.asarray(extractor.w_head.coef_.ravel(), dtype=np.float32),
        np.asarray(extractor.h_head.coef_.ravel(), dtype=np.float32),
        np.asarray(extractor.ss_head.coef_.ravel(), dtype=np.float32),
        surr_t.ravel(),
    ]
    assert blobs[0].size == n_w and blobs[1].size == n_h
    assert blobs[2].size == n_w and blobs[3].size == n_h and blobs[4].size == n_total
    (out / "tier1.bin").write_bytes(b"".join(b.tobytes() for b in blobs))

    spec = {
        "n_w": n_w,
        "n_h": n_h,
        "n_surr": n_surr,
        "text_chars": u9.TEXT_CHARS,
        "word_ngram_range": list(wv.ngram_range),
        "host_ngram_range": list(hv.ngram_range),
        "word_vocab": word_vocab,
        "host_vocab": host_vocab,
        "intercepts": {
            "w": float(extractor.w_head.intercept_[0]),
            "h": float(extractor.h_head.intercept_[0]),
            "ss": float(extractor.ss_head.intercept_[0]),
            "surr": [float(x) for x in extractor.surr.intercept_],
        },
    }
    (out / "tier1.json").write_text(json.dumps(spec, ensure_ascii=False, allow_nan=False))
    return spec


def export_eg_mlp(mlp: u9.EgMlpWeights, out: Path) -> dict:
    hidden, inp = mlp.w1.shape
    blobs = [
        np.ascontiguousarray(mlp.w1, dtype=np.float32).ravel(),
        np.ascontiguousarray(mlp.b1, dtype=np.float32).ravel(),
        np.ascontiguousarray(mlp.ln_w, dtype=np.float32).ravel(),
        np.ascontiguousarray(mlp.ln_b, dtype=np.float32).ravel(),
        np.ascontiguousarray(mlp.w2, dtype=np.float32).ravel(),
        np.array([mlp.b2], dtype=np.float32),
    ]
    (out / "eg_mlp.bin").write_bytes(b"".join(b.tobytes() for b in blobs))
    spec = {
        "input_dim": int(inp),
        "hidden_dim": int(hidden),
        "eps": float(mlp.eps),
        "scale": float(mlp.scale),
        "prod_scale": float(mlp.prod_scale),
    }
    (out / "eg_mlp.json").write_text(json.dumps(spec, allow_nan=False))
    return spec


def export_trees_model(
    model: HistGradientBoostingClassifier,
    name: str,
    stage1_run: str,
    columns: list[str],
    thresholds: dict,
    out_path: Path,
    extra: dict | None = None,
) -> dict:
    if not isinstance(model, HistGradientBoostingClassifier) or model.n_trees_per_iteration_ != 1:
        raise SystemExit(f"{name} is not a binary HistGradientBoostingClassifier")
    if model.is_categorical_ is not None:
        raise SystemExit("categorical features are not supported")
    trees = []
    for (predictor,) in model._predictors:
        n = predictor.nodes
        thresholds_list = [
            "Infinity" if np.isposinf(x) else ("-Infinity" if np.isneginf(x) else float(x))
            for x in n["num_threshold"]
        ]
        trees.append({
            "feature": n["feature_idx"].tolist(),
            "threshold": thresholds_list,
            "missing_left": n["missing_go_to_left"].astype(int).tolist(),
            "left": n["left"].tolist(),
            "right": n["right"].tolist(),
            "leaf": n["is_leaf"].astype(int).tolist(),
            "value": [float(x) for x in n["value"]],
        })
    spec = {
        "model": name,
        "stage1_run": stage1_run,
        "columns": list(columns),
        "baseline": float(model._baseline_prediction.ravel()[0]),
        "thresholds": thresholds,
        **(extra or {}),
        "trees": trees,
    }
    out_path.write_text(json.dumps(spec, allow_nan=False))
    return spec


def export_suffixes(out: Path) -> None:
    text = pkgutil.get_data("tldextract", ".tld_set_snapshot").decode("utf-8")
    public, private = extract_tlds_from_suffix_list(text)
    (out / "suffixes.json").write_text(json.dumps({"public": public, "private": private}, ensure_ascii=False))


def vendor_litertlm(ext_root: Path) -> None:
    """Copy @litert-lm/core/dist and @litertjs/utils/dist/index.js into extension/vendor/litertlm/ with relative imports."""
    nm = ext_root / "node_modules"
    core_dist = nm / "@litert-lm" / "core" / "dist"
    utils_js = nm / "@litertjs" / "utils" / "dist" / "index.js"
    if not (core_dist.exists() and utils_js.exists()):
        raise SystemExit(f"missing @litert-lm/core or @litertjs/utils in {nm}")
    dst = ext_root / "vendor" / "litertlm"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(utils_js, dst / "utils.js")
    for src in core_dist.rglob("*.js"):
        rel = src.relative_to(core_dist)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        txt = src.read_text(encoding="utf-8")
        if "'@litertjs/utils'" in txt or '"@litertjs/utils"' in txt:
            prefix = "./" if len(rel.parts) == 1 else "../" * (len(rel.parts) - 1)
            txt = txt.replace("'@litertjs/utils'", f"'{prefix}utils.js'").replace('"@litertjs/utils"', f'"{prefix}utils.js"')
        target.write_text(txt, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=ROOT / "data" / "models")
    ap.add_argument("--run", type=Path, default=ROOT / "runs" / "u9" / "refit")
    ap.add_argument("--out", type=Path, default=ROOT / "extension" / "model")
    args = ap.parse_args(argv)

    select = json.loads((args.run / "select.json").read_text())
    with (args.run / "models.pkl").open("rb") as f:
        cascade: u9.CascadeModel = pickle.load(f)
    if not isinstance(cascade, u9.CascadeModel):
        sys.exit(f"{args.run / 'models.pkl'} is not a u9.CascadeModel")
    run = cascade.stage1_run
    if run != select["stage1_run"] or run not in stage1.MODELS:
        sys.exit(f"unsupported or mismatched stage1_run: {run}")
    stage1_pkl = args.models / f"{run}.pkl"
    with stage1_pkl.open("rb") as f:
        s1_model = pickle.load(f)

    args.out.mkdir(parents=True, exist_ok=True)
    # Remove any legacy U6 brand files if present
    for obsolete in ("brands.json", "fold.json", "verifier.litertlm", "event.json"):
        (args.out / obsolete).unlink(missing_ok=True)

    s1_spec = export_stage1(s1_model, args.out)
    t1_spec = export_tier1(cascade.tier1_extractor, args.out)
    mlp_spec = export_eg_mlp(cascade.eg_mlp, args.out)
    export_trees_model(
        cascade.tier1_trees,
        "u9-tier1",
        run,
        cascade.tier1_columns,
        cascade.tier1_thresholds,
        args.out / "event_tier1.json",
        extra={"gate_threshold": float(cascade.gate_threshold)},
    )
    export_trees_model(
        cascade.tier2_trees,
        "u9-cascade",
        run,
        cascade.tier2_columns,
        cascade.cascade_thresholds,
        args.out / "event_tier2.json",
        extra={"gate_threshold": float(cascade.gate_threshold)},
    )
    export_suffixes(args.out)

    embedder = args.out / "embedder.litertlm"
    embedder.unlink(missing_ok=True)
    src_model = args.models / "embeddinggemma-2-text-270m.litertlm"
    try:
        os.link(src_model, embedder)
    except OSError:
        shutil.copyfile(src_model, embedder)

    ext_root = args.out.parent
    vendor_litertlm(ext_root)

    instrument = subprocess.run(
        ["git", "show", f"{INSTRUMENT_COMMIT}:capture/instrument.js"], cwd=ROOT, check=True, capture_output=True
    ).stdout
    (ext_root / "content" / "instrument.js").write_bytes(instrument)

    exported = [
        "stage1.json",
        "stage1.bin",
        "tier1.json",
        "tier1.bin",
        "eg_mlp.json",
        "eg_mlp.bin",
        "event_tier1.json",
        "event_tier2.json",
        "suffixes.json",
        "embedder.litertlm",
    ]
    inputs = (stage1_pkl, args.run / "models.pkl", args.run / "select.json")
    manifest = {
        "unit": "u9",
        "inputs": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
        "instrument": {"commit": INSTRUMENT_COMMIT, "sha256": hashlib.sha256(instrument).hexdigest()},
        "files": {name: sha256(args.out / name) for name in exported if (args.out / name).exists()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    t1_mb = ((args.out / "tier1.bin").stat().st_size + (args.out / "tier1.json").stat().st_size) / (1024 * 1024)
    mlp_mb = (args.out / "eg_mlp.bin").stat().st_size / (1024 * 1024)
    print(
        f"exported U9 to {args.out}: stage1={s1_spec['nonzero']:,} nz; "
        f"tier1={t1_spec['n_w']:,}w+{t1_spec['n_h']:,}h ({t1_mb:.2f} MB); "
        f"eg_mlp={mlp_spec['input_dim']}->{mlp_spec['hidden_dim']} ({mlp_mb:.2f} MB); "
        f"trees={len(cascade.tier1_trees._predictors)}+{len(cascade.tier2_trees._predictors)}"
    )


if __name__ == "__main__":
    main()
