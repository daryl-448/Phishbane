"""Export the models U6's extension runs to extension/model/ (docs/PLAN.md, U6).

    uv run python scripts/export_extension.py [--models data/models] [--run runs/u6/refit] [--out extension/model]

--run names the models.pkl and select.json to export: runs/u6/refit, the refit `event` of scripts/u6_refit.py, or
runs/u5, U5's frozen one. Writes:
- stage1.json and stage1.bin: select.json's stage1_run, U5's pick `url_html`, as its hashed blocks, the dom block's
  log1p-and-standardize, the intercept, and the non-zero weights (uint32 columns, then float32 values).
  antiphish/stage1.py MODELS gives the block order, and ColumnTransformer stacks the blocks in that order.
- event.json: the run's `event` model, as HistGradientBoosting node arrays, with its input columns and select.json's
  thresholds for it.
- suffixes.json: tldextract's bundled public suffix list, public and private parts, for extension/src/domains.js.
- ../content/instrument.js: capture/instrument.js as U4's crawler ran it (INSTRUMENT_COMMIT, protocol version 1),
  because U5's event model learned from the events of that script. Main holds protocol version 2 (C4), whose wallet
  hook and field rules change the events.
- verifier.litertlm: a hard link to (or copy of) the brand verifier's model, EmbeddingGemma 2 Text 270M.
- manifest.json: the SHA-256 of each file above, and of brands.json and fold.json from scripts/export_brands.py, and of the inputs they came from.

The weights are rounded to float32, which moves a stage-1 score by about 1e-6; scripts/u6_parity.py measures it.
"""

import argparse
import hashlib
import json
import pickle
import os
import pkgutil
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from tldextract.suffix_list import extract_tlds_from_suffix_list

from antiphish import stage1, u5

ROOT = Path(__file__).resolve().parent.parent
INSTRUMENT_COMMIT = "cb54c75"  # U4's deploy, which every U5 capture ran (docs/PLAN.md, U5)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hashing_kind(v: HashingVectorizer) -> dict:
    """The analyzer settings extension/src/hashing.js implements; anything else is refused."""
    base = {"n_features": v.n_features}
    checks = dict(norm="l2", alternate_sign=True, binary=False, preprocessor=None, tokenizer=None, strip_accents=None,
                  stop_words=None, input="content", decode_error="strict")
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
            blocks.append({"name": name, "kind": "numeric", "columns": list(columns), "offset": offset,
                           "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()})
            offset += len(columns)
    coef = lr.coef_.ravel()
    assert coef.size == offset, (coef.size, offset)
    cols = np.flatnonzero(coef).astype(np.uint32)
    (out / "stage1.bin").write_bytes(cols.tobytes() + coef[cols].astype(np.float32).tobytes())
    spec = {"run": "url_html", "n_features": int(offset), "nonzero": int(cols.size),
            "intercept": float(lr.intercept_[0]), "blocks": blocks}
    (out / "stage1.json").write_text(json.dumps(spec))
    return spec


def export_trees(fitted: u5.Fitted, thresholds: dict, out: Path) -> dict:
    model = fitted.model
    if not isinstance(model, HistGradientBoostingClassifier) or model.n_trees_per_iteration_ != 1:
        raise SystemExit(f"{fitted.name} is not a binary HistGradientBoostingClassifier")
    if model.is_categorical_ is not None:
        raise SystemExit("categorical features are not supported")
    trees = []
    for (predictor,) in model._predictors:
        n = predictor.nodes
        trees.append({
            "feature": n["feature_idx"].tolist(),
            "threshold": [float(x) for x in n["num_threshold"]],
            "missing_left": n["missing_go_to_left"].astype(int).tolist(),
            "left": n["left"].tolist(),
            "right": n["right"].tolist(),
            "leaf": n["is_leaf"].astype(int).tolist(),
            "value": [float(x) for x in n["value"]],
        })
    spec = {"model": fitted.name, "stage1_run": fitted.stage1_run, "columns": fitted.columns,
            "baseline": float(model._baseline_prediction.ravel()[0]), "thresholds": thresholds, "trees": trees}
    (out / "event.json").write_text(json.dumps(spec, allow_nan=False))
    return spec


def export_suffixes(out: Path) -> None:
    text = pkgutil.get_data("tldextract", ".tld_set_snapshot").decode("utf-8")
    public, private = extract_tlds_from_suffix_list(text)
    (out / "suffixes.json").write_text(json.dumps({"public": public, "private": private}, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=ROOT / "data" / "models")
    ap.add_argument("--run", type=Path, default=ROOT / "runs" / "u6" / "refit")
    ap.add_argument("--out", type=Path, default=ROOT / "extension" / "model")
    args = ap.parse_args(argv)

    select = json.loads((args.run / "select.json").read_text())
    with (args.run / "models.pkl").open("rb") as f:
        selection: u5.Selection = pickle.load(f)
    event = selection.models["event"]
    if select["stage1_run"] != selection.stage1_run or event.stage1_run != selection.stage1_run:
        sys.exit("models.pkl and select.json disagree on the stage-1 run")
    run = selection.stage1_run
    if run not in stage1.MODELS:
        sys.exit(f"{run} is stacked; the export handles a plain stage-1 run only")
    stage1_pkl = args.models / f"{run}.pkl"
    with stage1_pkl.open("rb") as f:
        model = pickle.load(f)

    args.out.mkdir(parents=True, exist_ok=True)
    spec = export_stage1(model, args.out)
    export_trees(event, select["thresholds"]["event"], args.out)
    export_suffixes(args.out)
    verifier = args.out / "verifier.litertlm"
    verifier.unlink(missing_ok=True)
    try:
        os.link(args.models / "embeddinggemma-2-text-270m.litertlm", verifier)
    except OSError:
        shutil.copyfile(args.models / "embeddinggemma-2-text-270m.litertlm", verifier)
    instrument = subprocess.run(["git", "show", f"{INSTRUMENT_COMMIT}:capture/instrument.js"], cwd=ROOT, check=True,
                                capture_output=True).stdout
    (ROOT / "extension" / "content" / "instrument.js").write_bytes(instrument)
    files = ["stage1.json", "stage1.bin", "event.json", "suffixes.json"]
    inputs = (stage1_pkl, args.run / "models.pkl", args.run / "select.json")
    manifest = {
        "inputs": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
        "instrument": {"commit": INSTRUMENT_COMMIT, "sha256": hashlib.sha256(instrument).hexdigest()},
        "files": {name: sha256(args.out / name) for name in files + ["brands.json", "fold.json", "verifier.litertlm"]
                  if (args.out / name).exists()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"stage 1 {run}: {spec['nonzero']:,} non-zero weights of {spec['n_features']:,}; "
          f"event: {len(event.model._predictors)} trees; wrote {args.out}")


if __name__ == "__main__":
    main()
