"""Stage 1 plus the stage-2 brand check, as Scores files.

s1 is the url_html score and p the verifier probability of the page's claim (runs/brand/claims, from brand_check.py).

    flag rule:  a claim, not legit, p >= tau  ->  s1 + OFFSET
    allow rule: a claim, owned, p >= tau      ->  s1 - OFFSET

legit also accepts a ccTLD or generic variant of a brand domain (amazon.de for amazon.com). That is enough to withhold a
flag, not to push a page below every other page, so the allow rule needs the exact domain (owned).

OFFSET exceeds the range of s1, so flagged pages rank above every other page and allowed pages below. Every other
page keeps s1. (cap, max_rank, tau) is picked once, on runs/cascade (both rules), by val ROC AUC up to FPR 1e-2, the
rule stage 1 uses to pick C. The ablations runs/cascade-flag and runs/cascade-allow reuse the pick. The grid and the
pick go to runs/cascade/select.json. Test claims are needed only for the pick:

    unshare --map-current-user -n uv run --offline python scripts/brand_check.py test --cap C --max-rank R
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from antiphish.splits import split_val
from antiphish.stage1 import SELECT_MAX_FPR

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CLAIMS = RUNS / "brand" / "claims"
STAGE1 = RUNS / "url_html"
FEATURES = ROOT / "data" / "features"
OFFSET = 100.0
TAUS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999)
RULES = {"cascade": ("flag", "allow"), "cascade-flag": ("flag",), "cascade-allow": ("allow",)}
CLAIM_FILE = re.compile(r"val-cap(\w+)-rank(\w+)\.parquet")


def cascade(s1: pl.DataFrame, claims: pl.DataFrame, tau: float, rules=("flag", "allow")) -> pl.DataFrame:
    """Scores for every row of s1 (sha256, score), in s1's order. Rows absent from claims, or without a claim, keep s1."""
    if claims["sha256"].n_unique() != claims.height:
        sys.exit("claims hold a page twice; rerun brand_check.py")
    df = s1.join(claims, on="sha256", how="left", maintain_order="left")
    passed = pl.col("brand").is_not_null() & (pl.col("p") >= tau)
    shift = pl.lit(0.0)
    if "flag" in rules:
        shift = pl.when(passed & ~pl.col("legit")).then(OFFSET).otherwise(shift)
    if "allow" in rules:
        shift = pl.when(passed & pl.col("owned")).then(-OFFSET).otherwise(shift)
    return df.select("sha256", score=pl.col("score") + shift)


def config_name(cap: str, max_rank: str) -> str:
    return f"cap{cap}-rank{max_rank}"


def main() -> None:
    s1 = {split: pl.read_parquet(STAGE1 / f"scores-{split}.parquet") for split in ("val", "test")}
    span = max(s["score"].max() for s in s1.values()) - min(s["score"].min() for s in s1.values())
    assert OFFSET > span, f"OFFSET {OFFSET} must exceed the s1 range {span}"

    train = pl.read_parquet(FEATURES / "train-*.parquet", columns=["sha256", "y", "date"])
    _, val_split = split_val(train)
    val = s1["val"].join(val_split.select("sha256", "y"), on="sha256", how="left")
    if val.height != val_split.height or val["y"].null_count():
        sys.exit("url_html scores-val.parquet must hold exactly the val split")
    y = val["y"].to_numpy()

    grid = []
    for path in sorted(CLAIMS.glob("val-*.parquet")):
        cap, max_rank = CLAIM_FILE.fullmatch(path.name).groups()
        claims = pl.read_parquet(path)
        if claims.height != val.height or set(claims["sha256"]) != set(val["sha256"]):
            sys.exit(f"{path} must hold exactly the val split; rerun brand_check.py val")
        for tau in TAUS:
            score = cascade(val.select("sha256", "score"), claims, tau)["score"].to_numpy()
            grid.append({"cap": cap, "max_rank": max_rank, "tau": tau,
                         "val_pauc": roc_auc_score(y, score, max_fpr=SELECT_MAX_FPR),
                         "val_benign_flagged": int(((score > OFFSET / 2) & (y == 0)).sum()),
                         "val_phish_flagged": int(((score > OFFSET / 2) & (y == 1)).sum()),
                         "val_benign_allowed": int(((score < -OFFSET / 2) & (y == 0)).sum()),
                         "val_phish_allowed": int(((score < -OFFSET / 2) & (y == 1)).sum())})
    if not grid:
        sys.exit(f"no claims in {CLAIMS}; run brand_check.py val")
    pick = max(grid, key=lambda g: g["val_pauc"])
    baseline = roc_auc_score(y, val["score"].to_numpy(), max_fpr=SELECT_MAX_FPR)
    (RUNS / "cascade").mkdir(parents=True, exist_ok=True)
    select = {"rule": f"max val roc_auc_score(max_fpr={SELECT_MAX_FPR:g}) on runs/cascade", "offset": OFFSET,
              "s1_range": span, "val_rows": val.height, "url_html_val_pauc": baseline, "pick": pick, "grid": grid}
    (RUNS / "cascade" / "select.json").write_text(json.dumps(select, indent=2) + "\n")
    print(f"url_html val pAUC {baseline:.4f}; pick {pick}")

    name = config_name(pick["cap"], pick["max_rank"])
    claims = {split: CLAIMS / f"{split}-{name}.parquet" for split in ("val", "test")}
    if not claims["test"].exists():
        cap, max_rank = pick["cap"], pick["max_rank"]
        sys.exit(f"{claims['test']} is missing. Run: unshare --map-current-user -n uv run --offline python "
                 f"scripts/brand_check.py test --cap {cap} --max-rank {max_rank}")
    claims = {split: pl.read_parquet(path) for split, path in claims.items()}
    for run, rules in RULES.items():
        (RUNS / run).mkdir(exist_ok=True)
        for split in ("val", "test"):
            out = cascade(s1[split], claims[split], pick["tau"], rules)
            assert out.height == s1[split].height and np.isfinite(out["score"].to_numpy()).all()
            out.write_parquet(RUNS / run / f"scores-{split}.parquet")
        print(f"wrote {RUNS / run}")


if __name__ == "__main__":
    main()
