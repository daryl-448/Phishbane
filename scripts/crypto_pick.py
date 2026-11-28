"""Pick C3's static crypto scam model on the crypto val (docs/PLAN.md, C3, Protocol).

    .venv/bin/python scripts/crypto_pick.py

Reads runs/crypto_c3/scores.parquet and train.json from scripts/train_crypto.py, the C3 split, and the PhreshPhish val
labels and C1 crypto tags from the train shards. The crypto val scores must be those of split part val. At each
total FPR in FPRS, every candidate's threshold sits on the PhreshPhish val benign pages (threshold_at_fpr), a union
candidate takes its j, the guard compares its PhreshPhish val phish caught with stage1's, and the pick walks ORDER
with a paired bootstrap of the metric (Protocol: Thresholds, Metric, Guard, Pick). DECIDE_FPR decides; the other FPR
is reported only. Writes runs/crypto_c3/report.json, report.md, and select.json.
"""

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

from antiphish.crypto_model import CANDIDATES, MODEL_FILES, ORDER, SETS, frontier, metric, union_score
from antiphish.splits import split_val
from evaluate import json_safe, threshold_at_fpr
from score_pages import count_cell, flagged, table

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "crypto_c3"
FPRS = (1e-3, 1e-2)
DECIDE_FPR = 1e-3
GUARD = Fraction(1, 100)  # a candidate may catch at most this share fewer PhreshPhish val phish than stage1
REPLICATES = 2_000
SEED = 0
DATASETS = ("phreshphish", "scamferret", "scamweb")
SIDES = ("benign", "phish", "scam", "legit")  # PhreshPhish val benign and phish, crypto val scams and legit pages


class Option(NamedTuple):
    """One score a candidate can take: a single model's, or a union's at one j with its offsets t1 and t2."""

    j: int | None
    t1: float | None
    t2: float | None
    score: np.ndarray


def load_pages(scores: pl.DataFrame, split: pl.DataFrame, val: pl.DataFrame) -> pl.DataFrame:
    """One row per scored page with set, y (1 for a phish or a scam), dataset, category, group, c1_crypto, and a score
    column per model of MODEL_FILES, sorted by set and sha256. Exits unless every model scores each page of
    PhreshPhish val and of the crypto val (split part val) exactly once, and no other page (C3, What C3 does not
    read)."""
    crypto_val = split.filter(pl.col("part") == "val")
    want = {"phreshphish_val": set(val["sha256"]), "crypto_val": set(crypto_val["sha256"])}
    pairs = {(s, m) for s, m in scores.select("set", "model").unique().iter_rows()}
    if pairs != {(s, m) for s in SETS for m in MODEL_FILES}:
        sys.exit(f"scores: want sets {SETS} for models {list(MODEL_FILES)}, got {sorted(pairs)}")
    for (s, m), g in scores.group_by("set", "model"):
        if g.height != len(want[s]) or set(g["sha256"]) != want[s]:
            sys.exit(f"scores: {m} on {s} must score each of its {len(want[s])} pages once")
    wide = scores.pivot(on="model", index=["sha256", "set"], values="score")
    labels = val.select("sha256", "y", c1_crypto=pl.col("crypto"), dataset=pl.lit("phreshphish"))
    phresh = wide.filter(pl.col("set") == "phreshphish_val").join(labels, on="sha256", validate="1:1")
    crypto = wide.filter(pl.col("set") == "crypto_val").join(
        crypto_val.select("sha256", "dataset", "category", "group", y=(pl.col("label") == "phish").cast(pl.Int8)),
        on="sha256", validate="1:1")
    return pl.concat([phresh, crypto], how="diagonal_relaxed").sort("set", "sha256")


def sides(pages: pl.DataFrame) -> dict[str, np.ndarray]:
    phresh = (pages["set"] == "phreshphish_val").to_numpy()
    y = (pages["y"] == 1).to_numpy()
    return dict(zip(SIDES, (phresh & ~y, phresh & y, ~phresh & y, ~phresh & ~y)))


def options(pages: pl.DataFrame, name: str, benign: np.ndarray, fpr: float) -> list[Option]:
    """Every score the candidate can take at fpr: one for a single model, one per j (frontier) for a union."""
    kind, models = CANDIDATES[name]
    s = [pages[m].to_numpy() for m in models]
    if kind == "single":
        return [Option(None, None, None, s[0])]
    return [Option(j, t1, t2, union_score(*s, t1, t2)) for j, t1, t2 in frontier(s[0][benign], s[1][benign], fpr)]


def measure(score: np.ndarray, side: dict[str, np.ndarray], fpr: float) -> dict:
    """A score at its threshold on PhreshPhish val benign: the threshold, val benign flagged, the share of val phish
    caught, and the metric on the crypto val."""
    t = threshold_at_fpr(score[side["benign"]], fpr)
    flags = score > t
    caught = int(flags[side["phish"]].sum())
    return {"threshold": t, "val_benign_flagged": int(flags[side["benign"]].sum()), "val_phish_caught": caught,
            "val_phish": caught / int(side["phish"].sum()), "metric": metric(flags[side["scam"]], flags[side["legit"]])}


def bootstrap(pages: pl.DataFrame, scores: dict[str, np.ndarray], fpr: float, seed: int = SEED,
              replicates: int = REPLICATES) -> dict[str, np.ndarray]:
    """Each score's metric in paired replicates. A replicate draws PhreshPhish val benign pages and crypto val groups
    with replacement, the same draws for every score, and sets each threshold on that score's drawn benign pages with
    threshold_at_fpr. A crypto val page counts as often as its group was drawn."""
    side = sides(pages)
    crypto = side["scam"] | side["legit"]
    _, group = np.unique(pages["group"].to_numpy()[crypto].astype(str), return_inverse=True)
    scam = side["scam"][crypto]
    n_benign, n_groups = int(side["benign"].sum()), int(group.max()) + 1
    benign = {name: s[side["benign"]] for name, s in scores.items()}
    crypto_scores = {name: s[crypto] for name, s in scores.items()}
    rng = np.random.default_rng(seed)
    out = {name: np.empty(replicates) for name in scores}
    for i in range(replicates):
        w_benign = np.bincount(rng.integers(0, n_benign, n_benign), minlength=n_benign)
        w = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[group]
        for name in scores:
            flags = crypto_scores[name] > threshold_at_fpr(np.repeat(benign[name], w_benign), fpr)
            out[name][i] = metric(flags[scam], flags[~scam], w[scam], w[~scam])
    return out


def walk(metrics: dict[str, float], replicates: dict[str, np.ndarray]) -> tuple[str, list[dict]]:
    """The pick: start at ORDER[0]. Each later candidate that counts, a key of metrics, replaces the current pick when
    the 95% bootstrap interval of its paired metric difference over the current pick lies above zero."""
    current, steps = ORDER[0], []
    for name in ORDER[1:]:
        step = {"candidate": name, "current": current, "counts": name in metrics, "replaces": False}
        if name in metrics:
            lo, hi = np.percentile(replicates[name] - replicates[current], [2.5, 97.5])
            step |= {"diff": metrics[name] - metrics[current], "ci95": [float(lo), float(hi)], "replaces": bool(lo > 0)}
            current = name if lo > 0 else current
        steps.append(step)
    return current, steps


def slice_masks(pages: pl.DataFrame) -> list[tuple[str, str, str, np.ndarray]]:
    """(side, dataset, category, mask) of every slice the report lists, in report order."""
    side = sides(pages)
    c1 = pages["c1_crypto"].eq_missing(True).to_numpy()
    out = [(s, "phreshphish", c, side[s] & m) for s in ("phish", "benign") for c, m in (("all", True), ("crypto", c1))]
    for s in ("scam", "legit"):
        out.append((s, "all", "all", side[s]))
        keys = pages.filter(side[s]).select("dataset", "category").unique().sort(pl.all()).rows()
        for d in sorted({d for d, _ in keys}):
            in_d = side[s] & pages["dataset"].eq_missing(d).to_numpy()
            out.append((s, d, "all", in_d))
            out += [(s, d, c, in_d & pages["category"].eq_missing(c).to_numpy()) for d2, c in keys if d2 == d]
    return out


def decide(pages: pl.DataFrame, fpr: float, seed: int = SEED, replicates: int = REPLICATES) -> dict:
    """Every candidate's numbers at total FPR fpr, each union candidate's j, and the pick. A union candidate whose
    every j fails the guard reports its best j and does not count, like a single candidate that fails it."""
    side = sides(pages)
    opts = {name: options(pages, name, side["benign"], fpr) for name in ORDER}
    points = {name: [{"j": o.j, "t1": o.t1, "t2": o.t2} | measure(o.score, side, fpr) for o in opts[name]]
              for name in ORDER}
    n_phish, base = int(side["phish"].sum()), points[ORDER[0]][0]["val_phish_caught"]
    chosen = {}
    for name in ORDER:
        for p in points[name]:
            p["passes_guard"] = Fraction(base - p["val_phish_caught"], n_phish) <= GUARD
        passing = [i for i, p in enumerate(points[name]) if p["passes_guard"]] or range(len(points[name]))
        chosen[name] = max(passing, key=lambda i: (points[name][i]["metric"], i))  # options run in j order
    counted = [name for name in ORDER if points[name][chosen[name]]["passes_guard"]]
    reps = bootstrap(pages, {name: opts[name][chosen[name]].score for name in counted}, fpr, seed, replicates)
    pick, steps = walk({name: points[name][chosen[name]]["metric"] for name in counted}, reps)

    candidates = {name: {"kind": CANDIDATES[name].kind, "models": list(CANDIDATES[name].models)}
                  | points[name][chosen[name]] for name in ORDER}
    score = {name: opts[name][chosen[name]].score for name in ORDER}
    records = [
        {"side": s, "dataset": d, "category": c, "n": int(m.sum()),
         "candidates": {name: flagged(score[name][m], candidates[name]["threshold"]) for name in ORDER}}
        for s, d, c, m in slice_masks(pages)
    ]
    return {
        "fpr": fpr,
        "decides": fpr == DECIDE_FPR,
        "val_benign": int(side["benign"].sum()),
        "allowed": int(fpr * side["benign"].sum()),
        "guard_floor": float(Fraction(base, n_phish) - GUARD),
        "candidates": candidates,
        "union_j": {name: points[name] for name in ORDER if CANDIDATES[name].kind == "union"},
        "slices": records,
        "bootstrap": {"replicates": replicates, "seed": seed, "steps": steps},
        "pick": pick,
    }


def rows_cell(n: dict) -> str:
    return f"{n.get('phish', 0)} phish, {n.get('benign', 0)} benign"


def offsets_cell(c: dict) -> str:
    return "" if c["j"] is None else f"{c['j']}, {c['t1']:.4f}, {c['t2']:.4f}"


def fpr_section(r: dict) -> list[str]:
    f = f"{r['fpr']:g}"
    role = "decides" if r["decides"] else "is reported only and decides nothing"
    lines = [
        f"## Total FPR {f}",
        "",
        f"This FPR {role}. Every threshold sits on the {r['val_benign']} PhreshPhish val benign pages, {r['allowed']} "
        f"of which may score above it. A candidate counts when it catches at least {r['guard_floor']:.4f} of the "
        "PhreshPhish val phish, stage1's share minus the guard. The metric is the share of crypto val scams caught "
        "minus the share of crypto val legitimate pages flagged.",
        "",
        f"**Pick: {r['pick']}.**",
        "",
    ]
    head = ["candidate", "kind", "j, t1, t2", "threshold", "val benign flagged", "val phish caught", "metric", "counts"]
    rows = [[name, c["kind"], offsets_cell(c), f"{c['threshold']:.4f}", c["val_benign_flagged"],
             f"{c['val_phish']:.4f}", f"{c['metric']:.4f}", "yes" if c["passes_guard"] else "no"]
            for name, c in r["candidates"].items()]
    lines += table(head, rows)
    steps = r["bootstrap"]["steps"]
    lines += ["", f"### The pick, by a paired bootstrap of {r['bootstrap']['replicates']} replicates (seed "
              f"{r['bootstrap']['seed']})", ""]
    rows = [[s["candidate"], s["current"], "yes" if s["counts"] else "no",
             *((f"{s['diff']:.4f}", f"[{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]") if s["counts"] else ("", "")),
             "yes" if s["replaces"] else "no"] for s in steps]
    lines += table(["candidate", "current pick", "counts", "metric minus current", "95% interval", "replaces"], rows)
    lines += ["", "### Pages caught or flagged", "",
              "Each cell gives the pages above the candidate's threshold, then their share with a 95% Wilson interval. "
              "PhreshPhish crypto pages are those C1's rule marks.", ""]
    rows = [[s["side"], s["dataset"], s["category"], s["n"], *(count_cell(s["candidates"][n]) for n in ORDER)]
            for s in r["slices"]]
    lines += table(["side", "dataset", "category", "pages", *ORDER], rows)
    for name, points in r["union_j"].items():
        lines += ["", f"### {name} at each j", ""]
        rows = [[p["j"], f"{p['t1']:.4f}", f"{p['t2']:.4f}", f"{p['threshold']:.4f}", p["val_benign_flagged"],
                 f"{p['val_phish']:.4f}", "yes" if p["passes_guard"] else "no", f"{p['metric']:.4f}"] for p in points]
        lines += table(["j", "t1", "t2", "threshold", "val benign flagged", "val phish caught", "passes guard",
                        "metric"], rows)
    return lines + [""]


def training_section(train: dict) -> list[str]:
    cost = train["cost"]
    lines = [
        "## Training (train.json)",
        "",
        f"Per-page cost that C3 adds to stage 1, n_addresses and one claim, on {cost['pages']} PhreshPhish val pages "
        f"over {cost['passes']} passes: mean {cost['mean_ms']:.3f} ms, median {cost['median_ms']:.3f} ms, 99th "
        f"percentile {cost['p99_ms']:.3f} ms, max {cost['max_ms']:.3f} ms.",
        "",
        "Crypto keys stopped, by field: "
        + ", ".join(f"{field} {n}" for field, n in train["stopped_crypto_keys"].items()) + ".",
        "",
    ]
    rows = [[name, f"{m['C']:g}", m["fit_secs"], *(rows_cell(m["rows"].get(s, {})) for s in DATASETS)]
            for name, m in train["models"].items()]
    return lines + table(["model", "C", "fit secs", "PhreshPhish rows", "ScamFerret rows", "ScamWeb rows"], rows) + [""]


def markdown(report: dict) -> str:
    lines = [
        "# A crypto model on val (C3)",
        "",
        "Four candidates on the crypto val, by the frozen protocol in docs/PLAN.md, C3. `stage1` is url_html.pkl, "
        "`retrain` refits url_html with the imported train pages, and `union` and `union_brand` flag what stage 1 or "
        "a crypto model flags, with the val FPR split at j. Choosing j on the crypto val makes the union candidates' "
        "numbers optimistic, and the bootstrap holds j and the offsets fixed.",
        "",
        f"**The pick at total FPR {report['decide_fpr']:g} is {report['pick']}.**",
        "",
    ]
    for r in report["by_fpr"].values():
        lines += fpr_section(r)
    return "\n".join(lines + training_section(report["train"]))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=OUT / "scores.parquet")
    ap.add_argument("--train-json", type=Path, default=OUT / "train.json")
    ap.add_argument("--split", type=Path, default=ROOT / "data" / "crypto" / "c3-split.parquet")
    ap.add_argument("--train-features", type=Path, default=ROOT / "data" / "features", help="for the val labels")
    ap.add_argument("--models", type=Path, default=ROOT / "data" / "models", help="the scored models, for their sha256")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    shards = args.train_features / "train-*.parquet"
    _, val = split_val(pl.read_parquet(shards, columns=["sha256", "y", "date", "crypto"]))
    pages = load_pages(pl.read_parquet(args.scores), pl.read_parquet(args.split), val)
    by_fpr = {f"{fpr:g}": decide(pages, fpr) for fpr in FPRS}
    decided = by_fpr[f"{DECIDE_FPR:g}"]
    pick = decided["pick"]
    c = decided["candidates"][pick]
    select = {
        "rule": "docs/PLAN.md, C3, Protocol: max metric over guard-passing j, then the sequential paired bootstrap",
        "fpr": DECIDE_FPR,
        "pick": pick,
        "kind": c["kind"],
        "models": {m: f"data/models/{MODEL_FILES[m]}" for m in c["models"]},
        **{k: c[k] for k in ("j", "t1", "t2", "threshold", "val_phish", "metric")},
        "steps": decided["bootstrap"]["steps"],
    }
    report = json_safe({
        "decide_fpr": DECIDE_FPR,
        "pick": pick,
        "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (args.scores, args.split, *(args.models / f for f in MODEL_FILES.values()))},
        "by_fpr": by_fpr,
        "train": json.loads(args.train_json.read_text()),
    })
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (args.out / "select.json").write_text(json.dumps(json_safe(select), indent=2, allow_nan=False))
    (args.out / "report.md").write_text(markdown(report))
    print(f"pick at total FPR {DECIDE_FPR:g}: {pick}")
    print(f"wrote {args.out / 'report.md'}, {args.out / 'report.json'}, and {args.out / 'select.json'}")


if __name__ == "__main__":
    main()
