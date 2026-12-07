"""Report C6's models on one split's capture risks (docs/PLAN.md, C6, Protocol: Population FPR, The gate's population,
Metrics, Slices, The answer).

    uv run python scripts/c6_evaluate.py --split val [--labels labels.tsv] [--second-labels labels-b.tsv]
    uv run python scripts/c6_evaluate.py --split test --allow-test --labels labels.tsv [--second-labels labels-b.tsv]

Reads <runs>/scores-<split>.parquet and the val thresholds in <runs>/select.json, both from scripts/c6_fit.py, and C3's
own threshold for `union-at-load` from <c3>/select.json. --labels takes the joined labels of scripts/c6_labels.py, a
tab-separated file with the columns task_id, label (one of LABELS) and crypto (`y` or `n`).

Benign sides. `population` is the split's benign captures that pass c6.drop_reason, the Tranco pages (source `tranco`)
and the list pages (sources in c6.LISTS) together. `tranco` and `list` are its two parts, and `all` is every benign
capture with decision points, the not-found and filtered pages included.

Thresholds (READINGS). A capture is flagged when its risk is strictly above a threshold. evaluate.threshold_at_fpr sets
one so that at most the given fraction of a benign side is above it.
- population@f, at each f in u5.FPRS, on the population. The protocol's primary reading.
- val@f, select.json's, set on val's population, held fixed.
- tranco@f, on the Tranco pages alone, U5's benign mix.
- list@0.01, on the list pages alone, which cannot resolve 1e-3.
- c3, `union-at-load` only, at C3's threshold.
At each threshold, `benign_fpr` gives each model's FPR on every benign side with its denominator and the site groups
above it. At the population thresholds the Tranco and list FPRs have intervals from fpr_bootstrap, which draws the
population's site groups and sets the threshold again in each replicate. `list_groups_flagged` names the list site
groups above each population threshold.

Scam sides. `feed` is the population scam captures by feed label. With --labels, `gate` is the labelled population scam
captures whose label and crypto mark pass c6_labels.gate, the gate's population, and four more readings of it:
`gate_unsure_in` adds the `unsure` cards, `gate_every_credential` adds every `credential` card, `gate_crypto_y` keeps
only `crypto` `y` cards, `gate_without_google_sites` leaves out Google Sites tasks, and `gate_unseen_kit` keeps the
captures whose kit group holds no scam capture of an earlier split. --second-labels takes a second
labeller's joined labels over the same cards or a part of them. It adds `gate_second`, the gate's population by that
labeller's labels, and `gate_both`, the captures that both labellers put in it. The first labeller's labels stay the
gate's. For each side and model, the
report gives the TPR at every threshold. At the population, Tranco and list thresholds the TPR has an interval, and
PAIRS their paired differences, from u5_evaluate.bootstrap, which draws benign site groups and scam kit groups and sets
each threshold again in each replicate. Slices give rates with Wilson intervals at the population and val thresholds:
by hand label (the threat class), `crypto` mark, source, kind of cutoff, and holdings arm, with and without a wallet
probe and a connect request, new kits (`unseen_kit`), and Google Sites tasks and the rest.

`labels` gives each model's flags on every label. `benign_slices` gives the population's list pages by list and by
kind, and the not-found and filtered benign pages, Tranco and list apart. `flagged_benign@0.001` lists the population
benign captures that any model flags at its population threshold, for the label step. `answer` holds the three parts
of the protocol's answer, at population FPR ANSWER_FPR. Part 1 is not verified when the gate's population holds fewer
than MIN_GATE_CAPTURES captures or MIN_GATE_KITS kit groups, or without labels.

Writes <runs>/report-<split>.json and <runs>/report-<split>.md, with the answer first. `test` needs --allow-test, and
the script never overwrites the `test` report.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

from antiphish import c6
from antiphish.c6_models import RISKS
from antiphish.u5 import FPRS
from evaluate import PAIRED_BOOTSTRAP, json_safe, share, threshold_at_fpr
from u5_evaluate import _above, bootstrap

ROOT = Path(__file__).resolve().parent.parent
LABELS = ("credential", "wallet_secret", "drainer", "investment", "other_scam", "not", "unsure")
CRYPTO = ("y", "n")
LIST_FPR = 1e-2
ANSWER_FPR = FPRS[0]
MIN_GATE_CAPTURES, MIN_GATE_KITS = 50, 20
MIN_RATE = 30  # a TPR on fewer captures is given as counts
PAIRS = (("event", "union-at-load"), ("event", "stage1-at-load"), ("event", "static-timeline"),
         ("static-timeline", "static-at-load"), ("static-at-load", "union-at-load"), ("event-wallet", "event"),
         ("event", "event-twin"))
ANSWER_MODELS = ("event", "union-at-load", "stage1-at-load", "event-twin")
BOOTSTRAPPED = ("population", "tranco", "list")  # the benign sides whose thresholds a bootstrap sets again
WALLET_READING = ("In this week the wallet block mostly marks a DefiLlama dapp that the crawler connected. A model "
                  "that reads it can lower its risk on such pages, and a drainer that connects would get the same "
                  "lower risk. So this difference cannot show that wallet signals catch scams.")
SCAM_SLICES = {
    "wallet_probe": pl.col("wallet_probe"),
    "no_wallet_probe": ~pl.col("wallet_probe"),
    "wallet_connect": pl.col("wallet_connect"),
    "no_wallet_connect": ~pl.col("wallet_connect"),
    "unseen_kit": pl.col("unseen"),
    "google_sites": pl.col("google_sites"),
    "not_google_sites": ~pl.col("google_sites"),
}
BY_VALUE = {"label": "label", "crypto": "crypto", "source": "source", "cutoff": "cutoff_kind", "holdings": "holdings"}


class Reading(NamedTuple):
    """A threshold: the benign side it sits on, or `val` for select.json's and `c3` for C3's, and its FPR."""

    side: str
    fpr: float | None = None

    @property
    def key(self) -> str:
        return self.side if self.fpr is None else f"{self.side}@{self.fpr:g}"


READINGS = (*(Reading("population", f) for f in FPRS), *(Reading("val", f) for f in FPRS),
            *(Reading("tranco", f) for f in FPRS), Reading("list", LIST_FPR), Reading("c3"))
SLICED = tuple(r for r in READINGS if r.side in ("population", "val"))
PRIMARY = Reading("population", ANSWER_FPR)


def benign_sides(scores: pl.DataFrame) -> dict[str, pl.DataFrame]:
    benign = scores.filter(pl.col("y") == 0)
    pop = benign.filter(pl.col("drop").is_null())
    return {"population": pop, "tranco": pop.filter(pl.col("source") == "tranco"),
            "list": pop.filter(pl.col("source").is_in(list(c6.LISTS))), "all": benign}


def thresholds(sides: dict[str, pl.DataFrame], val: dict, c3: float,
               models: tuple[str, ...]) -> dict[Reading, dict[str, float]]:
    """Each reading's threshold per model. A reading whose benign side is empty is left out."""
    out = {}
    for r in READINGS:
        if r.side == "val":
            out[r] = {m: val[m][f"{r.fpr:g}"]["threshold"] for m in models}
        elif r.side == "c3":
            out[r] = {m: c3 for m in models if m == "union-at-load"}
        elif sides[r.side].height:
            out[r] = {m: threshold_at_fpr(sides[r.side][m].to_numpy(), r.fpr) for m in models}
    return out


def fpr_bootstrap(pop: pl.DataFrame, models: tuple[str, ...], replicates: int = PAIRED_BOOTSTRAP,
                  seed: int = 0) -> dict[str, dict[str, np.ndarray]]:
    """Each model's FPR on the Tranco pages and on the list pages of the population at its population threshold, a
    (replicates, len(FPRS)) array per model and part. A replicate draws the population's site groups with replacement,
    counts each capture as often as its group was drawn, and sets each threshold on the drawn captures, as
    u5_evaluate.bootstrap does. A replicate that draws no page of a part gives NaN there."""
    codes = np.unique(pop["group"].to_numpy(), return_inverse=True)[1]
    n = codes.max() + 1
    parts = {"tranco": (pop["source"] == "tranco").to_numpy(), "list": pop["source"].is_in(list(c6.LISTS)).to_numpy()}
    out = {m: {p: np.full((replicates, len(FPRS)), np.nan) for p in parts} for m in models}
    rng = np.random.default_rng(seed)
    for i in range(replicates):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[codes]
        for m in models:
            risk = pop[m].to_numpy()
            drawn = np.repeat(risk, w)
            for j, fpr in enumerate(FPRS):
                hit = risk > threshold_at_fpr(drawn, fpr)
                for p, mask in parts.items():
                    if total := w[mask].sum():
                        out[m][p][i, j] = w[mask] @ hit[mask] / total
    return out


def benign_fpr(sides: dict[str, pl.DataFrame], ts: dict[Reading, dict[str, float]], boot: dict) -> dict:
    out = {}
    for r, by_model in ts.items():
        out[r.key] = {}
        for m, t in by_model.items():
            entry = {side: {"benign": rows.height, **_above(rows[m].to_numpy(), rows["group"].to_numpy(), t)}
                     for side, rows in sides.items()}
            if r.side == "population":
                for part in ("tranco", "list"):
                    if sides[part].height:
                        reps = boot[m][part][:, FPRS.index(r.fpr)]
                        entry[part]["ci95"] = np.nanpercentile(reps, [2.5, 97.5]).tolist()
            out[r.key][m] = entry
    return out


def scam_sets(scores: pl.DataFrame, gate) -> dict[str, pl.DataFrame]:
    """The population scam captures by feed label, and with a gate, the gate's population and its readings. The two
    by a second labeller are there when scores has `label_second`."""
    scam = scores.filter((pl.col("y") == 1) & pl.col("drop").is_null())
    if gate is None:
        return {"feed": scam}
    labelled = scam.filter(pl.col("label").is_not_null())
    passes = [bool(gate(label, crypto)) for label, crypto in labelled.select("label", "crypto").iter_rows()]
    labelled = labelled.with_columns(gate=pl.Series(passes, dtype=pl.Boolean))
    g = pl.col("gate")
    second = {}
    if "label_second" in scam.columns:
        by_second = scam.filter(pl.col("label_second").is_not_null())
        passes = [bool(gate(label, crypto)) for label, crypto in
                  by_second.select("label_second", "crypto_second").iter_rows()]
        gate_second = by_second.filter(pl.Series(passes, dtype=pl.Boolean))
        second = {"gate_second": gate_second,
                  "gate_both": labelled.filter(g).join(gate_second.select("task_id"), on="task_id", how="semi")}
    return second | {
        "feed": scam,
        "gate": labelled.filter(g),
        "gate_unsure_in": labelled.filter(g | (pl.col("label") == "unsure")),
        "gate_every_credential": labelled.filter(g | (pl.col("label") == "credential")),
        "gate_crypto_y": labelled.filter(g & (pl.col("crypto") == "y")),
        "gate_without_google_sites": labelled.filter(g & ~pl.col("google_sites")),
        "gate_unseen_kit": labelled.filter(g & pl.col("unseen")),
    }


def _rates(rows: pl.DataFrame, ts: dict[Reading, dict[str, float]], models: tuple[str, ...]) -> dict:
    out = {"captures": rows.height}
    for m in models:
        out[m] = {}
        for r in SLICED:
            if r in ts:
                flags = rows[m].to_numpy() > ts[r][m]
                out[m][r.key] = {"flagged": int(flags.sum()), "captures": len(flags), **share(flags)}
    return out


def slices(scam: pl.DataFrame) -> dict[str, pl.Expr]:
    out = {}
    for name, column in BY_VALUE.items():
        for value in sorted(scam[column].drop_nulls().unique().to_list()):
            out[f"{name}:{str(value).lower()}"] = pl.col(column) == value
    return out | SCAM_SLICES


def scam_set(scam: pl.DataFrame, sides: dict[str, pl.DataFrame], ts: dict[Reading, dict[str, float]],
             models: tuple[str, ...], pairs: tuple[tuple[str, str], ...], replicates: int) -> dict:
    kits = scam.group_by("group").len()
    out = {"captures": scam.height, "kit_groups": kits.height,
           "largest_kit_group": int(kits["len"].max()) if kits.height else 0}
    if not scam.height:
        return out
    p = {m: scam[m].to_numpy() for m in models}
    reps = {side: bootstrap({m: sides[side][m].to_numpy() for m in models}, sides[side]["group"].to_numpy(), p,
                            scam["group"].to_numpy(), replicates)
            for side in BOOTSTRAPPED if side in {r.side for r in ts}}
    booted = [r for r in ts if r.side in reps]
    out["models"] = {m: {} for m in models}
    for r, by_model in ts.items():
        for m, t in by_model.items():
            flags = p[m] > t
            entry = {"threshold": t, "flagged": int(flags.sum()), "captures": len(flags), "tpr": float(flags.mean())}
            if r in booted:
                entry["tpr_ci95"] = np.percentile(reps[r.side][m][:, FPRS.index(r.fpr)], [2.5, 97.5]).tolist()
            out["models"][m][r.key] = entry
    out["paired"] = {}
    for a, z in pairs:
        out["paired"][f"{a} - {z}"] = {}
        for r in booted:
            j = FPRS.index(r.fpr)
            diff = out["models"][a][r.key]["tpr"] - out["models"][z][r.key]["tpr"]
            ci = np.percentile(reps[r.side][a][:, j] - reps[r.side][z][:, j], [2.5, 97.5]).tolist()
            out["paired"][f"{a} - {z}"][r.key] = {"diff": diff, "ci95": ci}
    out["slices"] = {name: _rates(scam.filter(where), ts, models) for name, where in slices(scam).items()}
    return out


def benign_slices(scores: pl.DataFrame) -> dict[str, pl.DataFrame]:
    benign = scores.filter(pl.col("y") == 0)
    lists = benign.filter(pl.col("drop").is_null() & pl.col("source").is_in(list(c6.LISTS)))
    out = {f"list:{s}": lists.filter(pl.col("source") == s) for s in sorted(lists["source"].unique())}
    for s, k in sorted(lists.select("source", "kind").unique().rows()):
        out[f"list:{s}/{k}"] = lists.filter((pl.col("source") == s) & (pl.col("kind") == k))
    notfound = pl.col("kind") == "notfound"
    for name, sources in (("tranco", ["tranco"]), ("list", list(c6.LISTS))):
        mine = benign.filter(pl.col("source").is_in(sources))
        out[f"notfound:{name}"] = mine.filter(notfound)
        out[f"dropped:{name}"] = mine.filter(pl.col("drop").is_not_null() & ~notfound)
    return out


def label_flags(scores: pl.DataFrame, labels: pl.DataFrame, ts: dict[Reading, dict[str, float]],
                models: tuple[str, ...]) -> dict:
    """The labelled captures by side, population or dropped, and label, with how many each model flags at its
    population thresholds."""
    where = (pl.when(pl.col("y") == 1).then(pl.lit("scam")).otherwise(pl.lit("benign"))
             + pl.when(pl.col("drop").is_null()).then(pl.lit(" population")).otherwise(pl.lit(" dropped")))
    labelled = scores.filter(pl.col("label").is_not_null()).with_columns(where=where).sort("where", "label")
    out = {"unscored": labels.join(scores, on="task_id", how="anti").height}
    population = [r for r in ts if r.side == "population"]
    for (w, label), rows in labelled.group_by("where", "label", maintain_order=True):
        out[f"{w}:{label}"] = {"captures": rows.height, "crypto_y": int((rows["crypto"] == "y").sum())} | {
            m: {r.key: int((rows[m] > ts[r][m]).sum()) for r in population} for m in models}
    return out


def _reading(ci: list[float]) -> str:
    if ci[0] > 0:
        return "The interval is above zero: the event-driven model catches more crypto scams than static detection."
    if ci[1] < 0:
        return "The interval is below zero: the event-driven model catches fewer crypto scams than static detection."
    return "The interval holds zero: C6 measured no gain."


def answer(report: dict) -> dict:
    """The protocol's three parts of the answer, at population FPR ANSWER_FPR."""
    key, sets = PRIMARY.key, report["scam_sets"]
    name = "gate" if "gate" in sets else "feed"
    s = sets[name]
    limits = []
    if name == "feed":
        limits.append("no hand labels were given, so the gate's population is unknown, and these numbers are by "
                      "feed label")
    if name == "gate" and s["captures"] < MIN_GATE_CAPTURES:
        limits.append(f"the gate's population holds {s['captures']} captures, fewer than {MIN_GATE_CAPTURES}")
    if name == "gate" and s["kit_groups"] < MIN_GATE_KITS:
        limits.append(f"the gate's population holds {s['kit_groups']} kit groups, fewer than {MIN_GATE_KITS}")
    paired = s.get("paired", {})
    part1 = {"scam_set": name, "captures": s["captures"], "kit_groups": s["kit_groups"],
             "largest_kit_group": s["largest_kit_group"], "verified": not limits, "limits": limits}
    if gate := paired.get("event - union-at-load"):
        part1 |= {"event - union-at-load": gate[key], "reading": _reading(gate[key]["ci95"]),
                  "event - stage1-at-load": paired["event - stage1-at-load"][key]}
    if other := sets.get("gate_without_google_sites"):
        part1["without_google_sites"] = {"captures": other["captures"], "kit_groups": other["kit_groups"]} | {
            pair: d[key] for pair, d in other.get("paired", {}).items()
            if pair in ("event - union-at-load", "event - stage1-at-load")}
    for other_name in ("gate_unseen_kit", "gate_second", "gate_both"):
        if other := sets.get(other_name):
            part1[other_name] = {"captures": other["captures"], "kit_groups": other["kit_groups"]} | {
                pair: d[key] for pair, d in other.get("paired", {}).items()
                if pair in ("event - union-at-load", "event - stage1-at-load")}
    fpr = report["benign_fpr"].get(key, {})
    lists = report["benign"]["list"]
    part2 = {"list_pages": lists["captures"], "list_site_groups": lists["site_groups"],
             "models": {m: fpr[m]["list"] | {"groups": report["list_groups_flagged"][key][m]}
                        for m in ANSWER_MODELS if m in fpr}}
    part3 = {"scam_set": name, "reading": WALLET_READING}
    if wallet := paired.get("event-wallet - event"):
        part3["event-wallet - event"] = wallet[key]
    return {"fpr": ANSWER_FPR, "part1": part1, "part2": part2, "part3": part3}


def load_gate():
    """scripts/c6_labels.py's gate(label, crypto). It is imported only when labels are read, so the rest of this
    script runs before that file exists."""
    from c6_labels import gate

    return gate


def evaluate(scores: pl.DataFrame, val: dict, c3: float, labels: pl.DataFrame | None = None, gate=None,
             replicates: int = PAIRED_BOOTSTRAP, models: tuple[str, ...] = RISKS,
             pairs: tuple[tuple[str, str], ...] = PAIRS, second: pl.DataFrame | None = None) -> dict:
    """The report of one split on the risk columns models. val holds each model's thresholds in the shape of
    select.json's `thresholds`, and c3 is C3's threshold for `union-at-load`. gate defaults to c6_labels.gate when
    labels are given."""
    if labels is None:
        scores = scores.with_columns(label=pl.lit(None, pl.String), crypto=pl.lit(None, pl.String))
    else:
        scores = scores.join(labels, on="task_id", how="left")
        gate = gate or load_gate()
        if second is not None:
            scores = scores.join(second.rename({"label": "label_second", "crypto": "crypto_second"}), on="task_id",
                                 how="left")
    sides = benign_sides(scores)
    ts = thresholds(sides, val, c3, models)
    dropped = scores.filter(pl.col("drop").is_not_null()).group_by("y", "drop").len().sort("y", "drop")
    population = [r for r in ts if r.side == "population"]
    flagged = sides["population"].filter(pl.any_horizontal(pl.col(m) > ts[PRIMARY][m] for m in models))
    report = {
        "models": list(models),
        "benign": {side: {"captures": rows.height, "site_groups": rows["group"].n_unique()}
                   for side, rows in sides.items()},
        "dropped": {f"{('benign', 'scam')[y]}:{d}": n for y, d, n in dropped.iter_rows()},
        "thresholds": {r.key: by_model for r, by_model in ts.items()},
        "benign_fpr": benign_fpr(sides, ts, fpr_bootstrap(sides["population"], models, replicates)),
        "list_groups_flagged": {r.key: {m: sorted(set(sides["list"].filter(pl.col(m) > t)["group"].to_list()))
                                        for m, t in ts[r].items()} for r in population},
        "scam_sets": {name: scam_set(rows, sides, ts, models, pairs, replicates)
                      for name, rows in scam_sets(scores, gate if labels is not None else None).items()},
        "benign_slices": {
            name: {"benign": rows.height, "site_groups": rows["group"].n_unique()} | {
                m: {r.key: _above(rows[m].to_numpy(), rows["group"].to_numpy(), ts[r][m]) for r in SLICED if r in ts}
                for m in models}
            for name, rows in benign_slices(scores).items()},
        f"flagged_benign@{ANSWER_FPR:g}": sorted(flagged["task_id"].to_list()),
    }
    if labels is not None:
        report["labels"] = label_flags(scores, labels, ts, models)
    report["answer"] = answer(report)
    return json_safe(report)


def read_labels(path: Path) -> pl.DataFrame:
    labels = pl.read_csv(path, separator="\t", columns=["task_id", "label", "crypto"],
                         schema_overrides={c: pl.String for c in ("task_id", "label", "crypto")})
    if bad := set(labels["label"].to_list()) - set(LABELS):
        sys.exit(f"{path}: labels {sorted(map(str, bad))} are not in {LABELS}")
    if bad := set(labels["crypto"].to_list()) - set(CRYPTO):
        sys.exit(f"{path}: crypto marks {sorted(map(str, bad))} are not in {CRYPTO}")
    if labels["task_id"].n_unique() != labels.height:
        sys.exit(f"{path}: a task_id has more than one label")
    return labels


def _tpr(x: dict | None) -> str:
    """A TPR with its interval and counts, or only the counts on fewer than MIN_RATE captures."""
    if x is None:
        return ""
    k, n = x["flagged"], x["captures"]
    if n < MIN_RATE:
        return f"{k}/{n}"
    ci = x.get("tpr_ci95", x.get("ci95"))
    interval = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci and None not in ci else ""
    return f"{x.get('tpr', x.get('rate')):.3f}{interval} ({k}/{n})"


def _fpr(x: dict) -> str:
    if not x["benign"]:
        return "-"
    ci = x.get("ci95")
    interval = f" [{ci[0]:.5f}, {ci[1]:.5f}]" if ci and None not in ci else ""
    return f"{x['fpr']:.5f}{interval} ({x['benign_above']}/{x['benign']}, {x['groups_above']} groups)"


def _diff(d: dict) -> str:
    return f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows)]


def _answer_lines(report: dict) -> list[str]:
    a, b = report["answer"], report["benign"]
    p1, p2, p3 = a["part1"], a["part2"], a["part3"]
    where = "the gate's population" if p1["scam_set"] == "gate" else "the population scam captures by feed label"
    lines = [f"## The answer, at population FPR {a['fpr']:g}", "",
             f"Each model's threshold sits on this split's {b['population']['captures']} population benign captures "
             f"({b['tranco']['captures']} Tranco pages and {b['list']['captures']} list pages), so that at most "
             f"{a['fpr']:g} of them are above it.", ""]
    one = (f"1. On {where}, {p1['captures']} captures in {p1['kit_groups']} kit groups, the largest holding "
           f"{p1['largest_kit_group']}")
    if "event - union-at-load" in p1:
        one += (f": `event` minus `union-at-load` is **{_diff(p1['event - union-at-load'])}**. {p1['reading']} "
                f"`event` minus `stage1-at-load` is {_diff(p1['event - stage1-at-load'])}.")
    else:
        one += "."
    if wo := p1.get("without_google_sites"):
        one += f" Without Google Sites tasks, {wo['captures']} captures in {wo['kit_groups']} kit groups"
        one += (f": `event` minus `union-at-load` is {_diff(wo['event - union-at-load'])}, and `event` minus "
                f"`stage1-at-load` is {_diff(wo['event - stage1-at-load'])}." if "event - union-at-load" in wo else ".")
    for other_name, text in (("gate_unseen_kit", "On the gate's captures of kits that no earlier split holds"),
                             ("gate_second", "By the second labeller's labels"),
                             ("gate_both", "On the captures that both labellers put in the gate's population")):
        if wo := p1.get(other_name):
            one += f" {text}, {wo['captures']} captures in {wo['kit_groups']} kit groups"
            one += (f": `event` minus `union-at-load` is {_diff(wo['event - union-at-load'])}, and `event` minus "
                    f"`stage1-at-load` is {_diff(wo['event - stage1-at-load'])}." if "event - union-at-load" in wo
                    else ".")
    lines += [one, "", ("   **Part 1 is verified.**" if p1["verified"] else
                        "   **Part 1 is not verified**: " + "; ".join(p1["limits"]) + "."), ""]
    lines += [f"2. The FPR on this split's {p2['list_pages']} list pages in {p2['list_site_groups']} site groups, at "
              "each model's population threshold, with an interval that draws population site groups and sets the "
              "threshold again:", ""]
    lines += ["   " + line for line in _table(
        ["model", "list FPR (above/pages, site groups)", "list site groups flagged"],
        [[m, _fpr(x), ", ".join(x["groups"]) or "none"] for m, x in p2["models"].items()])]
    three = f"3. On {where}: "
    three += (f"`event-wallet` minus `event` is **{_diff(p3['event-wallet - event'])}**. "
              if "event-wallet - event" in p3 else "")
    return [*lines, "", three + p3["reading"], ""]


def markdown(report: dict, title: str) -> str:
    models, b = report["models"], report["benign"]
    lines = [f"# {title}", "", *_answer_lines(report)]
    lines += ["## Benign sides and thresholds", "",
              f"Population: {b['population']['captures']} benign captures in {b['population']['site_groups']} site "
              f"groups, {b['tranco']['captures']} Tranco pages and {b['list']['captures']} list pages. All benign "
              f"captures with decision points: {b['all']['captures']}. Dropped: "
              + (", ".join(f"{k} {n}" for k, n in report["dropped"].items()) or "none") + ".", "",
              "A reading names the benign side a threshold sits on and its FPR: `population`, `tranco` and `list` are "
              "set on this split, `val` is select.json's held fixed, and `c3` is C3's own threshold.", ""]
    keys = list(report["thresholds"])
    pop = [k for k in keys if k.startswith("population@")]
    thresholds = report["thresholds"]
    lines += _table(["model", *keys], [[m, *(f"{thresholds[k][m]:.4f}" if thresholds[k].get(m) is not None else ""
                                             for k in keys)] for m in models])
    lines += ["", "### FPR at each threshold", "",
              "Each cell: FPR [interval at the population thresholds] (benign above / benign, site groups above).", ""]
    rows = [[k, m, *(_fpr(x[side]) for side in ("population", "tranco", "list", "all"))]
            for k, by_model in report["benign_fpr"].items() for m, x in by_model.items()]
    lines += _table(["reading", "model", "population", "Tranco", "list", "all benign"], rows)
    for name, s in report["scam_sets"].items():
        lines += ["", f"## Scam side `{name}`: {s['captures']} captures in {s['kit_groups']} kit groups, the largest "
                      f"holding {s['largest_kit_group']}", ""]
        if "models" not in s:
            continue
        lines += ["TPR [interval] (flagged/captures), or counts alone on fewer than 30 captures.", ""]
        lines += _table(["model", *keys], [[m, *(_tpr(s["models"][m].get(k)) for k in keys)] for m in models])
        booted = list(next(iter(s["paired"].values()), {}))
        lines += [""] + _table(["difference", *booted], [[pair, *(_diff(d[k]) for k in booted)]
                                                        for pair, d in s["paired"].items()])
        for r in pop:
            lines += ["", f"Slices at `{r}`:", ""]
            lines += _table(["slice", "captures", *models], [
                [slice_, x["captures"], *(_tpr(x[m].get(r)) for m in models)] for slice_, x in s["slices"].items()])
    if "labels" in report:
        lines += ["", "## Hand labels", "",
                  f"Labelled captures not in the scores file: {report['labels']['unscored']}. Flags at each population "
                  "threshold, " + " / ".join(pop) + ".", ""]
        lines += _table(["side:label", "captures", "crypto y", *models],
                        [[k, x["captures"], x["crypto_y"], *("/".join(str(x[m][r]) for r in pop) for m in models)]
                         for k, x in report["labels"].items() if k != "unscored"])
    lines += ["", "## Benign slices", "", "Benign captures above each population threshold, " + " / ".join(pop) + ".",
              ""]
    lines += _table(["slice", "benign (site groups)", *models], [
        [name, f"{x['benign']} ({x['site_groups']})", *("/".join(str(x[m][r]["benign_above"]) for r in pop)
                                                      for m in models)]
        for name, x in report["benign_slices"].items()])
    flagged = report[f"flagged_benign@{ANSWER_FPR:g}"]
    lines += ["", f"{len(flagged)} population benign captures are above some model's population threshold at FPR "
              f"{ANSWER_FPR:g}. The JSON report lists them under `flagged_benign@{ANSWER_FPR:g}`, for the label step."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "c6")
    ap.add_argument("--c3", type=Path, default=ROOT / "runs" / "crypto_c3", help="C3's select.json, for its threshold")
    ap.add_argument("--labels", type=Path, help="tab-separated task_id, label and crypto, with a header")
    ap.add_argument("--second-labels", type=Path, help="a second labeller's, in the same form; needs --labels")
    args = ap.parse_args(argv)
    if args.split in c6.HELD_OUT and not args.allow_test:
        sys.exit(f"refusing --split {args.split} without --allow-test: {args.split} is held out")
    if args.second_labels and not args.labels:
        sys.exit("--second-labels needs --labels, whose labels are the gate's")
    out = {ext: args.runs / f"report-{args.split}.{ext}" for ext in ("json", "md")}
    if args.split in c6.HELD_OUT and any(p.exists() for p in out.values()):
        sys.exit(f"refusing --split {args.split}: {out['json']} exists, and the protocol reports {args.split} once")

    select = json.loads((args.runs / "select.json").read_text())
    c3 = json.loads((args.c3 / "select.json").read_text())["threshold"]
    scores = pl.read_parquet(args.runs / f"scores-{args.split}.parquet")
    report = evaluate(scores, select["thresholds"], c3, read_labels(args.labels) if args.labels else None,
                      second=read_labels(args.second_labels) if args.second_labels else None)
    out["json"].write_text(json.dumps(report, indent=2, allow_nan=False))
    md = markdown(report, f"C6 on capture {args.split}")
    out["md"].write_text(md)
    print(md)


if __name__ == "__main__":
    main()
