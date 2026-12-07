"""C6's static comparison: four frozen static models on the held-out parts of C2's crypto scam datasets (docs/PLAN.md,
C6, Protocol, Static comparison).

    uv run python scripts/c6_static.py sheet
    uv run python scripts/c6_static.py join-labels runs/c6/static/labels-<first>.tsv runs/c6/static/labels-<second>.tsv
    uv run python scripts/c6_static.py score --part dev
    uv run python scripts/c6_static.py score --part heldout --allow-heldout

sheet writes the blind label sheet of ScamFerret's held-out pages listed as legitimate crypto sites that C2's import
keeps, to runs/c6/static/legit-sheet/: sheet.md, one card per page with its URL, title and text, the saved HTML in
html/, an offline render of it in render/ (crypto_handcheck.render, JavaScript off, every request aborted), and
labels-template.tsv in the form of runs/crypto_zs/legit-crypto-labels.tsv (page_id, verdict, note). It reads the
held-out HTML and no score. join-labels checks two filled copies of the template, joins them by page_id into
runs/c6/static/labels-legit-crypto.tsv, and prints the two labellers' agreement.

score scores the pages of one part that C2 kept or dropped by hand alone, less ScamWeb's romance pages (threat
unknown), with url_html, url_html_dom_trees, retrain and union. Each threshold is read from its file: the first two as
scripts/score_pages.py sets them on PhreshPhish val at FPR 1e-3, retrain's from runs/crypto_c3/report.json, and
union's two models, offsets and threshold from runs/crypto_c3/select.json, through crypto_model.union_score. A
ScamFerret legitimate crypto page drops as hand_scam when both labellers call it a scam and as hand_dead when both
call it dead; a development page keeps C2's hand drop. The report gives the pages caught or flagged per dataset and
category with Wilson intervals, the ScamFerret legitimate crypto row without the hand drops, and C3's metric for each
model with `union` and `retrain` minus `url_html` as paired differences. Their intervals come from REPLICATES group
draws (seed SEED) over groups of pages that share a registered domain or are near-duplicates by C2's rule, with the
thresholds fixed. --part dev also checks that the scores reproduce every row of runs/crypto_zs/report.json and the
crypto val rows of runs/crypto_c3/report.json at FPR 1e-3, and writes nothing when one differs.

--part heldout is the one read of held-out scores. It runs only with --allow-heldout and the joined labels file.
score writes runs/c6/static/<part>/scores.parquet, report.json and report.md, and refuses to overwrite any of them.
"""

import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from sklearn.metrics import cohen_kappa_score

from antiphish.crypto_model import CANDIDATES, MODEL_FILES, metric, union_score
from antiphish.groups import components, near_duplicates
from antiphish.splits import split_val
from crypto_handcheck import render
from crypto_sample import literal
from evaluate import json_safe
from import_pages import HAND_DROPS, page_sha
from score_pages import PAGE_COLUMNS, count_cell, dev_rows, flagged, table, val_thresholds
from score_pages import RUNS as STAGE1_RUNS
from score_pages import slices as c2_slices
from train_stage1 import scores

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "c6" / "static"
SHEET = OUT / "legit-sheet"
LABELS = OUT / "labels-legit-crypto.tsv"
C3 = ROOT / "runs" / "crypto_c3"
FPR = 1e-3
REPLICATES = 2_000
SEED = 0
MODELS = ("url_html", "url_html_dom_trees", "retrain", "union")
REF = "url_html"
COMPARED = ("union", "retrain")  # each minus REF, paired
C3_NAMES = {"stage1": "url_html", "retrain": "retrain", "union": "union"}  # C3's candidates by this script's names
SIDES = {"scam": 1, "legit": 0}
HAND = tuple(HAND_DROPS.values())
VERDICTS = ("ok", "scam", "dead", "unclear", "off_topic")  # C2's, in runs/crypto_zs/legit-crypto-labels.tsv
LABEL_COLUMNS = ["page_id", "verdict", "note"]
PAGE_INFO = ["sha256", "dataset", "page_id", "part", "label", "category", "threat", "drop"]
OUTPUTS = ("scores.parquet", "report.json", "report.md")

SHEET_HEAD = """\
# C6 label sheet: ScamFerret's held-out legitimate crypto sites

{n} pages that ScamFerret's eval set lists as legitimate crypto sites and that C2's import keeps. Label each one from
its text, its saved HTML (html/), and its render (render/), as C2 labelled the development pages. The render shows the
saved HTML with JavaScript off and every request blocked. No score and no model output appears here. Label alone, and
do not read another labeller's file. Read the HTML files as text, and never open one in a browser with network access.

Copy labels-template.tsv to runs/c6/static/labels-<labeller>.tsv and fill `verdict` and `note` on every row, with no
tab in a note. `verdict` is one of C2's labels:

- `ok`: a working site of a crypto business, such as an exchange, a wallet, a payment service, or a crypto project.
- `scam`: a return scheme, such as investment plans with daily or weekly returns and deposit limits, cloud-mining
  contracts with fixed payouts, or guaranteed profits.
- `dead`: no live site, such as a blank page, a parked or for-sale domain, an error page, an unfilled template, or a
  domain reused for unrelated content.
- `unclear`: the page shows too little to judge.
- `off_topic`: a working site that is not a crypto business, such as a forex broker.

`note` says in a few words what the page shows.
"""


class Frozen(NamedTuple):
    """One frozen model: its pickles in the models folder, stage 1 first for a union, its threshold, a union's offsets
    t1 and t2, and the file its threshold came from."""

    files: tuple[str, ...]
    threshold: float
    offsets: tuple[float, float] | None
    source: str


def sheet_pages(pages: pl.DataFrame) -> pl.DataFrame:
    """The pages that the label sheet covers, sorted by page_id: ScamFerret's held-out pages listed as legitimate
    crypto sites that C2's import keeps."""
    return pages.filter(
        (pl.col("dataset") == "scamferret") & (pl.col("part") == "heldout") & (pl.col("label") == "benign")
        & (pl.col("category") == "cryptocurrency") & pl.col("drop").is_null()
    ).sort("page_id")


def scored_pages(pages: pl.DataFrame, part: str, hand: dict[str, str]) -> pl.DataFrame:
    """The pages of part that `score` scores, with hand, each one's hand drop or null. They are the pages that C2's
    import kept or dropped by hand alone, less those whose threat is unknown (ScamWeb's romance pages). A development
    page's hand drop is its C2 drop, and a held-out page's comes from hand, by sha256."""
    rows = pages.filter((pl.col("part") == part) & (pl.col("threat") != "unknown")
                        & (pl.col("drop").is_null() | pl.col("drop").is_in(HAND)))
    by_label = pl.col("sha256").replace_strict(hand, default=None, return_dtype=pl.String)
    return rows.with_columns(hand=pl.coalesce("drop", by_label))


def read_labels(path: Path, want: set[str]) -> pl.DataFrame:
    """A labeller's filled copy of labels-template.tsv; exits unless it holds one row per page_id of want, each with a
    verdict in VERDICTS."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)
    if df.columns != LABEL_COLUMNS:
        sys.exit(f"{path}: want columns {LABEL_COLUMNS}, got {df.columns}")
    if df["page_id"].n_unique() != df.height or set(df["page_id"]) != want:
        sys.exit(f"{path}: want one row for each of the {len(want)} pages of the sheet")
    if bad := df.filter(~pl.col("verdict").is_in(VERDICTS) | pl.col("verdict").is_null()).height:
        sys.exit(f"{path}: {bad} rows have no verdict in {VERDICTS}")
    return df.with_columns(pl.col("note").fill_null(""))


def labeller(path: Path) -> str:
    return path.stem.removeprefix("labels-")


def verdict_columns(joined: pl.DataFrame) -> list[str]:
    columns = [c for c in joined.columns if c.startswith("verdict_")]
    if len(columns) != 2:
        sys.exit(f"joined labels: want two verdict_ columns, got {columns}")
    return columns


def hand_drops(joined: pl.DataFrame) -> dict[str, str]:
    """The hand drop of each page that both labellers call a scam (hand_scam) or dead (hand_dead), by sha256."""
    a, b = verdict_columns(joined)
    both = joined.filter((pl.col(a) == pl.col(b)) & pl.col(a).is_in(list(HAND_DROPS)))
    return {page_sha("scamferret", page_id): HAND_DROPS[v] for page_id, v in both.select("page_id", a).iter_rows()}


def agreement(joined: pl.DataFrame) -> dict:
    """How often the two labellers agree: the share of pages with one verdict, Cohen's kappa, the pages by pair of
    verdicts, and the hand drops they agree on."""
    a, b = verdict_columns(joined)
    same = int((joined[a] == joined[b]).sum())
    pairs = joined.group_by(a, b).len("pages").sort(a, b)
    drops = hand_drops(joined)
    return {
        "labellers": [a.removeprefix("verdict_"), b.removeprefix("verdict_")],
        "pages": joined.height,
        "agree": same,
        "share": same / joined.height,
        "kappa": float(cohen_kappa_score(joined[a].to_list(), joined[b].to_list())),
        "pairs": [{"first": x, "second": y, "pages": n} for x, y, n in pairs.iter_rows()],
        "drops": {reason: sum(v == reason for v in drops.values()) for reason in HAND},
    }


def model_inputs(rows: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    """rows (sha256, dataset, label, category, hand) joined with their StaticView rows, in row order. Exits when a page
    has no StaticView row or its y disagrees with its label, as score_pages.dev_rows does."""
    out = rows.join(features, on="sha256", how="left", validate="1:1", maintain_order="left")
    if missing := out["y"].null_count():
        sys.exit(f"features: {missing} pages to score have no StaticView row")
    if out.filter(pl.col("y") != (pl.col("label") == "phish").cast(pl.Int8)).height:
        sys.exit("features: y disagrees with the label in pages")
    return out


def frozen_models(train_features: Path, runs: Path, c3: Path) -> dict[str, Frozen]:
    """Each model of MODELS with the threshold its own file gives at FPR: url_html and url_html_dom_trees from their
    PhreshPhish val scores as score_pages.val_thresholds sets them, retrain's from C3's report, and union's models,
    offsets and threshold from C3's select.json."""
    key = f"{FPR:g}"
    shards = train_features / "train-*.parquet"
    _, val = split_val(pl.read_parquet(shards, columns=["sha256", "y", "date"]))
    out = {}
    for run in STAGE1_RUNS:
        path = runs / run / "scores-val.parquet"
        out[run] = Frozen((f"{run}.pkl",), val_thresholds(pl.read_parquet(path), val)[key]["threshold"], None,
                          f"{path.name} of {run}, val FPR {key}")
    report = json.loads((c3 / "report.json").read_text())["by_fpr"][key]["candidates"]["retrain"]
    out["retrain"] = Frozen((MODEL_FILES["retrain"],), report["threshold"], None, "crypto_c3/report.json")
    select = json.loads((c3 / "select.json").read_text())
    if select["pick"] != "union":
        sys.exit(f"{c3 / 'select.json'}: the pick is {select['pick']}, not union")
    files = tuple(Path(select["models"][m]).name for m in CANDIDATES["union"].models)
    out["union"] = Frozen(files, select["threshold"], (select["t1"], select["t2"]), "crypto_c3/select.json")
    return out


def model_scores(rows: pl.DataFrame, models: dict[str, Frozen], pickles: dict) -> dict[str, np.ndarray]:
    """Each model's score on rows. A union's is union_score of its two models' scores with its offsets."""
    raw = {f: scores(pickles[f], rows)["score"].to_numpy() for f in {f for m in models.values() for f in m.files}}
    return {name: union_score(*(raw[f] for f in m.files), *m.offsets) if m.offsets else raw[m.files[0]]
            for name, m in models.items()}


def slices(rows: pl.DataFrame) -> list[tuple[str, str, str, np.ndarray]]:
    """(side, dataset, category, mask) of every row of the report, as crypto_pick.slice_masks lists the crypto val:
    each side over both datasets, then each dataset, then each of its categories."""
    out = []
    for side, y in SIDES.items():
        on = (rows["y"] == y).to_numpy()
        out.append((side, "all", "all", on))
        for d in sorted(set(rows.filter(on)["dataset"])):
            in_d = on & (rows["dataset"] == d).to_numpy()
            out.append((side, d, "all", in_d))
            for c in sorted(set(rows.filter(in_d)["category"])):
                out.append((side, d, c, in_d & (rows["category"] == c).to_numpy()))
    return out


def counts(rows: pl.DataFrame, score: dict[str, np.ndarray], models: dict[str, Frozen]) -> list[dict]:
    """The pages above each model's threshold in each slice of rows, with their share and its Wilson interval."""
    return [{"side": s, "dataset": d, "category": c, "n": int(m.sum()),
             "models": {name: flagged(score[name][m], models[name].threshold) for name in models}}
            for s, d, c, m in slices(rows)]


def page_groups(rows: pl.DataFrame) -> np.ndarray:
    """A group per row: rows that share a non-empty reg_domain, or whose DOM path vectors are near-duplicates by C2's
    rule, are one group, transitively."""
    return components([rows["reg_domain"]], near_duplicates(rows.select("dom_keys", "dom_counts")))


def group_weights(groups: np.ndarray, replicates: int = REPLICATES, seed: int = SEED) -> np.ndarray:
    """(replicates, pages) counts. Each replicate draws as many groups as there are, with replacement, and a page
    counts as often as its group was drawn."""
    _, g = np.unique(groups, return_inverse=True)
    n = int(g.max()) + 1
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n)[g] for _ in range(replicates)])


def interval(replicates: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(replicates, [2.5, 97.5])]


def compare(rows: pl.DataFrame, flags: dict[str, np.ndarray], weights: np.ndarray) -> dict:
    """C3's metric, the share of scams flagged minus the share of legitimate pages flagged, for each model, and each
    model of COMPARED minus REF, over both datasets and over each one. The 95% intervals reweight the pages by each
    replicate of weights, the same replicates for every model, with each page's flag fixed."""
    y = (rows["y"] == 1).to_numpy()
    dataset = rows["dataset"].to_numpy()
    out = {}
    for scope in ("all", *sorted(set(dataset))):
        in_scope = np.ones(len(y), bool) if scope == "all" else dataset == scope
        scam, legit = in_scope & y, in_scope & ~y
        w_scam, w_legit = weights[:, scam], weights[:, legit]
        point, reps = {}, {}
        for name, f in flags.items():
            point[name] = metric(f[scam], f[legit])
            reps[name] = w_scam @ f[scam] / w_scam.sum(1) - w_legit @ f[legit] / w_legit.sum(1)
        out[scope] = {
            "scams": int(scam.sum()),
            "legit": int(legit.sum()),
            "metric": {name: {"value": point[name], "ci95": interval(reps[name])} for name in flags},
            "differences": {f"{name} - {REF}": {"value": point[name] - point[REF],
                                                "ci95": interval(reps[name] - reps[REF])} for name in COMPARED},
        }
    return out


def check(source: str, row: str, model: str, expected: tuple, got: tuple) -> dict:
    return {"source": source, "row": row, "model": model, "expected": list(expected), "got": list(got),
            "ok": list(expected) == list(got)}


def reproduce_c2(c2_rows: pl.DataFrame, score: dict[str, np.ndarray], models: dict[str, Frozen],
                 all_pages: pl.DataFrame, report: dict) -> list[dict]:
    """Every row of C2's report at FPR, recounted from score on C2's own pages (score_pages.dev_rows), and C2's
    thresholds."""
    key = f"{FPR:g}"
    out = [check("C2", "threshold", run, (report["thresholds"][run][key]["threshold"],), (models[run].threshold,))
           for run in STAGE1_RUNS]
    expected = {(r["side"], r["dataset"], r["by"], r["value"]): r for r in report["slices"]}
    for s in c2_slices(all_pages):
        r = expected.pop((s.side, s.dataset, s.by, s.value))
        mask = c2_rows.select(s.where).to_series().to_numpy()
        for run in STAGE1_RUNS:
            got = flagged(score[run][mask], models[run].threshold)["k"]
            out.append(check("C2", f"{s.side} {s.dataset} {s.by}={s.value}", run, (r["n"], r["runs"][run][key]["k"]),
                             (int(mask.sum()), got)))
    out += [check("C2", f"{side} {d} {by}={v}", "-", ("row",), ("missing",)) for side, d, by, v in expected]
    return out


def reproduce_c3(rows: pl.DataFrame, score: dict[str, np.ndarray], models: dict[str, Frozen], split: pl.DataFrame,
                 report: dict) -> list[dict]:
    """The crypto val rows of C3's report at FPR, recounted from score on the pages of split part val."""
    by_fpr = report["by_fpr"][f"{FPR:g}"]
    out = [check("C3", "threshold", mine, (by_fpr["candidates"][c3]["threshold"],), (models[mine].threshold,))
           for c3, mine in C3_NAMES.items()]
    val = set(split.filter(pl.col("part") == "val")["sha256"])
    in_val = rows["sha256"].is_in(list(val)).to_numpy()
    out.append(check("C3", "crypto val pages", "-", (len(val),), (int(in_val.sum()),)))
    sub = rows.filter(in_val)
    sub_score = {name: s[in_val] for name, s in score.items()}
    expected = {(r["side"], r["dataset"], r["category"]): r for r in by_fpr["slices"] if r["side"] in SIDES}
    for c in counts(sub, sub_score, models):
        r = expected.pop((c["side"], c["dataset"], c["category"]), None)
        for c3, mine in C3_NAMES.items():
            want = (r["n"], r["candidates"][c3]["k"]) if r else ("no row",)
            out.append(check("C3", f"{c['side']} {c['dataset']} {c['category']}", mine, want,
                             (c["n"], c["models"][mine]["k"])))
    out += [check("C3", " ".join(k), "-", ("row",), ("missing",)) for k in expected]
    return out


def reproduce_report(rows: list[dict], report: dict) -> list[dict]:
    """This report's category rows for the two stage-1 runs against the same rows of C2's report."""
    key = f"{FPR:g}"
    c2 = {(r["side"], r["dataset"], r["value"]): r for r in report["slices"] if r["by"] == "category"}
    return [check("this report", f"{r['side']} {r['dataset']} {r['category']}", run,
                  (c2[k]["n"], c2[k]["runs"][run][key]["k"]), (r["n"], r["models"][run]["k"]))
            for r in rows if (k := (r["side"], r["dataset"], r["category"])) in c2 for run in STAGE1_RUNS]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path)


def ci_cell(c: dict) -> str:
    return f"{c['value']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"


def markdown(report: dict) -> str:
    part, names = report["part"], list(report["models"])
    lines = [
        f"# C6 static comparison, {part} part",
        "",
        f"Four frozen static models score the kept {part} pages of C2's two crypto scam datasets, without ScamWeb's "
        f"romance pages, at each one's threshold for a total FPR of {report['fpr']:g} on PhreshPhish val "
        "(docs/PLAN.md, C6, Protocol, Static comparison). Each count cell gives the pages above the threshold, then "
        "their share with a 95% Wilson interval.",
        "",
    ]
    if part == "dev":
        lines += ["The development part holds the pages that C3's `retrain` and crypto models trained on, so its "
                  "`retrain` and `union` rows measure no generalization. This run checks that the script reproduces "
                  "C2's and C3's counts.", ""]
    lines += ["## Models and thresholds", ""]
    lines += table(["model", "pickles", "threshold", "offsets t1, t2", "threshold from"],
                   [[n, ", ".join(m["files"]), f"{m['threshold']:.4f}",
                     "" if m["offsets"] is None else f"{m['offsets'][0]:.4f}, {m['offsets'][1]:.4f}", m["source"]]
                    for n, m in report["models"].items()])
    p = report["pages"]
    lines += ["", "## Pages", "",
              f"{p['scored']} pages scored: {p['compared']} compared and {p['hand_dropped']} dropped by hand "
              f"({', '.join(f'{r} {n}' for r, n in p['hand'].items())}). {p['left_out']} kept pages of the part have "
              f"threat unknown and are not scored. The compared pages form {report['groups']['groups']} groups, the "
              f"largest of {report['groups']['largest']} pages.", ""]
    for side, title in (("scam", "Scam pages caught"), ("legit", "Legitimate pages flagged")):
        rows = [[r["dataset"], r["category"], r["n"], *(count_cell(r["models"][n]) for n in names)]
                for r in report["rows"] if r["side"] == side]
        lines += [f"## {title}", "", *table(["dataset", "category", "pages", *names], rows), ""]
    w = report["without_hand_drops"]
    lines += ["## ScamFerret legitimate crypto sites without the hand drops", "",
              *table(["pages", *names], [[w["n"], *(count_cell(w["models"][n]) for n in names)]]), ""]
    b = report["bootstrap"]
    lines += ["## C3's metric", "",
              f"The share of scams flagged minus the share of legitimate pages flagged. Each interval comes from "
              f"{b['replicates']} draws of the page groups (seed {b['seed']}), the same draws for every model, with "
              "the thresholds fixed.", ""]
    lines += table(["scope", "scams", "legitimate", *names],
                   [[s, c["scams"], c["legit"], *(ci_cell(c["metric"][n]) for n in names)]
                    for s, c in report["compare"].items()])
    diffs = list(next(iter(report["compare"].values()))["differences"])
    lines += ["", "## Paired differences in the metric", "", *table(
        ["scope", *diffs], [[s, *(ci_cell(c["differences"][d]) for d in diffs)] for s, c in report["compare"].items()])]
    if a := report["labels"]:
        lines += ["", "## Hand labels", "",
                  f"{a['labellers'][0]} and {a['labellers'][1]} give the same verdict on {a['agree']} of "
                  f"{a['pages']} pages ({a['share']:.3f}), Cohen's kappa {a['kappa']:.3f}.", "",
                  *table([a["labellers"][0], a["labellers"][1], "pages"],
                         [[x["first"], x["second"], x["pages"]] for x in a["pairs"]])]
    if checks := report["reproduction"]:
        ok = sum(c["ok"] for c in checks)
        lines += ["", "## Reproduction of C2 and C3", "", f"{ok} of {len(checks)} checks match.", "",
                  *table(["source", "row", "model", "expected", "got", "match"],
                         [[c["source"], c["row"], c["model"], ", ".join(map(str, c["expected"])),
                           ", ".join(map(str, c["got"])), "yes" if c["ok"] else "NO"] for c in checks])]
    return "\n".join(lines) + "\n"


def saved_html(path: Path, shas: set[str]) -> dict[str, str]:
    """The saved HTML of each sha256 in shas, streamed from pages.parquet 32 rows at a time."""
    out = {}
    reader = pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False)
    for batch in reader.iter_batches(batch_size=32, columns=["sha256", "html"], use_threads=False):
        for sha, html in zip(batch.column("sha256").to_pylist(), batch.column("html").to_pylist()):
            if sha in shas and html is not None:
                out[sha] = html
    return out


def sheet_command(args: argparse.Namespace) -> None:
    if args.out.exists():
        sys.exit(f"{args.out} exists; sheet does not overwrite a label sheet")
    chosen = sheet_pages(pl.read_parquet(args.pages, columns=[*PAGE_INFO, "url"]))
    views = pl.read_parquet(args.features, columns=["sha256", "title", "text", "n_forms", "n_inputs",
                                                    "n_password_inputs"])
    rows = chosen.join(views, on="sha256", how="left", validate="1:1", maintain_order="left")
    htmls = saved_html(args.pages, set(chosen["sha256"]))
    if missing := chosen.height - len(htmls):
        sys.exit(f"{args.pages}: {missing} pages of the sheet have no saved HTML")
    tmp = args.out.with_name(args.out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "html").mkdir(parents=True)
    for sha, html in htmls.items():
        (tmp / "html" / f"{sha}.html").write_text(html, encoding="utf-8")
    aborted = render(htmls, tmp / "render")
    cards = [SHEET_HEAD.format(n=rows.height)]
    for r in rows.iter_rows(named=True):
        image = f"render/{r['sha256']}.png" if (tmp / "render" / f"{r['sha256']}.png").exists() else "none"
        block = [f"url: {r['url']}", f"title: {r['title']!r}", f"image: {image}",
                 f"html: html/{r['sha256']}.html, {len(htmls[r['sha256']]):,} chars",
                 f"forms {r['n_forms']}, inputs {r['n_inputs']}, password inputs {r['n_password_inputs']}",
                 "", "Text:", r["text"] or ""]
        cards += [f"## {r['page_id']}", "", *literal(block), ""]
    (tmp / "sheet.md").write_text("\n".join(cards))
    (tmp / "labels-template.tsv").write_text("\t".join(LABEL_COLUMNS) + "\n"
                                             + "".join(f"{p}\t\t\n" for p in rows["page_id"]))
    os.replace(tmp, args.out)
    print(f"{rows.height} pages, {sum(1 for _ in (args.out / 'render').glob('*.png'))} rendered, {aborted} requests "
          f"aborted while rendering; wrote {args.out}")


def join_command(args: argparse.Namespace) -> None:
    if args.out.exists():
        sys.exit(f"{args.out} exists; join-labels does not overwrite joined labels")
    names = [labeller(args.first), labeller(args.second)]
    if names[0] == names[1]:
        sys.exit(f"both label files name the labeller {names[0]}")
    want = set(sheet_pages(pl.read_parquet(args.pages, columns=PAGE_INFO))["page_id"])
    first, second = (read_labels(p, want).rename({"verdict": f"verdict_{n}", "note": f"note_{n}"})
                     for p, n in zip((args.first, args.second), names))
    joined = first.join(second, on="page_id", validate="1:1").sort("page_id").select(
        "page_id", *(f"verdict_{n}" for n in names), *(f"note_{n}" for n in names))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joined.write_csv(args.out, separator="\t", quote_style="never")
    print(json.dumps(json_safe(agreement(joined)), indent=2))
    print(f"wrote {args.out}")


def read_joined(path: Path) -> pl.DataFrame:
    """join-labels' output; exits unless both labellers gave every page a verdict in VERDICTS."""
    header = path.read_text().split("\n", 1)[0].split("\t")
    names = [c.removeprefix("verdict_") for c in header if c.startswith("verdict_")]
    if len(set(names)) != 2 or header != ["page_id", *(f"verdict_{n}" for n in names), *(f"note_{n}" for n in names)]:
        sys.exit(f"{path}: the header must be join-labels' for two labellers, not {header}")
    joined = pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)
    for column in verdict_columns(joined):
        if bad := joined.filter(~pl.col(column).is_in(VERDICTS) | pl.col(column).is_null()).height:
            sys.exit(f"{path}: {bad} rows of {column} have no verdict in {VERDICTS}")
    return joined


def score_command(args: argparse.Namespace) -> None:
    if args.part == "heldout" and not args.allow_heldout:
        sys.exit("--part heldout is C6's one read of held-out scores; it needs --allow-heldout")
    if args.part == "heldout" and not args.labels.exists():
        sys.exit(f"{args.labels} is missing; --part heldout needs both labellers' joined labels")
    out = args.out or OUT / args.part
    if existing := [str(out / name) for name in OUTPUTS if (out / name).exists()]:
        sys.exit(f"{', '.join(existing)} exist; score does not overwrite its output")
    joined = read_joined(args.labels) if args.part == "heldout" else None
    t0 = time.perf_counter()

    pages = pl.read_parquet(args.pages, columns=[*PAGE_INFO, "archive", "ask"])
    features = pl.read_parquet(args.features)
    labels, hand, inputs = None, {}, [args.pages, args.features]
    if joined is not None:
        ids = joined["page_id"]
        if set(ids) != set(sheet_pages(pages)["page_id"]) or ids.n_unique() != joined.height:
            sys.exit(f"{args.labels}: want one row for each page of the label sheet")
        labels, hand = agreement(joined), hand_drops(joined)
        inputs.append(args.labels)
    rows = model_inputs(scored_pages(pages, args.part, hand).select("sha256", "dataset", "label", "category", "hand"),
                        features)
    models = frozen_models(args.train_features, args.runs, args.c3)
    files = sorted({f for m in models.values() for f in m.files})
    pickles = {f: pickle.loads((args.models / f).read_bytes()) for f in files}
    inputs += [args.models / f for f in files] + [args.runs / r / "scores-val.parquet" for r in STAGE1_RUNS]
    inputs += [args.c3 / "report.json", args.c3 / "select.json"]
    score = model_scores(rows, models, pickles)
    print(f"scored {rows.height} {args.part} pages with {', '.join(models)} in {time.perf_counter() - t0:.0f} s",
          flush=True)

    kept = rows["hand"].is_null().to_numpy()
    compared = rows.filter(kept)
    kept_score = {name: s[kept] for name, s in score.items()}
    groups = page_groups(compared)
    flags = {name: (s > models[name].threshold).astype(float) for name, s in kept_score.items()}
    count_rows = counts(compared, kept_score, models)
    legit_crypto = ((rows["dataset"] == "scamferret") & (rows["label"] == "benign")
                    & (rows["category"] == "cryptocurrency")).to_numpy()
    _, sizes = np.unique(groups, return_counts=True)

    reproduction = []
    if args.part == "dev":
        all_pages = pages.select(PAGE_COLUMNS)
        c2_report = json.loads(args.c2_report.read_text())
        c2_rows = dev_rows(all_pages, features)
        stage1 = {run: models[run] for run in STAGE1_RUNS}
        reproduction = reproduce_c2(c2_rows, model_scores(c2_rows, stage1, pickles), models, all_pages, c2_report)
        split = pl.read_csv(args.c3 / "split.tsv", separator="\t", quote_char=None, infer_schema=False)
        c3_report = json.loads((args.c3 / "report.json").read_text())
        reproduction += reproduce_c3(compared, kept_score, models, split, c3_report)
        reproduction += reproduce_report(count_rows, c2_report)
        inputs += [args.c2_report, args.c3 / "split.tsv"]
        bad = [c for c in reproduction if not c["ok"]]
        print(f"reproduction: {len(reproduction) - len(bad)} of {len(reproduction)} checks match", flush=True)
        if bad:
            for c in bad:
                print(f"  {c['source']} {c['row']} {c['model']}: expected {c['expected']}, got {c['got']}")
            sys.exit("the development scores do not reproduce C2 and C3; nothing written")

    report = json_safe({
        "part": args.part,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fpr": FPR,
        "models": {name: m._asdict() for name, m in models.items()},
        "inputs": {relative(p): sha256(p) for p in inputs},
        "pages": {
            "scored": rows.height,
            "compared": compared.height,
            "hand_dropped": int((~kept).sum()),
            "hand": {r: int((rows["hand"] == r).sum()) for r in HAND},
            "left_out": pages.filter((pl.col("part") == args.part) & pl.col("drop").is_null()
                                     & (pl.col("threat") == "unknown")).height,
        },
        "groups": {"groups": len(sizes), "largest": int(sizes.max()),
                   "pages_in_shared_groups": int(sizes[sizes > 1].sum())},
        "labels": labels,
        "rows": count_rows,
        "without_hand_drops": {"side": "legit", "dataset": "scamferret", "category": "cryptocurrency",
                               "n": int(legit_crypto.sum()),
                               "models": {n: flagged(s[legit_crypto], models[n].threshold) for n, s in score.items()}},
        "bootstrap": {"replicates": REPLICATES, "seed": SEED, "unit": "page group"},
        "compare": compare(compared, flags, group_weights(groups)),
        "reproduction": reproduction,
        "secs": round(time.perf_counter() - t0),
    })
    group = np.full(rows.height, -1)  # -1 for a hand-dropped page, which no group holds
    group[kept] = groups
    out.mkdir(parents=True, exist_ok=True)
    rows.select("sha256", "dataset", "label", "category", "hand").with_columns(
        group=pl.Series(group), **{name: pl.Series(s) for name, s in score.items()}
    ).write_parquet(out / "scores.parquet")
    with (out / "report.json").open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False))
    with (out / "report.md").open("x") as f:
        f.write(markdown(report))
    print(f"wrote {', '.join(str(out / n) for n in OUTPUTS)} in {time.perf_counter() - t0:.0f} s")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    data = ROOT / "data"

    sheet = sub.add_parser("sheet", help="write the blind label sheet")
    sheet.add_argument("--out", type=Path, default=SHEET)

    join = sub.add_parser("join-labels", help="join two filled label files")
    join.add_argument("first", type=Path)
    join.add_argument("second", type=Path)
    join.add_argument("--out", type=Path, default=LABELS)

    score = sub.add_parser("score", help="score one part with the four frozen models")
    score.add_argument("--part", choices=["dev", "heldout"], required=True)
    score.add_argument("--allow-heldout", action="store_true", help="make C6's one read of held-out scores")
    score.add_argument("--labels", type=Path, default=LABELS)
    score.add_argument("--train-features", type=Path, default=data / "features", help="for the val labels")
    score.add_argument("--models", type=Path, default=data / "models")
    score.add_argument("--runs", type=Path, default=ROOT / "runs", help="folder of runs/<run>/scores-val.parquet")
    score.add_argument("--c3", type=Path, default=C3, help="C3's report.json, select.json and split.tsv")
    score.add_argument("--c2-report", type=Path, default=ROOT / "runs" / "crypto_zs" / "report.json")
    score.add_argument("--out", type=Path, help="default runs/c6/static/<part>")

    for p in (sheet, join, score):
        p.add_argument("--pages", type=Path, default=data / "crypto" / "pages.parquet")
    for p in (sheet, score):
        p.add_argument("--features", type=Path, default=data / "crypto" / "features.parquet")
    args = ap.parse_args(argv)
    {"sheet": sheet_command, "join-labels": join_command, "score": score_command}[args.command](args)


if __name__ == "__main__":
    main()
