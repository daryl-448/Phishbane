"""Check that the extension's JavaScript reproduces the Python scores of the exported run on saved val captures
(docs/PLAN.md, U6).

    uv run python scripts/u6_parity.py [--n 100] [--seed 6] [--run runs/u6/refit] [--out runs/u6]

Draws a seeded sample of val captures with decision points from <u5>/scores-val.parquet: 40 population phish,
40 population benign, 10 benign not-found pages, and 10 captures the population filter dropped. For each capture it
loads the saved record and runs extension/src/replay.js in Chromium, which finds the decision points, parses each
snapshot's HTML with DOMParser, and computes the StaticView, the stage-1 score, and the event features. The event
model then scores each point with the extension's brand claim and the verifier's answers from
data/timelines/brand-val.parquet, because the verifier needs WebGPU on a hardware adapter, which headless Chromium
lacks.

The Python side reads data/timelines/val.parquet (views and event features) and stage1-val.parquet, and scores each
point with the `event` model of <run>/models.pkl, the run scripts/export_extension.py exported; a capture's event risk
is its largest point score. Flags use the thresholds <run>/select.json holds, of `stage1-at-load` (U5's) and `event`.
It writes <out>/parity.json with every difference and prints a summary. It reads val only.
"""

import argparse
import functools
import gzip
import json
import math
import pickle
import sqlite3
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import polars as pl

from antiphish import u5

ROOT = Path(__file__).resolve().parent.parent
EXTENSION = ROOT / "extension"
VIEW_TEXT = ["url", "host", "reg_domain", "title", "text", "form_actions", "link_domains", "script_domains"]
VIEW_NUMERIC = ["n_forms", "n_password_inputs", "n_inputs", "n_external_form_actions", "n_links",
                "external_link_fraction", "n_scripts", "n_iframes", "html_length", "n_meta_refresh"]
STRATA = [  # name, filter, share of n
    ("population phish", (pl.col("y") == 1) & pl.col("drop").is_null(), 0.4),
    ("population benign", (pl.col("y") == 0) & pl.col("drop").is_null() & (pl.col("kind") != "notfound"), 0.4),
    ("benign notfound", (pl.col("y") == 0) & (pl.col("kind") == "notfound"), 0.1),
    ("dropped", pl.col("drop").is_not_null() & (pl.col("kind") != "notfound"), 0.1),
]

JS = """
async ({record, brand, verify}) => {
  if (!window.__u6) {
    const [{ Stage1 }, { Trees }, { replay }, { loadSuffixes }, { fetchBrands }] = await Promise.all([
      import('/src/stage1.js'), import('/src/trees.js'), import('/src/replay.js'), import('/src/domains.js'),
      import('/src/brands.js')]);
    loadSuffixes(await (await fetch('/model/suffixes.json')).json());
    const stage1 = await Stage1.load('/model');
    const trees = new Trees(await (await fetch('/model/event.json')).json());
    const matcher = await fetchBrands(new URL('/model/', location.href));
    let verifier = null;
    if (verify) {
      const { Verifier } = await import('/src/verifier.js');
      verifier = await Verifier.create({ wasmBase: '/node_modules/@mediapipe/tasks-decision/wasm',
        model: '/model/verifier.litertlm' });
    }
    window.__u6 = { stage1, trees, replay, matcher, verifier };
  }
  const { stage1, trees, replay, matcher, verifier } = window.__u6;
  const num = (b) => (b === null ? NaN : Number(b));
  const t0 = performance.now();
  const out = [];
  for (const p of replay(record)) {
    const s1 = stage1.score(p.view);
    const c = matcher.claim(p.view);
    // Without --verifier the claim is the extension's and the verifier's two answers are Python's.
    let pBrand = c ? brand[p.name].brand_p : NaN, pSignin = brand[p.name].brand_p_signin;
    if (verifier) {
      const t = p.view.title, x = p.view.text;
      pSignin = await verifier.pSignin(t, x);
      if (c) {
        const i = matcher.brands.indexOf(c.brand);
        pBrand = await verifier.pBrand(t, x, matcher.spec.names[i], matcher.spec.descriptions[i] || '');
      }
    }
    const b = { no_claim: c ? 0 : 1, brand_score: c ? c.score : NaN, brand_legit: c ? num(c.legit) : NaN,
      brand_owned: c ? num(c.owned) : NaN, brand_p: pBrand, brand_p_signin: pSignin };
    const row = { [trees.columns[0]]: s1, ...b, ...p.events };
    out.push({ name: p.name, view: p.view, events: p.events, stage1: s1, claim: c, event: trees.scoreNamed(row),
      p: pBrand, p_signin: pSignin });
  }
  return { points: out, ms: performance.now() - t0 };
}
"""


def serve(directory: Path):
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(directory)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def sample(scores: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    parts = []
    for i, (name, keep, share) in enumerate(STRATA):
        pool = scores.filter(keep).sort("task_id")
        parts.append(pool.sample(min(pool.height, round(n * share)), seed=seed + i).with_columns(stratum=pl.lit(name)))
    return pl.concat(parts)


def record_paths(captures: Path, task_ids: list[str]) -> dict[str, Path]:
    with sqlite3.connect(f"file:{captures / 'tasks.sqlite'}?mode=ro", uri=True) as db:
        rows = db.execute(f"select task_id, record from tasks where task_id in ({','.join('?' * len(task_ids))})",
                          task_ids).fetchall()
    return {t: captures / "captures" / path for t, path in rows}


def load_record(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def _float(x) -> float:
    return math.nan if x is None else float(x)


def compare(py: dict, js: dict) -> dict:
    """Per point: the view fields that differ, the largest event-feature difference, and the score differences."""
    diffs = {}
    for c in VIEW_TEXT:
        if py[c] != js["view"][c]:
            diffs[c] = {"py": py[c][:300], "js": js["view"][c][:300]}
    for c in VIEW_NUMERIC:
        if not math.isclose(_float(py[c]), _float(js["view"][c]), rel_tol=1e-6, abs_tol=1e-6):
            diffs[c] = {"py": py[c], "js": js["view"][c]}
    events = {}
    for c in u5.EVENTS:
        a, b = _float(py[c]), _float(js["events"][c])
        if not (a == b or (math.isnan(a) and math.isnan(b))):
            events[c] = {"py": a, "js": b}
    return {"view": diffs, "events": events,
            "claim": claim_diff(py, js["claim"]),
            "stage1": abs(py["url_html"] - js["stage1"]), "event": abs(py["event_point"] - js["event"]),
            "p": _absdiff(py["brand_p"], js["p"]), "p_signin": _absdiff(py["brand_p_signin"], js["p_signin"])}


def _absdiff(a, b) -> float | None:
    a, b = _float(a), _float(b)
    return None if math.isnan(a) and math.isnan(b) else abs(a - b)


def claim_diff(py: dict, claim: dict | None) -> dict | None:
    want = None if py["brand"] is None else {"brand": py["brand"], "score": py["score"], "legit": py["legit"],
                                             "owned": py["owned"]}
    return None if want == claim else {"py": want, "js": claim}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--timelines", type=Path, default=ROOT / "data" / "timelines")
    ap.add_argument("--captures", type=Path, default=ROOT / "data" / "captures")
    ap.add_argument("--u5", type=Path, default=ROOT / "runs" / "u5", help="the run whose scores-val.parquet is sampled")
    ap.add_argument("--run", type=Path, default=ROOT / "runs" / "u6" / "refit",
                    help="the exported models.pkl and select.json")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "u6")
    ap.add_argument("--verifier", action="store_true",
                    help="run the verifier in JavaScript too; needs a headed browser on a hardware WebGPU adapter")
    args = ap.parse_args(argv)

    scores = pl.read_parquet(args.u5 / "scores-val.parquet")
    picked = sample(scores, args.n, args.seed)
    ids = picked["task_id"].to_list()
    rows = (pl.read_parquet(args.timelines / "val.parquet", columns=["sha256", "task_id", "point", *VIEW_TEXT,
                                                                     *VIEW_NUMERIC, *u5.EVENTS])
            .filter(pl.col("task_id").is_in(ids))
            .join(pl.read_parquet(args.timelines / "stage1-val.parquet", columns=["sha256", "url_html"]), on="sha256")
            .join(u5.brand_features(pl.read_parquet(args.timelines / "brand-val.parquet")), on="sha256")
            .join(pl.read_parquet(args.timelines / "brand-val.parquet", columns=["sha256", "brand", "score", "legit",
                                                                                 "owned"]), on="sha256"))
    with (args.run / "models.pkl").open("rb") as f:
        event = pickle.load(f).models["event"]
    rows = rows.with_columns(event_point=pl.Series(event.model.decision_function(
        rows.select(pl.col(event.columns).cast(pl.Float64)).to_numpy())))
    by_point = {(r["task_id"], r["point"]): r for r in rows.iter_rows(named=True)}
    paths = record_paths(args.captures, ids)

    from playwright.sync_api import sync_playwright

    server = serve(EXTENSION)
    results, blocked = [], []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chromium", headless=not args.verifier,
                                         args=["--enable-unsafe-webgpu"] if args.verifier else [])
            page = browser.new_page()
            local = f"http://127.0.0.1:{server.server_port}"
            page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(local)
                       else (blocked.append(route.request.url), route.abort()))
            page.goto(f"{local}/tests/harness.html")
            for cap in picked.iter_rows(named=True):
                t = cap["task_id"]
                brand = {p: {c: by_point[t, p][c] for c in u5.BRAND} for p in ("loaded", "last")}
                js = page.evaluate(JS, {"record": load_record(paths[t]), "brand": brand, "verify": args.verifier})
                points = {p["name"]: p for p in js["points"]}
                cmp = {p: compare(by_point[t, p], points[p]) for p in ("loaded", "last") if p in points}
                risk_js = max(p["event"] for p in js["points"]) if js["points"] else math.nan
                results.append({
                    "task_id": t, "stratum": cap["stratum"], "y": cap["y"], "kind": cap["kind"],
                    "points_js": sorted(points), "ms": js["ms"], "points": cmp,
                    "stage1_at_load": {"py": cap["stage1-at-load"], "js": points["loaded"]["stage1"] if "loaded" in points else None},
                    "event_risk": {"py": max(by_point[t, p]["event_point"] for p in u5.CAPTURE_MODELS["event"].points),
                                   "js": risk_js},
                })
            browser.close()
    finally:
        server.shutdown()

    thresholds = json.loads((args.run / "select.json").read_text())["thresholds"]
    summary = summarize(results, thresholds)
    summary["verifier_in_js"] = args.verifier
    summary["blocked_requests"] = blocked
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "parity.json").write_text(json.dumps({"summary": summary, "captures": results}, indent=1, default=str))
    print(json.dumps(summary, indent=2))


def summarize(results: list[dict], thresholds: dict) -> dict:
    points = [p for r in results for p in r["points"].values()]
    missing = [r["task_id"] for r in results if r["points_js"] != ["last", "loaded"]]
    view_fields: dict[str, int] = {}
    event_fields: dict[str, int] = {}
    for p in points:
        for c in p["view"]:
            view_fields[c] = view_fields.get(c, 0) + 1
        for c in p["events"]:
            event_fields[c] = event_fields.get(c, 0) + 1
    flags = {}
    for model, key in [("stage1-at-load", "stage1_at_load"), ("event", "event_risk")]:
        for fpr, t in thresholds.get(model, {}).items():
            agree = sum((r[key]["py"] > t["threshold"]) == (r[key]["js"] is not None and r[key]["js"] > t["threshold"])
                        for r in results)
            flags[f"{model} at {fpr}"] = f"{agree}/{len(results)}"
    for key in ("p", "p_signin"):
        d = np.array([p[key] for p in points if p[key] is not None])
        flags[f"{key}_abs_diff"] = {"n": int(d.size), "max": float(d.max()) if d.size else None,
                                    "mean": float(d.mean()) if d.size else None}
    risk = np.array([abs(r["event_risk"]["py"] - r["event_risk"]["js"]) for r in results])
    s1 = np.array([abs(r["stage1_at_load"]["py"] - (r["stage1_at_load"]["js"] or math.nan)) for r in results])
    ms = np.array([r["ms"] for r in results])
    return {
        "captures": len(results),
        "captures_without_both_points": missing,
        "points": len(points),
        "points_with_view_differences": sum(bool(p["view"]) for p in points),
        "view_fields_differing": view_fields,
        "points_with_event_differences": sum(bool(p["events"]) for p in points),
        "points_with_claim_differences": sum(p["claim"] is not None for p in points),
        "event_fields_differing": event_fields,
        "stage1_abs_diff_max": float(np.nanmax(s1)),
        "event_risk_abs_diff_max": float(np.nanmax(risk)),
        "event_risk_abs_diff_over_1e-4": int((risk > 1e-4).sum()),
        "flag_agreement": flags,
        "replay_ms_per_capture_median": float(np.median(ms)),
        "replay_ms_per_capture_max": float(ms.max()),
    }


if __name__ == "__main__":
    main()
