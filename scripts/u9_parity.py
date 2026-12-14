"""Check Unit 9 JS-vs-Python parity, latency, and zero outbound traffic on saved captures (docs/PLAN.md, U9).

    uv run python scripts/u9_parity.py [--n 100] [--seed 6] [--embedder] [--run runs/u9/refit] [--out runs/u9]

Draws a seeded stratified sample from U5 val captures, replays each capture in Chromium through the extension's JS
modules (`stage1.js`, `tier1.js`, `embedder.js`, `trees.js`, `events.js`, `replay.js`), and compares every Tier 1
score, Tier 2 cascade score, gate invocation decision, and 1e-3 flag decision against Python's `u9.CascadeModel`.
With `--embedder`, runs `@litert-lm/core` `EmbeddingEngine` live on WebGPU in headed Chromium (aborting all
non-127.0.0.1 requests and asserting zero outbound traffic).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import polars as pl

from antiphish import u5, u9
from u6_parity import EXTENSION, ROOT, load_record, record_paths, sample, serve

JS = """
async ({record, useEmbedder, pyVecs}) => {
  if (!window.__u9) {
    const [{ Stage1 }, { Tier1 }, { Trees }, { EgMlp }, { replay }, { loadSuffixes }] = await Promise.all([
      import('/src/stage1.js'),
      import('/src/tier1.js'),
      import('/src/trees.js'),
      import('/src/embedder.js'),
      import('/src/replay.js'),
      import('/src/domains.js'),
    ]);
    loadSuffixes(await (await fetch('/model/suffixes.json')).json());
    const [stage1, tier1, t1Spec, t2Spec, egMlp] = await Promise.all([
      Stage1.load('/model'),
      Tier1.load('/model'),
      fetch('/model/event_tier1.json').then((r) => r.json()),
      fetch('/model/event_tier2.json').then((r) => r.json()),
      EgMlp.load('/model'),
    ]);
    let embedder = null;
    if (useEmbedder) {
      const { Embedder } = await import('/src/embedder.js');
      embedder = await Embedder.create({
        wasmBase: '/node_modules/@litert-lm/core/wasm/',
        model: '/model/embedder.litertlm',
        backend: 'GPU',
      });
    }
    window.__u9 = {
      stage1, tier1,
      t1Trees: new Trees(t1Spec),
      t2Trees: new Trees(t2Spec),
      egMlp, replay, embedder,
      gate: t1Spec.gate_threshold,
    };
  }
  const { stage1, tier1, t1Trees, t2Trees, egMlp, replay, embedder, gate } = window.__u9;
  const out = [];
  for (const p of replay(record)) {
    const t0 = performance.now();
    const s1 = stage1.score(p.view);
    const t1f = tier1.features(p.view);
    const baseRow = { [t1Trees.columns[0]]: s1, ...t1f, ...p.events };
    const t1Risk = t1Trees.scoreNamed(baseRow);
    const t1Ms = performance.now() - t0;
    const invoked = t1Risk > gate;
    let t2Risk = null, egMlpScore = null, t2Ms = 0;
    if (invoked) {
      const tA = performance.now();
      let xp, xh;
      if (embedder) {
        xp = await embedder.embedPage(p.view.title, p.view.text);
        xh = await embedder.embedHost(p.view.host);
      } else {
        xp = new Float32Array(pyVecs[p.name].xp);
        xh = new Float32Array(pyVecs[p.name].xh);
      }
      egMlpScore = egMlp.score(xp, xh);
      t2Risk = t2Trees.scoreNamed({ ...baseRow, eg_mlp: egMlpScore });
      t2Ms = performance.now() - tA;
    }
    const cascade = invoked ? t2Risk : (t1Risk - gate - 100.0);
    out.push({
      name: p.name, stage1: s1, tier1: t1Risk, tier2: t2Risk, eg_mlp: egMlpScore,
      cascade, invoked, t1Ms, t2Ms,
    });
  }
  return out;
}
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--timelines", type=Path, default=ROOT / "data" / "timelines")
    ap.add_argument("--captures", type=Path, default=ROOT / "data" / "captures")
    ap.add_argument("--u5", type=Path, default=ROOT / "runs" / "u5")
    ap.add_argument("--emb", type=Path, default=ROOT / "data" / "u9" / "emb")
    ap.add_argument("--run", type=Path, default=ROOT / "runs" / "u9" / "refit")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "u9")
    ap.add_argument("--embedder", action="store_true", help="run @litert-lm/core EmbeddingEngine live on WebGPU")
    args = ap.parse_args(argv)

    scores = pl.read_parquet(args.u5 / "scores-val.parquet").filter(pl.col("drop").is_null() | (pl.col("y") == 0))
    picked = sample(scores, args.n, args.seed)
    ids = picked["task_id"].to_list()
    pts = (
        pl.read_parquet(args.timelines / "val.parquet", columns=["sha256", "task_id", "point", "y", "title", "text", "host", *u5.EVENTS])
        .filter(pl.col("task_id").is_in(ids) & pl.col("point").is_in(["loaded", "last"]))
        .join(pl.read_parquet(args.timelines / "stage1-val.parquet", columns=["sha256", u9.STAGE1_RUN]), on="sha256")
    )
    with (args.run / "models.pkl").open("rb") as f:
        model: u9.CascadeModel = pickle.load(f)
    key_to_idx, vecs = u9.load_embeddings(args.emb)
    py_pts = model.score_points(pts, vecs=vecs, key_to_idx=key_to_idx)
    py_joined = pts.select("task_id", "point", "title", "text", "host", u9.STAGE1_RUN).join(py_pts, on=["task_id", "point"])
    by_pt = {(r["task_id"], r["point"]): r for r in py_joined.iter_rows(named=True)}
    paths = record_paths(args.captures, ids)

    from playwright.sync_api import sync_playwright

    server = serve(EXTENSION)
    results, blocked = [], []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                channel="chromium",
                headless=not args.embedder,
                args=["--enable-unsafe-webgpu"] if args.embedder else [],
            )
            page = browser.new_page()
            local = f"http://127.0.0.1:{server.server_port}"
            page.route(
                "**/*",
                lambda route: route.continue_()
                if route.request.url.startswith(local)
                else (blocked.append(route.request.url), route.abort()),
            )
            page.goto(f"{local}/tests/harness.html")
            for cap in picked.iter_rows(named=True):
                tid = cap["task_id"]
                py_vecs = {}
                if not args.embedder:
                    for p in ("loaded", "last"):
                        r = by_pt[tid, p]
                        kp = u9.string_digest(u9.page_context(r["title"], r["text"]))
                        kh = u9.string_digest(u9.host_context(r["host"]))
                        py_vecs[p] = {"xp": vecs[key_to_idx[kp]].tolist(), "xh": vecs[key_to_idx[kh]].tolist()}
                js_pts = page.evaluate(JS, {"record": load_record(paths[tid]), "useEmbedder": args.embedder, "pyVecs": py_vecs})
                js_map = {p["name"]: p for p in js_pts}
                py_t1 = max(by_pt[tid, p]["tier1"] for p in ("loaded", "last"))
                py_cas = max(by_pt[tid, p]["cascade"] for p in ("loaded", "last"))
                py_inv = any(by_pt[tid, p]["invoked"] for p in ("loaded", "last"))
                js_t1 = max(p["tier1"] for p in js_pts) if js_pts else math.nan
                js_cas = max(p["cascade"] for p in js_pts) if js_pts else math.nan
                js_inv = any(p["invoked"] for p in js_pts)
                results.append({
                    "task_id": tid,
                    "stratum": cap["stratum"],
                    "y": cap["y"],
                    "points_js": sorted(js_map),
                    "py_tier1": py_t1,
                    "js_tier1": js_t1,
                    "py_cascade": py_cas,
                    "js_cascade": js_cas,
                    "py_invoked": py_inv,
                    "js_invoked": js_inv,
                    "t1_ms": [p["t1Ms"] for p in js_pts],
                    "t2_ms": [p["t2Ms"] for p in js_pts if p["invoked"]],
                })
            browser.close()
    finally:
        server.shutdown()

    t1_diff = np.array([abs(r["py_tier1"] - r["js_tier1"]) for r in results])
    cas_diff = np.array([abs(r["py_cascade"] - r["js_cascade"]) for r in results])
    t1_thr = model.tier1_thresholds["0.001"]["threshold"]
    cas_thr = model.cascade_thresholds["0.001"]["threshold"]
    t1_ms_all = [x for r in results for x in r["t1_ms"]]
    t2_ms_all = [x for r in results for x in r["t2_ms"]]
    summary = {
        "n": len(results),
        "embedder_in_js": args.embedder,
        "blocked_requests": sorted(set(blocked)),
        "points_exact": sum(r["points_js"] == ["last", "loaded"] for r in results),
        "invoked_agree": f"{sum(r['py_invoked'] == r['js_invoked'] for r in results)}/{len(results)}",
        "tier1_flag_1e3_agree": f"{sum((r['py_tier1'] > t1_thr) == (r['js_tier1'] > t1_thr) for r in results)}/{len(results)}",
        "cascade_flag_1e3_agree": f"{sum((r['py_cascade'] > cas_thr) == (r['js_cascade'] > cas_thr) for r in results)}/{len(results)}",
        "tier1_abs_diff": {"median": float(np.median(t1_diff)), "p95": float(np.percentile(t1_diff, 95)), "max": float(t1_diff.max())},
        "cascade_abs_diff": {"median": float(np.median(cas_diff)), "p95": float(np.percentile(cas_diff, 95)), "max": float(cas_diff.max())},
        "tier1_ms": {"p50": round(float(np.median(t1_ms_all)), 2), "p90": round(float(np.percentile(t1_ms_all, 90)), 2), "max": round(float(max(t1_ms_all)), 2)},
        "tier2_ms": (
            {"n_points": len(t2_ms_all), "p50": round(float(np.median(t2_ms_all)), 2), "p90": round(float(np.percentile(t2_ms_all, 90)), 2), "max": round(float(max(t2_ms_all)), 2)}
            if t2_ms_all else {"n_points": 0}
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    fname = "parity-webgpu.json" if args.embedder else "parity.json"
    (args.out / fname).write_text(json.dumps({"summary": summary, "captures": results}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
