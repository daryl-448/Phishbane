"""Measure the extension's latency per decision point in Chromium, on saved val pages (docs/PLAN.md, U6).

    uv run python scripts/u6_latency.py [--n 100] [--seed 6] [--verifier] [--out runs/u6/latency.json]

Takes the captures scripts/u6_parity.py draws, serves each one's `loaded` HTML from 127.0.0.1, opens it in a
Chromium profile with the unpacked extension, and reads the timing of the extension's `loaded` point from its
service worker: serializing the page in the content script, then the offscreen scorer's view, stage-1, brand, and
event-and-trees steps, and the total from the content script's request to the verdict. Requests to any other host
are aborted and listed, so the pages render without their remote scripts, styles, and images; the numbers time the
extension's work on real page sizes, not a page's full load. With --verifier the browser runs headed so the brand
verifier gets a hardware WebGPU adapter.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import polars as pl

from u6_parity import ROOT, load_record, record_paths, sample, serve

STEPS = ["serialize", "view", "stage1", "brand", "events_trees", "total"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--verifier", action="store_true")
    ap.add_argument("--u5", type=Path, default=ROOT / "runs" / "u5")
    ap.add_argument("--captures", type=Path, default=ROOT / "data" / "captures")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "u6" / "latency.json")
    args = ap.parse_args(argv)

    picked = sample(pl.read_parquet(args.u5 / "scores-val.parquet"), args.n, args.seed)
    paths = record_paths(args.captures, picked["task_id"].to_list())
    from playwright.sync_api import sync_playwright

    rows, foreign = [], []
    with tempfile.TemporaryDirectory() as pages, tempfile.TemporaryDirectory() as profile:
        sizes = {}
        for t, path in paths.items():
            rec = load_record(path)
            snap = next(s for s in rec["snapshots"] if s["trigger"] == "loaded")
            html = rec["html"][snap["html_sha256"]]
            (Path(pages) / f"{t}.html").write_text(html, encoding="utf-8")
            sizes[t] = len(html)
        server = serve(Path(pages))
        base = f"http://127.0.0.1:{server.server_port}"
        ext = ROOT / "extension"
        with sync_playwright() as pw:
            ctx = pw.chromium.launch_persistent_context(
                profile, channel="chromium", headless=not args.verifier, viewport={"width": 1280, "height": 800},
                args=[f"--disable-extensions-except={ext}", f"--load-extension={ext}",
                      *(["--enable-unsafe-webgpu"] if args.verifier else [])])
            ctx.route("**/*", lambda route: route.continue_() if urlsplit(route.request.url).hostname == "127.0.0.1"
                      else (foreign.append(route.request.url), route.abort()))
            sw = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
            sw.evaluate("1")
            if args.verifier:  # let the offscreen scorer create the verifier before timing anything
                page = ctx.new_page()
                page.goto(f"{base}/{picked['task_id'][0]}.html")
                time.sleep(15)
                page.close()
            for t in picked["task_id"].to_list():
                sw.evaluate("self.__antiphishLog.length = 0")
                page = ctx.new_page()
                try:
                    page.goto(f"{base}/{t}.html", wait_until="commit", timeout=20_000)
                except Exception:
                    pass
                entry, deadline = None, time.monotonic() + 30
                while entry is None and time.monotonic() < deadline:
                    time.sleep(0.2)
                    entry = sw.evaluate("self.__antiphishLog.find(l => l.point === 'loaded') || null")
                page.close()
                if entry:
                    rows.append({"task_id": t, "html_chars": sizes[t], "verifier": entry["out"]["verifier"],
                                 **{k: entry["timing"].get(k) for k in STEPS}})
            ctx.close()
        server.shutdown()

    summary = {"pages": len(picked), "timed": len(rows), "verifier": args.verifier,
               "foreign_requests_aborted": len(foreign), "ms": {}}
    for k in STEPS:
        x = np.array([r[k] for r in rows if r[k] is not None], dtype=float)
        summary["ms"][k] = {q: round(float(np.percentile(x, p)), 1) for q, p in [("p50", 50), ("p90", 90), ("max", 100)]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "pages": rows}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
