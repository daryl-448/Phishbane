"""Live MV3 extension latency and Chrome NetLog zero-traffic check for Unit 9 (docs/PLAN.md, U9).

    uv run python scripts/u9_extension_check.py [--n 30] [--seed 6] [--embedder] [--out runs/u9/extension-check.json]

Loads the unpacked U9 extension in a fresh Chromium profile with Chrome NetLog enabled (`--log-net-log`, capture mode
Everything) and `--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1`, serves a seeded sample of saved val pages
plus `tests/fixtures/capture/login.html` from 127.0.0.1, records per-point Tier 1 / Tier 2 latency and invocation rate,
and verifies that ZERO network requests initiated by the extension leave the extension origin.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import polars as pl

from u6_parity import EXTENSION, ROOT, load_record, record_paths, sample, serve
from u6_traffic import requests as netlog_requests

STEPS = ["serialize", "view", "stage1", "tier1", "events_trees", "tier2", "total"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--embedder", action="store_true", help="run headed with --enable-unsafe-webgpu so Tier 2 activates")
    ap.add_argument("--u5", type=Path, default=ROOT / "runs" / "u5")
    ap.add_argument("--captures", type=Path, default=ROOT / "data" / "captures")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "u9" / "extension-check.json")
    args = ap.parse_args(argv)

    picked = sample(pl.read_parquet(args.u5 / "scores-val.parquet"), args.n, args.seed)
    paths = record_paths(args.captures, picked["task_id"].to_list())
    from playwright.sync_api import sync_playwright

    rows, console = [], []
    with tempfile.TemporaryDirectory() as pages, tempfile.TemporaryDirectory() as profile, tempfile.TemporaryDirectory() as logs:
        sizes = {}
        for t, path in paths.items():
            rec = load_record(path)
            snap = next(s for s in rec["snapshots"] if s["trigger"] == "loaded")
            html = rec["html"][snap["html_sha256"]]
            (Path(pages) / f"{t}.html").write_text(html, encoding="utf-8")
            sizes[t] = len(html)
        (Path(pages) / "login.html").write_bytes((ROOT / "tests/fixtures/capture/login.html").read_bytes())
        server = serve(Path(pages))
        base = f"http://127.0.0.1:{server.server_port}"
        netlog = Path(logs) / "netlog.json"
        with sync_playwright() as pw:
            ctx = pw.chromium.launch_persistent_context(
                profile,
                channel="chromium",
                headless=not args.embedder,
                viewport={"width": 1280, "height": 800},
                args=[
                    f"--disable-extensions-except={EXTENSION}",
                    f"--load-extension={EXTENSION}",
                    f"--log-net-log={netlog}",
                    "--net-log-capture-mode=Everything",
                    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                    *(["--enable-unsafe-webgpu"] if args.embedder else []),
                ],
            )
            ctx.on("console", lambda m: console.append(m.text[:300]))
            sw = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
            sw.on("console", lambda m: console.append("sw: " + m.text[:300]))
            sw.evaluate("1")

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
                    out = entry["out"]
                    rows.append({
                        "task_id": t,
                        "html_chars": sizes[t],
                        "embedder": out.get("embedder"),
                        "invoked": out.get("invoked"),
                        "tier": out.get("tier"),
                        "risk": entry.get("risk"),
                        "flagged": entry.get("flagged"),
                        **{k: entry["timing"].get(k) for k in STEPS},
                    })
            ctx.close()
        server.shutdown()
        reqs = netlog_requests(netlog)

    ext_origin = "chrome-extension://"
    from_ext = [r for r in reqs if r["initiator"].startswith(ext_origin) or r["url"].startswith(ext_origin)]
    leaving = [r for r in from_ext if not r["url"].startswith(ext_origin)]

    def pcts(vals: list[float]) -> dict:
        if not vals:
            return {"n": 0}
        a = np.asarray(vals, dtype=float)
        return {
            "n": int(a.size),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p90": round(float(np.percentile(a, 90)), 2),
            "max": round(float(a.max()), 2),
        }

    ms_all = {k: pcts([r[k] for r in rows if r[k] is not None]) for k in STEPS}
    ms_t1_only = pcts([r["total"] for r in rows if r["tier"] == 1 and r["total"] is not None])
    ms_t2_inv = pcts([r["tier2"] for r in rows if r["tier"] == 2 and r["tier2"] is not None])
    summary = {
        "pages": len(picked),
        "timed": len(rows),
        "embedder_requested": args.embedder,
        "embedder_active_count": sum(bool(r["embedder"]) for r in rows),
        "tier2_invoked_count": sum(r["tier"] == 2 for r in rows),
        "ms": ms_all,
        "ms_total_tier1_only": ms_t1_only,
        "ms_tier2_when_invoked": ms_t2_inv,
        "requests_logged": len(reqs),
        "requests_from_extension": len(from_ext),
        "extension_requests_off_extension": leaving,
        "console_csp_or_telemetry": [m for m in console if "Content Security Policy" in m or "odml" in m or "googleapis" in m],
        "by_tier": dict(Counter(r["tier"] for r in rows)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "pages": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
