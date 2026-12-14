"""Compare what the extension sees live with what U4's crawler recorded, on the same local pages (docs/PLAN.md, U6).

    uv run python scripts/u6_fidelity.py [--pages tests/fixtures/capture] [--out runs/u6/fidelity.json]

The parity check (scripts/u6_parity.py) shows that the extension's code computes U5's features from a crawler record.
This check asks whether the extension's own live record, built from webRequest, webNavigation, and content script
events (extension/src/live.js), gives the same features as the crawler's record of the same page. It runs the
crawler of U4's deploy (INSTRUMENT_COMMIT, extracted from git into a temporary folder) on each fixture page, and the
extension in a fresh Chromium profile on the same page, and compares the event features and the stage-1 score at the
`loaded` point. Both browsers reach only the local fixture server.

Timing features (ms_dom_ready, ms_load) differ run to run, so the report gives their difference, not a match.
"""

import argparse
import functools
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from antiphish import timeline  # noqa: E402

INSTRUMENT_COMMIT = "cb54c75"  # Historical crawler, not the shipping content scripts.

TIMING = {"ev_ms_dom_ready", "ev_ms_load"}
# Fixture pages that hang or need the crawler's wallet stub (protocol version 2) are left out.
SKIP = {"hang.html"}


def serve(directory: Path):
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(directory)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def v1_crawler(tmp: Path):
    """livecapture as deployed at INSTRUMENT_COMMIT."""
    tar = subprocess.run(["git", "archive", INSTRUMENT_COMMIT, "capture"], cwd=ROOT, check=True, capture_output=True).stdout
    tarfile.open(fileobj=io.BytesIO(tar)).extractall(tmp, filter="data")
    sys.path.insert(0, str(tmp / "capture"))
    from livecapture import crawl
    from livecapture.taskdb import new_task
    return crawl, new_task


def crawler_points(crawl, new_task, browser, url: str) -> dict:
    task = new_task(url, "phish", "openphish", "feed", 1.0)
    record = crawl.capture(browser, task, sources=[], code_version=INSTRUMENT_COMMIT).record
    pts = timeline.points(record)
    out = {}
    for p in pts:
        out[p.name] = {"events": {f"ev_{k}": v for k, v in timeline.event_features(record, p.stop).items()}}
    return out


def extension_loaded(ctx, sw, url: str, wait_s: float = 25.0) -> dict | None:
    sw.evaluate("self.__antiphishLog = []")
    page = ctx.new_page()
    page.goto(url, wait_until="commit", timeout=30_000)
    deadline = time.monotonic() + wait_s
    entry = None
    while time.monotonic() < deadline and entry is None:
        time.sleep(0.25)
        entry = sw.evaluate("self.__antiphishLog.find(l => l.point === 'loaded') || null")
    page.close()
    return entry


def compare(py: dict, js: dict) -> dict:
    exact, timing = {}, {}
    for name, a in py.items():
        b = js.get(name)
        if name in TIMING:
            timing[name] = None if b is None else b - a
        elif b is None or not (np.float32(a) == np.float32(b) or (a != a and b != b)):  # the model reads float32
            exact[name] = {"crawler": a, "extension": b}
    return {"differ": exact, "timing": timing}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=Path, default=ROOT / "tests" / "fixtures" / "capture")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "u6" / "fidelity.json")
    ap.add_argument("--only", nargs="*", help="page file names")
    args = ap.parse_args(argv)
    pages = sorted(p.name for p in args.pages.glob("*.html") if p.name not in SKIP)
    if args.only:
        pages = [p for p in pages if p in args.only]

    server = serve(args.pages)
    base = f"http://127.0.0.1:{server.server_port}"
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        crawl, new_task = v1_crawler(Path(tmp))
        crawled = {}
        with crawl.Browser() as browser:
            for name in pages:
                crawled[name] = crawler_points(crawl, new_task, browser, f"{base}/{name}")
        from playwright.sync_api import sync_playwright

        ext = ROOT / "extension"
        with sync_playwright() as pw, tempfile.TemporaryDirectory() as profile:
            ctx = pw.chromium.launch_persistent_context(
                profile, channel="chromium", headless=True, viewport={"width": 1280, "height": 800}, locale="en-US",
                args=[f"--disable-extensions-except={ext}", f"--load-extension={ext}"])
            sw = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
            for name in pages:
                entry = extension_loaded(ctx, sw, f"{base}/{name}")
                py = crawled[name].get("loaded")
                row = {"page": name, "crawler_points": sorted(crawled[name]), "extension_loaded": entry is not None}
                if py and entry:
                    row |= compare(py["events"], entry["out"]["events"])
                results.append(row)
                print(name, "" if not (py and entry) else sorted(row["differ"]), flush=True)
            ctx.close()
    server.shutdown()

    compared = [r for r in results if "differ" in r]
    by_feature: dict[str, int] = {}
    for r in compared:
        for f in r["differ"]:
            by_feature[f] = by_feature.get(f, 0) + 1
    summary = {
        "pages": len(results),
        "compared": len(compared),
        "pages_all_exact": sum(not r["differ"] for r in compared),
        "features_differing": dict(sorted(by_feature.items(), key=lambda kv: -kv[1])),
        "not_compared": [r["page"] for r in results if "differ" not in r],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "pages": results}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
