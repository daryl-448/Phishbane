"""Record Chrome's network log while the extension scores pages, and list every request it made (docs/PLAN.md, U6).

    uv run python scripts/u6_traffic.py [--n 20] [--minutes 3] [--verifier] [--out runs/u6/traffic.json]

Opens the val pages scripts/u6_latency.py uses, and the login fixture, in a Chromium profile with the unpacked
extension, for at least --minutes (the verifier's usage logger fires after 60 s). Chrome writes its NetLog
(--log-net-log, capture mode Everything), and nothing is intercepted, so the log holds every request the browser
started, before DNS. Host resolution is closed to everything except 127.0.0.1, so no request reaches the internet
whatever the page or the extension tries.

--control instead loads a copy of the extension without its CSP and has its service worker fetch
https://control.invalid/, to show that the NetLog does record an extension's request and its initiator.

The report groups the logged requests by initiator. The claim to check is that no request whose initiator is the
extension's origin goes anywhere but the extension itself. The extension's console messages are kept too, because a
request its CSP blocks never reaches the NetLog.
"""

import argparse
import json
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import polars as pl

from u6_parity import ROOT, load_record, record_paths, sample, serve


def requests(netlog: Path) -> list[dict]:
    """url and initiator of each URL request the NetLog started."""
    log = json.loads(netlog.read_text())
    names = {v: k for k, v in log["constants"]["logEventTypes"].items()}
    out = []
    for e in log["events"]:
        if names.get(e["type"]) == "URL_REQUEST_START_JOB":
            p = e.get("params", {})
            out.append({"url": p.get("url", ""), "initiator": p.get("initiator", "")})
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--verifier", action="store_true")
    ap.add_argument("--control", action="store_true", help="positive control: an extension copy that makes a request")
    ap.add_argument("--u5", type=Path, default=ROOT / "runs" / "u5")
    ap.add_argument("--captures", type=Path, default=ROOT / "data" / "captures")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "u6" / "traffic.json")
    args = ap.parse_args(argv)

    picked = sample(pl.read_parquet(args.u5 / "scores-val.parquet"), args.n, args.seed)
    paths = record_paths(args.captures, picked["task_id"].to_list())
    from playwright.sync_api import sync_playwright

    console = []
    with tempfile.TemporaryDirectory() as pages, tempfile.TemporaryDirectory() as profile, \
            tempfile.TemporaryDirectory() as logs:
        for t, path in paths.items():
            rec = load_record(path)
            snap = next(s for s in rec["snapshots"] if s["trigger"] == "loaded")
            (Path(pages) / f"{t}.html").write_text(rec["html"][snap["html_sha256"]], encoding="utf-8")
        (Path(pages) / "login.html").write_bytes((ROOT / "tests/fixtures/capture/login.html").read_bytes())
        server = serve(Path(pages))
        base = f"http://127.0.0.1:{server.server_port}"
        ext = ROOT / "extension"
        if args.control:
            ext = Path(logs) / "extension"
            shutil.copytree(ROOT / "extension", ext, symlinks=True, ignore=shutil.ignore_patterns("node_modules"))
            manifest = json.loads((ext / "manifest.json").read_text())
            manifest.pop("content_security_policy")
            (ext / "manifest.json").write_text(json.dumps(manifest))
        netlog = Path(logs) / "netlog.json"
        with sync_playwright() as pw:
            ctx = pw.chromium.launch_persistent_context(
                profile, channel="chromium", headless=not args.verifier,
                args=[f"--disable-extensions-except={ext}", f"--load-extension={ext}",
                      f"--log-net-log={netlog}", "--net-log-capture-mode=Everything",
                      "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                      *(["--enable-unsafe-webgpu"] if args.verifier else [])])
            ctx.on("console", lambda m: console.append(m.text[:300]))
            sw = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
            sw.on("console", lambda m: console.append("sw: " + m.text[:300]))
            sw.evaluate("self.__antiphishLog = []")
            if args.control:
                sw.evaluate("fetch('https://control.invalid/').catch(() => {})")
            start = time.monotonic()
            names = ["login.html", *[f"{t}.html" for t in picked["task_id"].to_list()]]
            i = 0
            while time.monotonic() - start < args.minutes * 60:
                page = ctx.new_page()
                try:
                    page.goto(f"{base}/{names[i % len(names)]}", wait_until="load", timeout=20_000)
                    if names[i % len(names)] == "login.html":
                        page.focus("#password")
                except Exception:
                    pass
                time.sleep(6)
                page.close()
                i += 1
            scored = sw.evaluate("self.__antiphishLog.length")
            verifier = sw.evaluate("self.__antiphishLog.some(l => l.out.verifier)")
            ctx.close()
        server.shutdown()
        reqs = requests(netlog)

    ext_origin = "chrome-extension://"
    def where(u: str) -> str:
        s = urlsplit(u)
        return f"{s.scheme}://{s.hostname}" if s.hostname else s.scheme

    by_initiator = Counter((r["initiator"].split("/")[0] + "//" + r["initiator"].split("/")[2]
                            if r["initiator"].startswith(ext_origin) else (r["initiator"] or "(browser)"),
                            where(r["url"])) for r in reqs)
    from_extension = [r for r in reqs if r["initiator"].startswith(ext_origin) or r["url"].startswith(ext_origin)]
    leaving = [r for r in from_extension if not r["url"].startswith(ext_origin)]
    summary = {
        "minutes": args.minutes, "pages_opened": i, "points_scored": scored, "verifier_ran": verifier,
        "requests_logged": len(reqs), "requests_from_extension": len(from_extension),
        "extension_requests_off_extension": leaving,
        "by_initiator_and_destination": {f"{a} -> {b}": n for (a, b), n in by_initiator.most_common()},
        "console_blocked": [m for m in console if "Content Security Policy" in m or "odml" in m or "googleapis" in m],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=2)[:6000])


if __name__ == "__main__":
    main()
