"""Time two versions of the capture protocol on the same local fixture pages, for C4's perf check.

Each `--capture` folder is a `capture/` tree holding `livecapture`, so a checkout of an older commit times protocol
version 1 and this checkout times version 2. The script alternates the two versions run by run, so that drift favors
neither. Each run starts a fresh browser and captures every page once. It appends one JSON line per capture to
`--out` and prints the median capture time of each version, the range of the run medians, each page's median, and
the captures that did not load.

    uv run python scripts/capture_perf.py --capture v1=/path/to/v1/capture --capture v2=capture --runs 5 --out runs.jsonl
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import statistics
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "capture"
# Login pages, homepages, and other pages that protocol version 1 handles too, then six wallet pages that only
# version 2 acts on. hang.html is left out because it ends in the capture timeout.
PAGES = [
    "login.html", "echo_login.html", "home.html", "apis.html", "iframe.html", "late_field.html", "hidden_field.html",
    "submit.html", "overwrite.html", "stale_path.html", "field_names.html", "field_scotrail.html", "field_grid_form.html",
    "hook_probe.html", "stub_blank.html", "field_textarea.html", "crawl_phrase.html", "crawl_key.html",
    "crawl_drain.html", "crawl_providers.html",
]

RUN = """
import json, sys
from livecapture import crawl
from livecapture.taskdb import new_task
base, pages = sys.argv[1], sys.argv[2:]
with crawl.Browser() as browser:
    for page in pages:
        cap = crawl.capture(browser, new_task(f"{base}/{page}", "benign", "perf", "home", 1.0), sources=[], code_version="perf")
        r = cap.record
        print(json.dumps({"page": page, "outcome": r["outcome"], "error": r["error"], "ms": r["finished_at"] - r["started_at"],
                          "triggers": [s["trigger"] for s in r["snapshots"]], "events": len(r["events"])}), flush=True)
"""


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def run_once(capture: Path, base: str) -> list[dict]:
    env = os.environ | {"PYTHONPATH": str(capture.resolve())}
    out = subprocess.run([sys.executable, "-c", RUN, base, *PAGES], env=env, capture_output=True, text=True, timeout=60 * 60)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    return [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="append", required=True, help="LABEL=PATH of a capture/ folder; give two")
    parser.add_argument("--runs", type=int, default=5, help="runs of each version")
    parser.add_argument("--out", type=Path, required=True, help="JSON lines, appended")
    args = parser.parse_args(argv)
    versions = [tuple(c.split("=", 1)) for c in args.capture]
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(FIXTURES)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    rows: list[dict] = []
    try:
        for run in range(args.runs):
            for label, path in versions:
                got = [r | {"label": label, "run": run} for r in run_once(Path(path), f"http://127.0.0.1:{server.server_port}")]
                with open(args.out, "a") as f:
                    f.writelines(json.dumps(r) + "\n" for r in got)
                rows += got
                print(f"run {run} {label}: median {statistics.median(r['ms'] for r in got) / 1000:.2f} s", flush=True)
    finally:
        server.shutdown()

    def median_s(xs) -> float:
        return statistics.median(xs) / 1000

    for label, _ in versions:
        mine = [r for r in rows if r["label"] == label]
        runs = [median_s([r["ms"] for r in mine if r["run"] == i]) for i in range(args.runs)]
        bad = [(r["page"], r["outcome"], r["error"]) for r in mine if r["outcome"] != "loaded"]
        print(f"{label}: median {median_s([r['ms'] for r in mine]):.2f} s over {len(mine)} captures, "
              f"run medians {min(runs):.2f} to {max(runs):.2f} s, not loaded {len(bad)} {sorted(set(bad))}")
    print("page " + " ".join(label for label, _ in versions) + "  triggers of the last version")
    for page in PAGES:
        mine = {label: [r for r in rows if r["label"] == label and r["page"] == page] for label, _ in versions}
        cells = " ".join(f"{median_s([r['ms'] for r in mine[label]]):6.2f}" for label, _ in versions)
        print(f"{page:24} {cells}  {mine[versions[-1][0]][-1]['triggers']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
