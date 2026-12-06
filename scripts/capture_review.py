"""Summarise live captures and draw the seeded hand-check sample for the U4 gate (docs/PLAN.md, U4).

    uv run python scripts/capture_review.py summary [--root data/captures] [--since 2026-11-21T08:41:29Z] [--until ...]
    uv run python scripts/capture_review.py sample --seed 4 --since 2026-11-21T08:41:29Z [--until ...] [--n 25] [--out runs/capture-review] [--benign defillama,esma_casps]
    uv run python scripts/capture_review.py checks runs/capture-review/seed-4/checks.tsv
    uv run python scripts/capture_review.py holdings --root data/captures-c5/pilot
    uv run python scripts/capture_review.py funnel --root data/captures-c5/pilot

`summary` prints counts by class, kind, and outcome, captures per UTC day, the longest gap between captures, and
the delay from the first feed listing to the capture. `sample` draws n phish and n benign captures, runs the checks
that need no eyes, and writes `sheet.html` and `checks.tsv` for the rest. `--benign` keeps the benign draw to the
captures whose task came from the named lists, as C5's check 2 needs. `checks` reads a filled `checks.tsv` and
reports each column, with a Wilson interval for the share of phish that show a live phishing page. `--since` and
`--until` keep captures that started at or after one UTC time and before another. The U4 week runs from
2026-11-21T08:41:29Z to 2026-11-28T08:41:29Z (docs/PLAN.md, U4). `holdings` applies the C5 pilot's rule for the stub
wallet's holdings mode to a pull folder (docs/PLAN.md, C5). `funnel` counts, per label and arm over the same window,
the captures that reach each step from a wallet probe to a reaching request, and lists the phish pages' leading
titles and response sites. It describes the pull and decides nothing.
"""

import argparse
import csv
import gzip
import html
import json
import math
import random
import re
import shutil
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from selectolax.lexbor import LexborHTMLParser

from antiphish.views import reg_domain, url_host

# What the crawler types (capture/livecapture/crawl.py), and the marker it writes in place of a typed value.
SYNTHETIC = re.compile(r"[a-z]{10}@example\.com|4111111111111111|\[typed\]")
# Page events whose fields come from instrument.js alone. doc_start and submit carry URLs that the page controls.
OWN_FIELDS = {"credential_field", "focus", "input", "mutations", "api_first", "counts", "dom_ready", "load", "pagehide"}
HAND_COLUMNS = ["screenshot_matches_html", "visible_fields_have_events", "live_phish", "note"]


def capture_paths(root: Path, since: float = 0.0, until: float = math.inf) -> list[Path]:
    """Capture files whose capture started at or after `since` and before `until`, in epoch ms. Folders are UTC start
    dates."""
    day0 = day(since)
    day1 = day(until) if until < math.inf else "9999"
    paths = sorted(p for p in root.glob("captures/*/*.json.gz") if day0 <= p.parent.name <= day1)
    if since or until < math.inf:
        return [p for p in paths if since <= read(p)["started_at"] < until]
    return paths


def read(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def light(rec: dict) -> dict:
    task = rec["task"]
    return {
        "label": task["label"],
        "kind": task["kind"],
        "source": task["source"],
        "outcome": rec["outcome"],
        "started_at": rec["started_at"],
        "finished_at": rec["finished_at"],
        "delay_s": (rec["started_at"] - task["listed_at"]) / 1000,
    }


def day(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d")


def iso(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat()


def first_start(root: Path) -> float | None:
    """When the first capture under root started. Folders are UTC start dates, so only the first one is read."""
    paths = capture_paths(root)
    return min(read(p)["started_at"] for p in paths if p.parent == paths[0].parent) if paths else None


def summary(root: Path, since: float = 0.0, until: float = math.inf) -> dict:
    rows = [light(read(p)) for p in capture_paths(root, since, until)]
    if not rows:
        return {"captures": 0}
    ends = sorted(r["finished_at"] for r in rows)
    gaps = [(b - a) / 1000 for a, b in zip(ends, ends[1:])]
    phish_delays = [r["delay_s"] for r in rows if r["label"] == "phish"]
    per_day: dict[str, Counter] = {}
    for r in rows:
        per_day.setdefault(day(r["started_at"]), Counter())[r["label"]] += 1
    return {
        "captures": len(rows),
        "by_label_kind_outcome": {
            " ".join(k): n for k, n in sorted(Counter((r["label"], r["kind"], r["outcome"]) for r in rows).items())
        },
        "by_source": dict(sorted(Counter((r["source"]) for r in rows).items())),
        "per_day": {d: dict(c) for d, c in sorted(per_day.items())},
        "first": datetime.fromtimestamp(ends[0] / 1000, UTC).isoformat(),
        "last": datetime.fromtimestamp(ends[-1] / 1000, UTC).isoformat(),
        "longest_gap_s": max(gaps, default=0.0),
        "phish_listing_to_capture_s": {
            "median": statistics.median(phish_delays) if phish_delays else None,
            "p90": statistics.quantiles(phish_delays, n=10)[-1] if len(phish_delays) > 1 else None,
        },
        "capture_seconds": {
            "median": statistics.median((r["finished_at"] - r["started_at"]) / 1000 for r in rows),
        },
    }


def auto_checks(rec: dict) -> dict:
    """The gate's checks that need no eyes. None means the capture has nothing to check."""
    events = rec["events"]
    clicks = [e["t"] for e in events if e["src"] == "crawler" and e["type"] == "click"]
    inputs = [e["t"] for e in events if e["src"] == "page" and e["type"] == "input"]
    by_doc: dict[str, list[float]] = {}
    for e in events:
        if e["src"] == "page":
            by_doc.setdefault(e["doc"], []).append(e["t"])
    own = [e for e in events if e["src"] == "page" and e["type"] in OWN_FIELDS]
    echoed = {e["type"] for e in events if e not in own and SYNTHETIC.search(json.dumps(e))}
    if any(SYNTHETIC.search(r["url"]) for r in rec.get("requests", [])):
        echoed.add("requests")
    if any(SYNTHETIC.search(h) for h in rec["html"].values()):
        echoed.add("html")
    return {
        "click_before_input": (min(clicks) < min(inputs)) if inputs and clicks else (None if not inputs else False),
        "no_value_in_instrument_events": not SYNTHETIC.search(json.dumps(own)),
        "page_times_ordered": all(ts == sorted(ts) for ts in by_doc.values()),
        "value_seen_in": " ".join(sorted(echoed)),
    }


def page_text(doc: str, chars: int = 400) -> tuple[str, str]:
    tree = LexborHTMLParser(doc)
    title = tree.css_first("title")
    for node in tree.css("script, style, noscript, template"):
        node.decompose()
    body = tree.body.text(separator=" ", strip=True) if tree.body else ""
    return (title.text(strip=True) if title else ""), " ".join(body.split())[:chars]


def timeline(rec: dict) -> str:
    t0 = rec["started_at"]
    skip = {"mutations", "counts", "api_first"}
    lines = [f"{(e['t'] - t0) / 1000:7.2f}s {e['src']:7} {e['type']} {json.dumps({k: v for k, v in e.items() if k not in {'t', 'src', 'doc', 'type'}})[:160]}"
             for e in rec["events"] if e["type"] not in skip]
    apis = sorted({e["api"] for e in rec["events"] if e["type"] == "api_first"})
    return "\n".join(lines) + f"\napi_first: {' '.join(apis)}"


def sample(root: Path, seed: int, n: int, out: Path, since: float = 0.0, until: float = math.inf,
           benign: set[str] | None = None) -> Path:
    """With benign, the benign draw takes only captures whose task came from one of those lists. A list with no
    benign capture in the window is an error, so a misspelt name cannot shrink the draw unseen."""
    paths = capture_paths(root, since, until)
    by_label: dict[str, list[Path]] = {"phish": [], "benign": []}
    benign_lists = set()
    for p in paths:
        task = read(p)["task"]
        if task["label"] == "benign":
            benign_lists.add(task["source"])
            if benign is not None and task["source"] not in benign:
                continue
        by_label[task["label"]].append(p)
    if benign is not None and (missing := benign - benign_lists):
        raise SystemExit(f"no benign capture from {', '.join(sorted(missing))}; lists: {', '.join(sorted(benign_lists))}")
    rng = random.Random(seed)
    chosen = [(label, p) for label in ("phish", "benign") for p in rng.sample(by_label[label], min(n, len(by_label[label])))]
    dest = out / f"seed-{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    rows, cards = [], []
    for i, (label, p) in enumerate(chosen):
        rec = read(p)
        task = rec["task"]
        checks = auto_checks(rec)
        cid = f"{i:02d}-{task['task_id']}"
        shots = [s for s in rec["snapshots"] if s["screenshot"]]
        for s in shots:
            shutil.copy(p.parent / s["screenshot"], dest / f"{cid}-{s['trigger']}.jpg")
        loaded = next((s for s in rec["snapshots"] if s["trigger"] == "loaded"), None)
        # A snapshot's hash is None when the crawler could not read the page's HTML.
        doc = rec["html"].get(loaded["html_sha256"]) if loaded else None
        title, text = page_text(doc) if doc is not None else ("", "")
        fields = [e for e in rec["events"] if e["type"] == "credential_field"]
        rows.append({"id": cid, "label": label, "kind": task["kind"], "source": task["source"], "url": task["url"],
                     "outcome": rec["outcome"], **checks, **{c: "" for c in HAND_COLUMNS}})
        imgs = "".join(f'<figure><img src="{cid}-{s["trigger"]}.jpg"><figcaption>{s["trigger"]}</figcaption></figure>' for s in shots)
        field_rows = "".join(f"<li>{html.escape(json.dumps({k: f.get(k) for k in ('kind', 'visible', 'via', 'type', 'name', 'path')}))}</li>" for f in fields)
        cards.append(f"""<section id="{cid}"><h2>{cid} {label} {task['kind']} {task['source']} {rec['outcome']}</h2>
<p>{html.escape(task['url'])}<br>final: {html.escape(str((rec.get('response') or {}).get('url')))} status {html.escape(str((rec.get('response') or {}).get('status')))}</p>
<p>auto: {html.escape(json.dumps(checks))}</p><div class="shots">{imgs}</div>
<p><b>title</b> {html.escape(title)}<br><b>text</b> {html.escape(text) if doc is not None else "<i>no saved HTML</i>"}</p><ul>{field_rows}</ul>
<pre>{html.escape(timeline(rec))}</pre></section>""")
    with (dest / "checks.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    (dest / "sheet.html").write_text(f"""<!doctype html><meta charset="utf-8"><title>Capture review seed {seed}</title>
<style>body{{font:14px system-ui;margin:16px}} .shots{{display:flex;gap:8px;flex-wrap:wrap}} img{{width:480px;border:1px solid #888}}
pre{{font-size:11px;white-space:pre-wrap}} section{{border-top:2px solid #444;padding-top:8px}}</style>
<h1>Capture review, seed {seed}, {len(chosen)} captures from {len(paths)}</h1>{''.join(cards)}""")
    return dest


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """k1/n1 - k2/n2 and Newcombe's hybrid score 95% interval, built from the Wilson interval of each share."""
    p1, p2 = k1 / n1, k2 / n2
    (l1, u1), (l2, u2) = wilson(k1, n1), wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


# The wallet requests that ask to sign or send a transaction or typed data, as instrument.js names them: the EVM
# methods it decodes, the legacy Solana methods, and the Wallet Standard features, named in full (DESIGN.md "Live
# monitoring"). A Solana method reaches a request through the legacy provider's `request` too.
REACH_METHODS = frozenset({
    "eth_sendTransaction", "eth_signTransaction", "wallet_sendCalls",
    "eth_signTypedData", "eth_signTypedData_v1", "eth_signTypedData_v3", "eth_signTypedData_v4",
    "signTransaction", "signAllTransactions", "signAndSendTransaction", "signAndSendAllTransactions",
    "solana:signTransaction", "solana:signAndSendTransaction",
})


# The fields that instrument.js decodes from a wallet request, as each `reaching` row lists them.
REQUEST_FIELDS = ("to", "spender", "selector", "primary_type", "domain_name")


def method_name(e: dict) -> str | None:
    """An event's method, or None when it is not a string. A page can write an event of any shape."""
    method = e.get("method")
    return method if isinstance(method, str) else None


def reaching_events(rec: dict, src: str = "page", event: str = "wallet_request") -> list[dict]:
    """The events from src of type event whose method asks to sign or send a transaction or typed data. Each field
    is read as optional."""
    return [e for e in rec["events"] if e.get("src") == src and e.get("type") == event
            and method_name(e) in REACH_METHODS]


def reach_methods(rec: dict, src: str = "page", event: str = "wallet_request") -> list[str]:
    """The transaction and typed-data methods that the page asked the wallet for, once each, or with src `stub` and
    event `stub_call`, those that reached the stub."""
    return sorted({e["method"] for e in reaching_events(rec, src, event)})


def drainer_keys(requests: list[dict], domain: str) -> set[str]:
    """The keys that tie a capture's reaching requests to a kit. Each request gives its spender, or else its `to`,
    whichever comes first as a string other than `self`, the stub's own account, lowercased. A capture whose requests
    give none, such as one that only asks a Solana wallet, has one key, `domain:` and its registered domain."""
    keys = set()
    for e in requests:
        address = next((v for v in (e.get("spender"), e.get("to")) if isinstance(v, str) and v != "self"), None)
        if address is not None:
            keys.add(address.lower())
    return keys or {f"domain:{domain}"}


def groups(key_sets: list[set[str]]) -> int:
    """The number of groups that the captures make when captures that share a key, directly or through other
    captures, join one group."""
    joined: list[set[str]] = []
    for keys in key_sets:
        touching = [g for g in joined if g & keys]
        joined = [g for g in joined if not g & keys] + [keys.union(*touching)]
    return len(joined)


PILOT_MS = 24 * 3_600_000


def pilot_window(root: Path) -> tuple[dict | None, bool, list[Path]]:
    start = first_start(root)
    if start is None:
        return None, False, []
    end = start + PILOT_MS
    return {"start": iso(start), "end": iso(end)}, bool(capture_paths(root, end)), capture_paths(root, start, end)


def label_arm(rec: dict) -> tuple[str, str]:
    return rec["task"]["label"], "fake" if rec["crawler"]["wallet"]["fake_holdings"] else "empty"


def holdings(root: Path) -> dict:
    """The C5 pilot's rule for the holdings mode, fixed before the pilot, over the captures that started in the 24 h
    from the first capture. Per label and arm, the arm being the record's crawler.wallet.fake_holdings: the captures
    by source, which a task has before its arm acts and so are the balance check, the captures by outcome, and those
    that reach a transaction or typed-data request, with the share of the arm's captures that reach and its Wilson
    interval. Every capture counts whatever its outcome, because the crawler sets `loaded` only at the end of its
    steps, so a drainer that times out during the claim step would otherwise drop out. One kit on many domains would
    count once per domain, so each phish arm also counts its reaching captures by drainer address: the captures that
    share a key of drainer_keys, directly or through other captures, are one group. `reached_by_address` is the arm's
    number of groups, with its Wilson interval over the same captures. For phish, fake - empty of both counts, each
    with Newcombe's interval, and the pick: fake when both intervals are above zero, empty when both are below, and
    split otherwise. `reaching` lists each phish capture that reaches, by registered domain, with its sources and the
    distinct string values of REQUEST_FIELDS in its reaching requests, so that what joins a group shows.
    `stub_reached` counts the captures in which a reaching method reached the stub, including calls the hook missed.
    It describes an arm and is not part of the rule. `complete` is true once the pull holds a capture that started at
    or after the window's end, so a pick from a window still running says so."""
    window, complete, paths = pilot_window(root)
    tally = {label: {arm: {"sources": Counter(), "outcomes": Counter(), "reached": 0, "stub_reached": 0}
                     for arm in ("empty", "fake")} for label in ("phish", "benign")}
    reaching, keys = [], {"empty": [], "fake": []}
    for p in paths:
        rec = read(p)
        label, arm = label_arm(rec)
        c = tally[label][arm]
        c["sources"][rec["task"]["source"]] += 1
        c["outcomes"][rec["outcome"]] += 1
        if methods := reach_methods(rec):
            c["reached"] += 1
            if label == "phish":
                url, requests = rec["task"]["url"], reaching_events(rec)
                domain = reg_domain(url_host(url))
                keys[arm].append(drainer_keys(requests, domain))
                reaching.append({"url": url, "domain": domain, "arm": arm, "outcome": rec["outcome"], "methods": methods,
                                 "sources": rec["task"]["sources"]}
                                | {f: sorted({e[f] for e in requests if isinstance(e.get(f), str)}) for f in REQUEST_FIELDS})
        if reach_methods(rec, "stub", "stub_call"):
            c["stub_reached"] += 1

    def arm_report(c: dict) -> dict:
        n = c["outcomes"].total()
        return {"captures": n, "sources": dict(sorted(c["sources"].items())), "loaded": c["outcomes"]["loaded"],
                "outcomes": dict(sorted(c["outcomes"].items())),
                "reached": c["reached"], "share": c["reached"] / n if n else None, "wilson95": wilson(c["reached"], n),
                "stub_reached": c["stub_reached"]}

    report = {
        "window": window,
        "complete": complete,
        "arms": {label: {arm: arm_report(c) for arm, c in arms.items()} for label, arms in tally.items()},
        "phish_fake_minus_empty": None,
        "phish_fake_minus_empty_by_address": None,
        "pick": "split",
        "reaching": sorted(reaching, key=lambda r: (r["domain"], r["url"])),
    }
    for arm, key_sets in keys.items():
        a = report["arms"]["phish"][arm]
        a["reached_by_address"] = groups(key_sets)
        a["wilson95_by_address"] = wilson(a["reached_by_address"], a["captures"])
    fake, empty = report["arms"]["phish"]["fake"], report["arms"]["phish"]["empty"]
    if fake["captures"] and empty["captures"]:
        intervals = []
        for name, count in (("phish_fake_minus_empty", "reached"),
                            ("phish_fake_minus_empty_by_address", "reached_by_address")):
            d, lower, upper = newcombe(fake[count], fake["captures"], empty[count], empty["captures"])
            report[name] = {"difference": d, "newcombe95": (lower, upper)}
            intervals.append((lower, upper))
        report["pick"] = ("fake" if all(lo > 0 for lo, _ in intervals)
                          else "empty" if all(hi < 0 for _, hi in intervals) else "split")
    return report


CONNECTS = frozenset({"eth_requestAccounts", "wallet_requestPermissions", "standard:connect", "connect"})


def wallet_click(step: str, failed: bool = False):
    """Whether an event is the crawler's click of a wallet step, or with failed, a click that Playwright reported as
    failed, such as one that timed out because a dialog covered the control."""
    return lambda e: (e.get("src") == "crawler" and e.get("type") == "wallet_click" and e.get("step") == step
                      and (not failed or "error" in e))


FUNNEL_STEPS = {
    "probed": lambda e: e.get("src") == "page" and e.get("type") == "wallet_probe",
    "connect_click": wallet_click("connect"),
    "connect_click_failed": wallet_click("connect", failed=True),
    "wallet_choice_click": wallet_click("wallet"),
    "wallet_choice_click_failed": wallet_click("wallet", failed=True),
    "wallet_request": lambda e: e.get("src") == "page" and e.get("type") == "wallet_request"
                                and method_name(e) is not None,
    "connected": lambda e: e.get("src") == "stub" and e.get("type") == "stub_call" and e.get("answer") == "result"
                           and method_name(e) in CONNECTS,
    "claim_click": wallet_click("claim"),
    "claim_click_failed": wallet_click("claim", failed=True),
}


def funnel(root: Path) -> dict:
    """How far the captures in holdings' window went toward a wallet request, per label and arm: the captures, their
    outcomes, the captures with an event of each step of FUNNEL_STEPS, and those that reach a transaction or
    typed-data request, as holdings counts them. A capture counts at every step it shows, so a page that asks the
    wallet with no click counts at the request and not at the click. A click step counts the captures with that click,
    and its `_failed` step those with a click that Playwright reported as failed. `phish_pages` covers the phish captures
    that did not end in nav_error: the 15 commonest pairs of response status and the title of the first snapshot, cut to
    60 characters, and the 15 commonest registered domains of the response's URL, or else the task's."""
    window, complete, paths = pilot_window(root)
    tally = {label: {arm: {"captures": 0, "outcomes": Counter(), **dict.fromkeys([*FUNNEL_STEPS, "reached"], 0)}
                     for arm in ("empty", "fake")} for label in ("phish", "benign")}
    titles, sites = Counter(), Counter()
    for p in paths:
        rec = read(p)
        label, arm = label_arm(rec)
        c = tally[label][arm]
        c["captures"] += 1
        c["outcomes"][rec["outcome"]] += 1
        for step, shows in FUNNEL_STEPS.items():
            c[step] += any(shows(e) for e in rec["events"])
        c["reached"] += bool(reach_methods(rec))
        if label == "phish" and rec["outcome"] != "nav_error":
            response, snapshots = rec.get("response") or {}, rec.get("snapshots") or []
            doc = rec["html"].get(snapshots[0].get("html_sha256")) if snapshots else None
            titles[(response.get("status"), page_text(doc)[0][:60] if doc else "")] += 1
            sites[reg_domain(url_host(response.get("url") or rec["task"]["url"]))] += 1
    return {
        "window": window,
        "complete": complete,
        "arms": {label: {arm: c | {"outcomes": dict(sorted(c["outcomes"].items()))} for arm, c in arms.items()}
                 for label, arms in tally.items()},
        "phish_pages": {"titles": [[status, title, n] for (status, title), n in titles.most_common(15)],
                        "response_sites": [[site, n] for site, n in sites.most_common(15)]},
    }


def checks(path: Path) -> dict:
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    report = {}
    for col in ["click_before_input", "no_value_in_instrument_events", "page_times_ordered", "value_seen_in",
                *HAND_COLUMNS[:2]]:
        report[col] = dict(Counter(r[col] for r in rows))
    phish = [r for r in rows if r["label"] == "phish" and r["live_phish"] in {"y", "n"}]
    k = sum(r["live_phish"] == "y" for r in phish)
    report["live_phish"] = {"live": k, "checked": len(phish), "share": k / len(phish) if phish else None,
                            "wilson95": wilson(k, len(phish))}
    report["mismatches"] = [{"id": r["id"], "note": r["note"]} for r in rows
                            if r["note"] or "n" in (r["screenshot_matches_html"], r["visible_fields_have_events"])]
    return report


def epoch_ms(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() * 1000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--root", type=Path, default=Path("data/captures"))
    s.add_argument("--since", type=epoch_ms, default=0.0)
    s.add_argument("--until", type=epoch_ms, default=math.inf)
    d = sub.add_parser("sample")
    d.add_argument("--root", type=Path, default=Path("data/captures"))
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--n", type=int, default=25)
    d.add_argument("--out", type=Path, default=Path("runs/capture-review"))
    d.add_argument("--since", type=epoch_ms, default=0.0)
    d.add_argument("--until", type=epoch_ms, default=math.inf)
    d.add_argument("--benign", type=lambda v: set(v.split(",")), metavar="LISTS",
                   help="comma-separated benign lists to draw from, such as defillama,esma_casps; default every list")
    c = sub.add_parser("checks")
    c.add_argument("tsv", type=Path)
    h = sub.add_parser("holdings")
    h.add_argument("--root", type=Path, required=True)
    f = sub.add_parser("funnel")
    f.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "summary":
        print(json.dumps(summary(args.root, args.since, args.until), indent=1))
    elif args.cmd == "sample":
        print(sample(args.root, args.seed, args.n, args.out, args.since, args.until, args.benign))
    elif args.cmd == "holdings":
        print(json.dumps(holdings(args.root), indent=1))
    elif args.cmd == "funnel":
        print(json.dumps(funnel(args.root), indent=1))
    else:
        print(json.dumps(checks(args.tsv), indent=1))


if __name__ == "__main__":
    main()
