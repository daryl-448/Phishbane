"""C6's splits, cutoff, wallet block, and population rule over C5 capture records (docs/PLAN.md, C6, Protocol).

U5's code (antiphish/timeline.py, groups.py, population.py) stays unchanged until U6's run of 2026-12-12, so this
module imports it and adds what C6 changes.

- Splits. A scam capture and a Tranco homepage are candidates for the window of their start. A list homepage, from
  `defillama` or `esma_casps`, is a candidate for the split that a hash of its task id gives. A benign task that is not
  a homepage takes its homepage's candidate. A benign site group, U5's, takes the earliest candidate among its
  captures. Then the late rules drop a Tranco capture that starts after its group's window and a list capture that
  starts after `val` ends. Once runs/c6/manifest-pull.tsv exists, a capture in it keeps its split, and no other
  capture becomes `train` or `val`. A new `test` capture must start before window_end's instant, where the crawler
  stopped or a class went missing, and once runs/c6/manifest-test.tsv exists no other capture becomes `test`.
- Cutoff. The first sensitive action, in the order of the record's `events`: the crawler's first `type` event, the
  first page `wallet_request` that asks to sign or send, or the crawler's first `download` event. A capture with none
  has its cutoff at the crawler's `end` event. For a cutoff of kind `type` or `end`, the points and U5's event
  columns are timeline's.
- Inputs. A replayed record loses every `OPTIONS` request first, because the holdings arm answers CORS preflights
  itself. The wallet block reads page `wallet_probe`, `wallet_request`, and `wallet_secret` field events.
- Population. U5's filter, plus the shared-host rule after `tranco_redirect` and the EXTRA_BLOCK_PAGES patterns.
"""

import hashlib
import math
import re
from datetime import UTC, datetime
from itertools import pairwise
from urllib.parse import urlsplit

import numpy as np
import polars as pl
import pyarrow as pa

from antiphish import groups, population, timeline, views
from antiphish.timeline import Point, Seen

# Start inclusive, end exclusive, in UTC.
SPLITS = {
    name: (timeline._ms(start), timeline._ms(end))
    for name, start, end in [
        ("train", "2026-11-29 22:33:11", "2026-12-04 22:33:11"),
        ("val", "2026-12-04 22:33:11", "2026-12-06 22:33:11"),
        ("test", "2026-12-06 22:33:11", "2026-12-13 22:33:11"),
    ]
}
HELD_OUT = frozenset({"test"})
DEV = ("train", "val")
LISTS = frozenset({"defillama", "esma_casps"})  # benign lists whose homepages split by task id
MAX_GAP_MS = 2 * 3600 * 1000  # a longer stretch with no capture ends the held-out window
DAY_MS = 24 * 3600 * 1000

# The sensitive wallet requests: scripts/capture_review.py's REACH_METHODS and the message signatures.
REACH_METHODS = frozenset({
    "eth_sendTransaction", "eth_signTransaction", "wallet_sendCalls",
    "eth_signTypedData", "eth_signTypedData_v1", "eth_signTypedData_v3", "eth_signTypedData_v4",
    "signTransaction", "signAllTransactions", "signAndSendTransaction", "signAndSendAllTransactions",
    "solana:signTransaction", "solana:signAndSendTransaction",
})
MESSAGE_SIGNATURES = frozenset({"eth_sign", "personal_sign", "signMessage", "solana:signMessage", "solana:signIn"})
SIGNS = REACH_METHODS | MESSAGE_SIGNATURES
# capture/livecapture/crawl.py's CONNECTS and scripts/capture_review.py's READ_ONLY; tests/test_c6.py checks both.
CONNECTS = frozenset({"eth_requestAccounts", "wallet_requestPermissions", "standard:connect", "connect"})
READ_ONLY = re.compile(r"eth_(?!requestAccounts$|send|sign|decrypt$|getEncryptionPublicKey$)\w+|net_\w+|web3_\w+|wallet_get\w+")
CHAIN = frozenset({"wallet_switchEthereumChain", "wallet_addEthereumChain"})
SURFACES = ("ethereum", "solana", "eip6963", "wallet_standard")

# Hosts where a path names the publisher.
SHARED_HOSTS = frozenset({"sites.google.com", "docs.google.com", "drive.google.com", "script.google.com",
                          "console.firebase.google.com"})
# More pages that show no site of their own, matched as population.block_page matches BLOCK_PAGES.
EXTRA_BLOCK_PAGES = {
    name: re.compile(pattern)
    for name, pattern in {
        "hosting_default": r"fastpanel|站点创建成功|site is being set up",
        "takedown": r"takedown notice|lovable trust",
        "unused_domain": r"this domain is available to be registered|hasn't put up a website yet",
        "gate": r"security check before opening",
        "browser_error": r"can[’']t find the server",
    }.items()
}


def _window(t: float) -> str | None:
    return next((name for name, (lo, hi) in SPLITS.items() if lo <= t < hi), None)


def hash_split(task_id: str) -> str:
    n = int(hashlib.sha256(f"c6-split:{task_id}".encode()).hexdigest(), 16) % 100
    return "train" if n < 40 else "val" if n < 50 else "test"


def candidate_split(source: str, task_id: str, home_started_at: float | None) -> str | None:
    """The split a capture is a candidate for. For a benign task that is not a homepage, task_id and home_started_at
    are its homepage's. None when the time that decides it lies in no window or is unknown."""
    if source in LISTS:
        return hash_split(task_id)
    return None if home_started_at is None else _window(home_started_at)


def _utc(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def window_end(captures: pl.DataFrame, split: str = "test") -> tuple[float, list[str]]:
    """Where a split's window ends for captures outside a manifest, and why when that is before its nominal end.
    captures has label and started_at for every record, whatever its split. The window ends just after the last
    capture before the first stretch of over MAX_GAP_MS with none, the window's own edges included, or at the start of the
    first of its 24-hour days, counted from its start, that lacks a scam or a benign capture, whichever is earlier."""
    start, end = SPLITS[split]
    inside = captures.filter((pl.col("started_at") >= start) & (pl.col("started_at") < end)).sort("started_at")
    cut, why = end, []
    for a, b in pairwise([start, *inside["started_at"], end]):
        if b - a > MAX_GAP_MS:
            cut = a + 1 if a > start else start
            why.append(f"no capture from {_utc(a)} to {_utc(b)}")
            break
    for day in range(int(start), int(cut), DAY_MS):
        today = inside.filter((pl.col("started_at") >= day) & (pl.col("started_at") < day + DAY_MS))
        missing = [name for name, scam in [("scam", True), ("benign", False)]
                   if today.filter((pl.col("label") == "phish") == scam).is_empty()]
        if missing:
            cut = float(day)
            why.append(f"no {' or '.join(missing)} capture in the 24 hours from {_utc(day)}")
            break
    return cut, why


def assign(captures: pl.DataFrame, home_starts: dict[str, float], manifest: dict[str, str] | None = None,
           test_end: float | None = None, test_fixed: bool = False) -> pl.DataFrame:
    """captures with candidate, group, split, and drop. captures has task_id, label, source, kind, parent, started_at,
    and loaded_reg_domain, null for a capture without decision points; home_starts holds the start of each homepage. A
    benign capture's group joins it to its homepage, and homepages that load one registered domain, as U5's site
    groups do; a scam capture has no group. split is null exactly when drop names why: `late` by the protocol's late
    rules, `no_window` when no candidate decides the split, and with a manifest, `dev_group` for a new `test`
    candidate whose group holds a `train` or `val` capture of the manifest, and `not_in_manifest` for any other
    capture that would join `train` or `val`. A `test` capture outside the manifest that starts at or after test_end
    drops as `after_test_end`. With test_fixed the manifest holds every `test` capture too, so any other capture that
    would join `test` drops as `not_in_manifest`."""
    rows = captures.to_dicts()
    benign = []
    for r in rows:
        if r["label"] == "phish":
            r["candidate"] = candidate_split(r["source"], r["task_id"], r["started_at"])
            r["group"] = None
            continue
        home = r["started_at"] if r["parent"] is None else home_starts.get(r["parent"])
        r["candidate"] = candidate_split(r["source"], r["parent"] or r["task_id"], home)
        benign.append(r)
    site = pl.Series([r["parent"] or r["task_id"] for r in benign], dtype=pl.String)
    domain = pl.Series([r["loaded_reg_domain"] if r["kind"] == "home" else "" for r in benign], dtype=pl.String)
    component = groups.components([site, domain], (np.empty(0, np.int64), np.empty(0, np.int64)))
    names = groups._named(pl.Series([r["task_id"] for r in benign], dtype=pl.String), component, "site:")
    order = {name: i for i, name in enumerate(SPLITS)}
    earliest: dict[str, int] = {}
    for r, name in zip(benign, names):
        r["group"] = name
        if r["candidate"] is not None:
            earliest[name] = min(earliest.get(name, len(order)), order[r["candidate"]])
    dev_groups = {r["group"] for r in benign if manifest and manifest.get(r["task_id"]) in DEV}
    for r in rows:
        r["split"], r["drop"] = _split(r, earliest, dev_groups, manifest, test_end, test_fixed)
    return pl.DataFrame(rows, schema={**captures.schema, "candidate": pl.String, "group": pl.String, "split": pl.String,
                                      "drop": pl.String})


def _split(r: dict, earliest: dict[str, int], dev_groups: set[str], manifest: dict[str, str] | None,
           test_end: float | None, test_fixed: bool):
    if manifest is not None and r["task_id"] in manifest:
        return manifest[r["task_id"]], None
    if manifest is not None and r["group"] in dev_groups and r["candidate"] == "test":
        return None, "dev_group"
    if r["group"] is None:
        split = r["candidate"]
    else:
        split = list(SPLITS)[earliest[r["group"]]] if r["group"] in earliest else None
    if split is None:
        return None, "no_window"
    end = SPLITS["val"][1] if r["label"] == "benign" and r["source"] in LISTS else SPLITS[split][1]
    if r["started_at"] >= end:
        return None, "late"
    if split in HELD_OUT and test_end is not None and r["started_at"] >= test_end:
        return None, "after_test_end"
    if manifest is not None and (split in DEV or test_fixed):
        return None, "not_in_manifest"
    return split, None


def _method(e: dict) -> str | None:
    """A wallet request's method, or None when it is not a string. A page can write an event of any shape."""
    method = e.get("method")
    return method if isinstance(method, str) else None


def _sensitive(e: dict) -> str | None:
    if e.get("src") == "crawler" and e.get("type") in ("type", "download"):
        return e["type"]
    if timeline._is_page(e) and e["type"] == "wallet_request" and _method(e) in SIGNS:
        return "wallet"
    return None


def cutoff(record: dict) -> tuple[int, str]:
    """The index in `events` of the first sensitive action and its kind, `type`, `wallet`, or `download`, or else of
    the crawler's `end` event, or len(events) when it has none, with kind `end`."""
    events = record["events"]
    for i, e in enumerate(events):
        if kind := _sensitive(e):
            return i, kind
    end = timeline._crawler(record, "end")
    return (len(events) if end is None else end), "end"


def points(record: dict) -> list[Point]:
    """timeline.points with C6's cutoff: [loaded, last], or [] when the `loaded` snapshot has no HTML or comes after
    the cutoff."""
    events = record["events"]
    loaded = next((s for s in record["snapshots"] if s["trigger"] == "loaded"), None)
    loaded_stop = timeline._crawler(record, "snapshot", "loaded")
    cut, _ = cutoff(record)
    if loaded is None or not timeline._has_html(record, loaded) or loaded_stop is None or loaded_stop > cut:
        return []
    latest, latest_stop = loaded, loaded_stop
    for snap in record["snapshots"]:
        stop = timeline._crawler(record, "snapshot", snap["trigger"])
        if stop is not None and latest_stop < stop < cut and timeline._has_html(record, snap):
            latest, latest_stop = snap, stop
    t = events[cut]["t"] if cut < len(events) else latest["t"]
    return [Point("loaded", loaded_stop, loaded["t"], loaded), Point("last", cut, t, latest)]


def _request_class(e: dict) -> str:
    method = _method(e)
    if method is None:
        return "other"
    if method in CONNECTS:
        return "connect"
    if READ_ONLY.fullmatch(method):
        return "read"
    return "chain" if method in CHAIN else "other"


def _requests(kind: str):
    return lambda s: math.log1p(sum(_request_class(e) == kind for e in s.page["wallet_request"]))


WALLET = {
    **{f"wallet_probe_{surface}": (lambda s, surface=surface: any(e.get("surface") == surface
                                                                  for e in s.page["wallet_probe"]))
       for surface in SURFACES},
    **{f"wallet_{kind}": _requests(kind) for kind in ("connect", "read", "chain", "other")},
    "wallet_secret_fields": lambda s: sum(e.get("kind") == "wallet_secret" for e in s.page["credential_field"]),
}


def wallet_features(record: dict, stop: int) -> dict[str, float]:
    s = Seen.of(record, stop)
    return {name: float(f(s)) for name, f in WALLET.items()}


SCHEMA = pa.schema([
    *timeline.SCHEMA,
    ("cutoff_kind", pa.string()),
    ("holdings", pa.bool_()),
    ("task_host", pa.string()),
    ("loaded_host", pa.string()),
    ("kit_key", pa.string()),
    *((f"ev_{name}", pa.float32()) for name in WALLET),
])


def host(url: str) -> str:
    return views.url_host(views.page_url(url))


def kit_key(task_url: str) -> str:
    """The task's registered domain, or on a shared host, the host and the path that names the publisher: the first two
    segments on sites.google.com, and the whole path on the other shared hosts."""
    url = views.page_url(task_url)
    task_host = views.url_host(url)
    if task_host not in SHARED_HOSTS:
        return views.reg_domain(task_host) if task_host else ""
    try:
        path = urlsplit(url).path
    except ValueError:
        path = ""
    segments = [s for s in path.split("/") if s]
    return "/".join([task_host, *(segments[:2] if task_host == "sites.google.com" else segments)])


def holdings(record: dict) -> bool | None:
    """The stub wallet's holdings arm, or None for a record without one."""
    value = ((record.get("crawler") or {}).get("wallet") or {}).get("fake_holdings")
    return value if isinstance(value, bool) else None


def loaded_url(record: dict, loaded: Point) -> str:
    """The URL of the `loaded` point's StaticView, as timeline._view picks it, without parsing the HTML."""
    url = loaded.snapshot["url"]
    return views.page_url(url if timeline._web(url or "") else Seen.of(record, loaded.stop).url_at())


def without_preflights(record: dict) -> dict:
    return {**record, "requests": [q for q in record["requests"] if q.get("method") != "OPTIONS"]}


def replay(record: dict, split: str | None) -> list[dict]:
    """One SCHEMA row per decision point, as timeline.replay gives them, with C6's cutoff and columns, and the
    record's OPTIONS requests left out. split is the capture's final split."""
    record = without_preflights(record)
    task, started, events = record["task"], record["started_at"], record["events"]
    pts = points(record)
    if not pts:
        return []
    loaded, last = pts
    loaded_view = timeline._view(record, loaded)
    last_view = loaded_view if last.snapshot is loaded.snapshot else timeline._view(record, last)
    responses = [e for e in events[: loaded.stop] if e.get("src") == "crawler" and e.get("type") == "response"]
    cut, kind = cutoff(record)
    capture = {
        "task_id": task["task_id"],
        "cutoff_t": events[cut]["t"] - started if cut < len(events) else None,
        "source": task["source"],
        "kind": task["kind"],
        "site": task["parent"] or task["task_id"],
        "split": split,
        "outcome": record["outcome"],
        "pre_cutoff_inputs": sum(1 for e in events[:cut] if timeline._is_page(e) and e["type"] == "input"),
        "last_trigger": last.snapshot["trigger"],
        "loaded_status": responses[-1].get("status") if responses else None,
        "loaded_html_length": loaded_view["html_length"],
        "loaded_title": loaded_view["title"],
        "loaded_reg_domain": loaded_view["reg_domain"],
        "task_reg_domain": timeline._domain(views.page_url(task["url"])),
        "cutoff_kind": kind,
        "holdings": holdings(record),
        "task_host": host(task["url"]),
        "loaded_host": loaded_view["host"],
        "kit_key": kit_key(task["url"]),
    }
    return [
        {
            **capture,
            "point": p.name,
            "point_t": p.t - started,
            **view,
            "sha256": f"{task['task_id']}:{p.name}",
            **{f"ev_{name}": v for name, v in timeline.event_features(record, p.stop).items()},
            **{f"ev_{name}": v for name, v in wallet_features(record, p.stop).items()},
        }
        for p, view in [(loaded, loaded_view), (last, last_view)]
    ]


def _extra_block_page(title: str, text: str) -> str | None:
    heads = (title.lower(), text[: population.TEXT_HEAD].lower())
    return next((name for name, p in EXTRA_BLOCK_PAGES.items() if any(p.search(h) for h in heads)), None)


def drop_reason(loaded: dict, tranco: frozenset[str]) -> str | None:
    """population.drop_reason with C6's two additions: `shared_host`, right after `tranco_redirect`, when a task on a
    shared host loads a page on another host, and the EXTRA_BLOCK_PAGES patterns after U5's own."""
    reason = population.drop_reason(loaded, tranco)
    if reason in ("notfound", "status", "tranco_redirect"):
        return reason
    if loaded["task_host"] in SHARED_HOSTS and loaded["loaded_host"] != loaded["task_host"]:
        return "shared_host"
    if reason is None and (name := _extra_block_page(loaded["title"], loaded["text"])):
        return f"block:{name}"
    return reason
