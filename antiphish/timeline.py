"""Capture record to decision-point rows for U5 (docs/PLAN.md, U5, Protocol). Pure functions over one record dict.

Each capture has two decision points, `loaded` and `last`, or none when its `loaded` snapshot has no HTML. The cutoff
is the crawler's first `type` event in arrival order, or its `end` event when it typed nothing. `loaded` reads the
`loaded` snapshot. `last` reads the latest snapshot taken before the cutoff, which `last_trigger` names.

Events arrive out of time order, and a snapshot's HTML is read after its crawler `snapshot` event. So a point's
information set is a prefix of the record's `events` list: everything that arrived before the point's `snapshot`
event, or before the cutoff for `last`. A request counts when it started before that event's time.

What event features never read, and why:
- Events that arrived after the point's marker: the extension would not have seen them yet.
- Page `focus` and `input` events: the crawler's click and typing cause them.
- Crawler events, except the registered domains of `nav` events: they record the crawler's own steps and timing.
- Crawler `response` statuses: the crawler's not-found tasks are made to return 404, so status stands in for `kind`.
- Absolute timestamps: they place a capture in its split and in the feeds' timing; times are offsets from the
  capture's first page `doc_start`.
- Request URL paths and query strings: they carry the not-found tasks' generated paths; only a request's registered
  domain, resource type, and method count.
- Request `status` and the record's `response`: the crawler fills a status in when the response arrives, without a
  time, and `response` is the last main-frame response, so both can come from after the point.
- The outcome and the `end` event: they say how the capture ended, after every point.
- The task's kind, source, and rank: they record where the label came from.

Row columns that are not model inputs: the ids and times `task_id`, `point`, `point_t`, `cutoff_t`, `site`, and
`split`; `source`, `kind`, and `outcome`, for slicing and filtering; the audit columns `pre_cutoff_inputs`,
`last_trigger`, `loaded_status`, `loaded_html_length`, and `loaded_title`; and `loaded_reg_domain` and
`task_reg_domain`, for grouping. StaticView's `url`, `host`, and `reg_domain` feed the stage-1 score only, because
capture-fit models may not read URL text.

Page events come from the page's main world, so a page can forge them. Malformed ones are dropped.
"""

import bisect
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from typing import NamedTuple

import pyarrow as pa

from antiphish import views


def _ms(utc: str) -> float:
    return datetime.fromisoformat(utc).replace(tzinfo=UTC).timestamp() * 1000


# Start inclusive, end exclusive. A benign task takes its homepage's split, and a capture that starts after its
# split's window ends is dropped.
SPLITS = {
    name: (_ms(start), _ms(end))
    for name, start, end in [
        ("train", "2026-11-21 08:41:29", "2026-11-26 08:41:29"),
        ("val", "2026-11-26 08:41:29", "2026-11-28 08:41:29"),
        ("test", "2026-11-28 08:41:29", "2026-12-05 08:41:29"),
        ("test2", "2026-12-05 08:41:29", "2026-12-12 08:41:29"),
    ]
}
HELD_OUT = frozenset({"test", "test2"})  # the splits a script scores only with --allow-test

# capture/instrument.js's APIS registry by category; tests/test_timeline.py checks it against that file.
API_CATEGORIES = {
    "code": ("eval", "Function", "setTimeout", "setInterval", "document.write", "document.writeln", "atob"),
    "storage": ("document.cookie.get", "document.cookie.set", "Storage.getItem", "Storage.setItem", "indexedDB.open"),
    "device": ("geolocation.getCurrentPosition", "geolocation.watchPosition", "getUserMedia",
               "Notification.requestPermission", "permissions.query"),
    "fingerprint": ("canvas.toDataURL", "canvas.toBlob", "canvas.getImageData", "webgl.getParameter",
                    "webgl2.getParameter", "navigator.userAgent", "navigator.plugins", "navigator.webdriver"),
    "network": ("fetch", "XMLHttpRequest.open", "XMLHttpRequest.send", "sendBeacon", "WebSocket",
                "serviceWorker.register", "form.submit", "window.open"),
    "clipboard": ("clipboard.writeText", "clipboard.readText", "execCommand"),
    "history": ("history.pushState", "history.replaceState"),
    "worker": ("Worker", "SharedWorker", "WebAssembly.instantiate", "WebAssembly.instantiateStreaming",
               "WebAssembly.compile"),
    "listener": ("addEventListener",),
}
_CATEGORY = {api: category for category, apis in API_CATEGORIES.items() for api in apis}
# Playwright resource types; the rare ones (eventsource, manifest, texttrack, ...) count as other.
REQUEST_TYPES = ("document", "script", "stylesheet", "image", "font", "media", "xhr", "fetch", "ping", "websocket",
                 "other")
MUTATION_FIELDS = ("added", "removed", "attributes", "forms", "inputs", "iframes", "scripts")
FIELD_KINDS = ("password", "identifier", "otp", "card")
CRAWLER_CAUSED = ("focus", "input")


def split_of(home_started_at: float) -> str | None:
    return next((name for name, (lo, hi) in SPLITS.items() if lo <= home_started_at < hi), None)


class Point(NamedTuple):
    name: str  # "loaded" or "last"
    stop: int  # the information set is events[:stop]
    t: float  # epoch ms, for reporting only
    snapshot: dict  # whose HTML and URL the point reads


def _crawler(record: dict, type: str, trigger: str | None = None) -> int | None:
    """Index of the first crawler event of this type (and snapshot trigger) in `events`."""
    for i, e in enumerate(record["events"]):
        if e.get("src") == "crawler" and e.get("type") == type and (trigger is None or e.get("trigger") == trigger):
            return i
    return None


def _cutoff_index(record: dict) -> int:
    for type in ("type", "end"):
        if (i := _crawler(record, type)) is not None:
            return i
    return len(record["events"])


def _is_page(e: dict) -> bool:
    return (e.get("src") == "page" and isinstance(e.get("t"), int | float) and isinstance(e.get("type"), str)
            and isinstance(e.get("doc"), str))


def cutoff(record: dict) -> float | None:
    """The time of the first credential keystroke, the crawler's first `type` event, or else of its `end` event."""
    i = _cutoff_index(record)
    return record["events"][i]["t"] if i < len(record["events"]) else None


def pre_cutoff_inputs(record: dict) -> int:
    """Page `input` events that arrived before the cutoff."""
    return sum(1 for e in record["events"][: _cutoff_index(record)] if _is_page(e) and e["type"] == "input")


def _has_html(record: dict, snap: dict) -> bool:
    return snap["html_sha256"] in record["html"]


def points(record: dict) -> list[Point]:
    """[loaded, last], or [] when the `loaded` snapshot has no HTML."""
    loaded = next((s for s in record["snapshots"] if s["trigger"] == "loaded"), None)
    loaded_stop = _crawler(record, "snapshot", "loaded")
    cut = _cutoff_index(record)
    if loaded is None or not _has_html(record, loaded) or loaded_stop is None or loaded_stop > cut:
        return []
    latest, latest_stop = loaded, loaded_stop
    for snap in record["snapshots"]:
        stop = _crawler(record, "snapshot", snap["trigger"])
        if stop is not None and latest_stop < stop < cut and _has_html(record, snap):
            latest, latest_stop = snap, stop
    t = cutoff(record)
    return [Point("loaded", loaded_stop, loaded["t"], loaded),
            Point("last", cut, latest["t"] if t is None else t, latest)]


def _web(url: str) -> bool:
    return url.startswith(("http://", "https://"))


def _domain(url: str) -> str:
    host = views.url_host(url)
    return views.reg_domain(host) if host else ""


def _number(x) -> float:
    return float(x) if isinstance(x, int | float) and not isinstance(x, bool) else 0.0


@dataclass
class Seen:
    """What an extension has seen of a capture: the page events and crawler `nav` events of one prefix of `events`,
    and the requests that started before it ended."""

    task_url: str
    page: dict[str, list[dict]]
    navigations: list[dict]
    requests: list[dict]

    @classmethod
    def of(cls, record: dict, stop: int) -> "Seen":
        events = record["events"][:stop]
        horizon = record["events"][stop]["t"] if stop < len(record["events"]) else math.inf
        page = defaultdict(list)
        for e in events:
            if _is_page(e) and e["type"] not in CRAWLER_CAUSED:
                page[e["type"]].append(e)
        return cls(
            task_url=record["task"]["url"],
            page=page,
            navigations=[e for e in events if e.get("src") == "crawler" and e.get("type") == "nav"],
            requests=[q for q in record["requests"] if q["t"] < horizon],
        )

    def url_at(self, t: float = math.inf) -> str:
        """The main frame's web URL at crawler time t. Error and blank pages keep the URL before them."""
        times = [n["t"] for n in self.navigations]
        for n in reversed(self.navigations[: bisect.bisect_right(times, t)]):
            if _web(n["url"]):
                return n["url"]
        return self.task_url

    @cached_property
    def request_types(self) -> Counter:
        return Counter(q["type"] if q["type"] in REQUEST_TYPES else "other" for q in self.requests)

    @cached_property
    def parties(self) -> Counter:
        """Web requests by whether their registered domain is the main frame's when they started."""
        out = Counter()
        for q in self.requests:
            if domain := _domain(q["url"]):
                out["first" if domain == _domain(self.url_at(q["t"])) else "third"] += 1
        return out

    @cached_property
    def calls(self) -> Counter:
        """Calls per API category, summed over documents from each one's latest `counts` event. A name with `:` is a
        sub-count of the API before it, so it is skipped."""
        latest = {e["doc"]: e["counts"] for e in self.page["counts"] if isinstance(e.get("counts"), dict)}
        out = Counter()
        for counts in latest.values():
            for api, n in counts.items():
                if api in _CATEGORY:
                    out[_CATEGORY[api]] += _number(n)
        return out

    @cached_property
    def first_categories(self) -> set[str]:
        return {_CATEGORY.get(str(e.get("api")).split(":")[0]) for e in self.page["api_first"]}

    def since_first_doc(self, type: str) -> float:
        """Page-clock ms from the capture's first `doc_start` to the current top document's first `type` event, NaN
        before it."""
        starts = self.page["doc_start"]
        top = next((e for e in reversed(starts) if e.get("top") is True), None)
        hit = top and next((e for e in self.page[type] if e["doc"] == top["doc"]), None)
        return hit["t"] - starts[0]["t"] if hit else math.nan


def _count(type: str, keep=lambda e: True):
    return lambda s: sum(1 for e in s.page[type] if keep(e))


FEATURES = {
    "docs": _count("doc_start"),
    "docs_top": _count("doc_start", lambda e: e.get("top") is True),
    "nav_domains": lambda s: len({_domain(n["url"]) for n in s.navigations if _web(n["url"])}),
    "offsite": lambda s: _domain(s.url_at()) != _domain(s.task_url),
    "requests": lambda s: len(s.requests),
    **{f"req_{k}": (lambda s, k=k: s.request_types[k]) for k in REQUEST_TYPES},
    "req_post": lambda s: sum(q["method"] == "POST" for q in s.requests),
    "req_first_party": lambda s: s.parties["first"],
    "req_third_party": lambda s: s.parties["third"],
    **{f"api_{c}": (lambda s, c=c: c in s.first_categories) for c in API_CATEGORIES},
    **{f"calls_{c}": (lambda s, c=c: math.log1p(s.calls[c])) for c in API_CATEGORIES},
    **{f"mut_{f}": (lambda s, f=f: sum(_number(e.get(f)) for e in s.page["mutations"])) for f in MUTATION_FIELDS},
    **{f"cred_{k}": _count("credential_field", lambda e, k=k: e.get("kind") == k) for k in FIELD_KINDS},
    **{f"cred_{v}": _count("credential_field", lambda e, v=v: e.get("via") == v) for v in ("parse", "mutation")},
    "cred_visible": lambda s: len({(e["doc"], str(e.get("path"))) for e in s.page["credential_field"]
                                   if e.get("visible") is True}),
    "submit": _count("submit"),
    "ms_dom_ready": lambda s: s.since_first_doc("dom_ready"),
    "ms_load": lambda s: s.since_first_doc("load"),
}


def event_features(record: dict, stop: int) -> dict[str, float]:
    """FEATURES over the information set events[:stop], as a point's `stop` gives it."""
    s = Seen.of(record, stop)
    return {name: float(f(s)) for name, f in FEATURES.items()}


SCHEMA = pa.schema(
    [
        ("task_id", pa.string()),
        ("point", pa.string()),
        ("point_t", pa.float64()),
        ("cutoff_t", pa.float64()),
        ("y", pa.int8()),
        ("source", pa.string()),
        ("kind", pa.string()),
        ("site", pa.string()),
        ("split", pa.string()),
        ("outcome", pa.string()),
        ("pre_cutoff_inputs", pa.int32()),
        ("last_trigger", pa.string()),
        ("loaded_status", pa.int32()),
        ("loaded_html_length", pa.int32()),
        ("loaded_title", pa.string()),
        ("loaded_reg_domain", pa.string()),
        ("task_reg_domain", pa.string()),
        *(f for f in views.SCHEMA if f.name != "y"),
        *((f"ev_{name}", pa.float32()) for name in FEATURES),
    ]
)


def _view(record: dict, point: Point) -> dict:
    """The StaticView of a point's snapshot. A snapshot URL that is not a web page (`about:blank`,
    `chrome-error://`) gives way to the main frame's last web URL before the snapshot, then the task's."""
    snap, task = point.snapshot, record["task"]
    url = snap["url"] if _web(snap["url"] or "") else Seen.of(record, point.stop).url_at()
    return views.static_view({
        "sha256": f"{task['task_id']}:{point.name}",
        "url": url,
        "html": record["html"][snap["html_sha256"]],
        "label": task["label"],
        "target": task.get("target"),
        "date": datetime.fromtimestamp(record["started_at"] / 1000, UTC).date(),
    })


def replay(record: dict, home_started_at: float) -> list[dict]:
    """One SCHEMA row per decision point. `home_started_at` is the start of the capture whose split this one takes:
    its own for a phish or a homepage, its homepage's for another benign task."""
    task, started = record["task"], record["started_at"]
    pts = points(record)
    if not pts:
        return []
    loaded, last = pts
    loaded_view = _view(record, loaded)
    last_view = loaded_view if last.snapshot is loaded.snapshot else _view(record, last)
    before = record["events"][: loaded.stop]
    responses = [e for e in before if e.get("src") == "crawler" and e.get("type") == "response"]
    cut = cutoff(record)
    capture = {
        "task_id": task["task_id"],
        "cutoff_t": None if cut is None else cut - started,
        "source": task["source"],
        "kind": task["kind"],
        "site": task["parent"] or task["task_id"],
        "split": split_of(home_started_at),
        "outcome": record["outcome"],
        "pre_cutoff_inputs": pre_cutoff_inputs(record),
        "last_trigger": last.snapshot["trigger"],
        "loaded_status": responses[-1].get("status") if responses else None,
        "loaded_html_length": loaded_view["html_length"],
        "loaded_title": loaded_view["title"],
        "loaded_reg_domain": loaded_view["reg_domain"],
        "task_reg_domain": _domain(views.page_url(task["url"])),
    }
    return [
        {
            **capture,
            "point": p.name,
            "point_t": p.t - started,
            **view,
            "sha256": f"{task['task_id']}:{p.name}",
            **{f"ev_{name}": v for name, v in event_features(record, p.stop).items()},
        }
        for p, view in [(loaded, loaded_view), (last, last_view)]
    ]
