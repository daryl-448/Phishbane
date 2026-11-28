"""Load one task in a fresh browser context and follow capture protocol version 2: DESIGN.md "Live capture", and
"Crypto scams", "Crawler"."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import signal
import string
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

from . import wallet
from .feeds import MAX_URL, atomic_write
from .taskdb import Task

ROOT = Path(__file__).resolve().parent.parent
INSTRUMENT = (ROOT / "instrument.js").read_text()
PREFIX = "__antiphish:"
# Crawler only: forwards the instrument's CustomEvents to Python through a saved console.debug. A Playwright binding
# would not do: Playwright returns each binding result by calling the page's global eval, which the instrument counts.
# The extension's content script listens for the same CustomEvent instead.
FORWARDER = f"""(() => {{ try {{
  const k = Symbol.for('__antiphishForward');
  if (window[k]) return;
  Object.defineProperty(window, k, {{ value: 1 }});
  const apply = Reflect.apply, debug = console.debug, c = console;
  window.addEventListener('__antiphish', (e) => {{ try {{ apply(debug, c, ['{PREFIX}' + e.detail]); }} catch (_) {{}} }}, true);
}} catch (_) {{}} }})();
"""
VIEWPORT = {"width": 1280, "height": 800}
NAV_S = 30
LOAD_S = 15
CAPTURE_S = 90
WATCHDOG_GRACE_S = 20
MAX_REQUESTS = 1000
MAX_EVENTS = 20_000
MAX_DETAIL = 1 << 16
RESPONSE_HEADERS = (
    "content-type", "content-length", "content-security-policy", "cache-control", "date", "last-modified",
    "location", "server", "strict-transport-security", "x-frame-options", "x-powered-by",
)
TYPED_MARK = "[typed]"
# Text a record can gain after typing that no page wrote: what the instrument, the stub, and this module write, and
# Playwright's resource types and HTTP methods. A typed value avoids it, so scrubbing the value never rewrites them.
VOCABULARY = "\n".join([
    INSTRUMENT, wallet.STUB, Path(__file__).read_text(),
    "document stylesheet image media font script texttrack xhr fetch prefetch eventsource websocket manifest "
    "signedexchange ping cspviolationreport preflight other GET HEAD POST PUT DELETE OPTIONS PATCH",
])

# The connect step: accessible names of a control that connects a wallet, of a wallet in a connect dialog, and of a
# control that claims or mints. Playwright runs them as JavaScript patterns.
CONNECT_NAME = re.compile(
    r"^\s*connect\s*$|connect\s+(?:to\s+)?(?:your\s+|a\s+|the\s+)?wallets?"
    r"|connect\s+(?:to\s+)?(?:metamask|phantom|trust\s*wallet|walletconnect)|wallet\s*-?\s*connect",
    re.I,
)
WALLET_NAME = re.compile(r"\b(?:metamask|phantom|browser\s+wallet|injected|detected)\b", re.I)
CLAIM_NAME = re.compile(r"\b(?:claim|mint)", re.I)
CONNECTS = frozenset({"eth_requestAccounts", "wallet_requestPermissions", "standard:connect", "connect"})
# Whether a control submits a form, which the crawler never does, and the text it shows.
CONTROL = """(e) => [!!e.form && (e.type === 'submit' || e.type === 'image'),
  (e.innerText || e.value || e.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim().slice(0, 200)]"""


class Abandoned(Exception):
    """The service is stopping; the task goes back to the queue."""


class _Deadline(Exception):
    pass


def now_ms() -> float:
    return round(time.time() * 1000, 1)


class Browser:
    """One Playwright driver and one Chromium process. The service replaces it after a crash and every 50 captures."""

    def __init__(self):
        self._pw = sync_playwright().start()
        self._marker = f"--antiphish-browser={uuid.uuid4().hex}"
        try:
            self._browser = self._pw.chromium.launch(
                channel="chromium",
                chromium_sandbox=os.environ.get("LIVECAPTURE_SANDBOX", "1") != "0",
                args=[self._marker, "--disable-blink-features=AutomationControlled"],
            )
        except BaseException:
            self._pw.stop()
            raise
        self.dead = False
        self._browser.on("disconnected", lambda _: setattr(self, "dead", True))
        self.version = self._browser.version
        cdp = self._browser.new_browser_cdp_session()
        self.user_agent = cdp.send("Browser.getVersion")["userAgent"].replace("HeadlessChrome", "Chrome")
        cdp.detach()
        self.captures = 0

    def new_context(self):
        return self._browser.new_context(
            viewport=VIEWPORT, locale="en-US", user_agent=self.user_agent, accept_downloads=False
        )

    def kill(self) -> None:
        """SIGKILL the browser process from any thread. A hung renderer then fails the pending call."""
        marker = self._marker.encode()
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            try:
                if marker in (proc / "cmdline").read_bytes():
                    os.kill(int(proc.name), signal.SIGKILL)
            except OSError:
                pass

    def close(self) -> None:
        for step in (self._browser.close, self._pw.stop):
            try:
                step()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Session:
    """A fresh context with a fresh stub wallet and the instrument installed. Records events, requests, navigations,
    and downloads in arrival order."""

    def __init__(self, browser: Browser, *, fake_holdings: bool = False):
        self.events: list[dict] = []
        self.requests: list[dict] = []
        self.navigations: list[dict] = []
        self.response: dict | None = None
        self.crashed = False
        self._request_index: dict = {}
        self.context = browser.new_context()
        # One key per context, so every frame and page of the capture sees one address.
        self.wallet = wallet.new_wallet()
        self.context.add_init_script(FORWARDER + wallet.stub_script(self.wallet, fake_holdings=fake_holdings) + INSTRUMENT)
        self.context.on("request", self._on_request)
        self.context.on("response", self._on_response)
        self.context.on("page", lambda page: page.on("download", self._on_download))
        self.page = self.context.new_page()
        self.page.on("console", self._on_console)
        self.page.on("crash", lambda _: setattr(self, "crashed", True))
        self.page.on("framenavigated", self._on_navigated)

    def _on_console(self, message) -> None:
        text = message.text
        if not text.startswith(PREFIX) or len(text) > MAX_DETAIL or len(self.events) >= MAX_EVENTS:
            return
        try:
            event = json.loads(text[len(PREFIX):])
        except ValueError:
            return
        if isinstance(event, dict) and event.get("src") in ("page", "stub"):
            self.events.append(event)

    def _on_download(self, download) -> None:
        """The context refuses the file; Playwright still reports that the page started it."""
        name = download.suggested_filename
        self.crawler("download", url=download.url[:MAX_URL], filename=name, extension=PurePosixPath(name).suffix[1:].lower())

    def _on_request(self, request) -> None:
        if len(self.requests) < MAX_REQUESTS:
            self._request_index[request] = len(self.requests)
            self.requests.append(
                {"t": now_ms(), "url": request.url[:MAX_URL], "method": request.method, "type": request.resource_type, "status": None}
            )

    def _on_response(self, response) -> None:
        i = self._request_index.get(response.request)
        if i is not None:
            self.requests[i]["status"] = response.status
        try:
            main = response.frame == self.page.main_frame and response.request.is_navigation_request()
        except PlaywrightError:  # service worker responses have no frame
            return
        if main:
            headers = response.headers
            self.response = {
                "status": response.status,
                "url": response.url[:MAX_URL],
                "headers": {h: headers[h] for h in RESPONSE_HEADERS if h in headers},
            }
            self.crawler("response", status=response.status, url=response.url[:MAX_URL])

    def _on_navigated(self, frame) -> None:
        if frame == self.page.main_frame:
            event = self.crawler("nav", url=frame.url[:MAX_URL])
            self.navigations.append({"t": event["t"], "url": event["url"]})

    def crawler(self, type: str, **fields) -> dict:
        event = {"t": now_ms(), "src": "crawler", "doc": None, "type": type, **fields}
        self.events.append(event)
        return event

    def page_events(self, type: str) -> list[dict]:
        return [e for e in self.events if e.get("src") == "page" and e.get("type") == type]

    def current_docs(self) -> dict[str, list]:
        """doc id -> the frames that may hold it. The newest top document is the main frame's. A frame document
        matches the frames whose URL, without fragment, is its doc_start URL."""
        main = self.page.main_frame
        frames: dict[str, list] = {}
        for f in self.page.frames:
            if f != main:
                frames.setdefault(_defrag(f.url), []).append(f)
        out, top = {}, None
        for e in self.page_events("doc_start"):
            if e.get("top") is True:
                top = e.get("doc")
            elif _defrag(str(e.get("url"))) in frames:
                out[e.get("doc")] = frames[_defrag(str(e.get("url")))]
        if top is not None:
            out[top] = [main]
        return out

    def close(self) -> None:
        try:
            self.context.close()
        except PlaywrightError:
            pass


def _defrag(url: str) -> str:
    return url.partition("#")[0]


FIELD_ORDER = {"wallet_secret": 0, "identifier": 1}


def pick_fields(events: list[dict], live_docs) -> list[dict]:
    """Visible credential fields in live documents, in click order: wallet secrets, then identifiers, then the other
    kinds; within each, the top document first, then the order the fields were reported."""
    top = {e.get("doc"): e.get("top") is True for e in events if e.get("src") == "page" and e.get("type") == "doc_start"}
    latest: dict[tuple, dict] = {}
    for e in events:
        if e.get("src") == "page" and e.get("type") == "credential_field" and isinstance(e.get("path"), str):
            latest[(e.get("doc"), e["path"])] = e
    fields = [e for e in latest.values() if e.get("visible") is True and e.get("doc") in live_docs]
    return sorted(fields, key=lambda e: (FIELD_ORDER.get(e.get("kind"), 2), not top.get(e.get("doc"), False)))


def unmatched_stub_calls(events: list[dict]) -> list[dict]:
    """Stub calls with no wallet_request of the same top and method, counted as multisets: paths the hook missed.
    A page event's top is its document's doc_start top."""
    top = {e.get("doc"): e.get("top") for e in events if e.get("src") == "page" and e.get("type") == "doc_start"}
    hooked = Counter(
        (top.get(e.get("doc")), e.get("method")) for e in events if e.get("src") == "page" and e.get("type") == "wallet_request"
    )
    missed = []
    for e in events:
        if e.get("src") == "stub" and e.get("type") == "stub_call":
            key = (e.get("top"), e.get("method"))
            if hooked[key]:
                hooked[key] -= 1
            else:
                missed.append(e)
    return missed


def _selectors(field_event: dict) -> list[str]:
    """The reported path, then the field's id, then its name. Pages insert nodes after the report, which can leave
    the path pointing at another element or at none."""
    tag = "textarea" if field_event.get("input_type") == "textarea" else "input"
    out = ["css=" + field_event["path"]]
    for attr in ("id", "name"):
        if field_event.get(attr):
            out.append(f"css={tag}[{attr}={json.dumps(field_event[attr])}]")
    return out


def synthetic(kind: str, input_type: str | None, rng: random.Random) -> str:
    if kind == "identifier":
        if input_type in ("tel", "number"):
            return "".join(rng.choice(string.digits) for _ in range(10))
        return "".join(rng.choice(string.ascii_lowercase) for _ in range(10)) + "@example.com"
    if kind == "password":
        return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(12))
    if kind == "otp":
        return "".join(rng.choice(string.digits) for _ in range(6))
    return "4111111111111111"


def _prefix_len(value: str) -> int:
    """The shortest prefix of a typed value that the scrubber replaces: the whole value when it is all digits."""
    return len(value) if value.isdigit() else min(6, len(value))


def _prefixes(value: str, n: int) -> str:
    """A pattern for each prefix of value of n or more characters, longest first."""
    return re.escape(value[:n]) + "".join("(?:" + re.escape(c) for c in value[n:]) + ")?" * (len(value) - n)


def _scrubber(typed: list[tuple[str, str | None]]):
    """Replace what the crawler typed, so that the record never holds it, even when the page echoes or sends it.
    `typed` holds (value, secret) pairs, secret being a wallet_secret field's `phrase` or `key`, else None. A phrase
    goes word by word, each word's prefixes of 4 or more letters in any case. A key goes by its prefixes of 6 or more
    digits in any case. Any other value goes by itself, its percent-encoding, and its prefixes of 6 or more
    characters unless it is all digits."""
    patterns = []
    for value, secret in typed:
        if secret == "phrase":
            patterns += ["(?i:" + _prefixes(w, 4) + ")" for w in value.split()]
            continue
        pattern = _prefixes(value, _prefix_len(value))
        patterns.append("(?i:" + pattern + ")" if secret == "key" else pattern)
        if quote(value, safe="") != value:
            patterns.append(re.escape(quote(value, safe="")))
    rx = re.compile("|".join(sorted(patterns, key=len, reverse=True)))

    def scrub(x):
        if isinstance(x, str):
            return rx.sub(TYPED_MARK, x)
        if isinstance(x, list):
            return [scrub(v) for v in x]
        if isinstance(x, dict):
            return {k: scrub(v) for k, v in x.items()}
        return x

    return scrub


def _message(e: BaseException) -> str:
    return (str(e).strip().splitlines() or [type(e).__name__])[0][:500]


@dataclass
class Capture:
    record: dict
    screenshots: dict[str, bytes] = field(default_factory=dict)

    @property
    def outcome(self) -> str:
        return self.record["outcome"]

    def snapshot_html(self, trigger: str) -> tuple[str, str] | None:
        """(url, html) of the snapshot with this trigger."""
        for s in self.record["snapshots"]:
            if s["trigger"] == trigger and s["html_sha256"]:
                return s["url"], self.record["html"][s["html_sha256"]]
        return None


class _Protocol:
    def __init__(self, browser: Browser, task: Task, stop, rng: random.Random, head: dict, fake_holdings: bool):
        self.task, self.stop, self.rng, self.head = task, stop, rng, head
        self.deadline = time.monotonic() + CAPTURE_S
        self.s = Session(browser, fake_holdings=fake_holdings)
        self.page = self.s.page
        self.snapshots: list[dict] = []
        self.screenshots: dict[str, bytes] = {}
        self.typed: list[tuple[str, str | None]] = []  # (value, secret), as _scrubber takes them

    def left(self, seconds: float, until: float | None = None) -> float:
        """Milliseconds a step may take, capped by the capture deadline."""
        now = time.monotonic()
        if now >= self.deadline:
            raise _Deadline(f"capture passed {CAPTURE_S} s")
        end = min(self.deadline, until) if until else self.deadline
        return max(1.0, min(seconds, end - now) * 1000)

    def wait(self, seconds: float) -> None:
        if self.stop():
            raise Abandoned
        self.page.wait_for_timeout(self.left(seconds))

    def snapshot(self, trigger: str, screenshot: bool = False) -> None:
        if self.stop():
            raise Abandoned
        event = self.s.crawler("snapshot", trigger=trigger)
        try:
            html = self.page.content()
        except PlaywrightError:
            self.page.wait_for_timeout(self.left(0.5))
            try:
                html = self.page.content()
            except PlaywrightError as e:
                html, event["error"] = None, _message(e)
        name = None
        if screenshot:
            try:
                self.screenshots[trigger] = self.page.screenshot(type="jpeg", quality=50, timeout=self.left(10))
                name = f"{self.task.task_id}-{trigger}.jpg"
            except PlaywrightError as e:
                event["error"] = _message(e)
        self.snapshots.append({"t": event["t"], "trigger": trigger, "url": self.page.url[:MAX_URL], "html": html, "screenshot": name})

    def run(self) -> tuple[str, str | None]:
        page, s = self.page, self.s
        # 2. Load, wait for load at most 15 s after DOMContentLoaded, then 3 s more.
        s.crawler("goto", url=self.task.url[:MAX_URL])
        nav_end = time.monotonic() + NAV_S
        try:
            page.goto(self.task.url, wait_until="commit", timeout=self.left(NAV_S, nav_end))
            page.wait_for_load_state("domcontentloaded", timeout=self.left(NAV_S, nav_end))
        except PlaywrightTimeout as e:
            return "timeout", _message(e)
        except PlaywrightError as e:
            if s.crashed:
                raise
            return "nav_error", _message(e)
        try:
            page.wait_for_load_state("load", timeout=self.left(LOAD_S))
            loaded = True
        except PlaywrightTimeout:
            loaded = False
        self.wait(3)
        s.crawler("settled", load=loaded)
        self.snapshot("loaded", screenshot=True)
        mark = len(s.events)
        # 4. Mouse across the page, scroll down 400 px and back.
        s.crawler("mouse", action="move", points=[[100, 100], [1180, 700], [640, 400]])
        page.mouse.move(100, 100)
        page.mouse.move(1180, 700, steps=12)
        page.mouse.move(640, 400, steps=6)
        s.crawler("mouse", action="wheel", dy=400)
        page.mouse.wheel(0, 400)
        self.wait(0.3)
        s.crawler("mouse", action="wheel", dy=-400)
        page.mouse.wheel(0, -400)
        self.wait(1)
        if any(e.get("type") == "credential_field" and e.get("visible") is True for e in s.events[mark:] if e.get("src") == "page"):
            self.snapshot("credential")
        # 5. Click the first visible credential field.
        target = self.click()
        if target is not None:
            self.wait(1)
            self.snapshot("focus", screenshot=True)
            # 6. Type a synthetic value of the field's kind.
            self.type(target)
            self.wait(2)
            self.snapshot("typed")
        else:
            self.connect()
        # 7. Let the last counts event arrive.
        self.wait(1)
        return "loaded", None

    def connect(self) -> None:
        """The connect step: a control that names connecting a wallet, then a wallet choice if the stub did not
        connect, then, once the stub connected, a control that names claiming or minting."""
        mark = len(self.s.events)
        if self.press("connect", CONNECT_NAME, 2):
            if not self.connected(mark):
                self.press("wallet", WALLET_NAME, 2)
            self.snapshot("connect", screenshot=True)
        if self.connected(0) and self.press("claim", CLAIM_NAME, 3):
            self.snapshot("claim", screenshot=True)

    def connected(self, since: int) -> bool:
        """Whether the stub answered a connection request after event `since`."""
        return any(
            e.get("src") == "stub" and e.get("type") == "stub_call" and e.get("answer") == "result" and e.get("method") in CONNECTS
            for e in self.s.events[since:]
        )

    def press(self, step: str, name: re.Pattern, seconds: float) -> bool:
        """Click the first visible button or link whose accessible name matches, then wait. False when none does."""
        found = self.control(name)
        if found is None:
            return False
        frame, element, text = found
        event = self.s.crawler("wallet_click", step=step, text=text, frame=frame.url[:MAX_URL])
        try:
            element.click(timeout=self.left(3))
        except PlaywrightError as e:
            event["error"] = _message(e)
        self.wait(seconds)
        return True

    def control(self, name: re.Pattern):
        """(frame, element, text) of the first visible button or link with a matching name that submits no form, the
        top document first, then the frames in page order."""
        for frame in self.page.frames:
            try:
                controls = frame.get_by_role("button", name=name).or_(frame.get_by_role("link", name=name))
                for element in controls.filter(visible=True).element_handles():
                    submits, text = element.evaluate(CONTROL)
                    if not submits:
                        return frame, element, text
            except PlaywrightError:
                continue  # the frame detached
        return None

    def click(self) -> dict | None:
        docs = self.s.current_docs()
        for field_event in pick_fields(self.s.events, docs)[:3]:
            found = next(
                ((f, sel) for sel in _selectors(field_event) for f in docs[field_event["doc"]] if f.locator(sel).count() == 1),
                None,
            )
            event = self.s.crawler(
                "click", path=field_event["path"], kind=field_event["kind"], field_doc=field_event["doc"],
                frame=found[0].url[:MAX_URL] if found else None, selector=found[1] if found else None,
            )
            if found is None:
                event["error"] = "field not found"
                continue
            try:
                found[0].locator(found[1]).click(timeout=self.left(3))
                return field_event
            except PlaywrightError as e:
                event["error"] = _message(e)
        return None

    def seen(self) -> str:
        """The record's text so far, and the vocabulary it can gain. A typed value avoids what the scrubber would
        match in it, so the scrubber rewrites only what the page echoes or sends after typing."""
        so_far = [
            self.head, self.s.wallet.evm, self.s.wallet.solana, self.s.response, self.s.navigations, self.s.requests,
            self.s.events, self.snapshots,
        ]
        return json.dumps(so_far, ensure_ascii=False) + "\n" + VOCABULARY

    def type(self, field_event: dict) -> None:
        kind, seen = field_event["kind"], self.seen()
        secret = ("key" if field_event.get("secret") == "key" else "phrase") if kind == "wallet_secret" else None
        if secret == "key":
            value = wallet.private_key_hex(self.rng, seen)
        elif secret == "phrase":
            value = wallet.phrase(self.rng, seen)
        else:
            value = synthetic(kind, field_event.get("input_type"), self.rng)
            for _ in range(20):
                if value[: _prefix_len(value)] not in seen:
                    break
                value = synthetic(kind, field_event.get("input_type"), self.rng)
        event = self.s.crawler("type", kind=kind, length=len(value or ""))
        if value is None:
            event["error"] = "fewer than 12 BIP-39 words avoid the record's text"
            return
        self.typed.append((value, secret))
        for ch in value:
            self.page.keyboard.type(ch)
            self.page.wait_for_timeout(self.left(self.rng.uniform(0.06, 0.12)))


def capture(
    browser: Browser, task: Task, *, sources: list[str], code_version: str, stop=lambda: False, rng=None,
    fake_holdings: bool = False,
) -> Capture:
    """Run the protocol on one task. Raises Abandoned when stop() turns true; any other failure is the outcome."""
    started = now_ms()
    head = {
        "schema": 2,
        "task": task.record() | {"sources": sources},
        "crawler": {
            "code_version": code_version,
            "browser_version": browser.version,
            "user_agent": browser.user_agent,
            "viewport": VIEWPORT,
        },
    }
    fired = threading.Event()

    def bite():
        fired.set()
        browser.kill()

    watchdog = threading.Timer(CAPTURE_S + WATCHDOG_GRACE_S, bite)
    watchdog.daemon = True
    watchdog.start()
    proto = None
    try:
        proto = _Protocol(browser, task, stop, rng or random.Random(), head, fake_holdings)
        outcome, error = proto.run()
    except Abandoned:
        raise
    except Exception as e:
        if stop():  # the browser died with the service, as when systemd signals the whole cgroup
            raise Abandoned from e
        late = proto is not None and time.monotonic() >= proto.deadline
        outcome, error = ("timeout" if late else "crashed"), _message(e) or type(e).__name__
        if fired.is_set():
            error = f"watchdog killed the browser after {CAPTURE_S + WATCHDOG_GRACE_S} s"
    finally:
        watchdog.cancel()
        if proto is not None:
            proto.s.close()
    browser.captures += 1
    if outcome == "crashed" or (proto is not None and proto.s.crashed):
        browser.dead = True
    s = proto.s if proto else None
    if s is not None:
        s.crawler("end", outcome=outcome)
    head["crawler"]["wallet"] = {"evm": s and s.wallet.evm, "solana": s and s.wallet.solana, "fake_holdings": fake_holdings}
    record = {
        **head,
        "started_at": started,
        "finished_at": now_ms(),
        "outcome": outcome,
        "error": error,
        "response": s.response if s else None,
        "navigations": s.navigations if s else [],
        "requests": s.requests if s else [],
        "events": s.events if s else [],
        "snapshots": proto.snapshots if proto else [],
        "html": {},
    }
    if proto is not None and proto.typed:
        record = _scrubber(proto.typed)(record)
    for snap in record["snapshots"]:
        html = snap.pop("html")
        snap["html_sha256"] = None
        if html is not None:
            snap["html_sha256"] = hashlib.sha256(html.encode()).hexdigest()
            record["html"][snap["html_sha256"]] = html
    return Capture(record, proto.screenshots if proto else {})


def write_capture(captures: Path, cap: Capture) -> Path:
    """Screenshots first, then the JSON, each written to `<name>.tmp` and renamed. A capture exists once its JSON does."""
    day = datetime.fromtimestamp(cap.record["started_at"] / 1000, timezone.utc).strftime("%Y-%m-%d")
    folder = captures / day
    folder.mkdir(parents=True, exist_ok=True)
    task_id = cap.record["task"]["task_id"]
    for trigger, jpeg in cap.screenshots.items():
        atomic_write(folder / f"{task_id}-{trigger}.jpg", jpeg)
    path = folder / f"{task_id}.json.gz"
    atomic_write(path, gzip.compress(json.dumps(cap.record, ensure_ascii=False).encode()))
    return path
