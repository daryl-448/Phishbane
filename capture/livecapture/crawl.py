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
from typing import NamedTuple
from urllib.parse import quote, urlsplit

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Frame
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
    r"^\s*connect\s*$|\bconnect\s+(?:to\s+)?(?:your\s+|a\s+|the\s+)?wallets?"
    r"|\bconnect\s+(?:to\s+)?(?:metamask|phantom|trust\s*wallet|walletconnect)",
    re.I,
)
WALLET_NAME = re.compile(r"\b(?:metamask|phantom|browser\s+wallet|injected|detected)\b", re.I)
CLAIM_NAME = re.compile(r"\b(?:claim|mint)", re.I)
CONNECTS = frozenset({"eth_requestAccounts", "wallet_requestPermissions", "standard:connect", "connect"})
# Whether a control submits a form, which the crawler never does, and the text it shows. A click on an element also
# goes to the button or input that holds it, and to the control of the label that holds it.
CONTROL = """(e) => {
  const submits = (c) => !!c && !!c.form && (c.type === 'submit' || c.type === 'image'), label = e.closest('label');
  return [submits(e.closest('button, input')) || submits(label && label.control),
    (e.innerText || e.value || e.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim().slice(0, 200)];
}"""

# Whether an element takes typed text. A click or a typed space on any other input can press or toggle it.
TEXT_FIELD = """(e) => !!e && (e.localName === 'textarea' || e.isContentEditable || (e.localName === 'input'
  && !['button', 'checkbox', 'color', 'file', 'image', 'radio', 'range', 'reset', 'submit'].includes(e.type)))"""
TEXT_FOCUSED = f"() => ({TEXT_FIELD})(document.activeElement)"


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
        if fake_holdings:
            self.context.route(re.compile(rf"^https?://{HOLDINGS_HOSTS}(?::\d+)?/"), _fake_holdings)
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
    goes word by word, each word's prefixes of 4 or more letters in any ASCII case. A key goes by its prefixes of 6 or
    more digits in any ASCII case. Any other value goes by itself, its percent-encoding, and its prefixes of 6 or more
    characters unless it is all digits. Python's full case folding would also match İ, ı, and ſ to ASCII letters,
    which the typed value was not chosen to avoid."""
    patterns: list[tuple[int, str]] = []  # (the length of the longest text it matches, pattern)
    for value, secret in typed:
        if secret == "phrase":
            patterns += [(len(w), "(?ai:" + _prefixes(w, 4) + ")") for w in value.split()]
            continue
        pattern = _prefixes(value, _prefix_len(value))
        patterns.append((len(value), "(?ai:" + pattern + ")" if secret == "key" else pattern))
        if (encoded := quote(value, safe="")) != value:
            patterns.append((len(encoded), re.escape(encoded)))
    # The longest first, so a value's percent-encoding wins over the prefix that ends at its first escape.
    rx = re.compile("|".join(p for _, p in sorted(patterns, key=lambda lp: lp[0], reverse=True)))

    def scrub(x):
        if isinstance(x, str):
            return rx.sub(TYPED_MARK, x)
        if isinstance(x, list):
            return [scrub(v) for v in x]
        if isinstance(x, dict):
            return {scrub(k): scrub(v) for k, v in x.items()}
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
            self.type(*target)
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

    def click(self) -> tuple[dict, Frame] | None:
        docs = self.s.current_docs()
        for field_event in pick_fields(self.s.events, docs)[:3]:
            found = next(
                (
                    (f, sel) for sel in _selectors(field_event) for f in docs[field_event["doc"]]
                    if f.locator(sel).count() == 1 and f.locator(sel).evaluate(TEXT_FIELD)
                ),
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
                return field_event, found[0]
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

    def focus_lost(self, frame: Frame) -> str | None:
        try:
            return None if frame.evaluate(TEXT_FOCUSED) else "focus left the text fields"
        except PlaywrightError as e:
            return _message(e)  # the frame navigated or detached

    def type(self, field_event: dict, frame: Frame) -> None:
        """Type the value key by key. A space on a focused button or checkbox would click it, so typing stops before a
        space when focus has left the text fields, as a grid that moves focus on its own can make it."""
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
            if ch == " " and (lost := self.focus_lost(frame)):
                event["error"] = lost
                return
            self.page.keyboard.type(ch)
            self.page.wait_for_timeout(self.left(self.rng.uniform(0.06, 0.12)))


# Holdings mode, a candidate for the C5 pilot: balance services that drainer kits ask about an address before they
# build a request. Only this mode routes them, because a route turns off the context's HTTP cache.
HOLDINGS_HOSTS = (
    r"(?:[\w-]+\.)*(?:alchemy\.com|alchemyapi\.io|infura\.io|ankr\.com|quiknode\.pro|quicknode\.com|llamarpc\.com"
    r"|publicnode\.com|cloudflare-eth\.com|moralis\.io|opensea\.io|covalenthq\.com)"
)


class Holding(NamedTuple):
    contract: str
    symbol: str
    name: str
    decimals: int
    amount: int
    usd: float

    @property
    def raw(self) -> int:
        return self.amount * 10**self.decimals


# What the faked services report. The first row is the chain's own coin, as the stub's eth_getBalance reports it.
HOLDINGS = (
    Holding("0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", "ETH", "Ether", 18, 10, 3500),
    Holding("0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "USDC", "USD Coin", 6, 1000, 1),
    Holding("0xdac17f958d2ee523a2206206994597c13d831ec7", "USDT", "Tether USD", 6, 1000, 1),
    Holding("0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2", "WETH", "Wrapped Ether", 18, 1000, 3500),
)
TOKEN_BALANCE = f"0x{1000 * 10**18:064x}"  # balanceOf for any token, as the stub answers it
NFT = "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d"


def _fake_holdings(route) -> None:
    """Holdings mode's route: answer the holdings reads of a balance service, and send every other request on."""
    request = route.request
    try:
        if request.method == "POST":
            body = _rpc_body(route)
        elif request.method == "GET":
            body = holdings_rest(urlsplit(request.url).path)
        else:
            body = None
    except Exception:  # a page's request body this mode cannot read goes on unanswered
        body = None
    try:
        if body is None:
            route.continue_()
        else:
            origin = request.header_value("origin")
            route.fulfill(json=body, headers={"access-control-allow-origin": origin or "*", "access-control-allow-credentials": "true"})
    except PlaywrightError:
        pass  # the page or its context closed


def _rpc_body(route):
    """The answer to a JSON-RPC request, single or batch, whose holdings reads are faked, or None when it has none. A
    batch that mixes them with other calls takes the other answers from the service itself."""
    payload = json.loads(route.request.post_data or "null")
    calls = payload if isinstance(payload, list) else [payload]
    answers = [holdings_rpc(c) for c in calls]
    if all(a is None for a in answers):
        return None
    if None in answers:
        try:
            real = route.fetch().json()
        except (PlaywrightError, ValueError):
            real = None
        by_id = {r.get("id"): r for r in (real if isinstance(real, list) else [real]) if isinstance(r, dict)}
        error = {"code": -32603, "message": "Internal error"}
        answers = [a or by_id.get(c.get("id")) or {"jsonrpc": "2.0", "id": c.get("id"), "error": error} for c, a in zip(calls, answers)]
    return answers if isinstance(payload, list) else answers[0]


def holdings_rpc(call) -> dict | None:
    """Holdings mode's JSON-RPC response to one call, or None for a call it does not fake."""
    if not isinstance(call, dict):
        return None
    method, params = call.get("method"), call.get("params")
    first = params[0] if isinstance(params, list) and params else None
    if method == "eth_getBalance":
        result = hex(HOLDINGS[0].raw)
    elif method == "eth_call" and isinstance(first, dict) and str(first.get("data") or first.get("input") or "").lower().startswith("0x70a08231"):
        result = TOKEN_BALANCE
    elif method == "alchemy_getTokenBalances" and isinstance(first, str):
        listed = params[1] if len(params) > 1 and isinstance(params[1], list) else [h.contract for h in HOLDINGS[1:]]
        balances = [{"contractAddress": str(t).lower(), "tokenBalance": TOKEN_BALANCE, "error": None} for t in listed]
        result = {"address": first.lower(), "tokenBalances": balances}
    elif method == "ankr_getAccountBalance" and isinstance(params, dict):
        result = _ankr_balance(str(params.get("walletAddress", "")).lower())
    else:
        return None
    return {"jsonrpc": "2.0", "id": call.get("id"), "result": result}


def _ankr_balance(address: str) -> dict:
    assets = [
        {
            "blockchain": "eth", "tokenName": h.name, "tokenSymbol": h.symbol, "tokenDecimals": h.decimals,
            "tokenType": "NATIVE" if i == 0 else "ERC20", **({} if i == 0 else {"contractAddress": h.contract}),
            "holderAddress": address, "balance": str(h.amount), "balanceRawInteger": str(h.raw),
            "balanceUsd": str(h.amount * h.usd), "tokenPrice": str(h.usd), "thumbnail": "",
        }
        for i, h in enumerate(HOLDINGS)
    ]
    return {"totalBalanceUsd": str(sum(h.amount * h.usd for h in HOLDINGS)), "totalCount": len(assets), "assets": assets, "nextPageToken": ""}


def _moralis_erc20(address: str) -> list:
    return [
        {"token_address": h.contract, "symbol": h.symbol, "name": h.name, "logo": None, "thumbnail": None,
         "decimals": h.decimals, "balance": str(h.raw), "possible_spam": False, "verified_contract": True}
        for h in HOLDINGS[1:]
    ]


def _moralis_tokens(address: str) -> dict:
    total = sum(h.amount * h.usd for h in HOLDINGS)
    result = [
        {"token_address": h.contract, "symbol": h.symbol, "name": h.name, "logo": None, "thumbnail": None,
         "decimals": h.decimals, "balance": str(h.raw), "possible_spam": False, "verified_contract": True,
         "balance_formatted": str(h.amount), "usd_price": h.usd, "usd_value": h.amount * h.usd, "native_token": i == 0,
         "portfolio_percentage": round(100 * h.amount * h.usd / total, 2)}
        for i, h in enumerate(HOLDINGS)
    ]
    return {"cursor": None, "page": 0, "page_size": 100, "result": result}


def _opensea_nfts(address: str) -> dict:
    nft = {
        "identifier": "1", "collection": "boredapeyachtclub", "contract": NFT, "token_standard": "erc721", "name": "#1",
        "description": None, "image_url": None, "metadata_url": None, "opensea_url": f"https://opensea.io/assets/ethereum/{NFT}/1",
        "updated_at": "2026-11-01T00:00:00.000000", "is_disabled": False, "is_nsfw": False,
    }
    return {"nfts": [nft], "next": None}


def _covalent_balances(address: str) -> dict:
    items = [
        {"contract_decimals": h.decimals, "contract_name": h.name, "contract_ticker_symbol": h.symbol,
         "contract_address": h.contract, "native_token": i == 0, "type": "cryptocurrency", "is_spam": False,
         "balance": str(h.raw), "quote_rate": h.usd, "quote": h.amount * h.usd}
        for i, h in enumerate(HOLDINGS)
    ]
    data = {"address": address, "quote_currency": "USD", "chain_id": 1, "chain_name": "eth-mainnet", "items": items}
    return {"data": data, "error": False, "error_message": None, "error_code": None}


_ADDRESS = r"(0x[0-9a-fA-F]{40})"
# URL path -> the answer of a balance service's REST API: Moralis, OpenSea, Covalent.
HOLDINGS_REST = (
    (re.compile(rf"/wallets/{_ADDRESS}/tokens/?$"), _moralis_tokens),
    (re.compile(rf"/{_ADDRESS}/erc20/?$"), _moralis_erc20),
    (re.compile(rf"/{_ADDRESS}/balance/?$"), lambda address: {"balance": str(HOLDINGS[0].raw)}),
    (re.compile(rf"/api/v2/chain/[^/]+/account/{_ADDRESS}/nfts/?$"), _opensea_nfts),
    (re.compile(rf"/v1/[^/]+/address/{_ADDRESS}/balances_v2/?$"), _covalent_balances),
)


def holdings_rest(path: str) -> dict | list | None:
    """Holdings mode's answer to a GET of this URL path, or None for a path it does not fake."""
    for rx, answer in HOLDINGS_REST:
        if m := rx.search(path):
            return answer(m[1].lower())
    return None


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
