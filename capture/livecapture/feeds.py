"""Task sources. Phish come from public feeds. Benign tasks start from homepage lists: a pinned Tranco list and lists
of legitimate crypto services."""

from __future__ import annotations

import csv
import gzip
import io
import itertools
import json
import logging
import os
import random
import re
import string
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import tldextract

log = logging.getLogger("livecapture")

POLL_S = 300
TRANCO_LIST = "GQ9JK"
TRANCO_URL = f"https://tranco-list.eu/download/{TRANCO_LIST}/1000000"
TRANCO_TOP = 100_000
USER_AGENT = "livecapture/0.1"
MAX_URL = 2048
ESMA = "https://www.esma.europa.eu/sites/default/files/2024-12"
DEFILLAMA_URL = "https://api.llama.fi/protocols"
COINGECKO_URL = "https://api.coingecko.com/api/v3/exchanges?per_page=250&page={}"
COINGECKO_WAIT_S = 5
CHAINPATROL_URL = "https://app.chainpatrol.io/api/v2/asset/list"
CHAINPATROL_WAIT_S = 0.25  # its docs allow 5 paginated requests per second
CHAINPATROL_WINDOW = timedelta(hours=48)
# A sweep that runs past either limit fails the poll, so it cannot hold up the capture loop for long.
CHAINPATROL_MAX_PAGES = 50
CHAINPATROL_BUDGET_S = 120
CHAINPATROL_REQUEST_S = 30
# Block explorers, token trackers, app and extension stores, and download portals, by registered domain or by host.
# ChainPatrol blocks pages there, such as a scam token's explorer page or a fake wallet's store page, but the page the
# crawler would load is not the scammer's. A store on a domain that also hosts other pages, such as google.com, is
# listed by its host, so that a scam on sites.google.com stays in.
LISTING_SITES = frozenset({
    "oklink.com", "blockscout.com", "etherscan.io", "bscscan.com", "polygonscan.com", "arbiscan.io", "basescan.org",
    "solscan.io", "tronscan.org", "explorer.solana.com", "coinmarketcap.com", "coingecko.com", "dexscreener.com",
    "debank.com", "apkmirror.com", "apkpure.com", "apkpure.net", "apkbog.com", "uptodown.com", "appbrain.com",
    "play.google.com", "apps.apple.com", "itunes.apple.com", "testflight.apple.com", "chromewebstore.google.com",
    "chrome.google.com", "addons.mozilla.org", "microsoftedge.microsoft.com", "apps.microsoft.com", "apkcombo.com",
    "aptoide.com", "softonic.com", "download.it", "memuplay.com",
})

# Bundled suffix snapshot, no network, private suffixes included (as in antiphish/views.py).
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)
_DOWNLOADS = frozenset(
    "pdf zip gz tgz bz2 xz 7z rar tar exe msi dmg pkg apk deb rpm iso bin doc docx xls xlsx ppt pptx odt csv"
    " jpg jpeg png gif webp svg ico mp3 mp4 m4a avi mov wav webm".split()
)
_LOGIN = re.compile(r"\b(sign ?in|signon|log ?in|logon|accounts?|my ?account)\b")
_BANK = re.compile(r"bank|sparkasse|volksbank|raiffeisen", re.IGNORECASE)


def fetch(
    url: str, timeout: float = 30, limit: int = 64 << 20, data: bytes | None = None, headers: dict[str, str] | None = None,
    deadline: float = 300,
) -> bytes:
    """GET the URL, or POST `data` when it is given. The caller's headers, such as an API key, go to this URL only:
    urllib drops them when it follows a redirect. `timeout` bounds each socket read, and `deadline` the whole call, so
    a server that sends a byte now and then cannot hold the caller."""
    started = time.monotonic()
    req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    for name, value in (headers or {}).items():
        req.add_unredirected_header(name, value)
    body = bytearray()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        # read1 returns what one socket read gives, where read(n) would wait for all n bytes.
        while len(body) < limit and (chunk := resp.read1(min(64 << 10, limit - len(body)))):
            body += chunk
            if time.monotonic() - started > deadline:
                raise TimeoutError(f"{url} took more than {deadline} s")
    return bytes(body)


def web_url(line: str) -> str | None:
    """The line as an http(s) URL with a host, or None."""
    url = line.strip()
    if not url or len(url) > MAX_URL or any(c.isspace() for c in url):
        return None
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return None
    return url if parts.scheme in ("http", "https") and host else None


def parse_feed(text: str) -> list[str]:
    """One URL per line. Keeps http and https URLs in feed order, once each."""
    return list(dict.fromkeys(u for u in map(web_url, text.splitlines()) if u))


def parse_domains(text: str) -> list[str]:
    """One domain per line, as the https URL of its root, kept as parse_feed keeps lines."""
    return _roots(text.splitlines())


_HOST = re.compile(r"[\w-]+(?:\.[\w-]+)+")


def _roots(domains: list[str]) -> list[str]:
    """Each line shaped like a host name, so that the lines of an error page served with status 200 give none."""
    hosts = (d.strip() for d in domains)
    return parse_feed("\n".join(f"https://{h}/" for h in hosts if _HOST.fullmatch(h)))


def site_url(value: str) -> str | None:
    """A website as a register or a list writes it, such as `sample-44.test`, as an http(s) URL: https when it has
    no scheme, and path `/` when it has none. A host without a dot, such as a register's `N/A`, and a URL with a user
    name, such as an email address, are no website."""
    value = value.strip()
    url = web_url(value if "://" in value else f"https://{value}") if value else None
    if url is None:
        return None
    parts = urlsplit(url)
    if "." not in parts.hostname or parts.username is not None:
        return None
    return urlunsplit(parts._replace(path=parts.path or "/"))


def _sites(cells: list[str | None], split: bool = True) -> list[str]:
    """Every website in the cells once. A register's cell may hold several joined by `|`, `;`, or `,`, so it is split
    there; a list's URL is not."""
    values = (v for cell in cells if cell for v in (re.split(r"[|;,]", cell) if split else [cell]))
    return list(dict.fromkeys(u for v in values if (u := site_url(v))))


def _csv_rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text.removeprefix("﻿"))))


def parse_metamask(text: str) -> list[str]:
    """MetaMask's eth-phishing-detect `config.json`: the root of each `blacklist` domain."""
    return _roots(json.loads(text)["blacklist"])


def parse_phishdestroy(text: str) -> list[str]:
    """PhishDestroy's `hotlist.json`: the root of each domain its primary list added in the window."""
    return _roots(json.loads(text)["primary"]["added"])


def parse_ncasp(text: str) -> list[str]:
    """ESMA's register of non-compliant crypto-asset service providers: every site in `ae_website`."""
    return _sites([row.get("ae_website") for row in _csv_rows(text)])


def _chainpatrol_url(asset: dict) -> str | None:
    kind, content = asset.get("type"), asset.get("content")
    if kind not in ("URL", "PAGE") or not isinstance(content, str):
        return None
    content = content.strip()
    if kind == "URL" and not _HOST.fullmatch(content.removesuffix(".")):
        return None
    url = site_url(content if content.lower().startswith(("http://", "https://")) else f"https://{content}")
    if url is None:
        return None
    parts = urlsplit(url)
    if not _HOST.fullmatch(parts.hostname.removesuffix(".")):
        return None
    return urlunsplit(parts._replace(netloc=parts.netloc.lower()))


def parse_chainpatrol(text: str) -> list[str]:
    """ChainPatrol's saved assets: the root of each URL asset that is a host name, so not a pattern such as
    `*.evil.com`, and each PAGE asset, a host and path, as an https URL when it has no scheme. A PAGE asset's host
    must be a host name too. A host may end in one dot, and it is lowercased, so that `Evil.test` and `evil.test` are
    one task. Pages on the listing sites are left out."""
    urls = (_chainpatrol_url(a) for a in json.loads(text))
    return list(dict.fromkeys(
        u for u in urls if u and site(u) not in LISTING_SITES and urlsplit(u).hostname.rstrip(".") not in LISTING_SITES
    ))


def download_chainpatrol(
    get: Callable[..., bytes], *, key: str, now: datetime | None = None, wait: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bytes:
    """The URL and PAGE assets that ChainPatrol blocked since 48 h before now, as a JSON list of each one's id, type,
    content, blockedAt, and livenessStatus. The API filters by the day of updatedAt, which ChainPatrol bumps when it
    checks an old block again, so the sweep asks for the window's UTC days and one more day on each side, in case
    ChainPatrol's days are not UTC days, and keeps assets by blockedAt."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    since = now - CHAINPATROL_WINDOW
    window = {"status": "BLOCKED", "startDate": f"{now - timedelta(days=3):%Y-%m-%d}",
              "endDate": f"{now + timedelta(days=1):%Y-%m-%d}", "per_page": 1000}

    def recent(asset: dict) -> bool:
        try:
            return since <= datetime.fromisoformat(asset["blockedAt"])
        except (KeyError, TypeError, ValueError):
            return False

    assets, first, started = [], True, clock()

    def time_left() -> float:
        if (left := CHAINPATROL_BUDGET_S - (clock() - started)) <= 0:
            raise TimeoutError(f"ChainPatrol's sweep ran past {CHAINPATROL_BUDGET_S} s")
        return left

    for kind in ("URL", "PAGE"):
        cursor, seen, listed = None, set(), 0
        while True:
            if not first:
                wait(CHAINPATROL_WAIT_S)
            first = False
            bound = min(CHAINPATROL_REQUEST_S, time_left())
            body = window | {"type": kind} | ({} if cursor is None else {"next_page": cursor})
            page = json.loads(get(
                CHAINPATROL_URL, data=json.dumps(body).encode(),
                headers={"X-API-KEY": key, "Content-Type": "application/json"}, timeout=bound, deadline=bound,
            ))
            time_left()  # an answer that ends past the budget fails the sweep too
            listed += len(page["assets"])
            assets += [{k: a.get(k) for k in ("id", "type", "content", "blockedAt", "livenessStatus")}
                       for a in page["assets"] if recent(a)]
            if (cursor := page["next_page"]) is None:
                break
            if cursor in seen:
                raise ValueError(f"ChainPatrol gave page {cursor} twice")
            seen.add(cursor)
            if len(seen) == CHAINPATROL_MAX_PAGES:
                raise ValueError(f"ChainPatrol has more than {CHAINPATROL_MAX_PAGES} pages of {kind} assets")
        # So that a sweep's growth toward CHAINPATROL_MAX_PAGES shows in the journal before it fails a poll.
        log.info("chainpatrol %s sweep: pages %d, assets %d", kind, len(seen) + 1, listed)
    return json.dumps(assets).encode()


@dataclass(frozen=True)
class Feed:
    url: str
    parse: Callable[[str], list[str]] = parse_feed
    poll_s: int = POLL_S
    # For a list that only grows, such as CERT Polska's: queue only what the newest snapshot lacks. The first poll
    # queues nothing and saves the list.
    new_only: bool = False
    # For a feed behind an API: download(fetch) gives the snapshot that `parse` reads. None means a GET of `url`.
    download: Callable[[Callable[..., bytes]], bytes] | None = None


PHISH_FEEDS = {
    "openphish": Feed("https://openphish.com/feed.txt"),
    "phishunt": Feed("https://phishunt.io/feed.txt"),
    # Domains that CERT Polska's analysts added to its warning list. The crawler loads each domain's root.
    "certpl": Feed("https://hole.cert.pl/domains/v2/domains.txt", parse=parse_domains, poll_s=1800, new_only=True),
    # The crypto lists drop about as many entries as they add. The task table ignores a URL it has seen, so a
    # re-added entry is not captured twice. Each changed snapshot of the two large lists is about 1 MB: poll hourly.
    "metamask": Feed(
        "https://raw.githubusercontent.com/MetaMask/eth-phishing-detect/main/src/config.json",
        parse=parse_metamask, poll_s=3600, new_only=True,
    ),
    "seal_domain": Feed(
        "https://raw.githubusercontent.com/security-alliance/blocklists/main/domain.txt",
        parse=parse_domains, poll_s=3600, new_only=True,
    ),
    "seal_url": Feed("https://raw.githubusercontent.com/security-alliance/blocklists/main/url.txt", poll_s=1800, new_only=True),
    "phishdestroy": Feed(
        "https://raw.githubusercontent.com/phishdestroy/destroylist/dist/hotlist.json",
        parse=parse_phishdestroy, poll_s=1800, new_only=True,
    ),
    "esma_ncasp": Feed(f"{ESMA}/NCASP.csv", parse=parse_ncasp, poll_s=7 * 86400),
    "chainpatrol": Feed(CHAINPATROL_URL, parse=parse_chainpatrol, poll_s=1800, download=download_chainpatrol),
}


def latest_snapshot(folder: Path) -> bytes | None:
    newest = max(folder.glob("*.txt.gz"), default=None)
    return gzip.decompress(newest.read_bytes()) if newest is not None else None


def save_snapshot(folder: Path, content: bytes, at: datetime) -> Path | None:
    """Write `<utc-ts>.txt.gz` when the content differs from the newest snapshot."""
    folder.mkdir(parents=True, exist_ok=True)
    if latest_snapshot(folder) == content:
        return None
    path = folder / f"{at.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}.txt.gz"
    atomic_write(path, gzip.compress(content))
    return path


def atomic_write(path: Path, data: bytes) -> None:
    """Write `<name>.tmp`, fsync, and rename into place, so a reader sees the whole file or none of it."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@dataclass(frozen=True)
class Home:
    """A homepage on a benign list. `rank` is its Tranco rank, None on the other lists."""

    url: str
    rank: int | None = None


def parse_tranco(text: str) -> list[Home]:
    """Ranks 1 to 100,000 of the pinned list."""
    homes = []
    for line in text.splitlines():
        rank, _, domain = line.strip().partition(",")
        if rank.isdigit() and domain and int(rank) <= TRANCO_TOP:
            homes.append(Home(f"https://{domain}/", int(rank)))
    return homes


def parse_defillama(text: str) -> list[Home]:
    """DefiLlama's `/protocols`: each protocol's `url`, which may be blank."""
    return [Home(u) for u in _sites([p.get("url") for p in json.loads(text)], split=False)]


def parse_coingecko(text: str) -> list[Home]:
    """A JSON list of CoinGecko exchanges: each one's `url`."""
    return [Home(u) for u in _sites([e.get("url") for e in json.loads(text)], split=False)]


def parse_casps(text: str) -> list[Home]:
    """ESMA's register of authorised crypto-asset service providers: `ae_website` and `ae_website_platform`, leaving
    out the banks by legal or commercial name."""
    rows = [r for r in _csv_rows(text) if not _BANK.search(f"{r.get('ae_lei_name')} {r.get('ae_commercial_name')}")]
    return [Home(u) for u in _sites([cell for r in rows for cell in (r.get("ae_website"), r.get("ae_website_platform"))])]


def download_coingecko(get: Callable[..., bytes], wait: Callable[[float], None] = time.sleep) -> bytes:
    """Every page of CoinGecko's `/exchanges`, up to the first empty one, as one JSON list that keeps only `url`. The
    free API is rate limited, so it waits between pages."""
    exchanges: list[dict] = []
    for page in itertools.count(1):
        if page > 1:
            wait(COINGECKO_WAIT_S)
        batch = json.loads(get(COINGECKO_URL.format(page)))
        if not batch:
            return json.dumps(exchanges).encode()
        exchanges.extend({"url": e.get("url")} for e in batch)


@dataclass(frozen=True)
class BenignList:
    """A list of homepages. `download` fetches it once into `feeds/<name>/<file>`, and `parse` reads that file."""

    file: str
    download: Callable[[Callable[..., bytes]], bytes]
    parse: Callable[[str], list[Home]]
    tranco_list: str | None = None
    # The crypto lists are one population: a site that an earlier crypto list holds drops from the later ones.
    crypto: bool = True
    # The walk's shuffle seed; None means the list's name.
    seed: str | None = None


BENIGN_LISTS = {
    "tranco": BenignList(
        f"{TRANCO_LIST}.csv", lambda get: get(TRANCO_URL, timeout=120), parse_tranco, tranco_list=TRANCO_LIST,
        crypto=False, seed=TRANCO_LIST,
    ),
    "defillama": BenignList("protocols.json", lambda get: get(DEFILLAMA_URL, timeout=120), parse_defillama),
    "coingecko": BenignList("exchanges.json", download_coingecko, parse_coingecko),
    "esma_casps": BenignList("CASPS.csv", lambda get: get(f"{ESMA}/CASPS.csv"), parse_casps),
}


def load_homes(folder: Path, blist: BenignList, get: Callable[..., bytes] = fetch) -> list[Home]:
    """The list's homepages, downloading the list into the folder once when its file is missing. A download that
    gives no homepage, such as an error page served with status 200, is not kept, so the next load tries again."""
    path = folder / blist.file
    if path.exists():
        return blist.parse(path.read_text(encoding="utf-8"))
    data = blist.download(get)
    if not (homes := blist.parse(data.decode("utf-8"))):
        raise ValueError(f"{blist.file} lists no homepage")
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write(path, data)
    return homes


def by_site(homes: list[Home], held: set[str]) -> list[Home]:
    """The first homepage of each registered domain, leaving out the domains in `held`."""
    out, seen = [], set(held)
    for home in homes:
        if (domain := site(home.url)) not in seen:
            seen.add(domain)
            out.append(home)
    return out


def home_order(homes: list[Home], seed: str) -> list[Home]:
    """A seeded shuffle of the homepages sorted by rank, then URL, so walking it samples them uniformly without
    replacement. For Tranco this is U4's order."""
    order = sorted(homes, key=lambda h: (h.rank or 0, h.url))
    random.Random(seed).shuffle(order)
    return order


def site(url: str) -> str:
    """Registered domain of the URL's host; the host itself for IPs and single-label hosts."""
    host = urlsplit(url).hostname or ""
    return _extract(host).top_domain_under_public_suffix.lower() or host


class _Links(HTMLParser):
    def __init__(self, base: str):
        super().__init__(convert_charrefs=True)
        self.base = base
        self.links: list[tuple[str, str]] = []
        self._open: list[str] | None = None
        self._href = ""

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "base" and a.get("href") and not self.links:
            self.base = urljoin(self.base, a["href"])
        elif tag == "a" and a.get("href") and not a["href"].strip().startswith("#"):
            self._href, self._open = a["href"], []

    def handle_data(self, data):
        if self._open is not None:
            self._open.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._open is not None:
            try:
                url = urljoin(self.base, self._href.strip())
            except ValueError:
                url = ""
            self.links.append((url, " ".join("".join(self._open).split())[:200]))
            self._open = None


def links_of(html: str, base: str) -> list[tuple[str, str]]:
    """(absolute href, link text) for each `<a href>` that is not fragment-only, in document order."""
    parser = _Links(base)
    parser.feed(html)
    parser.close()
    return parser.links


def _words(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower())


def derive(home_url: str, final_url: str, links: list[tuple[str, str]], rng: random.Random) -> list[tuple[str, str]]:
    """Benign tasks from a loaded homepage: (kind, url) for `deep`, `login` when the page has a sign-in link, and
    `notfound`. Only links on the final URL's registered domain count."""
    final = urlsplit(final_url)
    domain = site(final_url)
    pages = {urlunsplit(urlsplit(u)._replace(fragment="")) for u in (home_url, final_url)}
    candidates: dict[str, str] = {}
    for url, text in links:
        try:
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname or site(url) != domain:
                continue
        except ValueError:
            continue
        page = urlunsplit(parts._replace(fragment=""))
        name = parts.path.rsplit("/", 1)[-1]
        ext = name.rpartition(".")[2].lower() if "." in name else ""
        if page in pages or (parts.path in ("", "/") and not parts.query) or ext in _DOWNLOADS or len(page) > MAX_URL:
            continue
        candidates.setdefault(page, text)
    login = next((u for u, text in candidates.items() if _LOGIN.search(_words(u) + " " + _words(text))), None)
    deep = [u for u in candidates if u != login]
    out = []
    if deep:
        out.append(("deep", rng.choice(deep)))
    if login:
        out.append(("login", login))
    path = "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(16))
    out.append(("notfound", f"{final.scheme}://{final.netloc}/{path}"))
    return out
