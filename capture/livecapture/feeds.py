"""Task sources. Phish come from three public feeds; benign tasks start from a pinned Tranco list."""

from __future__ import annotations

import gzip
import os
import random
import re
import string
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import tldextract

POLL_S = 300
TRANCO_LIST = "GQ9JK"
TRANCO_URL = f"https://tranco-list.eu/download/{TRANCO_LIST}/1000000"
TRANCO_TOP = 100_000
USER_AGENT = "livecapture/0.1"
MAX_URL = 2048

# Bundled suffix snapshot, no network, private suffixes included (as in antiphish/views.py).
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)
_DOWNLOADS = frozenset(
    "pdf zip gz tgz bz2 xz 7z rar tar exe msi dmg pkg apk deb rpm iso bin doc docx xls xlsx ppt pptx odt csv"
    " jpg jpeg png gif webp svg ico mp3 mp4 m4a avi mov wav webm".split()
)
_LOGIN = re.compile(r"\b(sign ?in|signon|log ?in|logon|accounts?|my ?account)\b")


def fetch(url: str, timeout: float = 30, limit: int = 64 << 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(limit)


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
    return parse_feed("\n".join(f"https://{line.strip()}/" for line in text.splitlines() if line.strip()))


@dataclass(frozen=True)
class Feed:
    url: str
    parse: Callable[[str], list[str]] = parse_feed
    poll_s: int = POLL_S
    # For a list that only grows, such as CERT Polska's: queue only what the newest snapshot lacks. The first poll
    # queues nothing and saves the list.
    new_only: bool = False


PHISH_FEEDS = {
    "openphish": Feed("https://openphish.com/feed.txt"),
    "phishunt": Feed("https://phishunt.io/feed.txt"),
    # Domains that CERT Polska's analysts added to its warning list. The crawler loads each domain's root.
    "certpl": Feed("https://hole.cert.pl/domains/v2/domains.txt", parse=parse_domains, poll_s=1800, new_only=True),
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


def tranco_sites(path: Path) -> list[tuple[int, str]]:
    """(rank, domain) for ranks 1 to 100,000 of the pinned list, downloading it once if the file is missing."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, fetch(TRANCO_URL, timeout=120))
    sites = []
    with open(path) as f:
        for line in f:
            rank, _, domain = line.strip().partition(",")
            if rank.isdigit() and domain and int(rank) <= TRANCO_TOP:
                sites.append((int(rank), domain))
    return sites


def home_order(sites: list[tuple[int, str]], seed: str = TRANCO_LIST) -> list[tuple[int, str]]:
    """A seeded shuffle, so walking it samples homepages uniformly without replacement."""
    order = sorted(sites)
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
