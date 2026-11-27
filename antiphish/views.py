"""Page row to StaticView row. One HTML parse per page; the HTML is parsed, never executed or followed."""

import re
from collections import Counter
from functools import lru_cache
from urllib.parse import urlsplit

import numpy as np
import pyarrow as pa
import tldextract
from selectolax.lexbor import LexborHTMLParser
from sklearn.utils import murmurhash3_32

from antiphish.crypto import is_crypto

TEXT_CHARS = 2000
TITLE_CHARS = 500
MAX_DOMAINS = 100

NUMERIC = [
    "n_forms",
    "n_password_inputs",
    "n_inputs",
    "n_external_form_actions",
    "n_links",
    "external_link_fraction",
    "n_scripts",
    "n_iframes",
    "html_length",
    "n_meta_refresh",
]

SCHEMA = pa.schema(
    [
        ("sha256", pa.string()),
        ("y", pa.int8()),
        ("target", pa.string()),
        ("date", pa.date32()),
        ("url", pa.string()),
        ("host", pa.string()),
        ("reg_domain", pa.string()),
        ("title", pa.string()),
        ("text", pa.string()),
        ("form_actions", pa.string()),
        ("link_domains", pa.string()),
        ("script_domains", pa.string()),
        *((name, pa.float32() if name == "external_link_fraction" else pa.int32()) for name in NUMERIC),
        ("dom_keys", pa.list_(pa.uint32())),
        ("dom_counts", pa.list_(pa.uint32())),
        ("threat", pa.string()),
        ("crypto", pa.bool_()),
        ("subtype", pa.string()),
    ]
)

# What the page asks the user to do (docs/DESIGN.md, Threat classes). y is 0 exactly when threat is none, and a phish
# whose class nobody checked, such as every PhreshPhish phish, is unknown.
THREATS = ("none", "credential", "wallet_secret", "drainer", "investment", "unknown")

# Bundled suffix snapshot, no network. Private suffixes (pages.dev, github.io, ...) count as public, so the
# registered domain of a page on a hosting platform is the tenant, not the platform.
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)
_SCHEME = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*:")
_URL_SCHEME = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://")
_OPTION = re.compile(r"<(/?)(option)\b", re.IGNORECASE)
_X_OPTION = re.compile(r"<(/?)x-(option)\b", re.IGNORECASE)
_LABELS = {"benign": 0, "phish": 1}
_DOM_TOKENS = {"-comment": "#comment", "x-option": "option"}


def page_url(url: str) -> str:
    """The page URL with a scheme. PhreshPhish writes some benign URLs without one (www.imdb.com/title/...) and no
    phish URL. Those get https, the scheme of 99% of benign URLs that have one, so the missing scheme is neither an
    empty host nor a benign-only URL pattern."""
    url = url.strip()
    if url.startswith("//"):
        return "https:" + url
    return url if _URL_SCHEME.match(url) else "https://" + url


def url_host(url: str) -> str:
    try:
        return urlsplit(url.strip()).hostname or ""
    except ValueError:
        return ""


@lru_cache(maxsize=1 << 16)
def reg_domain(host: str) -> str:
    """Registered domain of a host, in punycode; the host itself for IPs and single-label hosts."""
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        pass
    return _extract(host).top_domain_under_public_suffix.lower() or host


def link_domain(href: str, base_domain: str) -> str | None:
    """Registered domain an href points to; base_domain for relative hrefs; None for non-web schemes."""
    href = href.strip().replace("\\", "/")
    if href.startswith("//"):
        href = "http:" + href
    elif not _SCHEME.match(href):
        return base_domain
    if not href[:8].lower().startswith(("http://", "https://")):
        return None
    host = url_host(href)
    return reg_domain(host) if host else None


def _href(node) -> str:
    """The [href] selector also matches SVG's xlink:href."""
    attrs = node.attributes
    return attrs.get("href") or attrs.get("xlink:href") or ""


def _join(domains) -> str:
    return " ".join(list(dict.fromkeys(d for d in domains if d))[:MAX_DOMAINS])


def _squash(s: str, limit: int) -> str:
    """Collapse whitespace, and undo the <option> rename where it hit raw text such as <title> or <textarea>."""
    return " ".join(_X_OPTION.sub(r"<\1\2", s).split())[:limit]


def _dom_paths(tree) -> Counter:
    """DOM path n-grams of a parsed page: each node's token, parent>token, and grandparent>parent>token, with ^ for a
    missing ancestor. An element's token is its tag, a comment's is #comment, and text is skipped. Each attribute is
    a child token @name of its element."""
    bag = Counter()
    stack = [(tree.root, "^", "^")] if tree.root is not None else []
    while stack:
        node, parent, grandparent = stack.pop()
        tag = node.tag
        if tag == "-text" or tag is None:
            continue
        tag = _DOM_TOKENS.get(tag, tag)
        bag[tag] += 1
        bag[f"{parent}>{tag}"] += 1
        bag[f"{grandparent}>{parent}>{tag}"] += 1
        if tag == "#comment":
            continue
        for name in node.attributes:
            bag["@" + name] += 1
            bag[f"{tag}>@{name}"] += 1
            bag[f"{parent}>{tag}>@{name}"] += 1
        child = node.child
        while child is not None:
            stack.append((child, tag, parent))
            child = child.next
    return bag


def static_view(page: dict) -> dict:
    """A page's StaticView row. An imported page may carry `threat` and `subtype`; a PhreshPhish page carries neither,
    so its threat comes from its label."""
    y = _LABELS[page["label"]]
    threat = page.get("threat") or ("unknown" if y else "none")
    if threat not in THREATS or (threat == "none") == bool(y):
        raise ValueError(f"threat {threat!r} does not fit label {page['label']!r}")
    url, html = page_url(page["url"]), page["html"] or ""
    host = url_host(url)
    domain = reg_domain(host) if host else ""
    # Lexbor is quadratic in the <option>s of one <select>: a page with 205k options took minutes. No feature reads
    # options, so they become unknown elements before the parse. Their text stays. _squash undoes the rename in text.
    tree = LexborHTMLParser(_OPTION.sub(r"<\1x-\2", html))

    base = tree.css_first("base[href]")
    base_domain = link_domain(_href(base), domain) if base else domain
    base_domain = base_domain or domain

    forms = tree.css("form")
    # A missing or empty action submits to the document URL, not to <base href>.
    form_domains = [
        link_domain(action, base_domain) if (action := (f.attributes.get("action") or "").strip()) else domain
        for f in forms
    ]
    inputs = tree.css("input")
    link_domains = [link_domain(_href(a), base_domain) for a in tree.css("a[href]")]
    web_links = [d for d in link_domains if d is not None]
    scripts = tree.css("script")
    script_domains = [link_domain(s.attributes["src"] or "", base_domain) for s in scripts if s.attributes.get("src")]
    title = tree.css_first("title")
    metas = tree.css("meta[http-equiv]")

    row = {
        "sha256": page["sha256"],
        "y": y,
        "target": page["target"],
        "date": page["date"],
        "url": url,
        "host": host,
        "reg_domain": domain,
        "title": _squash(title.text(), TITLE_CHARS) if title else "",
        "form_actions": _join(form_domains),
        "link_domains": _join(link_domains),
        "script_domains": _join(script_domains),
        "n_forms": len(forms),
        "n_password_inputs": sum((i.attributes.get("type") or "").strip().lower() == "password" for i in inputs),
        "n_inputs": len(inputs),
        "n_external_form_actions": sum(d is not None and d != domain for d in form_domains),
        "n_links": len(link_domains),
        "external_link_fraction": sum(d != domain for d in web_links) / len(link_domains) if link_domains else 0.0,
        "n_scripts": len(scripts),
        "n_iframes": len(tree.css("iframe")),
        "html_length": len(html),
        "n_meta_refresh": sum((m.attributes.get("http-equiv") or "").strip().lower() == "refresh" for m in metas),
    }
    # Arrays rather than lists, as in domgraph.graph_view, because a writer buffers thousands of rows.
    bag = _dom_paths(tree)
    row["dom_keys"] = np.fromiter((murmurhash3_32(g, positive=True) for g in bag), np.uint32, len(bag))
    row["dom_counts"] = np.fromiter(bag.values(), np.uint32, len(bag))
    tree.strip_tags(["script", "style", "noscript", "template"])
    body = tree.body or tree.root
    row["text"] = _squash(body.text(separator=" ", strip=True), TEXT_CHARS) if body else ""
    row["threat"] = threat
    row["crypto"] = is_crypto(y, page["target"], row["title"], row["text"])
    row["subtype"] = page.get("subtype")
    return row
