"""U5's model-free population filter (docs/PLAN.md, U5, Protocol, Population). The same rules apply to both classes.

A capture's `loaded` row (antiphish/timeline.py) is in the population when its main-frame response was 2xx, it stayed
on the task's registered domain or landed outside the Tranco top 100,000, its HTML holds at least 500 characters, and
its title and the start of its text match no pattern in BLOCK_PAGES. Benign `notfound` tasks are never in it. The
patterns were read off train captures on 2026-11-28 and frozen before any capture was scored.
"""

import gzip
import re
from pathlib import Path

TRANCO_TOP = 100_000
MIN_HTML = 500
TEXT_HEAD = 300  # characters of page text that BLOCK_PAGES reads, after the title

# Pages that show no site of their own: a challenge, a block, a parked or expired domain, a web server's default page,
# a server error, or a not-found page served with 2xx. A phish kit's fake captcha matches "challenge" too, because the
# capture then holds no phish page.
BLOCK_PAGES = {
    name: re.compile(pattern)
    for name, pattern in {
        "not_found": r"page not found|404 not found|error 404|404 error|file not found",
        "challenge": r"verify you are human|verifying (your connection|you are human)"
        r"|checking (your browser|if the site connection is secure)|just a moment\.\.\.|attention required!"
        r"|please verify (that )?you are a (real user|human)|ddos protection by|request unsuccessful\. incapsula"
        r"|you have been blocked|why have i been blocked|access denied|403 forbidden",
        "interstitial": r"suspected phishing|deceptive site ahead|phishing site ahead|^account suspended"
        r"|this account has been suspended|(site|website) (is|has been) suspended",
        "parked": r"has expired and is parked|this domain (has expired|is for sale|may be for sale|is parked|is managed by)"
        r"|domain (is )?for sale|buy this domain|parked free",
        "default_server": r"welcome to nginx|apache2 (ubuntu|debian) default page|^it works!|^index of /"
        r"|default web site page",
        "server_error": r"^(fatal error|parse error) ?:|^warning ?: \w+\(\)|^50[023] |internal server error"
        r"|bad gateway|service unavailable",
    }.items()
}


def tranco_top(path: Path, n: int = TRANCO_TOP) -> frozenset[str]:
    """The first n registered domains of a Tranco list file, `rank,domain` lines, gzipped."""
    with gzip.open(path, "rt") as f:
        return frozenset(line.split(",", 1)[1].strip() for _, line in zip(range(n), f))


def block_page(title: str, text: str) -> str | None:
    """The name of the first BLOCK_PAGES pattern that the title or the start of the text matches."""
    heads = (title.lower(), text[:TEXT_HEAD].lower())
    return next((name for name, p in BLOCK_PAGES.items() if any(p.search(h) for h in heads)), None)


def drop_reason(loaded: dict, tranco: frozenset[str]) -> str | None:
    """None when the capture is in the population, else the first rule its `loaded` row fails."""
    if loaded["kind"] == "notfound":
        return "notfound"
    if loaded["loaded_status"] is None or loaded["loaded_status"] // 100 != 2:
        return "status"
    if loaded["loaded_reg_domain"] != loaded["task_reg_domain"] and loaded["loaded_reg_domain"] in tranco:
        return "tranco_redirect"
    if loaded["loaded_html_length"] < MIN_HTML:
        return "short"
    if name := block_page(loaded["title"], loaded["text"]):
        return f"block:{name}"
    return None
