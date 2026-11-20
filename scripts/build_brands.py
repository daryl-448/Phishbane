"""Build the stage-2 brand table from Wikidata, seeded by a pinned Tranco list.

A row is a Wikidata item, not a human, with an official website (P856) whose registered domain is in the Tranco top
1M. Its domains are its own websites' registered domains plus those of its corporate group. The seed never reads
PhreshPhish labels, so the table is as fair to the unseen-brand slice as to any other.

Writes data/brands/brands.parquet, data/brands/targets.parquet and data/brands/meta.json. targets.parquet maps
PhreshPhish targets to rows for evaluation only; the detector never reads it. Every network response is cached
gzipped under data/brands/raw/, keyed by a hash of the request, so a rerun with the cache present makes no network
calls and writes identical files.
"""

import gzip
import hashlib
import html
import ipaddress
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import polars as pl
from wordfreq import zipf_frequency

from antiphish.views import reg_domain

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "brands"
RAW = OUT / "raw"
FEATURES = ROOT / "data" / "features"
BENCHMARK_PHISH = ROOT / "data" / "raw" / "benchmark" / "phish.txt"
USER_AGENT = "anti-phish-research/0.1"

TRANCO_ID = "GQ9JK"  # latest list on 2026-11-20: created 2026-11-19 from daily ranks 2026-10-21..2026-11-19, PLDs
TRANCO_CREATED = "2026-11-19"
TRANCO_URL = f"https://tranco-list.eu/download/{TRANCO_ID}/1000000"
# QLever returns every P856 and ownership statement in one query each, which times out on WDQS. Label lookups for
# given items are the reverse: QLever scans its whole label index for them and times out, WDQS answers 5,000 items in
# 15 s, and in our runs QLever answered about one large query per four minutes.
QLEVER = "https://qlever.dev/api/wikidata"  # qlever.cs.uni-freiburg.de/api/wikidata redirects here
WDQS = "https://query.wikidata.org/sparql"
ENTITY = "http://www.wikidata.org/entity/"

# English plus every language over 0.1% of the loaded PhreshPhish rows (lang column, 2026-11-20), in that order.
# "mul" is Wikidata's label for all languages, which many items now carry instead of an English one. Chinese labels
# sit under several variant codes.
LANGS = ("en", "mul", "ja", "fr", "de", "it", "es", "nl", "pt", "da", "sv", "tr", "pl", "ko", "ru",
         "zh", "zh-hans", "zh-hant", "zh-cn", "zh-tw", "zh-hk", "el")

# A website is the item's own only when it is the site's root: no query, and a path of at most two locale segments
# (/en, /en-us, /us/en). github.com/someproject is not github.com's brand.
ROOT_PATH = re.compile(r"(/[a-z]{2}([-_][a-z]{2,4})?){0,2}", re.IGNORECASE)
# A root host is the registered domain, or it under www, wwwN or m.
ROOT_HOST = re.compile(r"(www\d*|m)?")
# A website on another subdomain (store.steampowered.com) claims its registered domain only when no item has the
# domain as a root host and at most this many items sit on its subdomains. That keeps a blog on wordpress.com, or one
# of 1,311 school sites under eq.edu.au, from owning the platform's domain.
MAX_SUBDOMAIN_CLAIMERS = 3

# Corporate group. P749 (parent organization), P127 (owned by) and P178 (developer) give the item's parents; P355
# (subsidiary), P199 (business division) and P1830 (owner of) give its children. Instagram reaches Meta only through
# P178, and LinkedIn reaches Microsoft only through Microsoft's P1830. P1830 is walked down only, never up: owners also
# list portfolio stakes there without a share, and one such owner lists Apple next to Adobe, Teva and Tiffany. A
# statement counts unless deprecated, ended (P582) or, for P127 and P1830, a minority stake (P1107 share below 0.5):
# BlackRock owns 7% of Microsoft but is not in its group. The group is the own domains of everything within DOWN_DEPTH
# levels below the item and below each ancestor up to UP_DEPTH levels above it. Climbing stops at the first level that
# would take the group past MAX_GROUP_DOMAINS: Microsoft's group has about 300, Disney's 340, while the Russian and
# Chinese governments pass 600.
UP_DEPTH = 3
DOWN_DEPTH = 3
MAX_GROUP_DOMAINS = 500
MIN_SHARE = 0.5

# Targets that name no brand, besides any whose slug contains "generic".
GENERIC_TARGETS = {"other", "otheruk", "unknown", "miscellaneous"}
COVERAGE_RANKS = (1_000, 10_000, 100_000, 1_000_000)

PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX pq: <http://www.wikidata.org/prop/qualifier/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX schema: <http://schema.org/>
"""
# Every non-deprecated website, not only the best-ranked: Google LLC prefers about.google over google.com.
P856_QUERY = """SELECT ?item ?url WHERE {
  ?item p:P856 ?st . ?st ps:P856 ?url .
  MINUS { ?st wikibase:rank wikibase:DeprecatedRank }
  MINUS { ?item wdt:P31 wd:Q5 }
}"""
EDGE_QUERY = """SELECT ?s ?p ?o ?share WHERE {
  { ?s p:P749 ?st . ?st ps:P749 ?o . BIND("P749" AS ?p) }
  UNION { ?s p:P127 ?st . ?st ps:P127 ?o . BIND("P127" AS ?p) OPTIONAL { ?st pq:P1107 ?share } }
  UNION { ?s p:P355 ?st . ?st ps:P355 ?o . BIND("P355" AS ?p) }
  UNION { ?s p:P199 ?st . ?st ps:P199 ?o . BIND("P199" AS ?p) }
  UNION { ?s p:P1830 ?st . ?st ps:P1830 ?o . BIND("P1830" AS ?p) OPTIONAL { ?st pq:P1107 ?share } }
  UNION { ?s p:P178 ?st . ?st ps:P178 ?o . BIND("P178" AS ?p) }
  MINUS { ?st wikibase:rank wikibase:DeprecatedRank }
  MINUS { ?st pq:P582 ?end }
  MINUS { ?s wdt:P31 wd:Q5 }
  MINUS { ?o wdt:P31 wd:Q5 }
}"""
# Properties whose subject is the parent; for P749 and P127 the subject is the child.
PARENT_FIRST = ("P355", "P199", "P1830")
DOWN_ONLY = ("P1830",)
TEXT_QUERY = """SELECT ?item ?kind ?text WHERE {{
  VALUES ?item {{ {items} }}
  {{ ?item rdfs:label ?text BIND("label" AS ?kind) }}
  UNION {{ ?item skos:altLabel ?text BIND("alias" AS ?kind) }}
  UNION {{ ?item schema:description ?text FILTER(LANG(?text) = "en") BIND("description" AS ?kind) }}
  FILTER(LANG(?text) IN ({langs}))
}}"""
ANY_LABEL_QUERY = """SELECT ?item (MIN(STR(?label)) AS ?text) WHERE {{
  VALUES ?item {{ {items} }}
  ?item rdfs:label ?label
}} GROUP BY ?item"""
TEXT_CHUNK = 5_000

network_calls = 0
used_raw: list[str] = []


def fetch(name: str, url: str, form: dict | None = None, headers: dict | None = None, check=None) -> bytes:
    """Body of a GET, or of a form POST, cached at raw/<name>-<request hash>.gz with a .json sidecar. check(body)
    raises on a body that must not be cached."""
    global network_calls
    key = hashlib.sha256(json.dumps([url, form, headers], sort_keys=True).encode()).hexdigest()[:12]
    path = RAW / f"{name}-{key}.gz"
    used_raw.append(path.stem)
    if path.exists():
        return gzip.decompress(path.read_bytes())
    data = urllib.parse.urlencode(form).encode() if form else None
    req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT, **(headers or {})})
    for attempt in range(1, 8):
        network_calls += 1
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=1800) as resp:
                body, date = resp.read(), resp.headers.get("Date")
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 502, 503, 504) or attempt == 7:
                raise
            print(f"  {name}: HTTP {e.code}, retry in {60 * attempt} s", flush=True)
            time.sleep(60 * attempt)
    print(f"  fetched {path.name}: {len(body) / 1e6:.1f} MB in {time.perf_counter() - t0:.0f} s", flush=True)
    if check:
        check(body)
    RAW.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps({"url": url, "date": date, "bytes": len(body)}) + "\n")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(body, mtime=0))
    os.replace(tmp, path)
    return body


def complete(body: bytes) -> None:
    """QLever streams a result and, when the query times out midway, appends an error to the partial body."""
    if b"!!!!>># An error has occurred" in body[-4096:]:
        raise RuntimeError(body[-4096:].decode(errors="replace").rsplit("!!!!>>", 1)[1])


def sparql_tsv(name: str, query: str) -> list[list[str]]:
    """Rows of a QLever query as TSV cells, header dropped. Only for queries that return IRIs."""
    body = fetch(name, QLEVER, {"query": PREFIXES + query}, {"Accept": "text/tab-separated-values"}, check=complete)
    return [line.split("\t") for line in body.decode().split("\n")[1:] if line]


def wdqs_json(name: str, query: str) -> list[dict]:
    """Bindings of a WDQS query. A body that does not parse is never cached."""
    accept = {"Accept": "application/sparql-results+json"}
    body = fetch(name, WDQS, {"query": PREFIXES + query}, accept, check=json.loads)
    return json.loads(body)["results"]["bindings"]


def qid(iri: str) -> str | None:
    """Q-id of an item IRI, bare or in <>; None for lexemes, properties and blank nodes."""
    iri = iri.strip("<>")
    return iri[len(ENTITY):] if iri.startswith(ENTITY + "Q") else None


def qnum(q: str) -> int:
    return int(q[1:])


def to_ascii(host: str) -> str:
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError:
        return host


def website(url: str) -> tuple[str, bool] | None:
    """(registered domain, whether the host is a root host) of a site-root URL; None for any other URL."""
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").rstrip(".")
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or "." not in host or parts.query:
        return None
    if not ROOT_PATH.fullmatch(parts.path.rstrip("/")):
        return None
    try:
        ipaddress.ip_address(host)
        return None
    except ValueError:
        pass
    domain, host = reg_domain(host), to_ascii(host)
    sub = host[: -len(domain)].rstrip(".") if host.endswith(domain) else host
    return domain, bool(ROOT_HOST.fullmatch(sub))


def domain_label(domain: str) -> str:
    """Second-level label: netflix from netflix.com, sbisec from sbisec.co.jp, in Unicode for IDNs."""
    label = domain.split(".", 1)[0]
    try:
        return label.encode("ascii").decode("idna") if label.startswith("xn--") else label
    except UnicodeError:
        return label


def slug(s: str) -> str:
    """Lowercase ASCII alphanumerics after HTML unescaping and folding accents: at&amp;t -> att."""
    s = unicodedata.normalize("NFKD", html.unescape(s).lower())
    return "".join(c for c in s if c.isascii() and c.isalnum())


@lru_cache(maxsize=None)
def zipf(alias: str) -> float:
    return zipf_frequency(alias.lower(), "en")


def load_tranco() -> dict[str, int]:
    """Best rank per registered domain."""
    ranks: dict[str, int] = {}
    for line in fetch("tranco", TRANCO_URL).decode().split():
        rank, domain = line.split(",")
        ranks.setdefault(reg_domain(domain), int(rank))
    return ranks


def load_own_domains() -> tuple[dict[str, set[str]], dict]:
    """Registered domains each item's websites claim, after the root-host and subdomain rules."""
    roots: dict[str, set[str]] = defaultdict(set)
    subs: dict[str, set[str]] = defaultdict(set)
    sub_claimers: dict[str, set[str]] = defaultdict(set)
    n_rows = 0
    for item, url in sparql_tsv("p856", P856_QUERY):
        n_rows += 1
        q = qid(item)
        site = website(url.strip("<>")) if q else None
        if site is None:
            continue
        domain, is_root = site
        if is_root:
            roots[q].add(domain)
        else:
            subs[q].add(domain)
            sub_claimers[domain].add(q)
    root_domains = set().union(*roots.values())
    own = {q: set(ds) for q, ds in roots.items()}
    n_sub = 0
    for q, ds in subs.items():
        kept = {d for d in ds if d not in root_domains and len(sub_claimers[d]) <= MAX_SUBDOMAIN_CLAIMERS}
        if kept:
            n_sub += 1
            own.setdefault(q, set()).update(kept)
    stats = {"p856_statements": n_rows, "items_with_own_domain": len(own), "items_with_subdomain_claim": n_sub}
    return own, stats


def majority(share: str) -> bool:
    """An ownership statement with no P1107 share, or a share of at least MIN_SHARE (given as 0-1, or by some editors
    as a percentage). An unknown share is a stake of unknown size, so it does not count."""
    if not share:
        return True
    try:
        value = float(share.split("^^")[0].strip('"'))
    except ValueError:
        return False
    return (value / 100 if value > 1 else value) >= MIN_SHARE


def load_edges() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Parent and child sets from the current ownership statements, both readings of each."""
    parents: dict[str, set[str]] = defaultdict(set)
    children: dict[str, set[str]] = defaultdict(set)
    for s, p, o, share in sparql_tsv("edges", EDGE_QUERY):
        s, o = qid(s), qid(o)
        if not s or not o or s == o or not majority(share):
            continue
        prop = p.strip('"')
        child, parent = (o, s) if prop in PARENT_FIRST else (s, o)
        if prop not in DOWN_ONLY:
            parents[child].add(parent)
        children[parent].add(child)
    return parents, children


def group_domains(q: str, parents: dict, children: dict, own: dict, below: dict) -> set[str]:
    """Own domains of everything within DOWN_DEPTH below the item and below each ancestor up to UP_DEPTH, climbing
    while the union stays within MAX_GROUP_DOMAINS. below caches each node's domains, or None past the cap."""

    def under(x: str) -> frozenset | None:
        if x not in below:
            seen, frontier, domains = {x}, {x}, set(own.get(x, ()))
            for _ in range(DOWN_DEPTH):
                frontier = {c for r in frontier for c in children.get(r, ())} - seen
                seen |= frontier
                for c in frontier:
                    domains.update(own.get(c, ()))
                if len(domains) > MAX_GROUP_DOMAINS:
                    break
            below[x] = frozenset(domains) if len(domains) <= MAX_GROUP_DOMAINS else None
        return below[x]

    group = under(q)
    if group is None:
        return set(own[q])
    level, seen = {q}, {q}
    for _ in range(UP_DEPTH):
        level = {p for x in level for p in parents.get(x, ())} - seen
        parts = [under(x) for x in level]
        if not level or None in parts:
            break
        wider = group.union(*parts)
        if len(wider) > MAX_GROUP_DOMAINS:
            break
        seen |= level
        group = wider
    return set(group)


def load_texts(items: list[str]) -> tuple[dict, dict, dict]:
    """Labels and aliases per item as (language, kind, text) lists, the English description, and any label."""
    langs = ", ".join(f'"{lang}"' for lang in LANGS)
    texts: dict[str, list] = defaultdict(list)
    descriptions: dict[str, str] = {}
    order = {lang: i for i, lang in enumerate(LANGS)}
    for i in range(0, len(items), TEXT_CHUNK):
        chunk = " ".join(f"wd:{q}" for q in items[i : i + TEXT_CHUNK])
        for b in wdqs_json(f"text-{i // TEXT_CHUNK:02d}", TEXT_QUERY.format(items=chunk, langs=langs)):
            q, kind, text = qid(b["item"]["value"]), b["kind"]["value"], b["text"]["value"].strip()
            if kind == "description":
                descriptions[q] = text
            elif text:
                texts[q].append((order[b["text"]["xml:lang"]], kind != "label", text))
    missing = [q for q in items if not any(not is_alias for _, is_alias, _ in texts[q])]
    any_label = {}
    for i in range(0, len(missing), TEXT_CHUNK):
        chunk = " ".join(f"wd:{q}" for q in missing[i : i + TEXT_CHUNK])
        for b in wdqs_json(f"anylabel-{i // TEXT_CHUNK:02d}", ANY_LABEL_QUERY.format(items=chunk)):
            any_label[qid(b["item"]["value"])] = b["text"]["value"].strip()
    return texts, descriptions, any_label


def dedupe(strings) -> list[str]:
    seen, out = set(), []
    for s in strings:
        if s and s.casefold() not in seen:
            seen.add(s.casefold())
            out.append(s)
    return out


def build_rows(seeds, own, ranks, parents, children) -> tuple[list[dict], dict]:
    texts, descriptions, any_label = load_texts(seeds)
    rows, n_grouped, below = [], 0, {}

    def by_rank(domain: str) -> tuple[int, str]:
        return ranks.get(domain, len(ranks) + 1), domain

    for q in seeds:
        own_domains = sorted(own[q], key=by_rank)
        group = sorted(group_domains(q, parents, children, own, below) - own[q], key=by_rank)
        n_grouped += bool(group)
        item_texts = sorted(texts[q])
        labels = [t for _, is_alias, t in item_texts if not is_alias]
        name = labels[0] if labels else any_label.get(q, "")
        aliases = dedupe([name] + [t for _, _, t in item_texts] + [domain_label(d) for d in own_domains])
        rows.append({
            "brand": q,
            "name": name,
            "description": descriptions.get(q, ""),
            "aliases": aliases,
            "alias_zipf": [zipf(a) for a in aliases],
            "domains": own_domains + group,
            "rank": ranks[own_domains[0]],
            "_wikidata_aliases": {slug(t) for _, _, t in item_texts},
        })
    return rows, {"rows_with_group_domains": n_grouped, "rows_without_label": sum(not r["name"] for r in rows)}


def map_targets(rows: list[dict], targets: list[str]) -> dict[str, str | None]:
    """Target slug to the row whose name or alias slug equals it: best rank, then name over Wikidata alias over
    domain label, then lowest Q-number."""
    best: dict[str, tuple] = {}
    for r in rows:
        for a in r["aliases"]:
            s = slug(a)
            kind = 0 if a == r["name"] else 1 if s in r["_wikidata_aliases"] else 2
            key = (r["rank"], kind, qnum(r["brand"]), r["brand"])
            if s and (s not in best or key < best[s]):
                best[s] = key
    out = {}
    for t in targets:
        s = slug(t)
        out[t] = None if s in GENERIC_TARGETS or "generic" in s or s not in best else best[s][3]
    return out


def coverage(phish: pl.DataFrame, mapping: dict, ranks_by_brand: dict) -> dict:
    """Share of phish rows whose target maps to a row of rank at most k, for each cutoff k."""
    brand_rank = [ranks_by_brand.get(mapping.get(t)) for t in phish["target"].to_list()]
    n = len(brand_rank)
    return {"rows": n, **{f"rank<={k}": round(sum(r is not None and r <= k for r in brand_rank) / n, 4)
                          for k in COVERAGE_RANKS}}


def write_atomic(path: Path, write) -> None:
    tmp = path.with_suffix(".tmp")
    write(tmp)
    os.replace(tmp, path)


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    ranks = load_tranco()
    own, counts = load_own_domains()
    parents, children = load_edges()
    seeds = sorted((q for q, ds in own.items() if any(d in ranks for d in ds)),
                   key=lambda q: (min(ranks.get(d, len(ranks) + 1) for d in own[q]), qnum(q)))
    rows, row_counts = build_rows(seeds, own, ranks, parents, children)
    counts |= {"seed_items": len(seeds), **row_counts}

    phish = pl.concat(
        pl.read_parquet(p, columns=["sha256", "target", "y"]).filter(pl.col("y") == 1).with_columns(split=pl.lit(split))
        for split in ("train", "test") for p in sorted(FEATURES.glob(f"{split}-*.parquet"))
    )
    targets = sorted(phish["target"].drop_nulls().unique().to_list())
    mapping = map_targets(rows, targets)

    brands = pl.DataFrame(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        schema={"brand": pl.String, "name": pl.String, "description": pl.String, "aliases": pl.List(pl.String),
                "alias_zipf": pl.List(pl.Float64), "domains": pl.List(pl.String), "rank": pl.Int32},
    )
    write_atomic(OUT / "brands.parquet", brands.write_parquet)
    write_atomic(OUT / "targets.parquet", pl.DataFrame({"target": targets, "brand": [mapping[t] for t in targets]},
                                                       schema={"target": pl.String, "brand": pl.String}).write_parquet)

    rank_of = dict(zip(brands["brand"], brands["rank"]))
    bench = set(BENCHMARK_PHISH.read_text().split())
    test_bench = phish.filter((pl.col("split") == "test") & pl.col("sha256").is_in(bench))
    stats = json.loads(fetch("qlever-stats", QLEVER + "?cmd=stats"))
    sidecars = {name: json.loads((RAW / f"{name}.json").read_text()) for name in sorted(set(used_raw))}
    meta = {
        "tranco": {"list_id": TRANCO_ID, "created": TRANCO_CREATED, "url": TRANCO_URL, "domains": len(ranks)},
        "wikidata": {"statements": QLEVER, "qlever_index": stats.get("name-index"),
                     "qlever_server": stats.get("version-server"), "texts": WDQS,
                     "fetched": {name: s["date"] for name, s in sidecars.items()}},
        "languages": list(LANGS),
        "rules": {"root_path": ROOT_PATH.pattern, "root_host": ROOT_HOST.pattern,
                  "max_subdomain_claimers": MAX_SUBDOMAIN_CLAIMERS, "up_depth": UP_DEPTH,
                  "down_depth": DOWN_DEPTH, "max_group_domains": MAX_GROUP_DOMAINS,
                  "min_share": MIN_SHARE},
        "counts": counts | {
            "rows": brands.height,
            "aliases": int(brands["aliases"].list.len().sum()),
            "domains": int(brands["domains"].list.len().sum()),
            "targets": len(targets),
            "targets_mapped": sum(v is not None for v in mapping.values()),
        },
        "coverage": {
            "train_phish": coverage(phish.filter(pl.col("split") == "train"), mapping, rank_of),
            "benchmark_phish_reported_not_used": coverage(test_bench, mapping, rank_of),
        },
    }
    write_atomic(OUT / "meta.json", lambda tmp: tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n"))
    print(json.dumps(meta["counts"] | meta["coverage"], indent=2))
    print(f"network calls: {network_calls}, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
