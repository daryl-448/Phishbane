"""Build brand rows for DeFi projects, crypto exchanges and wallets, for C3's candidate (c).

Rows come from DefiLlama's protocol list, CoinGecko's exchange list and the hand list WALLETS below. The table has
brands.parquet's schema, so pl.concat with it feeds antiphish.brands.Matcher unchanged; rank is null on every row.
brands.parquet and its siblings are frozen for U5 and this script never writes them.

Writes data/brands/crypto.parquet and data/brands/crypto-meta.json. Every network response is cached gzipped under
data/brands/raw/crypto/, keyed by a hash of the request, so a rerun with the cache present makes no network calls
and writes identical files.
"""

import gzip
import hashlib
import ipaddress
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import polars as pl

from antiphish.views import page_url, reg_domain, url_host

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "brands"
RAW = OUT / "raw" / "crypto"
USER_AGENT = "anti-phish-research/0.1"

DEFILLAMA_URL = "https://api.llama.fi/protocols"
DEFILLAMA_TOP = 500  # protocols with a url, by largest tvl
VERSION_SUFFIX = re.compile(r"\s+v\d+(\.\d+)?$", re.IGNORECASE)  # "Aave V3" also reads "Aave"

COINGECKO_URL = "https://api.coingecko.com/api/v3/exchanges?per_page=250&page={page}"
COINGECKO_PAGES = 4
COINGECKO_TOP = 200  # exchanges with a url, by smallest trust_score_rank
COINGECKO_PAUSE_S = 15  # between network calls; the keyless API allows a few calls a minute
EXCHANGE_SUFFIX = re.compile(r"\s+(Exchange|Global|Pro)$")  # "Gate.io Exchange" also reads "Gate.io"

BRANDS_SCHEMA = {"brand": pl.String, "name": pl.String, "description": pl.String, "aliases": pl.List(pl.String),
                 "domains": pl.List(pl.String), "rank": pl.Int32}

# Shared platforms: a project whose url is a page on one of these does not own the domain. Tenants of a private
# public suffix (foo.github.io, foo.notion.site) are their own registered domain under reg_domain and stay.
PLATFORMS = frozenset({
    "github.com", "gitbook.io", "gitlab.com", "medium.com", "twitter.com", "x.com", "t.me", "telegram.me",
    "telegram.org", "discord.gg", "discord.com", "linktr.ee", "google.com", "notion.site", "notion.so",
    "substack.com", "mirror.xyz", "youtube.com", "facebook.com", "instagram.com", "reddit.com", "linkedin.com",
    "carrd.co", "wixsite.com", "webflow.io", "vercel.app", "netlify.app", "pages.dev", "defillama.com",
    "coingecko.com", "coinmarketcap.com", "etherscan.io",
})

# Wallet vendors and the registered domains of their official sites. Only domains known to be the vendor's own.
WALLETS = {
    "MetaMask": ("metamask.io",),
    "Trezor": ("trezor.io",),
    "Ledger": ("ledger.com",),
    "Phantom": ("phantom.com", "phantom.app"),
    "Trust Wallet": ("trustwallet.com",),
    "Exodus": ("exodus.com",),
    "Coinbase Wallet": ("coinbase.com",),
    "Rabby": ("rabby.io",),
    "Keplr": ("keplr.app",),
    "Solflare": ("solflare.com",),
    "Backpack": ("backpack.app",),
    "SafePal": ("safepal.com",),
    "Tangem": ("tangem.com",),
    "Zerion": ("zerion.io",),
    "Rainbow": ("rainbow.me",),
    "Argent": ("argent.xyz",),
    "Atomic Wallet": ("atomicwallet.io",),
    "Electrum": ("electrum.org",),
    "BlueWallet": ("bluewallet.io",),
    "Wasabi": ("wasabiwallet.io",),
    "Sparrow": ("sparrowwallet.com",),
    "Mycelium": ("mycelium.com",),
    "Guarda": ("guarda.com",),
    "Coinomi": ("coinomi.com",),
    "Keystone": ("keyst.one",),
    "Ellipal": ("ellipal.com",),
    "Safe": ("safe.global",),
    "WalletConnect": ("walletconnect.com", "walletconnect.network", "reown.com"),
    "Tonkeeper": ("tonkeeper.com",),
    "TronLink": ("tronlink.org",),
    "Zengo": ("zengo.com",),
    "OKX Wallet": ("okx.com",),
    "Bitget Wallet": ("bitget.com",),
}
# Other names the same products go by.
WALLET_ALIASES = {"WalletConnect": ("Reown",), "Safe": ("Gnosis Safe",), "Bitget Wallet": ("BitKeep",)}

network_calls = 0
used_raw: list[str] = []


def fetch(name: str, url: str) -> bytes:
    """Body of a GET that parses as JSON, cached at raw/crypto/<name>-<request hash>.gz with a .json sidecar."""
    global network_calls
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    key = hashlib.sha256(json.dumps([url, headers], sort_keys=True).encode()).hexdigest()[:12]
    path = RAW / f"{name}-{key}.gz"
    used_raw.append(path.stem)
    if path.exists():
        return gzip.decompress(path.read_bytes())
    if network_calls and "coingecko" in url:
        time.sleep(COINGECKO_PAUSE_S)
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(1, 6):
        network_calls += 1
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                body, date = resp.read(), resp.headers.get("Date")
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 502, 503, 504) or attempt == 5:
                raise
            print(f"  {name}: HTTP {e.code}, retry in {60 * attempt} s", flush=True)
            time.sleep(60 * attempt)
    json.loads(body)
    print(f"  fetched {path.name}: {len(body) / 1e6:.1f} MB", flush=True)
    RAW.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps({"url": url, "date": date, "bytes": len(body)}) + "\n")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(body, mtime=0))
    os.replace(tmp, path)
    return body


def site_domain(url: str | None) -> str | None:
    """Registered domain of a site URL; None for an empty URL, an IP or a single-label host."""
    host = url_host(page_url(url)).rstrip(".") if url and url.strip() else ""
    if "." not in host:
        return None
    try:
        ipaddress.ip_address(host)
        return None
    except ValueError:
        return reg_domain(host)


def dedupe(strings) -> list[str]:
    seen, out = set(), []
    for s in strings:
        s = s.strip()
        if s and s.casefold() not in seen:
            seen.add(s.casefold())
            out.append(s)
    return out


def row(brand: str, name: str, description: str, aliases, domains) -> dict:
    return {"brand": brand, "name": name, "description": description, "aliases": dedupe(aliases),
            "domains": sorted(set(domains)), "rank": None}


def defillama_rows(protocols: list[dict], top: int = DEFILLAMA_TOP) -> list[dict]:
    """The top protocols by tvl among those with a url, largest first."""
    ranked = sorted((p for p in protocols if site_domain(p.get("url")) and p.get("tvl") is not None),
                    key=lambda p: (-p["tvl"], p["slug"]))
    return [row(f"defillama:{p['slug']}", p["name"], f"DefiLlama {p.get('category') or ''}".strip(),
                [p["name"], VERSION_SUFFIX.sub("", p["name"])], [site_domain(p["url"])]) for p in ranked[:top]]


def coingecko_rows(exchanges: list[dict], top: int = COINGECKO_TOP) -> list[dict]:
    """The top exchanges by trust_score_rank among those with a url, most trusted first."""
    ranked = sorted((e for e in exchanges if site_domain(e.get("url")) and e.get("trust_score_rank") is not None),
                    key=lambda e: (e["trust_score_rank"], e["id"]))
    return [row(f"coingecko:{e['id']}", e["name"], "CoinGecko exchange",
                [e["name"], EXCHANGE_SUFFIX.sub("", e["name"])], [site_domain(e["url"])]) for e in ranked[:top]]


def wallet_rows() -> list[dict]:
    return [row(f"wallet:{re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')}", name, "wallet",
                [name, *WALLET_ALIASES.get(name, ())], domains) for name, domains in WALLETS.items()]


def drop_platforms(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(rows kept, rows dropped): a row is dropped when any of its domains is a shared platform."""
    kept, dropped = [], []
    for r in rows:
        (dropped if PLATFORMS.intersection(r["domains"]) else kept).append(r)
    return kept, dropped


def table(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=BRANDS_SCHEMA)


def write_atomic(path: Path, write) -> None:
    tmp = path.with_suffix(".tmp")
    write(tmp)
    os.replace(tmp, path)


def main() -> None:
    protocols = json.loads(fetch("defillama-protocols", DEFILLAMA_URL))
    exchanges = [e for page in range(1, COINGECKO_PAGES + 1)
                 for e in json.loads(fetch(f"coingecko-exchanges-p{page}", COINGECKO_URL.format(page=page)))]
    sources = {"defillama": defillama_rows(protocols), "coingecko": coingecko_rows(exchanges), "wallet": wallet_rows()}
    kept, dropped = {}, {}
    for source, rows in sources.items():
        kept[source], dropped[source] = drop_platforms(rows)
    crypto = table([r for rows in kept.values() for r in rows])
    if crypto["brand"].n_unique() != crypto.height:
        raise RuntimeError("duplicate brand ids")
    OUT.mkdir(parents=True, exist_ok=True)
    write_atomic(OUT / "crypto.parquet", crypto.write_parquet)

    sidecars = {name: json.loads((RAW / f"{name}.json").read_text()) for name in sorted(set(used_raw))}
    meta = {
        "sources": {"defillama": DEFILLAMA_URL, "coingecko": [COINGECKO_URL.format(page=p)
                                                             for p in range(1, COINGECKO_PAGES + 1)]},
        "fetched": {name: s["date"] for name, s in sidecars.items()},
        "filters": {"defillama_top": DEFILLAMA_TOP, "version_suffix": VERSION_SUFFIX.pattern,
                    "coingecko_pages": COINGECKO_PAGES, "coingecko_top": COINGECKO_TOP,
                    "exchange_suffix": EXCHANGE_SUFFIX.pattern, "platforms": sorted(PLATFORMS),
                    "wallets": len(WALLETS)},
        "counts": {"defillama_protocols": len(protocols), "coingecko_exchanges": len(exchanges),
                   **{f"{s}_selected": len(sources[s]) for s in sources},
                   **{f"{s}_rows": len(kept[s]) for s in kept}, "rows": crypto.height,
                   "aliases": int(crypto["aliases"].list.len().sum()),
                   "domains": int(crypto["domains"].list.len().sum())},
        "dropped_platform": {s: [{"brand": r["brand"], "domains": r["domains"]} for r in rs]
                             for s, rs in dropped.items()},
    }
    write_atomic(OUT / "crypto-meta.json",
                 lambda tmp: tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n"))
    print(json.dumps(meta["counts"] | {"dropped_platform": meta["dropped_platform"]}, indent=2))
    print(f"network calls: {network_calls}")


if __name__ == "__main__":
    main()
