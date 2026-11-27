"""Import the crypto scam pages that scripts/fetch_crypto.py fetched into one table (docs/PLAN.md, C2).

    flock <heavy.lock> .venv/bin/python scripts/import_pages.py [--workers 3]
    .venv/bin/python scripts/import_pages.py --summary

Writes data/crypto/pages.parquet, one PAGES row per source page with its drop reason, dropped pages included, and
data/crypto/features.parquet, the StaticView row of every page with HTML. The saved HTML and MHTML are parsed, never
executed or followed, and no URL in them is fetched.

A ScamFerret page is its gunzipped top page, decoded as UTF-8 or else as the charset it declares. A ScamWeb page is
the text/html part of its MHTML at Snapshot-Content-Location, else the first text/html part. A page that ScamWeb saved
from the Wayback Machine loses what the Wayback Machine inserted (its toolbar, its head includes, and its trailing
comments), and each archive URL in it becomes the original URL again. Every page keeps the URL its source lists.

DROPS lists the drop reasons; a page gets the first that applies. dead_page is the frozen DEAD table over the title
and text, for both labels. The deduplication reads only sha256, reg_domain, dom_keys and dom_counts of PhreshPhish
train (val included), and compares pages by the cosine of their stage1.dom_paths vectors: near_sim and near_sha are a
page's nearest train page, cross_sim and cross_sha a development page's nearest held-out page of its own dataset. The
cross-part drops remove development pages only, so the held-out parts stay as published. NEAR_DUP comes from the
hand check of runs/crypto_zs/near-dup-pairs.tsv. hand_scam and hand_dead come from HAND_LABELS, a hand label of every
ScamFerret development page that its source calls a legitimate crypto site. --summary prints the check tables from
the written files.
"""

import os

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import argparse
import email
import email.errors
import email.policy
import email.utils
import gzip
import hashlib
import json
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from difflib import SequenceMatcher
from multiprocessing import get_context
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from antiphish.crypto import asks_for
from antiphish.stage1 import dom_paths
from antiphish.views import SCHEMA, page_url, reg_domain, static_view, url_host
from fetch_crypto import MANIFEST, SF_DIR, SF_PARTS, SOURCES, SW_DIR, SW_PARTS, scamferret_lists, scamweb_key

ROOT = Path(__file__).resolve().parent.parent
CRYPTO = ROOT / "data" / "crypto"
PAGES_PATH = CRYPTO / "pages.parquet"
FEATURES_PATH = CRYPTO / "features.parquet"
TRAIN = ROOT / "data" / "features"

NEAR_DUP = 0.90
HAND_LABELS = ROOT / "runs" / "crypto_zs" / "legit-crypto-labels.tsv"
HAND_DROPS = {"scam": "hand_scam", "dead": "hand_dead"}
TITLE_SIM = 0.30  # ScamWeb's audit_mhtml.classify_mhtml_record
DENSE_BYTES = 500_000_000
DROPS = (
    "missing_archive",
    "archive_mismatch",
    "dead_page",
    "train_domain",
    "train_near_dup",
    "cross_part_host",
    "cross_part_near_dup",
    *HAND_DROPS.values(),
)

PAGES = pa.schema(
    [
        ("sha256", pa.string()),
        ("dataset", pa.string()),
        ("page_id", pa.string()),
        ("part", pa.string()),
        ("category", pa.string()),
        ("label", pa.string()),
        ("threat", pa.string()),
        ("subtype", pa.string()),
        ("url", pa.string()),
        ("archive", pa.string()),
        ("date", pa.date32()),
        ("ask", pa.string()),
        ("drop", pa.string()),
        ("near_sim", pa.float32()),
        ("near_sha", pa.string()),
        ("cross_sim", pa.float32()),
        ("cross_sha", pa.string()),
        ("html", pa.string()),
    ]
)

# Dead or placeholder pages, frozen after reading the title and text of the development pages only. name: (pattern
# over "<title> | <text>", whether it counts only on a page of under SHORT_WORDS words). The short-only patterns are
# phrases that a live page also shows, in a news item or a menu, so they count only where little else is on the page.
DEAD = {
    name: (re.compile(pattern, re.I), short)
    for name, (pattern, short) in {
        "for_sale": (r"\bdomain (?:name )?(?:is|may be) for sale\b|hugedomains|\bbuy this domain\b|このドメインを購入|"
                     r"は売り出し中です|販売用です|our domain experts", False),
        "parked": (r"domain parking|parked domain|recently been registered with namecheap|this domain is registered at "
                   r"dynadot|coming soon to register\.com|\| (?:kontakt )?[\w.-]+ \d{4} 著作権\. 不許複製 プライバシーポリシー$", False),
        "expired": (r"\bdomain (?:name )?(?:has|is) expired|срок регистрации домена .{0,80}ист[её]к", False),
        "suspended": (r"\baccount (?:has been )?suspended|\b(?:web)?site (?:has been |is )?suspended", False),
        "hosting_default": (r"^(?:domain )?default page \||you are all set to go! all you have to do now is upload|"
                            r"default (?:web)?page generated for .{0,60} by plesk|welcome to nginx|"
                            r"apache2? ?\w* default page|^fastpanel \||^index of /", False),
        "error_title": (r"^(?:40[34]\b|page not found|not found|site not found|access denied|forbidden|wayback machine \|)", False),
        "maintenance": (r"maintenance mode|mode maintenance|undergoing maintenance|\b(?:web)?site (?:is )?(?:currently )?"
                        r"(?:down for|under) maintenance|\bunder (?:re)?construction\b|\bcoming soon\b|"
                        r"will be available soon|we.?ll be back soon", True),
        "error": (r"(?<![\d(])\b40[34]\b(?![\d,.)])|not found|forbidden|access denied|bad gateway|service unavailable|"
                  r"internal server error|nicht verfügbar|not available", True),
    }.items()
}
SHORT_WORDS = 80
NO_TEXT_WORDS = 3

_META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([A-Za-z0-9_.:-]+)""", re.I)
_WAYBACK_PAGE = re.compile(r"https?://web\.archive\.org/web/(\d{8})\d{0,6}(?:[a-z]{2}_)?/(.+)", re.I | re.S)
_TOOLBAR = re.compile(r"<!--\s*BEGIN WAYBACK TOOLBAR INSERT\s*-->.*?<!--\s*END WAYBACK TOOLBAR INSERT\s*-->", re.I | re.S)
# The head include: the Wayback scripts and stylesheets before an End Wayback Rewrite JS Include comment, and the
# comment. A page that inserted archived HTML of its own can hold a second include, so each is matched wherever it is.
_INCLUDE = re.compile(
    r"<!--\s*End Wayback Rewrite JS Include\s*-->"
    r"|<link\b[^>]*?href=[\"']?(?:https?:)?//(?:web-static\.|web\.)?archive\.org/_static/[^>]*>"
    r"|<script\b[^>]*?src=[\"']?(?:https?:)?//(?:web-static\.|web\.)?archive\.org/(?:_static|includes)/[^>]*>\s*</script\s*>"
    r"|<script\b[^>]*>(?:(?!</script).)*?(?:__wm\.|archive_analytics|RufflePlayer)(?:(?!</script).)*</script\s*>",
    re.I | re.S,
)
_ARCHIVE_COMMENT = re.compile(r"<!--\s*(?:FILE ARCHIVED ON|playback timings).*?-->", re.I | re.S)
_ARCHIVE_URL = re.compile(r"(?:https?:)?//web\.archive\.org/web/\d{1,14}(?:[a-z]{2}_)?/", re.I)
_RELATIVE_ARCHIVE_URL = re.compile(r"(?<![\w.:/%-])/web/\d{14}(?:[a-z]{2}_)?/(?=(?:https?:)?//)", re.I)
# A root-relative URL that the Wayback Machine left alone, which the saved page resolved against web.archive.org.
_ARCHIVE_ROOT = re.compile(r"(?:https?:)?//web\.archive\.org(?=/(?!web/|_static/))", re.I)


def decode_html(data: bytes, charset: str | None = None) -> str:
    """UTF-8 when the bytes are UTF-8, else the charset the MIME part or the page declares, else UTF-8 with
    replacement characters."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    declared = charset or ((m := _META_CHARSET.search(data[:8192])) and m.group(1).decode("ascii"))
    try:
        return data.decode(declared or "utf-8", "replace")
    except LookupError:
        return data.decode("utf-8", "replace")


def parse_mhtml(data: bytes) -> tuple[str, date | None, str | None]:
    """(Snapshot-Content-Location, the Date header's date, the HTML of the saved page, or None without one)."""
    msg = email.message_from_bytes(data, policy=email.policy.compat32)
    saved = "".join((msg.get("Snapshot-Content-Location") or "").split())
    try:
        saved_on = email.utils.parsedate_to_datetime(msg.get("Date") or "").date()
    except (TypeError, ValueError):
        saved_on = None
    parts = [p for p in msg.walk() if not p.is_multipart() and p.get_content_type() == "text/html"]
    main = next((p for p in parts if "".join((p.get("Content-Location") or "").split()) == saved), parts[0] if parts else None)
    payload = main.get_payload(decode=True) if main else None
    html = decode_html(payload, main.get_content_charset()) if payload else None
    return saved, saved_on, html if html and html.strip() else None


def wayback(saved_url: str) -> tuple[date, str] | None:
    """(capture date, original URL) of a Wayback Machine snapshot URL, else None."""
    if not (m := _WAYBACK_PAGE.fullmatch(saved_url)):
        return None
    d = m.group(1)
    try:
        return date(int(d[:4]), int(d[4:6]), int(d[6:])), m.group(2)
    except ValueError:
        return None


def strip_wayback(html: str, original_url: str) -> str:
    """The page without what the Wayback Machine inserted, its archive URLs pointing at the original URLs again."""
    html = _ARCHIVE_COMMENT.sub("", _INCLUDE.sub("", _TOOLBAR.sub("", html)))
    html = _RELATIVE_ARCHIVE_URL.sub("", _ARCHIVE_URL.sub("", html))
    origin = urlsplit(page_url(original_url))
    return _ARCHIVE_ROOT.sub(f"{origin.scheme}://{origin.netloc}", html) if origin.netloc else html


def _normalized(s: str | None) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", (s or "").lower()).strip()


def title_similarity(a: str | None, b: str | None) -> float:
    """ScamWeb's audit_mhtml.title_similarity."""
    a, b = _normalized(a), _normalized(b)
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def archive_mismatch(listed_url: str, listed_title: str | None, saved_url: str, title: str) -> bool:
    """The saved page, unwrapped from the Wayback Machine, sits on another registered domain than the listed URL, and
    its title is unlike the listed title, as in ScamWeb's audit rule."""
    original = w[1] if (w := wayback(saved_url)) else saved_url
    listed, saved = reg_domain(url_host(page_url(listed_url))), reg_domain(url_host(page_url(original)))
    return bool(listed and saved and listed != saved and title_similarity(listed_title, title) < TITLE_SIM)


def dead_page(title: str, text: str) -> str | None:
    """The first DEAD pattern that the page matches, or no_text when its title and text hold under NO_TEXT_WORDS
    words, else None."""
    s, words = f"{title} | {text}", len(f"{title} {text}".split())
    if name := next((n for n, (pattern, short) in DEAD.items() if (words < SHORT_WORDS or not short) and pattern.search(s)), None):
        return name
    return "no_text" if words < NO_TEXT_WORDS else None


def page_sha(dataset: str, page_id: str) -> str:
    return hashlib.sha256(f"{dataset}/{page_id}".encode()).hexdigest()


def import_page(dataset: str, page_id: str, part: str, key: str, url: str, html: str | None, archive: str = "live",
                saved_on: date | None = None, saved_url: str | None = None, listed_title: str | None = None
                ) -> tuple[dict, dict | None, str | None]:
    """(PAGES row with no deduplication yet, StaticView row or None, the first drop reason of the page alone)."""
    source = SOURCES[(dataset, key)]
    sha = page_sha(dataset, page_id)
    row = {
        "sha256": sha, "dataset": dataset, "page_id": page_id, "part": part, "category": source.category,
        "label": source.label, "threat": source.threat, "subtype": source.subtype, "url": url, "archive": archive,
        "date": saved_on, "ask": None, "drop": None, "near_sim": None, "near_sha": None, "cross_sim": None,
        "cross_sha": None, "html": html,
    }
    if html is None:
        return row, None, "missing_archive"
    view = static_view({"sha256": sha, "url": url, "html": html, "label": source.label, "target": None,
                        "date": saved_on, "threat": source.threat, "subtype": source.subtype})
    row["ask"] = asks_for(html)
    if saved_url and archive_mismatch(url, listed_title, saved_url, view["title"]):
        return row, view, "archive_mismatch"
    return row, view, "dead_page" if dead_page(view["title"], view["text"]) else None


def listed_urls(text: str) -> dict[str, str]:
    """host: the first URL of a ScamFerret groundtruth_url.txt with that host."""
    out = {}
    for u in text.split():
        out.setdefault((urlsplit(u).hostname or "").lower(), u)
    return out


def scamferret_url(urls: dict[str, str], stem: str) -> str:
    """The listed URL whose host is the file stem, or the stem's www variant; the stem host when the list has
    neither, as for 11 files of ScamFerret's commit."""
    host = stem.lower()
    other = host[4:] if host.startswith("www.") else "www." + host
    return urls.get(host) or urls.get(other) or host


def scamferret_task(folder: str) -> list[tuple[dict, dict | None, str | None]]:
    s, kind, category = folder.split("/")
    kind = kind.removesuffix("_websites")
    urls = listed_urls((SF_DIR / folder / "groundtruth_url.txt").read_text())
    out = []
    for path in sorted((SF_DIR / folder / "toppage_html").glob("*.html.gz")):
        stem = path.name.removesuffix(".html.gz")
        try:
            html = decode_html(gzip.decompress(path.read_bytes()))
        except (OSError, EOFError):
            html = None
        out.append(import_page("scamferret", f"{s}/{kind}/{category}/{stem}", SF_PARTS[s], f"{kind}/{category}",
                               scamferret_url(urls, stem), html if html and html.strip() else None))
    return out


def scamweb_task(shard: Path, splits: dict[str, str]) -> list[tuple[dict, dict | None, str | None]]:
    out = []
    cols = ["sample_id", "category", "url", "title", "scam_type", "mhtml_bytes"]
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=1, columns=cols):
        r = batch.to_pylist()[0]
        try:
            saved, saved_on, html = parse_mhtml(r["mhtml_bytes"]) if r["mhtml_bytes"] else ("", None, None)
        except (email.errors.MessageError, ValueError, LookupError):
            saved, saved_on, html = "", None, None
        archive = "live"
        if w := wayback(saved):
            archive, saved_on = "wayback", w[0]
            html = strip_wayback(html, w[1]) if html else None
        out.append(import_page("scamweb", r["sample_id"], SW_PARTS[splits[r["sample_id"]]],
                               scamweb_key(r["category"], r["scam_type"]), r["url"], html, archive, saved_on,
                               saved or None, r["title"]))
    return out


def run_task(task: tuple, out: Path) -> list[tuple[dict, dict | None, str | None]]:
    """Import one ScamFerret list or one ScamWeb shard, write its PAGES rows to out, and return them without html."""
    rows = scamferret_task(task[1]) if task[0] == "scamferret" else scamweb_task(*task[1:])
    pq.write_table(pa.Table.from_pylist([r for r, _, _ in rows], schema=PAGES), out)
    return [({**r, "html": None}, view, drop) for r, view, drop in rows]


def nearest(queries: pl.DataFrame, refs: pl.DataFrame) -> pl.DataFrame:
    """sha256 of each query bag, its highest cosine to a ref bag (sim), and that ref's sha256 (sha); both null when
    there is no ref. Rows of stage1.dom_paths are unit L2, so a product is a cosine. The queries go in chunks whose
    dense block, with the sparse product before it, stays under DENSE_BYTES."""
    if queries.height == 0 or refs.height == 0:
        return queries.select("sha256", sim=pl.lit(None, pl.Float32), sha=pl.lit(None, pl.String))
    x, r, ref_ids = dom_paths(queries), dom_paths(refs).T.tocsr(), refs["sha256"].to_list()
    step = max(1, DENSE_BYTES // (20 * refs.height))
    sims, ids = [], []
    for i in range(0, queries.height, step):
        block = (x[i:i + step] @ r).toarray()
        best = block.argmax(axis=1)
        sims.append(block[np.arange(len(best)), best])
        ids += [ref_ids[j] for j in best]
    return pl.DataFrame({"sha256": queries["sha256"], "sim": np.concatenate(sims).astype(np.float32), "sha": ids},
                        schema={"sha256": pl.String, "sim": pl.Float32, "sha": pl.String})


def deduplicate(pages: pl.DataFrame, views: pl.DataFrame, train: pl.DataFrame) -> pl.DataFrame:
    """sha256, near_sim, near_sha, cross_sim, cross_sha, and whether the page's reg_domain occurs in train."""
    have = views.join(pages.select("sha256", "dataset", "part"), on="sha256")
    domains = train["reg_domain"].filter(train["reg_domain"] != "").unique().implode()
    near = nearest(have, train).rename({"sim": "near_sim", "sha": "near_sha"}).with_columns(
        train_domain=have["reg_domain"].is_in(domains))
    cross = [
        nearest(have.filter(in_dataset & (pl.col("part") == "dev")), have.filter(in_dataset & (pl.col("part") == "heldout")))
        for in_dataset in (pl.col("dataset") == d for d in have["dataset"].unique().sort())
    ]
    cross = pl.concat(cross).rename({"sim": "cross_sim", "sha": "cross_sha"})
    return near.join(cross, on="sha256", how="left")


def site(url: str) -> str:
    """The host of a listed URL without a leading www., the unit of the cross-part host rule."""
    return url_host(page_url(url)).lower().removeprefix("www.")


def hand_drops(path: Path) -> dict[str, str]:
    """The hand_scam or hand_dead reason of each ScamFerret page that the labels file marks scam or dead, by sha256."""
    labels = pl.read_csv(path, separator="\t", quote_char=None).filter(pl.col("verdict").is_in(list(HAND_DROPS)))
    return {page_sha("scamferret", r["page_id"]): HAND_DROPS[r["verdict"]] for r in labels.iter_rows(named=True)}


def assign_drops(
    pages: pl.DataFrame, alone: dict[str, str | None], dedup: pl.DataFrame, hand: dict[str, str] | None = None
) -> pl.DataFrame:
    """The first DROPS reason of each page. alone holds the reasons that need only the page itself, and hand the
    reasons from HAND_LABELS."""
    hosts = pages.select("sha256", "dataset", "part", host=pl.col("url").map_elements(site, pl.String))
    held = hosts.filter((pl.col("part") == "heldout") & (pl.col("host") != "")).select("dataset", "host").unique()
    alone = pl.DataFrame({"sha256": list(alone), "alone": list(alone.values())}, schema={"sha256": pl.String, "alone": pl.String})
    hand = pl.DataFrame({"sha256": list(hand or {}), "hand": list((hand or {}).values())}, schema={"sha256": pl.String, "hand": pl.String})
    df = (
        hosts.join(held.with_columns(held=True), on=["dataset", "host"], how="left")
        .join(dedup, on="sha256", how="left")
        .join(alone, on="sha256", how="left")
        .join(hand, on="sha256", how="left")
    )
    dev = pl.col("part") == "dev"
    drop = (
        pl.when(pl.col("alone").is_not_null()).then(pl.col("alone"))
        .when(pl.col("train_domain")).then(pl.lit("train_domain"))
        .when(pl.col("near_sim") >= NEAR_DUP).then(pl.lit("train_near_dup"))
        .when(dev & pl.col("held").fill_null(False)).then(pl.lit("cross_part_host"))
        .when(dev & (pl.col("cross_sim") >= NEAR_DUP)).then(pl.lit("cross_part_near_dup"))
        .otherwise(pl.col("hand"))
    )
    return df.select("sha256", drop.alias("drop"), "near_sim", "near_sha", "cross_sim", "cross_sha")


def write_pages(parts: list[Path], drops: pl.DataFrame, dst: Path) -> None:
    """Stream the PAGES rows of each part file into dst, in part order, with the drop and deduplication columns."""
    by_sha = {r["sha256"]: r for r in drops.iter_rows(named=True)}
    tmp = dst.with_name(dst.name + ".tmp")
    with pq.ParquetWriter(tmp, PAGES, compression="zstd") as writer:
        for part in parts:
            for batch in pq.ParquetFile(part).iter_batches(batch_size=64):
                rows = [{**r, **by_sha[r["sha256"]]} for r in batch.to_pylist()]
                writer.write_table(pa.Table.from_pylist(rows, schema=PAGES))
    os.replace(tmp, dst)


def tasks() -> list[tuple]:
    rows = json.loads(MANIFEST.read_text())["scamweb"]["rows"]
    splits = {s: r["split"] for s, r in rows.items()}
    shards = sorted({r["shard"] for r in rows.values()})
    return [("scamferret", f) for f in sorted(scamferret_lists())] + [("scamweb", SW_DIR / s, splits) for s in shards]


def histogram(values: pl.Series) -> str:
    edges = [round(0.5 + 0.05 * i, 2) for i in range(11)]
    v = values.drop_nulls()
    cells = [f"<0.5: {(v < 0.5).sum()}"]
    cells += [f"[{a:.2f},{b:.2f}): {((v >= a) & (v < b)).sum()}" for a, b in zip(edges, edges[1:])]
    return ", ".join(cells + [f"1.00: {(v >= 1.0).sum()}"])


def summary(pages: pl.DataFrame, views: pl.DataFrame) -> str:
    """The check tables of docs/PLAN.md C2's import, from the written files."""
    lines = ["pages by dataset, part, category and drop:"]
    counts = pages.group_by("dataset", "part", "category", "drop").len().sort("dataset", "part", "category", "drop")
    lines += [f"  {d} {p} {c} {drop or 'kept'}: {n}" for d, p, c, drop, n in counts.iter_rows()]
    lines.append("Wayback share by dataset and label:")
    share = pages.group_by("dataset", "label").agg(n=pl.len(), wayback=(pl.col("archive") == "wayback").sum()).sort("dataset", "label")
    lines += [f"  {d} {lab}: {w} of {n} ({w / n:.1%})" for d, lab, n, w in share.iter_rows()]
    way = views.join(pages.filter(pl.col("archive") == "wayback").select("sha256", "page_id"), on="sha256")
    cols = ["link_domains", "script_domains", "form_actions"]
    left = way.filter(pl.any_horizontal(pl.col(c).str.contains(r"(^| )([a-z0-9-]+\.)?archive\.org( |$)") for c in cols))
    lines.append(f"Wayback pages with archive.org in link, script or form domains after the rewrite: {left.height} of {way.height}")
    lines += [f"  {r['page_id']}: links {r['link_domains'][:120]} | scripts {r['script_domains'][:80]} | forms {r['form_actions'][:80]}"
              for r in left.head(5).iter_rows(named=True)]
    sw = pages.filter(pl.col("dataset") == "scamweb")
    lines.append(f"ScamWeb missing_archive {(sw['drop'] == 'missing_archive').sum()} and archive_mismatch "
                 f"{(sw['drop'] == 'archive_mismatch').sum()} of {sw.height} imported pages; ScamWeb's audit marks 15 "
                 "missing and 161 mhtml_mismatch of all 5,658")
    dead = views.join(pages.select("sha256", "part"), on="sha256").select(
        "part", rule=pl.struct("title", "text").map_elements(lambda r: dead_page(r["title"], r["text"]), pl.String))
    lines.append("DEAD rule matches among pages with HTML, before earlier drop reasons:")
    lines += [f"  {rule} {part}: {n}" for part, rule, n in dead.drop_nulls().group_by("part", "rule").len().sort("rule", "part").iter_rows()]
    lines.append(f"near_sim, all pages with HTML: {histogram(pages['near_sim'])}")
    lines.append(f"cross_sim, development pages with HTML: {histogram(pages['cross_sim'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--summary", action="store_true", help="print the check tables of the written files and exit")
    args = ap.parse_args(argv)
    if not args.summary:
        t0 = time.perf_counter()
        work = CRYPTO / "import.tmp"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        todo = tasks()
        parts = [work / f"{i:03d}.parquet" for i in range(len(todo))]
        rows, views, alone = [], [], {}
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            for result in pool.map(run_task, todo, parts):
                for row, view, drop in result:
                    rows.append(row)
                    alone[row["sha256"]] = drop
                    if view is not None:
                        views.append(view)
        print(f"parsed {len(rows)} pages, {len(views)} with HTML, in {time.perf_counter() - t0:.0f}s", flush=True)
        pages = pl.from_arrow(pa.Table.from_pylist(rows, schema=PAGES))
        views = pl.from_arrow(pa.Table.from_pylist(views, schema=SCHEMA))
        train = pl.read_parquet(TRAIN / "train-*.parquet", columns=["sha256", "reg_domain", "dom_keys", "dom_counts"])
        dedup = deduplicate(pages, views, train)
        del train
        print(f"deduplicated in {time.perf_counter() - t0:.0f}s", flush=True)
        drops = assign_drops(pages, alone, dedup, hand_drops(HAND_LABELS))
        tmp = FEATURES_PATH.with_name(FEATURES_PATH.name + ".tmp")
        pq.write_table(views.to_arrow().cast(SCHEMA), tmp, compression="zstd")
        os.replace(tmp, FEATURES_PATH)
        write_pages(parts, drops, PAGES_PATH)
        shutil.rmtree(work)
        print(f"wrote {PAGES_PATH} and {FEATURES_PATH} in {time.perf_counter() - t0:.0f}s")
    cols = [c for c in PAGES.names if c != "html"]
    print(summary(pl.read_parquet(PAGES_PATH, columns=cols), pl.read_parquet(FEATURES_PATH)))


if __name__ == "__main__":
    main()
