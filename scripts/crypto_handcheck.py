"""Draw C2's hand-check samples of the imported crypto pages (docs/PLAN.md, C2). It reads no score.

    .venv/bin/python scripts/crypto_handcheck.py pairs [--seed 1]
    .venv/bin/python scripts/crypto_handcheck.py pages [--seed 1]

pairs draws the near-duplicate pairs that set import_pages.NEAR_DUP: BINS pairs per similarity bin, half a page and
its nearest PhreshPhish train page (near_sim), half a development page and its nearest held-out page (cross_sim). It
draws only pages whose drop does not come before the near-duplicate rules, so each pair is one the threshold decides.
It writes runs/crypto_zs/near-dup-pairs.md, each page's URL, title, text and DOM counts, and near-dup-pairs.tsv with
an empty same column. Train pages are read from data/features only.

pages draws PAGES_PER_GROUP development pages per dataset, label and category, from every development page with HTML,
dropped ones included, so the check also measures the dead-page rule. It writes runs/crypto_zs/handcheck.md and
handcheck.tsv with empty verdict and note columns. A ScamWeb page's image is its screenshot, fetched with
fetch_crypto.py --images. A ScamFerret page's image is its saved HTML rendered by Chromium offline, with JavaScript
off, every request aborted and every host unresolvable, to data/crypto/handcheck/<sha256>.png.

Page text goes into fenced code blocks, so nothing from a page renders as Markdown. A rerun keeps an existing TSV and
exits before writing anything when that TSV lists another sample.
"""

import argparse
import os
import random
import sys
from collections import Counter
from pathlib import Path

import polars as pl

import fetch_crypto
from antiphish.views import NUMERIC
from crypto_sample import literal
from fetch_crypto import SW_IMAGES
from import_pages import FEATURES_PATH, PAGES_PATH, TRAIN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "crypto_zs"
RENDERS = ROOT / "data" / "crypto" / "handcheck"
BINS = ((0.80, 0.85, 8), (0.85, 0.90, 10), (0.90, 0.95, 16), (0.95, 1.0, 16))  # (low, high, pairs); 1.0 is in the last
KINDS = {  # kind: (similarity column, nearest column, drops decided before the kind's rule)
    "train": ("near_sim", "near_sha", ("missing_archive", "archive_mismatch", "dead_page", "train_domain")),
    "heldout": ("cross_sim", "cross_sha", ("missing_archive", "archive_mismatch", "dead_page", "train_domain", "cross_part_host")),
}
PAIR_TEXT, PAGE_TEXT = 400, 600
PAGES_PER_GROUP = 20
VIEWPORT = {"width": 1280, "height": 800}


def keep_or_exit(tsv: Path, keys: list[tuple[str, ...]]) -> bool:
    """True when the leading columns of tsv list exactly keys, so a rerun keeps it; exits when they list anything
    else."""
    if not tsv.exists():
        return False
    kept = [tuple(line.split("\t")[:len(keys[0])]) for line in tsv.read_text().splitlines()[1:] if line]
    if kept != keys:
        sys.exit(f"{tsv} lists {len(kept)} rows that are not this sample of {len(keys)}; move it aside to draw again")
    return True


def draw_pairs(pages: pl.DataFrame, seed: int) -> list[dict]:
    """Per bin, half the pairs from each kind; a kind short of candidates leaves its share to the other."""
    rng = random.Random(seed)
    pairs = []
    for low, high, n in BINS:
        pools = {}
        for kind, (sim, other, before) in KINDS.items():
            in_bin = (pl.col(sim) >= low) & ((pl.col(sim) < high) if high < 1.0 else pl.lit(True))
            pool = pages.filter(in_bin & ~pl.col("drop").is_in(before).fill_null(False)).sort("sha256")
            pools[kind] = pool.select("sha256", other=pl.col(other), sim=pl.col(sim)).to_dicts()
        want = {"train": n // 2, "heldout": n - n // 2}
        for kind, other_kind in (("train", "heldout"), ("heldout", "train")):
            short = max(0, want[kind] - len(pools[kind]))
            want[kind] -= short
            want[other_kind] += short
        for kind in KINDS:
            pairs += [{**p, "kind": kind, "bin": f"[{low:.2f}, {high:.2f}{']' if high == 1.0 else ')'}"}
                      for p in rng.sample(pools[kind], min(want[kind], len(pools[kind])))]
    pairs.sort(key=lambda p: (p["kind"], p["sim"], p["sha256"]))
    return [{"pair": f"pair-{i:02d}", **p} for i, p in enumerate(pairs, 1)]


def describe(row: dict, text_chars: int) -> list[str]:
    dom = " ".join(f"{c}={round(row[c], 3)}" for c in NUMERIC)
    return [f"  url: {row['url']}", f"  title: {row['title']!r}", f"  dom: {dom}", f"  text: {(row['text'] or '')[:text_chars]}"]


def pairs_command(seed: int) -> None:
    pages = pl.read_parquet(PAGES_PATH, columns=["sha256", "dataset", "page_id", "part", "drop", *[c for k in KINDS.values() for c in k[:2]]])
    pairs = draw_pairs(pages, seed)
    tsv = OUT / "near-dup-pairs.tsv"
    keep = keep_or_exit(tsv, [(p["pair"], p["sha256"], p["other"]) for p in pairs])
    cols = ["sha256", "url", "title", "text", *NUMERIC]
    imported = pl.read_parquet(FEATURES_PATH, columns=cols).join(pages.select("sha256", "dataset", "page_id", "part", "drop"), on="sha256")
    imported = {r["sha256"]: r for r in imported.iter_rows(named=True)}
    train_ids = [p["other"] for p in pairs if p["kind"] == "train"]
    train = pl.scan_parquet(TRAIN / "train-*.parquet").select(cols).filter(pl.col("sha256").is_in(train_ids)).collect()
    train = {r["sha256"]: r for r in train.iter_rows(named=True)}
    if missing := set(train_ids) - train.keys():
        sys.exit(f"{TRAIN}: {len(missing)} nearest train pages are not in the train shards")

    counts = Counter((p["kind"], p["bin"]) for p in pairs)
    lines = [f"# C2 near-duplicate pairs, seed {seed}", "",
             f"{len(pairs)} pairs, by kind and similarity bin: "
             + ", ".join(f"{kind} {b}: {n}" for (kind, b), n in sorted(counts.items())) + ".",
             "train pairs an imported page with its nearest PhreshPhish train page; heldout pairs a development page "
             "with its nearest held-out page of the same dataset. Fill `same` in near-dup-pairs.tsv.", ""]
    for p in pairs:
        page, other = imported[p["sha256"]], (train if p["kind"] == "train" else imported)[p["other"]]
        where = "PhreshPhish train" if p["kind"] == "train" else f"{other['dataset']} {other['page_id']} ({other['part']})"
        block = [f"similarity {p['sim']:.4f} ({p['kind']}, bin {p['bin']})",
                 f"page: {page['dataset']} {page['page_id']} ({page['part']}, drop {page['drop']})", *describe(page, PAIR_TEXT),
                 f"nearest: {where} {p['other']}", *describe(other, PAIR_TEXT)]
        lines += [f"## {p['pair']}", "", *literal(block), ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "near-dup-pairs.md").write_text("\n".join(lines))
    if not keep:
        tsv.write_text("pair\tpage_sha256\tother_sha256\tkind\tsimilarity\tsame\n"
                       + "".join(f"{p['pair']}\t{p['sha256']}\t{p['other']}\t{p['kind']}\t{p['sim']:.4f}\t\n" for p in pairs))
    print(f"{len(pairs)} pairs: {dict(sorted(counts.items()))}; wrote {OUT / 'near-dup-pairs.md'} and {tsv}")


def draw_pages(pages: pl.DataFrame, seed: int) -> pl.DataFrame:
    rng = random.Random(seed)
    dev = pages.filter((pl.col("part") == "dev") & (pl.col("drop") != "missing_archive").fill_null(True)).sort("sha256")
    chosen = []
    for (dataset, label, category), group in sorted(dev.group_by("dataset", "label", "category"), key=lambda g: g[0]):
        chosen += rng.sample(group["sha256"].to_list(), min(PAGES_PER_GROUP, group.height))
    return dev.filter(pl.col("sha256").is_in(chosen)).sort("dataset", "label", "category", "page_id")


def render(htmls: dict[str, str], out: Path) -> int:
    """Screenshot each saved page offline, full page at VIEWPORT, to out/<sha256>.png, or the viewport alone when
    Chromium cannot capture the full page. JavaScript is off, the context is offline, every request is aborted, and
    every host resolves to nothing. Returns the requests aborted."""
    from playwright.sync_api import Error, sync_playwright

    aborted = 0

    def abort(route):
        nonlocal aborted
        aborted += 1
        route.abort()

    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--host-resolver-rules=MAP * ~NOTFOUND"])
        context = browser.new_context(viewport=VIEWPORT, java_script_enabled=False, offline=True,
                                      service_workers="block", accept_downloads=False)
        context.route("**/*", abort)
        for sha, html in sorted(htmls.items()):
            dst = out / f"{sha}.png"
            if dst.exists():
                continue
            page = context.new_page()
            try:
                page.set_content(html, wait_until="load", timeout=30_000)
            except Error:
                pass
            tmp = dst.with_name(dst.name + ".tmp.png")
            try:
                page.screenshot(path=tmp, full_page=True, timeout=60_000)
            except Error as e:
                print(f"{sha}: viewport only, the full page failed ({str(e).splitlines()[0]})")
                page.screenshot(path=tmp, timeout=60_000)
            os.replace(tmp, dst)
            page.close()
        browser.close()
    return aborted


def pages_command(seed: int) -> None:
    pages = pl.read_parquet(PAGES_PATH, columns=["sha256", "dataset", "page_id", "part", "category", "label", "url", "archive", "ask", "drop"])
    chosen = draw_pages(pages, seed)
    tsv = OUT / "handcheck.tsv"
    keep = keep_or_exit(tsv, [(i,) for i in chosen.sort("dataset", "label", "category", "page_id")["page_id"]])
    views = pl.read_parquet(FEATURES_PATH, columns=["sha256", "title", "text"])
    rows = chosen.join(views, on="sha256", how="left").sort("dataset", "label", "category", "page_id").to_dicts()

    scamweb = [r["page_id"] for r in rows if r["dataset"] == "scamweb"]
    RENDERS.mkdir(parents=True, exist_ok=True)
    ids = RENDERS / f"scamweb-ids-seed-{seed}.txt"
    ids.write_text("".join(f"{s}\n" for s in scamweb))
    fetch_crypto.main(["--images", str(ids)])
    ferret = {r["sha256"] for r in rows if r["dataset"] == "scamferret"}
    htmls = pl.scan_parquet(PAGES_PATH).select("sha256", "html").filter(pl.col("sha256").is_in(ferret)).collect()
    aborted = render(dict(htmls.iter_rows()), RENDERS)

    def image(r: dict) -> Path:
        return SW_IMAGES / f"{r['page_id'].replace('/', '_')}.png" if r["dataset"] == "scamweb" else RENDERS / f"{r['sha256']}.png"

    groups = chosen.group_by("dataset", "label", "category").len().sort("dataset", "label", "category")
    lines = [f"# C2 hand check of imported pages, seed {seed}", "",
             f"{len(rows)} development pages: " + ", ".join(f"{d} {lab} {c}: {n}" for d, lab, c, n in groups.iter_rows()) + ".",
             "Compare each page with its image and fill `verdict` and `note` in handcheck.tsv.", ""]
    for r in rows:
        img = image(r)
        block = [f"{r['dataset']} {r['page_id']} ({r['label']}, {r['category']})", f"url: {r['url']}",
                 f"title: {r['title']!r}", f"ask: {r['ask']}, archive: {r['archive']}, drop: {r['drop']}",
                 f"image: {img.relative_to(ROOT) if img.exists() else 'none'}", "", "Text:", (r["text"] or "")[:PAGE_TEXT]]
        lines += [f"## {r['page_id']}", "", *literal(block), ""]
    (OUT / "handcheck.md").write_text("\n".join(lines))
    if not keep:
        tsv.write_text("page_id\tdataset\tcategory\tlabel\tarchive\tdrop\tverdict\tasks\tnote\n"
                       + "".join(f"{r['page_id']}\t{r['dataset']}\t{r['category']}\t{r['label']}\t{r['archive']}\t{r['drop'] or ''}\t\t\t\n"
                                 for r in rows))
    have = sum(image(r).exists() for r in rows)
    print(f"{len(rows)} pages, {have} with an image; {aborted} requests aborted while rendering; wrote {OUT / 'handcheck.md'} and {tsv}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sample", choices=["pairs", "pages"])
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    (pairs_command if args.sample == "pairs" else pages_command)(args.seed)


if __name__ == "__main__":
    main()
