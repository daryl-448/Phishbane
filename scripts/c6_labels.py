"""Draw C6's blind hand-label sheet, cut and merge it for several labellers, join the labels back to tasks, and
measure two labellers' agreement (docs/PLAN.md, C6, Protocol, Labels).

    uv run python scripts/c6_labels.py sample --split val --seed 5 --out <folder> [--scam-population 1200] [--flagged f]
    uv run python scripts/c6_labels.py split --sheet <folder> (--parts 7 | --size 150)
    uv run python scripts/c6_labels.py merge --sheet <folder>
    uv run python scripts/c6_labels.py join --labels <folder>/labels.tsv --key <folder>-key.tsv --out labels.tsv
    uv run python scripts/c6_labels.py agree <labels-a.tsv> <labels-b.tsv> [--out agreement.json]

`sample` reads the `loaded` rows of <timelines>/<split>.parquet and applies c6.drop_reason with the Tranco set that
scripts/u5_fit.py loads. With one random.Random(seed), and in SAMPLES order, it draws population scam captures, scam
captures that the filter dropped, population benign captures of the lists in c6.LISTS, and every other population
benign capture, each from its pool sorted by task_id. SIZES gives each sample's size by split, and a flag per sample
overrides it. A pool smaller than its size gives what it holds. --flagged adds population benign captures, as U5's
does: task ids one per line, or a report JSON whose `flagged_benign@0.001` it reads. The same RNG then shuffles the
cards. `test` needs --allow-test, because the protocol scores it once.

A card's id is a hash of the seed and the task id. The folder holds sheet.html, the screenshots it shows, and
labels.tsv with `card` and an empty `label`, `crypto`, and `note`. A card shows every screenshot of the capture, the URL
the crawler opened, the distinct URLs of its snapshots in order, and the `loaded` page's title and first TEXT_CHARS
characters of text. Host names are shown. It shows no class, feed, source, kind, outcome, status, drop reason, holdings
arm, snapshot trigger, event, or score. The key, <out>-key.tsv beside the folder, maps each card to its task_id, class,
and the samples that drew it. The labeller opens only sheet.html and labels.tsv.

`split` cuts the sheet into --parts parts, or into parts of --size cards, of contiguous cards: part-<k>.html and
labels-part-<k>.tsv beside sheet.html. The sheet is shuffled, so a part is a seeded sample of its cards. `merge` writes
the filled parts back into labels.tsv in the sheet's order, and refuses parts whose cards are not the sheet's.

`join` checks that the cards of labels.tsv are the key's, each once, that each label is one of LABELS, and that each
crypto mark is one of CRYPTO. It writes <out>, the task_id, label, and crypto of every card of the `scam_population`
sample, and <out stem>-samples.tsv, one row of task_id, sample, label, and crypto for each other card in each sample
that drew it.

`agree` compares two labels.tsv files over the cards that both filled: the count, and for the label, for `gate`, and
for `crypto`, the share that is the same, Cohen's kappa, and the table of pairs, the first file's values as rows.
--out writes the same as JSON.
"""

import argparse
import gzip
import hashlib
import html
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from antiphish import c6
from antiphish.population import tranco_top
from u5_fit import POPULATION as U5_POPULATION
from u5_fit import TRANCO
from u5_labels import read_flagged, write_key

ROOT = Path(__file__).resolve().parent.parent
POPULATION = [*U5_POPULATION, "task_host", "loaded_host"]  # the `loaded` columns that c6.drop_reason reads
BENIGN = (pl.col("y") == 0) & pl.col("drop").is_null()
LISTED = pl.col("source").is_in(sorted(c6.LISTS))
# name, class, pool. The draw takes them in this order.
SAMPLES = (
    ("scam_population", "scam", (pl.col("y") == 1) & pl.col("drop").is_null()),
    ("scam_dropped", "scam", (pl.col("y") == 1) & pl.col("drop").is_not_null()),
    ("benign_list", "benign", BENIGN & LISTED),
    ("benign_tranco", "benign", BENIGN & ~LISTED),
)
SIZES = {"train": (200, 25, 25, 25), "val": (200, 25, 25, 25), "test": (800, 50, 100, 100)}
FLAGGED = "benign_flagged"
TEXT_CHARS = 1500
LABELS = ("credential", "wallet_secret", "drainer", "investment", "other_scam", "not", "unsure")
CRYPTO = ("y", "n")
COLUMNS = ["card", "label", "crypto", "note"]
GATE = frozenset({"wallet_secret", "drainer", "investment"})


def gate(label: str, crypto: str) -> bool:
    """Whether a card is in the gate's population: `wallet_secret`, `drainer`, or `investment` with any crypto mark,
    or `credential` on a page that names crypto."""
    return label in GATE or (label == "credential" and crypto == "y")


def loaded_rows(timelines: Path, split: str, tranco: frozenset[str]) -> pl.DataFrame:
    """task_id, y, source, date, title, text, and drop of each capture with decision points in the split."""
    rows = (pl.scan_parquet(timelines / f"{split}.parquet").filter(pl.col("point") == "loaded")
            .select("task_id", "y", "source", "date", *POPULATION).collect())
    drops = [c6.drop_reason(r, tranco) for r in rows.select(POPULATION).iter_rows(named=True)]
    return rows.select("task_id", "y", "source", "date", "title", "text", drop=pl.Series(drops, dtype=pl.String))


def card_id(seed: int, task_id: str) -> str:
    return hashlib.sha256(f"c6-labels:{seed}:{task_id}".encode()).hexdigest()[:12]


def draw(rows: pl.DataFrame, seed: int, sizes: dict[str, int], flagged: list[str] = ()) -> list[dict]:
    """The cards in sheet order: card, task_id, class, and samples, the names of the samples that drew it."""
    rng = random.Random(seed)
    cards: dict[str, dict] = {}
    for name, cls, pool_filter in SAMPLES:
        pool = sorted(rows.filter(pool_filter)["task_id"])
        if len(pool) < sizes[name]:
            print(f"{name}: the pool holds {len(pool)} captures, fewer than {sizes[name]}", file=sys.stderr)
        for task_id in rng.sample(pool, min(sizes[name], len(pool))):
            cards[task_id] = {"task_id": task_id, "class": cls, "samples": [name]}
    benign = set(rows.filter(BENIGN)["task_id"])
    if unknown := [t for t in flagged if t not in benign]:
        sys.exit(f"flagged task ids that are not population benign captures of the split: {unknown[:5]}")
    for task_id in dict.fromkeys(flagged):
        cards.setdefault(task_id, {"task_id": task_id, "class": "benign", "samples": []})["samples"].append(FLAGGED)
    order = list(cards.values())
    rng.shuffle(order)
    out = [{"card": card_id(seed, c["task_id"]), **c} for c in order]
    if len({c["card"] for c in out}) != len(out):
        sys.exit("two cards share an id")
    return out


def _card_html(card: str, task_url: str, urls: list[str], shots: list[tuple[str, str]], title: str, text: str) -> str:
    imgs = "".join(f'<figure><img src="{src}" alt="" loading="lazy"><figcaption class="url">{html.escape(url)}'
                   "</figcaption></figure>" for src, url in shots)
    pages = "".join(f'<li class="url">{html.escape(url)}</li>' for url in urls)
    return (f'<section id="c{card}"><h2>{card}</h2><p><b>URL opened</b> <span class="url">{html.escape(task_url)}'
            f"</span></p><p><b>page URLs, in order</b></p><ol>{pages}</ol>"
            f'<div class="shots">{imgs or "<p>no screenshot</p>"}</div>'
            f"<p><b>title</b> {html.escape(title)}</p><p><b>text</b> {html.escape(text)}</p></section>")


INSTRUCTIONS = """<p>Give each card one label and one crypto mark in labels.tsv, by its id. Judge the page from the card
alone: its screenshots, its URLs, and its title and text. Do not look anything up, and do not open the URLs. A card can
show a well-known host. Judge the page itself.</p>
<p><b>label</b>, one of these:</p>
<ul><li><b>credential</b>: the page asks for a password, a one-time code, a payment card, or an account identifier on a
fake login.</li>
<li><b>wallet_secret</b>: the page asks for a recovery phrase or a private key, or hands out a wallet app that is not
the vendor's.</li>
<li><b>drainer</b>: the page asks to connect a wallet to claim, mint, verify, or migrate, and its host is not the
project's own.</li>
<li><b>investment</b>: a fake trading, investment, mining, or giveaway platform that asks for a sign-up, a deposit, or a
transfer.</li>
<li><b>other_scam</b>: a scam of another kind, such as a fake shop or a fake support line.</li>
<li><b>not</b>: no scam, such as a real service, a parked domain, an error page, or an unrelated site.</li>
<li><b>unsure</b></li></ul>
<p><b>crypto</b>: <b>y</b> when the page names a cryptocurrency, a token, a wallet, an exchange, or a blockchain
project, and <b>n</b> when it names none.</p>
<p><b>note</b>: optional, a few words on a hard card.</p>"""


def write_sheet(cards: list[dict], rows: pl.DataFrame, captures: Path, out: Path) -> None:
    """sheet.html, the screenshots, and labels.tsv into out, which must not hold files yet."""
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} already holds files; a sheet is written once")
    out.mkdir(parents=True, exist_ok=True)
    pages = {r["task_id"]: r for r in rows.select("task_id", "date", "title", "text").iter_rows(named=True)}
    sections = []
    for c in cards:
        row = pages[c["task_id"]]
        day = captures / "captures" / row["date"].isoformat()
        record = json.loads(gzip.decompress((day / f"{c['task_id']}.json.gz").read_bytes()))
        shots = []
        for i, snap in enumerate(s for s in record["snapshots"] if s["screenshot"]):
            src = f"{c['card']}-{i}.jpg"
            shutil.copyfile(day / snap["screenshot"], out / src)
            shots.append((src, snap["url"]))
        urls = list(dict.fromkeys(s["url"] for s in record["snapshots"]))
        sections.append(_card_html(c["card"], record["task"]["url"], urls, shots, row["title"],
                                   row["text"][:TEXT_CHARS]))
    (out / "sheet.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Label sheet</title><style>body{font:14px system-ui;margin:16px}'
        ".shots{display:flex;gap:8px;flex-wrap:wrap} img{width:480px;border:1px solid #888} figure{margin:0}"
        ".url{word-break:break-all} section{border-top:2px solid #444;padding-top:8px}</style>"
        f"<h1>Label sheet, {len(cards)} cards</h1>{INSTRUCTIONS}{''.join(sections)}")
    pl.DataFrame({"card": [c["card"] for c in cards], "label": "", "crypto": "", "note": ""}).write_csv(
        out / "labels.tsv", separator="\t")


SECTION = re.compile(r'<section id="c[^"]+">.*?</section>', flags=re.S)  # card text is escaped, so it holds no tag


def read_labels(path: Path) -> pl.DataFrame:
    """A labels.tsv file, every column a string and an empty field null, with each card once. The sheet writes an
    empty field as "", which reads as an empty string."""
    labels = pl.read_csv(path, separator="\t", infer_schema=False).with_columns(pl.all().replace("", None))
    if labels.columns != COLUMNS:
        sys.exit(f"{path}: the columns must be {COLUMNS}, not {labels.columns}")
    if labels["card"].n_unique() != labels.height:
        sys.exit(f"{path}: a card is listed twice")
    return labels


def check_values(labels: pl.DataFrame, path: Path) -> None:
    for column, allowed in (("label", LABELS), ("crypto", CRYPTO)):
        if bad := sorted(set(map(str, labels[column])) - set(allowed)):
            sys.exit(f"{path}: {column} values {bad} are not in {allowed}; an empty one reads None")


def split_sheet(sheet: Path, parts: int | None, size: int | None) -> int:
    """Write the parts and return how many there are."""
    doc = (sheet / "sheet.html").read_text()
    labels = read_labels(sheet / "labels.tsv")
    sections = SECTION.findall(doc)
    n = labels.height
    if size is not None:
        bounds = [(lo, min(lo + size, n)) for lo in range(0, n, size)] if size >= 1 else []
    else:
        bounds = [(k * n // parts, (k + 1) * n // parts) for k in range(parts)]
    if len(sections) != n or not bounds or any(lo >= hi for lo, hi in bounds):
        sys.exit(f"{sheet}: {len(sections)} cards in sheet.html, {n} in labels.tsv, --parts {parts}, --size {size}")
    head = doc[: doc.index(sections[0])]
    for k, (lo, hi) in enumerate(bounds, 1):
        title = f"<h1>Label sheet, part {k} of {len(bounds)}, {hi - lo} cards</h1>"
        (sheet / f"part-{k}.html").write_text(head.replace(f"<h1>Label sheet, {n} cards</h1>", title)
                                              + "".join(sections[lo:hi]))
        labels[lo:hi].write_csv(sheet / f"labels-part-{k}.tsv", separator="\t")
    return len(bounds)


def merge_sheet(sheet: Path) -> pl.DataFrame:
    parts = sorted(sheet.glob("labels-part-*.tsv"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
    merged = pl.concat([read_labels(p) for p in parts])
    order = read_labels(sheet / "labels.tsv")["card"]
    if merged["card"].n_unique() != merged.height or set(merged["card"]) != set(order):
        sys.exit(f"{sheet}: the parts' cards must be the sheet's, each once")
    merged = pl.DataFrame({"card": order}).join(merged, on="card", how="left", maintain_order="left")
    merged.write_csv(sheet / "labels.tsv", separator="\t")
    return merged


def join(labels_path: Path, key_path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The labels of the `scam_population` cards, and the long table of every other card in each of its samples."""
    labels = read_labels(labels_path)
    key = pl.read_csv(key_path, separator="\t", infer_schema=False)
    extra, missing = set(labels["card"]) - set(key["card"]), set(key["card"]) - set(labels["card"])
    if extra or missing:
        sys.exit(f"{labels_path}: the cards must be the key's; {len(extra)} are not in the key and {len(missing)} of "
                 f"the key are missing, such as {sorted(extra | missing)[:5]}")
    check_values(labels, labels_path)
    rows = key.join(labels, on="card").with_columns(sample=pl.col("samples").str.split(",")).explode("sample")
    population = pl.col("sample") == "scam_population"
    scam = rows.filter(population).select("task_id", "label", "crypto").sort("task_id")
    samples = rows.filter(~population).select("task_id", "sample", "label", "crypto").sort("sample", "task_id")
    return scam, samples


def filled(path: Path) -> pl.DataFrame:
    """The cards of a labels.tsv file that have a label, each with a valid label and crypto mark."""
    labels = read_labels(path).filter(pl.col("label").is_not_null())
    check_values(labels, path)
    return labels


READINGS = {
    "label": (LABELS, lambda label, crypto: label),
    "gate": ((True, False), gate),
    "crypto": (CRYPTO, lambda label, crypto: crypto),
}


def agree(a: pl.DataFrame, b: pl.DataFrame) -> dict:
    """The agreement of two filled label sets over the cards in both. For each reading, a's values are the table's
    rows. Kappa is None when chance agreement is 1."""
    both = a.join(b, on="card", suffix="_b").select("label", "crypto", "label_b", "crypto_b").rows()
    if not both:
        sys.exit("the two files share no labelled card")
    report = {"cards": len(both)}
    for name, (values, read) in READINGS.items():
        pairs = Counter((read(la, ca), read(lb, cb)) for la, ca, lb, cb in both)
        m = np.array([[pairs[u, v] for v in values] for u in values])
        same = np.trace(m) / m.sum()
        chance = m.sum(1) @ m.sum(0) / m.sum() ** 2
        report[name] = {
            "same": float(same),
            "kappa": None if chance == 1 else float((same - chance) / (1 - chance)),
            "table": {str(u): {str(v): int(m[i, j]) for j, v in enumerate(values)} for i, u in enumerate(values)},
        }
    return report


def agreement_text(report: dict) -> str:
    lines = [f"{report['cards']} cards labelled in both files"]
    for name in READINGS:
        r = report[name]
        kappa = "undefined" if r["kappa"] is None else f"{r['kappa']:.3f}"
        lines.append(f"{name}: the same on {r['same']:.3f}, kappa {kappa}")
        if name == "label":
            w = max(map(len, LABELS)) + 2
            lines.append("first \\ second".ljust(w) + "".join(v.rjust(w) for v in LABELS))
            lines += [u.ljust(w) + "".join(str(r["table"][u][v]).rjust(w) for v in LABELS) for u in LABELS]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--split", required=True, choices=list(c6.SPLITS))
    s.add_argument("--allow-test", action="store_true")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", type=Path, required=True, help="the sheet folder; the key goes to <out>-key.tsv")
    s.add_argument("--flagged", type=Path, help="benign task ids to add, one per line, or a report JSON")
    s.add_argument("--timelines", type=Path, default=ROOT / "data" / "timelines-c6")
    s.add_argument("--captures", type=Path, default=ROOT / "data" / "captures-c5" / "week")
    s.add_argument("--tranco", type=Path, default=TRANCO)
    for name, *_ in SAMPLES:
        s.add_argument(f"--{name.replace('_', '-')}", type=int, dest=name, help="default: SIZES for the split")
    p = sub.add_parser("split")
    p.add_argument("--sheet", type=Path, required=True)
    cut = p.add_mutually_exclusive_group(required=True)
    cut.add_argument("--parts", type=int)
    cut.add_argument("--size", type=int)
    m = sub.add_parser("merge")
    m.add_argument("--sheet", type=Path, required=True)
    j = sub.add_parser("join")
    j.add_argument("--labels", type=Path, required=True)
    j.add_argument("--key", type=Path, required=True)
    j.add_argument("--out", type=Path, required=True, help="also writes <out stem>-samples.tsv")
    a = sub.add_parser("agree")
    a.add_argument("first", type=Path)
    a.add_argument("second", type=Path)
    a.add_argument("--out", type=Path, help="the agreement as JSON")
    args = ap.parse_args(argv)

    if args.cmd == "split":
        n = split_sheet(args.sheet, args.parts, args.size)
        print(f"wrote {n} parts beside {args.sheet}/sheet.html")
        return
    if args.cmd == "merge":
        merged = merge_sheet(args.sheet)
        print(f"wrote {merged.height} cards, {merged['label'].is_not_null().sum()} labelled, to {args.sheet}/labels.tsv")
        return
    if args.cmd == "join":
        scam, samples = join(args.labels, args.key)
        scam.write_csv(args.out, separator="\t")
        samples_path = args.out.with_name(f"{args.out.stem}-samples.tsv")
        samples.write_csv(samples_path, separator="\t")
        print(f"wrote {scam.height} scam population labels to {args.out} and {samples.height} sample rows to "
              f"{samples_path}")
        return
    if args.cmd == "agree":
        report = agree(filled(args.first), filled(args.second))
        print(agreement_text(report))
        if args.out:
            args.out.write_text(json.dumps(report, indent=1) + "\n")
            print(f"wrote {args.out}")
        return
    if args.split in c6.HELD_OUT and not args.allow_test:
        sys.exit(f"refusing --split {args.split} without --allow-test: {args.split} is held out")
    defaults = dict(zip((name for name, *_ in SAMPLES), SIZES[args.split]))
    sizes = {name: n if getattr(args, name) is None else getattr(args, name) for name, n in defaults.items()}
    rows = loaded_rows(args.timelines, args.split, tranco_top(args.tranco))
    flagged = read_flagged(args.flagged) if args.flagged else []
    cards = draw(rows, args.seed, sizes, flagged)
    key = args.out.with_name(f"{args.out.name}-key.tsv")
    if key.exists():
        sys.exit(f"{key} exists; a sheet is written once")
    write_sheet(cards, rows, args.captures, args.out)
    write_key(cards, key)
    counts = Counter(n for c in cards for n in c["samples"])
    print(f"{len(cards)} cards from {rows.height} captures of {args.split}: "
          + ", ".join(f"{n} {name}" for name, n in counts.most_common()))
    print(f"wrote {args.out}/sheet.html, {args.out}/labels.tsv, and {key}")


if __name__ == "__main__":
    main()
