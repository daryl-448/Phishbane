"""Draw U5's hand-label samples into a blind sheet, and join the filled labels back to tasks (docs/PLAN.md, U5,
Protocol, Labels).

    uv run python scripts/u5_labels.py sample --split val --seed 1 --out <folder> [--flagged report-val.json]
    uv run python scripts/u5_labels.py split --sheet <folder> --parts 7
    uv run python scripts/u5_labels.py merge --sheet <folder>
    uv run python scripts/u5_labels.py join --labels <folder>/labels.tsv --key <folder>-key.tsv --out labels.tsv

`sample` reads the `loaded` rows of <timelines>/<split>.parquet and applies population.drop_reason. With one
random.Random(seed), and in SAMPLES order, it draws population phish, phish that the filter dropped, and population
benign captures, each from its pool sorted by task_id. --flagged adds the benign captures that a file lists: task ids
one per line, or scripts/u5_evaluate.py's report JSON, whose `flagged_benign@0.001` it reads. Each must be a
population benign capture of the split, and one already drawn is not drawn twice. The same RNG then shuffles the cards.

A card's id is a hash of the seed and the task id, so a card keeps its id when --flagged adds cards. The folder holds
sheet.html, the screenshots it shows, and labels.tsv with `card`, an empty `label`, and an empty `note`. A card shows
the capture's screenshots and its `loaded` page's title and first TEXT_CHARS characters of text, with every URL, host,
and registered domain of the task and of the crawler's navigations replaced by REDACTED. It shows no class, kind,
feed, status, drop reason, or score. The key, <out>-key.tsv beside the folder, maps each card to its task_id, class,
and the samples that drew it. The labeller opens only sheet.html and labels.tsv.

`split` cuts a sheet into parts of contiguous cards for several labellers: part-<k>.html, with the sheet's
instructions and the same screenshots, and labels-part-<k>.tsv, both beside sheet.html. `merge` writes the filled parts
back into labels.tsv, in the sheet's card order, and refuses parts whose cards are not the sheet's.

`join` checks that the cards of labels.tsv are the key's and that each label is one of u5_evaluate.LABELS. It writes
<out>, the task_id and label of every phish card, which `u5_evaluate.py --labels` reads, and <out>-samples.tsv, one
row of task_id, sample, and label for each benign or dropped phish card in each sample that drew it, for the shares
the protocol asks for.

A split in timeline.HELD_OUT (test, test2) needs --allow-test, because the protocol scores it once.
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
from pathlib import Path

import polars as pl

from antiphish import timeline, views
from antiphish.population import drop_reason, tranco_top
from u5_evaluate import LABELS
from u5_fit import POPULATION, TRANCO

ROOT = Path(__file__).resolve().parent.parent
# name, y, in the population, default size. The draw takes them in this order.
SAMPLES = (("phish_population", 1, True, 800), ("phish_dropped", 1, False, 50), ("benign_population", 0, True, 200))
FLAGGED = "benign_flagged"
TEXT_CHARS = 1500
REDACTED = "[redacted]"
CLASSES = {0: "benign", 1: "phish"}


def loaded_rows(timelines: Path, split: str, tranco: frozenset[str]) -> pl.DataFrame:
    """task_id, y, date, title, text, and drop of each capture with decision points in the split."""
    rows = (pl.scan_parquet(timelines / f"{split}.parquet").filter(pl.col("point") == "loaded")
            .select("task_id", "y", "date", *POPULATION).collect())
    drops = [drop_reason(r, tranco) for r in rows.select(POPULATION).iter_rows(named=True)]
    return rows.select("task_id", "y", "date", "title", "text", drop=pl.Series(drops, dtype=pl.String))


def card_id(seed: int, task_id: str) -> str:
    return hashlib.sha256(f"u5-labels:{seed}:{task_id}".encode()).hexdigest()[:12]


def draw(rows: pl.DataFrame, seed: int, sizes: dict[str, int], flagged: list[str] = ()) -> list[dict]:
    """The cards in sheet order: card, task_id, class, and samples, the names of the samples that drew it."""
    rng = random.Random(seed)
    cards: dict[str, dict] = {}
    for name, y, in_population, _ in SAMPLES:
        pool = sorted(rows.filter((pl.col("y") == y) & (pl.col("drop").is_null() == in_population))["task_id"])
        if len(pool) < sizes[name]:
            print(f"{name}: the pool holds {len(pool)} captures, fewer than {sizes[name]}", file=sys.stderr)
        for task_id in rng.sample(pool, min(sizes[name], len(pool))):
            cards[task_id] = {"task_id": task_id, "class": CLASSES[y], "samples": [name]}
    benign = set(rows.filter((pl.col("y") == 0) & pl.col("drop").is_null())["task_id"])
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


def read_flagged(path: Path) -> list[str]:
    if path.suffix == ".json":
        return json.loads(path.read_text())["flagged_benign@0.001"]
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _names(record: dict) -> list[str]:
    """The task's URL, and every URL, host, and registered domain the crawler navigated to, longest first."""
    urls = [record["task"]["url"], *(s["url"] for s in record["snapshots"]),
            *(e["url"] for e in record["events"] if e.get("src") == "crawler" and e.get("type") == "nav")]
    hosts = [views.url_host(views.page_url(u)) for u in urls if u]
    names = {*urls, *hosts, *map(views.reg_domain, filter(None, hosts))}
    return sorted((n for n in names if n), key=len, reverse=True)


def redact(text: str, names: list[str]) -> str:
    if not names:
        return text
    pattern = "|".join(re.escape(n) for n in names)
    return re.sub(rf"(?<![\w-])(?:{pattern})(?![\w-])", REDACTED, text, flags=re.IGNORECASE)


def _card_html(card: str, title: str, text: str, shots: list[tuple[str, str]]) -> str:
    imgs = "".join(f'<figure><img src="{src}" alt="" loading="lazy"><figcaption>{html.escape(trigger)}</figcaption></figure>'
                   for src, trigger in shots)
    return (f'<section id="c{card}"><h2>{card}</h2><div class="shots">{imgs or "<p>no screenshot</p>"}</div>'
            f"<p><b>title</b> {html.escape(title)}</p><p><b>text</b> {html.escape(text)}</p></section>")


INSTRUCTIONS = """<p>Give each card one label in labels.tsv, by its id, from the screenshots and the page text.</p>
<ul><li><b>credential</b>: the page asks for a password, a one-time code, a payment card, or a wallet secret, on load
or after the click.</li><li><b>scam</b>: a scam that asks for none of these, such as a fake shop or a fake
investment.</li><li><b>not</b>: neither, such as a parked domain or an unrelated site.</li><li><b>unsure</b></li></ul>
<p>Site names in the text read [redacted]. Adult or gambling pages: add a note.</p>"""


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
            shots.append((src, snap["trigger"]))
        names = _names(record)
        sections.append(_card_html(c["card"], redact(row["title"], names), redact(row["text"][:TEXT_CHARS], names),
                                   shots))
    (out / "sheet.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Label sheet</title><style>body{font:14px system-ui;margin:16px}'
        ".shots{display:flex;gap:8px;flex-wrap:wrap} img{width:480px;border:1px solid #888}"
        "section{border-top:2px solid #444;padding-top:8px}</style>"
        f"<h1>Label sheet, {len(cards)} cards</h1>{INSTRUCTIONS}{''.join(sections)}")
    pl.DataFrame({"card": [c["card"] for c in cards], "label": "", "note": ""}).write_csv(out / "labels.tsv",
                                                                                           separator="\t")


LABEL_SCHEMA = {"card": pl.String, "label": pl.String, "note": pl.String}
SECTION = re.compile(r'<section id="c[^"]+">.*?</section>', flags=re.S)  # card text is escaped, so it holds no tag


def split_sheet(sheet: Path, parts: int) -> None:
    doc = (sheet / "sheet.html").read_text()
    labels = pl.read_csv(sheet / "labels.tsv", separator="\t", schema=LABEL_SCHEMA)
    sections = SECTION.findall(doc)
    n = labels.height
    if len(sections) != n or not 1 <= parts <= n:
        sys.exit(f"{sheet}: {len(sections)} cards in sheet.html, {n} in labels.tsv, and --parts {parts}")
    head = doc[: doc.index(sections[0])]
    for k in range(parts):
        lo, hi = k * n // parts, (k + 1) * n // parts
        title = f"<h1>Label sheet, part {k + 1} of {parts}, {hi - lo} cards</h1>"
        (sheet / f"part-{k + 1}.html").write_text(head.replace(f"<h1>Label sheet, {n} cards</h1>", title)
                                                + "".join(sections[lo:hi]))
        labels[lo:hi].write_csv(sheet / f"labels-part-{k + 1}.tsv", separator="\t")


def merge_sheet(sheet: Path) -> pl.DataFrame:
    parts = sorted(sheet.glob("labels-part-*.tsv"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
    merged = pl.concat([pl.read_csv(p, separator="\t", schema=LABEL_SCHEMA) for p in parts])
    order = pl.read_csv(sheet / "labels.tsv", separator="\t", schema=LABEL_SCHEMA)["card"]
    if merged["card"].n_unique() != merged.height or set(merged["card"]) != set(order):
        sys.exit(f"{sheet}: the parts' cards must be the sheet's, each once")
    merged = pl.DataFrame({"card": order}).join(merged, on="card", how="left", maintain_order="left")
    merged.write_csv(sheet / "labels.tsv", separator="\t")
    return merged


def write_key(cards: list[dict], path: Path) -> None:
    pl.DataFrame([{**c, "samples": ",".join(c["samples"])} for c in cards]).select(
        "card", "task_id", "class", "samples").write_csv(path, separator="\t")


def join(labels_path: Path, key_path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The phish labels that u5_evaluate.read_labels reads, and the long table of benign and dropped phish cards."""
    labels = pl.read_csv(labels_path, separator="\t", schema=LABEL_SCHEMA)
    key = pl.read_csv(key_path, separator="\t", schema={"card": pl.String, "task_id": pl.String, "class": pl.String,
                                                        "samples": pl.String})
    if labels["card"].n_unique() != labels.height or set(labels["card"]) != set(key["card"]):
        sys.exit(f"{labels_path}: the cards must be the key's, each once")
    if bad := sorted(set(map(str, labels["label"])) - set(LABELS)):
        sys.exit(f"{labels_path}: labels {bad} are not in {LABELS}; an empty label reads None")
    joined = key.join(labels, on="card")
    phish = joined.filter(pl.col("class") == "phish").select("task_id", "label").sort("task_id")
    samples = (joined.with_columns(sample=pl.col("samples").str.split(",")).explode("sample")
               .filter(pl.col("sample") != "phish_population").select("task_id", "sample", "label")
               .sort("sample", "task_id"))
    return phish, samples


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--split", required=True, choices=list(timeline.SPLITS))
    s.add_argument("--allow-test", action="store_true")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", type=Path, required=True, help="the sheet folder; the key goes to <out>-key.tsv")
    s.add_argument("--flagged", type=Path, help="benign task ids to add, one per line, or u5_evaluate's report JSON")
    s.add_argument("--timelines", type=Path, default=ROOT / "data" / "timelines")
    s.add_argument("--captures", type=Path, default=ROOT / "data" / "captures")
    s.add_argument("--tranco", type=Path, default=TRANCO)
    for name, _, _, n in SAMPLES:
        s.add_argument(f"--{name.replace('_', '-')}", type=int, default=n, dest=name)
    p = sub.add_parser("split")
    p.add_argument("--sheet", type=Path, required=True)
    p.add_argument("--parts", type=int, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--sheet", type=Path, required=True)
    j = sub.add_parser("join")
    j.add_argument("--labels", type=Path, required=True)
    j.add_argument("--key", type=Path, required=True)
    j.add_argument("--out", type=Path, required=True, help="also writes <out stem>-samples.tsv")
    args = ap.parse_args(argv)

    if args.cmd == "split":
        split_sheet(args.sheet, args.parts)
        print(f"wrote {args.parts} parts beside {args.sheet}/sheet.html")
        return
    if args.cmd == "merge":
        merged = merge_sheet(args.sheet)
        print(f"wrote {merged.height} cards, {merged['label'].is_not_null().sum()} labelled, to {args.sheet}/labels.tsv")
        return
    if args.cmd == "join":
        phish, samples = join(args.labels, args.key)
        phish.write_csv(args.out, separator="\t")
        samples_path = args.out.with_name(f"{args.out.stem}-samples.tsv")
        samples.write_csv(samples_path, separator="\t")
        print(f"wrote {phish.height} phish labels to {args.out} and {samples.height} sample rows to {samples_path}")
        return
    if args.split in timeline.HELD_OUT and not args.allow_test:
        sys.exit(f"refusing --split {args.split} without --allow-test: {args.split} is held out")
    rows = loaded_rows(args.timelines, args.split, tranco_top(args.tranco))
    flagged = read_flagged(args.flagged) if args.flagged else []
    cards = draw(rows, args.seed, {name: getattr(args, name) for name, *_ in SAMPLES}, flagged)
    key = args.out.with_name(f"{args.out.name}-key.tsv")
    if key.exists():
        sys.exit(f"{key} exists; a sheet is written once")
    write_sheet(cards, rows, args.captures, args.out)
    write_key(cards, key)
    counts = pl.DataFrame({"sample": [n for c in cards for n in c["samples"]]})["sample"].value_counts(sort=True)
    print(f"{len(cards)} cards from {rows.height} captures of {args.split}: "
          + ", ".join(f"{n} {name}" for name, n in counts.iter_rows()))
    print(f"wrote {args.out}/sheet.html, {args.out}/labels.tsv, and {key}")


if __name__ == "__main__":
    main()
