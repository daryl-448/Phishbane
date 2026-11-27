"""Draw C1's hand-check sample of benchmark phish that name connecting a wallet, and write a digest of each page.

    uv run python scripts/crypto_sample.py --seed 1 [--n 50] [--out runs/c1_wallet_connect]

Reads the benchmark phish list, the test feature shards, and the saved HTML in the raw test shards. It reads no
score. A page names connecting a wallet when its title or text matches CONNECT. The digest of a page holds its URL,
title, text, form fields, the domains of its script files, the inline script text around each wallet method name, and
the wallet method names elsewhere in the HTML, such as an onclick attribute, so a labeler can tell a drainer from a
page that only asks for a secret without running the page. docs/PLAN.md (C1) defines the labels. The saved HTML is
parsed, never executed or followed. Writes <out>/digests-seed-<seed>.md, and <out>/labels-seed-<seed>.tsv to fill in
unless that file exists, so a rerun keeps the hand labels.
"""

import os

# Each raw shard holds one row group whose html dictionary page decodes to ~300 MB (see scripts/extract.py).
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import argparse
import random
import re
import sys
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from antiphish.crypto import parse_html

ROOT = Path(__file__).resolve().parent.parent
CONNECT = re.compile(r"connect wallet|wallet connect|walletconnect|connect (?:your|a) wallet", re.I)
# Wallet RPC methods, and the ERC-20/721 calls and 4-byte selectors that grant or move tokens.
WALLET_CALLS = re.compile(
    r"eth_requestAccounts|eth_accounts|eth_sendTransaction|eth_signTypedData(?:_v[34])?|personal_sign|eth_sign\b|"
    r"wallet_switchEthereumChain|wallet_sendCalls|signTransaction|signAllTransactions|signAndSendTransaction|"
    r"signMessage|setApprovalForAll|increaseAllowance|transferFrom|\bapprove\s*\(|\bpermit\b|Permit2|PermitSingle|"
    r"0x095ea7b3|0xa22cb465|0xd505accf|0x23b872dd|seaport|multicall",
    re.I,
)
FIELD_ATTRS = ("type", "name", "id", "placeholder", "aria-label", "value")
CONTEXT, MAX_HITS, TEXT_CHARS = 160, 12, 1500


def connect_pages(features: Path, bench: Path) -> list[str]:
    phish = bench.joinpath("phish.txt").read_text().split()
    rows = pl.read_parquet(features / "test-*.parquet", columns=["sha256", "y", "title", "text"])
    rows = rows.filter(pl.col("sha256").is_in(phish) & (pl.col("y") == 1))
    return sorted(s for s, title, text in rows.select("sha256", "title", "text").iter_rows()
                  if CONNECT.search(f"{title or ''} {text or ''}"))


def saved_html(raw: Path, shas: set[str]) -> dict[str, str]:
    """The saved HTML of each sha256 in shas, streaming the raw test shards one at a time."""
    out = {}
    for shard in sorted(raw.glob("test-*.parquet")):
        reader = pq.ParquetFile(shard, buffer_size=1 << 20, pre_buffer=False)
        for batch in reader.iter_batches(batch_size=32, columns=["sha256", "html"], use_threads=False):
            for sha, html in zip(batch.column("sha256").to_pylist(), batch.column("html").to_pylist()):
                if sha in shas:
                    out[sha] = html
    return out


def digest(row: dict, html: str) -> str:
    tree = parse_html(html)
    fields = []
    for node in tree.css("input, textarea, select, button"):
        attrs = " ".join(f'{a}="{v[:60]}"' for a in FIELD_ATTRS if (v := (node.attributes.get(a) or "").strip()))
        label = " ".join(node.text().split())[:60] if node.tag in ("button", "textarea") else ""
        fields.append(f"<{node.tag} {attrs}>{label}")
    inline = [s.text() for s in tree.css("script") if not s.attributes.get("src")]
    matches = [(code, m) for code in inline for m in WALLET_CALLS.finditer(code)][:MAX_HITS]
    hits = [" ".join(code[max(0, m.start() - CONTEXT):m.end() + CONTEXT].split()) for code, m in matches]
    names = sorted({m.group(0) for code in inline for m in WALLET_CALLS.finditer(code)}, key=str.lower)
    tree.strip_tags(["script"])
    elsewhere = sorted({m.group(0) for m in WALLET_CALLS.finditer(tree.html or "")}, key=str.lower)
    lines = [
        f"## {row['sha256']}",
        "",
        f"- url: `{row['url']}`",
        f"- target: {row['target']}, date: {row['date']}, HTML {len(html):,} chars",
        f"- title: {row['title']!r}",
        f"- forms {row['n_forms']}, inputs {row['n_inputs']}, password inputs {row['n_password_inputs']}",
        f"- script file domains, own domain included: {row['script_domains'] or 'none'}",
        f"- inline scripts: {len(inline)}, {sum(map(len, inline)):,} chars; wallet names in them: {', '.join(names) or 'none'}",
        f"- wallet names outside scripts: {', '.join(elsewhere) or 'none'}",
        "",
        "Text:",
        "",
        "> " + (row["text"] or "")[:TEXT_CHARS],
        "",
        "Fields:",
        "",
        *([f"- `{f}`" for f in fields[:40]] or ["- none"]),
        "",
        "Inline script around wallet names:",
        "",
        *([f"- `{h}`" for h in hits] or ["- none"]),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "features")
    ap.add_argument("--benchmark", type=Path, default=ROOT / "data" / "raw" / "benchmark")
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "c1_wallet_connect")
    args = ap.parse_args(argv)

    pages = connect_pages(args.features, args.benchmark)
    chosen = sorted(random.Random(args.seed).sample(pages, min(args.n, len(pages))))
    cols = ["sha256", "url", "target", "date", "title", "text", "n_forms", "n_inputs", "n_password_inputs", "script_domains"]
    rows = pl.read_parquet(args.features / "test-*.parquet", columns=cols).filter(pl.col("sha256").is_in(chosen))
    rows = {r["sha256"]: r for r in rows.iter_rows(named=True)}
    html = saved_html(args.raw, set(chosen))
    if missing := len(set(chosen) - html.keys()):
        sys.exit(f"{args.raw}: {missing} sampled pages have no HTML row")

    args.out.mkdir(parents=True, exist_ok=True)
    head = [f"# C1 wallet-connect sample, seed {args.seed}", "",
            f"{len(chosen)} of the {len(pages)} benchmark phish whose title or text names connecting a wallet.", ""]
    (args.out / f"digests-seed-{args.seed}.md").write_text("\n".join(head + [digest(rows[s], html[s] or "") for s in chosen]))
    labels = args.out / f"labels-seed-{args.seed}.tsv"
    if not labels.exists():
        labels.write_text("sha256\tlabel\tevidence\texternal_scripts\n" + "".join(f"{s}\t\t\t\n" for s in chosen))
    print(f"{len(pages)} pages name connecting a wallet; wrote {len(chosen)} digests to {args.out}, labels in {labels}")


if __name__ == "__main__":
    main()
