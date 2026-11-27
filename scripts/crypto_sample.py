"""Draw C1's hand-check sample of benchmark phish that name connecting a wallet, and write a digest of each page.

    uv run python scripts/crypto_sample.py --seed 1 [--n 50] [--out runs/c1_wallet_connect]

Reads the benchmark phish list, the test feature shards, and the saved HTML in the raw test shards. It reads no
score. A page names connecting a wallet when its title or text matches CONNECT. The digest of a page holds its URL,
title, text, form fields, the domains of its script files, the inline script text around each wallet method name, and
the wallet method names outside script text, such as in an onclick attribute or a script's data: URL, so a labeler can
tell a drainer from a page that only asks for a secret without running the page. docs/PLAN.md (C1) defines the labels.
The saved HTML is parsed, never executed or followed, and each page's digest is one fenced code block, so no text from
the page renders as Markdown, such as an image that a viewer would fetch. A row whose html is null counts as missing. Writes
<out>/digests-seed-<seed>.md, and <out>/labels-seed-<seed>.tsv to fill in unless that file exists. A rerun keeps an
existing labels file, and exits before writing anything when that file lists other pages than the sample.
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
# Wallet RPC and library methods (EIP-1193, ethers, Solana, TronWeb), and the ERC-20/721 calls and 4-byte selectors
# that grant or move tokens. A name matches inside a longer one, so safeTransferFrom and eth_signTransaction match.
WALLET_CALLS = re.compile(
    r"eth_requestAccounts|eth_accounts|(?:eth_)?sendTransaction|(?:eth_)?signTypedData(?:_v[34])?|personal_sign|"
    r"eth_sign\b|wallet_switchEthereumChain|wallet_sendCalls|signTransaction|signAllTransactions|signAndSendTransaction|"
    r"signMessage|triggerSmartContract|setApprovalForAll|increaseAllowance|transferFrom|\btransfer\s*\(|\bapprove\s*\(|"
    r"\bpermit\b|Permit2|PermitSingle|0x095ea7b3|0xa22cb465|0xd505accf|0x23b872dd|0xa9059cbb|seaport|multicall",
    re.I,
)
FIELD_ATTRS = ("type", "name", "id", "placeholder", "aria-label", "value")
CONTEXT, MAX_HITS, TEXT_CHARS = 160, 12, 1500


def connect_pages(features: Path, bench: Path) -> list[str]:
    phish = bench.joinpath("phish.txt").read_text().split()
    rows = (
        pl.scan_parquet(features / "test-*.parquet")
        .select("sha256", "y", "title", "text")
        .filter(pl.col("sha256").is_in(phish) & (pl.col("y") == 1))
        .collect()
    )
    if rows.height != len(set(phish)) or rows["sha256"].n_unique() != rows.height:
        sys.exit(f"{features}: want one phish feature row per benchmark phish, found {rows.height} for {len(set(phish))}")
    return sorted(s for s, title, text in rows.select("sha256", "title", "text").iter_rows()
                  if CONNECT.search(f"{title or ''} {text or ''}"))


def saved_html(raw: Path, shas: set[str]) -> dict[str, str]:
    """The saved HTML of each sha256 in shas, streaming the raw test shards one at a time. A null html is left out."""
    out = {}
    for shard in sorted(raw.glob("test-*.parquet")):
        reader = pq.ParquetFile(shard, buffer_size=1 << 20, pre_buffer=False)
        for batch in reader.iter_batches(batch_size=32, columns=["sha256", "html"], use_threads=False):
            for sha, html in zip(batch.column("sha256").to_pylist(), batch.column("html").to_pylist()):
                if sha in shas and html is not None:
                    out[sha] = html
    return out


def literal(lines: list[str]) -> list[str]:
    """lines as one fenced code block whose fence is longer than any run of backticks in them."""
    longest = max((len(run) for line in lines for run in re.findall(r"`+", line)), default=0)
    fence = "`" * max(3, longest + 1)
    return [fence, *lines, fence]


def digest(row: dict, html: str) -> str:
    tree = parse_html(html)
    fields = []
    for node in tree.css("input, textarea, select, button"):
        attrs = " ".join(f'{a}="{v[:60]}"' for a in FIELD_ATTRS if (v := (node.attributes.get(a) or "").strip()))
        label = " ".join(node.text().split())[:60] if node.tag in ("button", "textarea") else ""
        fields.append(f"<{node.tag} {attrs}>{label}")
    scripts = tree.css("script")
    inline = [s.text() for s in scripts if not s.attributes.get("src")]
    script_attrs = " ".join(v or "" for s in scripts for v in s.attributes.values())
    matches = [(code, m) for code in inline for m in WALLET_CALLS.finditer(code)][:MAX_HITS]
    hits = [" ".join(code[max(0, m.start() - CONTEXT):m.end() + CONTEXT].split()) for code, m in matches]
    names = sorted({m.group(0) for code in inline for m in WALLET_CALLS.finditer(code)}, key=str.lower)
    tree.strip_tags(["script"])
    elsewhere = sorted({m.group(0) for m in WALLET_CALLS.finditer(f"{script_attrs} {tree.html or ''}")}, key=str.lower)
    lines = [
        f"- url: {row['url']}",
        f"- target: {row['target']}, date: {row['date']}, HTML {len(html):,} chars",
        f"- title: {row['title']!r}",
        f"- forms {row['n_forms']}, inputs {row['n_inputs']}, password inputs {row['n_password_inputs']}",
        f"- script file domains, own domain included: {row['script_domains'] or 'none'}",
        f"- inline scripts: {len(inline)}, {sum(map(len, inline)):,} chars; wallet names in them: {', '.join(names) or 'none'}",
        f"- wallet names outside script text: {', '.join(elsewhere) or 'none'}",
        "",
        "Text:",
        (row["text"] or "")[:TEXT_CHARS],
        "",
        "Fields:",
        *(fields[:40] or ["none"]),
        "",
        "Inline script around wallet names:",
        *(hits or ["none"]),
    ]
    return "\n".join([f"## {row['sha256']}", "", *literal(lines), ""])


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
    labels = args.out / f"labels-seed-{args.seed}.tsv"
    if labels.exists() and (kept := sorted(line.split("\t")[0] for line in labels.read_text().splitlines()[1:] if line)) != chosen:
        sys.exit(f"{labels} lists {len(kept)} pages that are not this sample of {len(chosen)}; move it aside to draw again")
    rows = pl.scan_parquet(args.features / "test-*.parquet").select(cols).filter(pl.col("sha256").is_in(chosen)).collect()
    rows = {r["sha256"]: r for r in rows.iter_rows(named=True)}
    html = saved_html(args.raw, set(chosen))
    if missing := len(set(chosen) - html.keys()):
        sys.exit(f"{args.raw}: {missing} sampled pages have no saved HTML")

    args.out.mkdir(parents=True, exist_ok=True)
    head = [f"# C1 wallet-connect sample, seed {args.seed}", "",
            f"{len(chosen)} of the {len(pages)} benchmark phish whose title or text names connecting a wallet.", ""]
    (args.out / f"digests-seed-{args.seed}.md").write_text("\n".join(head + [digest(rows[s], html[s]) for s in chosen]))
    if not labels.exists():
        labels.write_text("sha256\tlabel\tevidence\texternal_scripts\n" + "".join(f"{s}\t\t\t\n" for s in chosen))
    print(f"{len(pages)} pages name connecting a wallet; wrote {len(chosen)} digests to {args.out}, labels in {labels}")


if __name__ == "__main__":
    main()
