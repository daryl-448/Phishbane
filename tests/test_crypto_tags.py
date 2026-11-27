import datetime
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import crypto_tags
from antiphish.views import SCHEMA, static_view

RAW_SCHEMA = pa.schema(
    [
        ("sha256", pa.large_string()),
        ("url", pa.large_string()),
        ("label", pa.large_string()),
        ("target", pa.large_string()),
        ("date", pa.date32()),
        ("lang", pa.large_string()),
        ("lang_score", pa.float32()),
        ("html", pa.large_string()),
    ]
)

PAGES = [  # sha256, label, target, body
    ("b0", "benign", None, "<p>Slow-cooked beans</p>"),
    ("b1", "benign", None, "<p>Bitcoin and blockchain news</p>"),
    ("p0", "phish", "Trezor", '<textarea placeholder="Enter your recovery phrase"></textarea>'),
    ("p1", "phish", "other", '<p>Claim your airdrop on Ethereum</p><input type="password">'),
    ("p2", "phish", "Example Bank", '<p>Sign in</p><input type="password">'),
    ("p3", "phish", "MetaMask", "<p>Continue</p><script>let mnemonic;</script>"),
    ("x0", "phish", "Trezor", "<p>Not in the benchmark</p>"),
]


def raw_page(sha, label, target, body):
    html = f"<html><head><title>Page {sha}</title></head><body>{body}</body></html>"
    return {"sha256": sha, "url": f"https://{sha}.example/", "label": label, "target": target,
            "date": datetime.date(2025, 9, 1), "lang": "en", "lang_score": 1.0, "html": html}


@pytest.fixture
def world(tmp_path):
    feats, raw, bench = tmp_path / "features", tmp_path / "raw", tmp_path / "benchmark"
    for d in (feats, raw, bench):
        d.mkdir()
    pages = [raw_page(*p) for p in PAGES]
    pq.write_table(pa.Table.from_pylist([static_view(p) for p in pages], schema=SCHEMA), feats / "test-000.parquet")
    pq.write_table(pa.Table.from_pylist(pages[:3], schema=RAW_SCHEMA), raw / "test-000.parquet")
    pq.write_table(pa.Table.from_pylist(pages[3:], schema=RAW_SCHEMA), raw / "test-001.parquet")
    (bench / "benign.txt").write_text("b0\nb1\n")
    (bench / "phish.txt").write_text("p0\np1\np2\np3\n")
    out = tmp_path / "crypto" / "tags-test.parquet"
    args = ["--features", str(feats), "--raw", str(raw), "--benchmark", str(bench), "--out", str(out)]
    return raw, out, args


def test_one_tag_per_benchmark_row_with_the_ask_of_each_crypto_phish(world):
    _, out, args = world
    crypto_tags.main(args)

    assert pl.read_parquet(out).rows() == [
        ("b0", False, None),
        ("b1", True, None),
        ("p0", True, "wallet_secret"),
        ("p1", True, "password"),
        ("p2", False, None),
        ("p3", True, "neither"),
    ]


def test_a_crypto_phish_without_saved_html_fails_and_writes_nothing(world):
    raw, out, args = world
    (raw / "test-001.parquet").unlink()

    with pytest.raises(SystemExit, match="2 crypto phish have no saved HTML"):
        crypto_tags.main(args)
    assert not out.exists()


def test_a_crypto_phish_with_null_html_fails(world):
    raw, out, args = world
    rows = pq.read_table(raw / "test-000.parquet").to_pylist()
    pq.write_table(pa.Table.from_pylist([r | {"html": None} if r["sha256"] == "p0" else r for r in rows], schema=RAW_SCHEMA),
                   raw / "test-000.parquet")

    with pytest.raises(SystemExit, match="1 crypto phish have no saved HTML"):
        crypto_tags.main(args)
    assert not out.exists()


def test_a_duplicate_feature_row_fails(world):
    _, out, args = world
    feats = Path(args[args.index("--features") + 1])
    pq.write_table(pa.Table.from_pylist([static_view(raw_page(*PAGES[2]))], schema=SCHEMA), feats / "test-001.parquet")

    with pytest.raises(SystemExit, match="want exactly one test feature row per benchmark row"):
        crypto_tags.main(args)
    assert not out.exists()
