from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import crypto_sample
from antiphish.views import SCHEMA, static_view
from test_crypto_tags import RAW_SCHEMA, raw_page

PAGES = [  # sha256, label, target, body
    ("p0", "phish", "MetaMask", "<p>Connect wallet</p><button onclick=\"ethereum.request({method: 'eth_sendTransaction'})\">Go</button>"),
    ("p1", "phish", "Uniswap", "<p>Connect your wallet</p><script>provider.request({method: 'personal_sign'})</script>"),
    ("p2", "phish", "Example Bank", "<p>Sign in</p><input type=\"password\">"),
]


@pytest.fixture
def world(tmp_path):
    feats, raw, bench, out = tmp_path / "features", tmp_path / "raw", tmp_path / "benchmark", tmp_path / "out"
    for d in (feats, raw, bench):
        d.mkdir()
    pages = [raw_page(*p) for p in PAGES]
    pq.write_table(pa.Table.from_pylist([static_view(p) for p in pages], schema=SCHEMA), feats / "test-000.parquet")
    pq.write_table(pa.Table.from_pylist(pages, schema=RAW_SCHEMA), raw / "test-000.parquet")
    (bench / "phish.txt").write_text("p0\np1\np2\n")
    args = ["--seed", "1", "--features", str(feats), "--raw", str(raw), "--benchmark", str(bench), "--out", str(out)]
    return raw, out, args


def test_digests_show_wallet_calls_in_scripts_and_in_attributes(world):
    _, out, args = world
    crypto_sample.main(args)
    digests = (out / "digests-seed-1.md").read_text()

    assert "2 of the 2 benchmark phish" in digests
    p0, p1 = digests.split("## p0")[1].split("## p1")
    assert "- wallet names outside script text: eth_sendTransaction" in p0
    assert "wallet names in them: none" in p0
    assert "wallet names in them: personal_sign" in p1
    assert "- wallet names outside script text: none" in p1
    assert "## p2" not in digests


def test_digests_show_wallet_calls_in_script_attributes():
    page = raw_page("p9", "phish", "MetaMask", '<p>Connect wallet</p><script src="data:text/javascript,signer.sendTransaction(tx)">'
                    '</script><script src="w.js" onload="ethereum.request({method: \'eth_signTypedData_v4\'})"></script>')
    digest = crypto_sample.digest(static_view(page), page["html"])

    assert "inline scripts: 0, 0 chars; wallet names in them: none" in digest
    assert "- wallet names outside script text: eth_signTypedData_v4, sendTransaction" in digest


def test_a_rerun_keeps_filled_labels(world):
    _, out, args = world
    crypto_sample.main(args)
    labels = out / "labels-seed-1.tsv"
    assert labels.read_text() == "sha256\tlabel\tevidence\texternal_scripts\np0\t\t\t\np1\t\t\t\n"

    filled = "sha256\tlabel\tevidence\texternal_scripts\np0\tdrainer\tonclick eth_sendTransaction\tno\np1\tdrainer\tpersonal_sign\tno\n"
    labels.write_text(filled)
    crypto_sample.main(args)
    assert labels.read_text() == filled


def test_a_sampled_page_without_saved_html_fails(world):
    raw, _, args = world
    rows = pq.read_table(raw / "test-000.parquet").to_pylist()
    pq.write_table(pa.Table.from_pylist([r for r in rows if r["sha256"] != "p1"], schema=RAW_SCHEMA), raw / "test-000.parquet")

    with pytest.raises(SystemExit, match="1 sampled pages have no saved HTML"):
        crypto_sample.main(args)


def test_a_labels_file_for_another_sample_fails_and_writes_no_digests(world):
    _, out, args = world
    out.mkdir()
    (out / "labels-seed-1.tsv").write_text("sha256\tlabel\tevidence\texternal_scripts\np0\tnone\t\tno\n")

    with pytest.raises(SystemExit, match="lists 1 pages that are not this sample of 2"):
        crypto_sample.main(args)
    assert not (out / "digests-seed-1.md").exists()


def test_null_html_counts_as_missing(world):
    raw, _, args = world
    rows = pq.read_table(raw / "test-000.parquet").to_pylist()
    pq.write_table(pa.Table.from_pylist([r | {"html": None} if r["sha256"] == "p1" else r for r in rows], schema=RAW_SCHEMA),
                   raw / "test-000.parquet")

    with pytest.raises(SystemExit, match="1 sampled pages have no saved HTML"):
        crypto_sample.main(args)


def test_a_benchmark_phish_without_a_feature_row_fails(world):
    _, _, args = world
    bench = args[args.index("--benchmark") + 1]
    (Path(bench) / "phish.txt").write_text("p0\np1\np2\np9\n")

    with pytest.raises(SystemExit, match="found phish feature rows for 3 of the 4 benchmark phish"):
        crypto_sample.main(args)
