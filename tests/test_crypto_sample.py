import random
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


@pytest.mark.parametrize("listed", ["p0\np1\np2\np9\n", "p0\np1\np2\n"])
def test_a_missing_or_duplicate_feature_row_fails(world, listed):
    _, _, args = world
    feats, bench = Path(args[args.index("--features") + 1]), Path(args[args.index("--benchmark") + 1])
    (bench / "phish.txt").write_text(listed)
    if listed.count("\n") == 3:
        pq.write_table(pa.Table.from_pylist([static_view(raw_page(*PAGES[0]))], schema=SCHEMA), feats / "test-001.parquet")

    with pytest.raises(SystemExit, match="want one phish feature row per benchmark phish"):
        crypto_sample.main(args)


def test_page_text_cannot_render_as_markdown():
    page = raw_page("p8", "phish", "MetaMask", "<p>Connect wallet ![x](https://img.invalid/a.png) ```` [y](https://img.invalid/b)</p>")
    lines = crypto_sample.digest(static_view(page), page["html"]).splitlines()

    fence, body = lines[2], lines[3:-1]
    assert lines[:2] == ["## p8", ""] and lines[-1] == fence and fence == "`" * 5
    assert any("![x](https://img.invalid/a.png)" in line for line in body)
    assert not any(line.startswith("```") for line in body)


def test_the_sample_follows_the_seed_and_matches_titles_in_every_shard(tmp_path):
    feats, raw, bench = tmp_path / "features", tmp_path / "raw", tmp_path / "benchmark"
    for d in (feats, raw, bench):
        d.mkdir()
    pages = [raw_page(f"c{i}", "phish", "MetaMask", "<p>Connect wallet</p>") for i in range(5)]
    titled = raw_page("c5", "phish", "MetaMask", "<p>Continue</p>")
    pages.append(titled | {"html": titled["html"].replace("<title>Page c5</title>", "<title>Connect your wallet</title>")})
    pq.write_table(pa.Table.from_pylist([static_view(p) for p in pages], schema=SCHEMA), feats / "test-000.parquet")
    pq.write_table(pa.Table.from_pylist(pages[:3], schema=RAW_SCHEMA), raw / "test-000.parquet")
    pq.write_table(pa.Table.from_pylist(pages[3:], schema=RAW_SCHEMA), raw / "test-001.parquet")
    (bench / "phish.txt").write_text("".join(f"{p['sha256']}\n" for p in pages))
    common = ["--features", str(feats), "--raw", str(raw), "--benchmark", str(bench)]

    crypto_sample.main(["--seed", "1", "--out", str(tmp_path / "all"), *common])
    assert "6 of the 6 benchmark phish" in (tmp_path / "all" / "digests-seed-1.md").read_text()
    for seed in (7, 8):
        crypto_sample.main(["--seed", str(seed), "--n", "2", "--out", str(tmp_path / str(seed)), *common])
        drawn = (tmp_path / str(seed) / f"labels-seed-{seed}.tsv").read_text().split()[4:]
        assert drawn == sorted(random.Random(seed).sample([f"c{i}" for i in range(6)], 2))


def test_inline_script_hits_stop_at_max_hits_over_all_scripts():
    calls = "provider.request({method: 'personal_sign'});" * 7
    page = raw_page("p7", "phish", "MetaMask", f"<p>Connect wallet</p><script>{calls}</script><script>{calls}</script>")
    lines = crypto_sample.digest(static_view(page), page["html"]).splitlines()

    hits = lines[lines.index("Inline script around wallet names:") + 1:-1]
    assert len(hits) == crypto_sample.MAX_HITS == 12
