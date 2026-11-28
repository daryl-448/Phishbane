from pathlib import Path

import polars as pl
import pytest

from antiphish.brands import Matcher
from build_crypto_brands import (BRANDS_SCHEMA, coingecko_rows, defillama_rows, drop_platforms, table,
                                 wallet_rows)

BRANDS_PARQUET = Path(__file__).resolve().parent.parent / "data" / "brands" / "brands.parquet"

PROTOCOLS = [
    {"slug": "aave-v3", "name": "Aave V3", "url": "https://aave.com", "tvl": 30e9, "category": "Lending"},
    {"slug": "lido", "name": "Lido", "url": "https://lido.fi/", "tvl": 25e9, "category": "Liquid Staking"},
    {"slug": "no-url", "name": "No Url", "url": "", "tvl": 20e9, "category": "Dexs"},
    {"slug": "uniswap-v2", "name": "Uniswap v2.1", "url": "https://app.uniswap.org/#/swap", "tvl": 5e9,
     "category": "Dexs"},
    {"slug": "gitbook-dex", "name": "Book Dex", "url": "https://bookdex.gitbook.io/docs", "tvl": 4e9,
     "category": "Dexs"},
    {"slug": "tweet-fi", "name": "TweetFi", "url": "https://twitter.com/tweetfi", "tvl": 3e9, "category": "Yield"},
    {"slug": "no-tvl", "name": "No TVL", "url": "https://notvl.xyz", "tvl": None, "category": "Dexs"},
    {"slug": "tiny", "name": "Tiny Swap", "url": "https://tiny.finance", "tvl": 1.0, "category": "Dexs"},
]

EXCHANGES = [
    {"id": "gate", "name": "Gate.io Exchange", "url": "https://www.gate.io/", "trust_score_rank": 3},
    {"id": "binance", "name": "Binance", "url": "https://www.binance.com/en", "trust_score_rank": 1},
    {"id": "unranked", "name": "Unranked", "url": "https://unranked.com", "trust_score_rank": None},
    {"id": "nourl", "name": "No Url", "url": None, "trust_score_rank": 2},
    {"id": "kraken-pro", "name": "Kraken Pro", "url": "https://pro.kraken.com", "trust_score_rank": 4},
    {"id": "okx-global", "name": "OKX Global", "url": "https://www.okx.com", "trust_score_rank": 5},
]

MAIN = pl.DataFrame(
    [("Q1", "Netflix", "streaming service", ["Netflix"], ["netflix.com"], 30),
     ("Q2", "PayPal", "payment service", ["PayPal"], ["paypal.com"], 50)],
    schema=BRANDS_SCHEMA, orient="row",
)


def view(title="", text="", form_actions="", reg_domain="example.org"):
    return {"title": title, "text": text, "form_actions": form_actions, "reg_domain": reg_domain}


def test_defillama_keeps_the_largest_tvl_protocols_that_have_a_url():
    assert [r["brand"] for r in defillama_rows(PROTOCOLS, top=3)] == [
        "defillama:aave-v3", "defillama:lido", "defillama:uniswap-v2"]


def test_coingecko_keeps_the_best_trust_rank_exchanges_that_have_a_url():
    assert [r["brand"] for r in coingecko_rows(EXCHANGES, top=3)] == [
        "coingecko:binance", "coingecko:gate", "coingecko:kraken-pro"]


def test_a_trailing_version_is_stripped_into_a_second_alias():
    rows = {r["brand"]: r for r in defillama_rows(PROTOCOLS)}
    assert rows["defillama:aave-v3"]["aliases"] == ["Aave V3", "Aave"]
    assert rows["defillama:uniswap-v2"]["aliases"] == ["Uniswap v2.1", "Uniswap"]
    assert rows["defillama:lido"]["aliases"] == ["Lido"]
    assert rows["defillama:uniswap-v2"]["description"] == "DefiLlama Dexs"


def test_exchange_suffixes_are_stripped_into_a_second_alias():
    rows = {r["brand"]: r["aliases"] for r in coingecko_rows(EXCHANGES)}
    assert rows == {"coingecko:binance": ["Binance"], "coingecko:gate": ["Gate.io Exchange", "Gate.io"],
                    "coingecko:kraken-pro": ["Kraken Pro", "Kraken"], "coingecko:okx-global": ["OKX Global", "OKX"]}


def test_domains_are_registered_domains():
    rows = {r["brand"]: r["domains"] for r in defillama_rows(PROTOCOLS) + coingecko_rows(EXCHANGES)}
    assert rows["defillama:uniswap-v2"] == ["uniswap.org"]
    assert rows["coingecko:kraken-pro"] == ["kraken.com"]


def test_rows_on_shared_platforms_are_dropped():
    kept, dropped = drop_platforms(defillama_rows(PROTOCOLS))
    assert sorted(r["brand"] for r in dropped) == ["defillama:gitbook-dex", "defillama:tweet-fi"]
    assert "defillama:tiny" in {r["brand"] for r in kept}


def test_every_wallet_has_a_unique_id_and_a_domain():
    rows = wallet_rows()
    assert len({r["brand"] for r in rows}) == len(rows)
    assert all(r["domains"] and r["brand"].startswith("wallet:") for r in rows)
    assert drop_platforms(rows)[1] == []


def test_the_table_has_the_brand_table_schema():
    crypto = table(defillama_rows(PROTOCOLS) + coingecko_rows(EXCHANGES) + wallet_rows())
    assert crypto.schema == pl.Schema(BRANDS_SCHEMA)
    assert crypto["rank"].null_count() == crypto.height
    if not BRANDS_PARQUET.exists():
        pytest.skip("no data/brands/brands.parquet")
    assert crypto.schema == pl.read_parquet_schema(BRANDS_PARQUET)


@pytest.fixture(scope="module")
def matcher():
    crypto = table(drop_platforms(defillama_rows(PROTOCOLS) + coingecko_rows(EXCHANGES) + wallet_rows())[0])
    return Matcher(pl.concat([MAIN, crypto]))


def test_a_crypto_brand_is_claimed_and_owned_on_its_own_domain(matcher):
    claim = matcher.claim(view(title="Uniswap Interface", reg_domain="uniswap.org"))
    assert (claim.brand, claim.owned) == ("defillama:uniswap-v2", True)
    claim = matcher.claim(view(title="MetaMask - Restore your wallet", reg_domain="metamask.io"))
    assert (claim.brand, claim.owned) == ("wallet:metamask", True)


def test_a_crypto_brand_on_another_domain_is_claimed_and_not_owned(matcher):
    claim = matcher.claim(view(title="Uniswap Airdrop Claim", reg_domain="uniswap-claim.xyz"))
    assert (claim.brand, claim.owned, claim.legit) == ("defillama:uniswap-v2", False, False)
    claim = matcher.claim(view(title="MetaMask - Restore your wallet", reg_domain="metamask-restore.app"))
    assert (claim.brand, claim.owned) == ("wallet:metamask", False)


def test_main_table_brands_still_match_next_to_crypto_rows(matcher):
    assert matcher.claim(view(title="Netflix - Sign In", reg_domain="netflix.com")).brand == "Q1"
