import numpy as np
import polars as pl
import pytest

from antiphish.brands import Matcher
from antiphish.crypto_model import CRYPTO_CAP, brand_columns, crypto_matcher, frontier, metric, n_addresses, union_score
from evaluate import threshold_at_fpr

EVM = "0x52908400098527886E0F7030069857D2E4169EE7"
P2PKH = "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa"
P2SH = "3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy"
BECH32 = "bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq"
TRON = "TQn9Y2khEsLJW1ChVWFMSMeRDow5KcbLSE"


@pytest.mark.parametrize("address", [EVM, P2PKH, P2SH, BECH32, TRON])
def test_each_address_kind_counts_once(address):
    assert n_addresses(f"Send USDT to {address} now.") == 1


def test_distinct_addresses_are_counted_and_repeats_are_not():
    text = f"{EVM} {P2PKH} {P2SH} {BECH32} {TRON}, again: {EVM}, {EVM.lower()}, {TRON}"
    assert n_addresses(text) == 5


def test_a_longer_hex_run_is_no_address():
    tx_hash = "0x" + "5c504ed432cb51138bcf09aa5e8a410dd4a1e204ef84bfed1be16dfba1b22060"
    assert n_addresses(f"tx {tx_hash} confirmed") == 0
    assert n_addresses("no address here, 0x1234 and bc1 only") == 0


def distinct(n, seed):
    return np.random.default_rng(seed).permutation(n) / n  # distinct values, so no threshold sits on a tie


@pytest.mark.parametrize("ties", [False, True])
def test_frontier_keeps_every_j_within_the_allowance_and_moves_monotonically(ties):
    s1, s2 = distinct(1000, 1), distinct(1000, 2)
    if ties:
        s1, s2 = np.round(s1, 2), np.round(s2, 2)
    allowed = 10  # FPR 0.01 of 1,000 benign pages
    points = frontier(s1, s2, 0.01)

    assert [j for j, _, _ in points] == list(range(allowed + 1))
    for j, t1, t2 in points:
        stage1 = s1 > t1
        union = stage1 | (s2 > t2)
        assert stage1.sum() <= j and union.sum() <= allowed
        if not ties:
            assert stage1.sum() == j and union.sum() == allowed
            # t2 is the lowest such threshold: just below it, one more page joins the union.
            assert (stage1 | (s2 > np.nextafter(t2, -np.inf))).sum() == allowed + 1
    t1s, t2s = np.array([t1 for _, t1, _ in points]), np.array([t2 for _, _, t2 in points])
    assert (np.diff(t1s) <= 0).all() and (np.diff(t2s) >= 0).all()


def test_union_score_flags_exactly_the_union_at_its_own_threshold():
    s1, s2 = distinct(2000, 3), distinct(2000, 4)
    for fpr in (1e-3, 1e-2):
        for _, t1, t2 in frontier(s1, s2, fpr):
            u = union_score(s1, s2, t1, t2)
            assert ((u > threshold_at_fpr(u, fpr)) == ((s1 > t1) | (s2 > t2))).all()


def test_metric_is_scams_flagged_minus_legit_flagged_with_weights_as_repeats():
    scam, legit = np.array([True, False]), np.array([False, True, False])
    assert metric(scam, legit) == pytest.approx(1 / 2 - 1 / 3)
    assert metric(scam, legit, np.array([2, 1]), np.array([1, 1, 2])) == pytest.approx(2 / 3 - 1 / 4)


SCHEMA = {"brand": pl.String, "name": pl.String, "description": pl.String, "aliases": pl.List(pl.String),
          "domains": pl.List(pl.String), "rank": pl.Int32}
MAIN = pl.DataFrame([("Q1", "Apple", "", ["Apple"], ["apple.com"], 5)], schema=SCHEMA, orient="row")
CRYPTO = pl.DataFrame(
    [
        ("defillama:re", "Re", "", ["Re"], ["re.xyz"], None),
        ("defillama:apple", "Apple Swap", "", ["Apple"], ["appleswap.fi"], None),
        ("defillama:uniswap", "Uniswap", "", ["Uniswap"], ["uniswap.org"], None),
    ],
    schema=SCHEMA,
    orient="row",
)


def view(title="", text="", form_actions="", reg_domain="example.org"):
    return {"title": title, "text": text, "form_actions": form_actions, "reg_domain": reg_domain}


# Benign pages off every brand's domain: CRYPTO_CAP of them say "we're" and "apple" in their text, one fewer says
# "uniswap", and none uses a key in its title.
BENIGN = pl.DataFrame(
    [view(text="we're here, apple pie", reg_domain=f"site{i}.example") for i in range(CRYPTO_CAP)]
    + [view(text="uniswap tutorial", reg_domain=f"blog{i}.example") for i in range(CRYPTO_CAP - 1)]
)


def test_a_crypto_only_key_stops_in_a_field_at_the_cap_and_a_key_shared_with_the_main_table_does_not():
    matcher, stops = crypto_matcher(MAIN, CRYPTO, BENIGN)

    assert stops.select("key", "field").rows() == [(" re ", "text")]
    unstopped = Matcher(pl.concat([MAIN, CRYPTO]))
    assert unstopped.claim(view(text="re re re", reg_domain="scam.example")).brand == "defillama:re"
    assert matcher.claim(view(text="re re re", reg_domain="scam.example")) is None
    assert matcher.claim(view(title="Re staking", reg_domain="scam.example")).brand == "defillama:re"
    assert matcher.claim(view(text="apple apple apple", reg_domain="scam.example")).brand == "Q1"
    assert matcher.claim(view(text="uniswap uniswap uniswap", reg_domain="scam.example")).brand == "defillama:uniswap"


def test_brand_columns_set_a_missing_claim_to_no_claim_and_zeros():
    matcher, _ = crypto_matcher(MAIN, CRYPTO, BENIGN)
    rows = pl.DataFrame([
        view(title="Uniswap", reg_domain="uniswap.org"),
        view(text="nothing to claim"),
        view(title="Uniswap", reg_domain="uniswap.de"),
        view(title="Uniswap", reg_domain="uniswap.xyz.ru"),
    ])
    assert brand_columns(matcher, rows).rows() == [
        (0.0, 3.0, 1.0, 1.0),  # on the brand's domain
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 3.0, 1.0, 0.0),  # a ccTLD variant is legit but not owned
        (0.0, 3.0, 0.0, 0.0),
    ]
