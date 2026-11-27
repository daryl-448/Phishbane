import hashlib

from antiphish.crypto import CRYPTO_TARGETS, TERMS, WALLET_SECRET, asks_for, crypto_terms, is_crypto, parse_html, target_key
from antiphish.views import static_view
from test_crypto_tags import raw_page


def test_the_frozen_lists_are_unchanged():
    frozen = repr((sorted(CRYPTO_TARGETS), [(n, p.pattern, p.flags) for n, p in TERMS.items()], WALLET_SECRET.pattern, WALLET_SECRET.flags))
    assert hashlib.sha256(frozen.encode()).hexdigest() == "fc1776a601e751187fa9c0ea176ff2c4c7a058311af4e84cfcecd3627c564f5c", (
        "C1 froze these lists in 700393b and read test scores with them. A change needs a new gate and a new read (docs/PLAN.md, C1)."
    )


def test_phish_with_a_crypto_brand_target_is_crypto_without_any_term():
    assert is_crypto(1, "Trezor", "Sign in", "Enter your email")


def test_target_names_are_normalized():
    assert target_key("  Trust Wallet ") == "trust_wallet"
    assert is_crypto(1, "Trust Wallet", None, None)
    assert not is_crypto(1, "Example Bank", None, None)


def test_one_term_repeated_is_not_crypto():
    assert not is_crypto(1, "other", "Bitcoin", "bitcoin BITCOIN")


def test_two_distinct_terms_are_crypto_whatever_their_case():
    assert is_crypto(1, "other", "BITCOIN news", "Read about the Blockchain")
    assert is_crypto(0, None, "", "bitcoin blockchain")


def test_nft_and_nfts_are_one_term():
    assert crypto_terms("NFT NFTs") == {"nft"}
    assert not is_crypto(1, "other", "NFT", "NFTs")


def test_claim_tokens_and_claim_your_rewards_are_one_term():
    assert crypto_terms("Claim tokens or claim your rewards") == {"claim tokens"}


def test_benign_row_is_never_crypto_by_target():
    assert not is_crypto(0, "trezor", "Welcome", "Nothing here")


def page(body: str, title: str = "Welcome") -> str:
    return f"<html><head><title>{title}</title></head><body>{body}</body></html>"


def test_recovery_phrase_placeholder_alone_asks_for_a_wallet_secret():
    assert asks_for(page('<p>Restore your account</p><textarea placeholder="Enter your recovery phrase"></textarea>')) == "wallet_secret"


def test_wallet_words_with_a_password_input_ask_for_a_wallet_secret():
    assert asks_for(page('<p>Paste your private key</p><input type="password">')) == "wallet_secret"


def test_a_password_input_alone_asks_for_a_password():
    assert asks_for(page('<p>Sign in</p><input type=" Password ">')) == "password"


def test_wallet_words_only_inside_a_script_ask_for_neither():
    assert asks_for(page('<p>Connect</p><script>const mnemonic = wallet.mnemonic;</script>')) == "neither"


def test_wallet_words_after_the_first_2000_characters_of_text_ask_for_a_wallet_secret():
    assert asks_for(page(f"<p>{'filler ' * 400}</p><p>Type your seed phrase</p>")) == "wallet_secret"


def test_wallet_words_in_a_label_or_the_title_ask_for_a_wallet_secret():
    assert asks_for(page('<label for="k">Mnemonic</label><input id="k" type="text">')) == "wallet_secret"
    assert asks_for(page("<p>Continue</p>", title="Import secret phrase")) == "wallet_secret"


def test_wallet_words_in_an_aria_label_or_a_field_name_ask_for_a_wallet_secret():
    assert asks_for(page('<p>Continue</p><input aria-label="Secret phrase">')) == "wallet_secret"
    assert asks_for(page('<p>Continue</p><textarea name="mnemonic"></textarea>')) == "wallet_secret"
    assert asks_for(page('<p>Continue</p><input id="mnemonic">')) == "wallet_secret"


def test_wallet_words_only_in_style_noscript_or_template_ask_for_neither():
    assert asks_for(page("<style>/* seed phrase */</style><p>Continue</p>")) == "neither"
    assert asks_for(page("<noscript>Enter your seed phrase</noscript><p>Continue</p>")) == "neither"
    assert asks_for(page("<template><p>Your recovery phrase</p></template><p>Continue</p>")) == "neither"


def test_wallet_words_split_by_a_line_break_ask_for_a_wallet_secret():
    assert asks_for(page("<p>Type your seed\n   phrase</p>")) == "wallet_secret"


def test_a_password_input_counts_inside_noscript_but_not_template_as_in_static_view():
    for body, ask in [('<noscript><input type="password"></noscript>', "password"), ('<template><input type="password"></template>', "neither")]:
        row = raw_page("p0", "phish", "Trezor", body + "<p>Sign in</p>")
        assert asks_for(row["html"]) == ask
        assert (static_view(row)["n_password_inputs"] > 0) == (ask == "password")


def test_options_are_renamed_before_the_parse():
    tree = parse_html("<select><option>a</option><OPTION>b</OPTION></select>")
    assert [n.text() for n in tree.css("x-option")] == ["a", "b"]
    assert tree.css_first("option") is None
