import polars as pl
import pytest

from antiphish.brands import Claim, Matcher, is_legit

NETFLIX, APPLE, APPLE_RECORDS, AMAZON, RAKUTEN, NESTLE, PAYPAL = "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"

TABLE = pl.DataFrame(
    [
        (NETFLIX, "Netflix", "streaming service", ["Netflix"], [4.19], ["netflix.com", "nflxext.com"], 30),
        (APPLE, "Apple", "technology company", ["Apple", "Apple Inc.", "iCloud"], [4.76, 2.1, 2.9], ["apple.com", "icloud.com"], 5),
        (APPLE_RECORDS, "Apple Records", "record label", ["Apple", "Apple Records"], [4.76, 1.5], ["applerecords.com"], 90000),
        (AMAZON, "Amazon", "online retailer", ["Amazon", "Amazon.com"], [4.6, 2.5], ["amazon.com"], 10),
        (RAKUTEN, "Rakuten", "", ["Rakuten", "楽天"], [2.4, 0.0], ["rakuten.co.jp"], 400),
        (NESTLE, "Nestlé", "food company", ["Nestlé", "Nestle"], [2.8, 3.1], ["nestle.com"], 5000),
        (PAYPAL, "PayPal", "payment service", ["PayPal"], [2.9], ["paypal.com"], 50),
    ],
    schema={
        "brand": pl.String,
        "name": pl.String,
        "description": pl.String,
        "aliases": pl.List(pl.String),
        "alias_zipf": pl.List(pl.Float64),
        "domains": pl.List(pl.String),
        "rank": pl.Int32,
    },
    orient="row",
)


@pytest.fixture(scope="module")
def matcher():
    return Matcher(TABLE)


def view(title="", text="", form_actions="", reg_domain="example.org"):
    return {"title": title, "text": text, "form_actions": form_actions, "reg_domain": reg_domain}


def test_brand_in_title_on_a_foreign_domain_is_claimed_and_not_legit(matcher):
    assert matcher.claim(view(title="Netflix - Sign In", reg_domain="netflix-billing.xyz")) == Claim(NETFLIX, 3.0, False)


def test_same_page_on_the_brand_domain_is_legit(matcher):
    assert matcher.claim(view(title="Netflix - Sign In", reg_domain="netflix.com")) == Claim(NETFLIX, 3.0, True)


@pytest.mark.parametrize("domain", ["amazon.de", "amazon.co.jp", "amazon.net"])
def test_cctld_and_generic_variants_of_a_brand_domain_are_legit(matcher, domain):
    assert matcher.claim(view(title="Amazon.com: Sign In", reg_domain=domain)).legit


@pytest.mark.parametrize("domain", ["amazon.xyz", "amazon.github.io", "amazon-login.de", "evil.com"])
def test_other_domains_are_not_legit(domain):
    assert not is_legit(domain, ["amazon.com"])


def test_a_weak_alias_in_text_only_makes_no_claim(matcher):
    text = "An apple a day: apple pie, apple juice and apple cider."
    assert matcher.claim(view(title="Grandma's recipes", text=text)) is None


def test_a_weak_alias_in_the_title_claims_and_ties_go_to_the_lower_rank(matcher):
    assert matcher.claim(view(title="Apple ID - Sign In")).brand == APPLE


def test_a_strong_alias_in_a_form_action_domain_claims(matcher):
    assert matcher.claim(view(form_actions="paypal-verify.top")) == Claim(PAYPAL, 2.0, False)


def test_a_weak_alias_in_a_form_action_domain_makes_no_claim(matcher):
    assert matcher.claim(view(form_actions="apple-recipes.com", reg_domain="apple-recipes.com")) is None


def test_a_form_posting_to_a_brand_domain_claims_the_brand(matcher):
    assert matcher.claim(view(form_actions="paypal.com")).brand == PAYPAL


def test_two_strong_text_hits_claim_and_one_does_not(matcher):
    assert matcher.claim(view(text="Your iCloud storage is full. Upgrade iCloud now.")) == Claim(APPLE, 1.0, False)
    assert matcher.claim(view(text="Your iCloud storage is full.")) is None


def test_a_cjk_alias_matches_inside_text(matcher):
    claim = matcher.claim(view(text="楽天カードをご利用いただきありがとうございます。楽天市場でのお買い物", reg_domain="rakuten-card.top"))
    assert claim == Claim(RAKUTEN, 1.0, False)


def test_an_ascii_alias_next_to_cjk_text_matches(matcher):
    assert matcher.claim(view(title="Amazonプライム会員情報の更新")).brand == AMAZON


@pytest.mark.parametrize("title", ["NETFLIX_Login", "netflix.account", "[Netflix]"])
def test_underscores_and_punctuation_separate_words(matcher, title):
    assert matcher.claim(view(title=title)).brand == NETFLIX


def test_an_ascii_alias_inside_a_longer_word_does_not_match(matcher):
    assert matcher.claim(view(title="Supernetflixer tips", text="paypalpro paypalpro")) is None


@pytest.mark.parametrize("title", ["Nétflíx - Sign In", "ＮＥＴＦＬＩＸ", "Net\u200bflix"])
def test_diacritics_width_and_invisible_characters_fold(matcher, title):
    assert matcher.claim(view(title=title)).brand == NETFLIX


def test_an_alias_with_diacritics_matches_plain_text(matcher):
    assert matcher.claim(view(title="NESTLE careers")).brand == NESTLE


def test_an_alias_that_is_weak_in_any_spelling_counts_as_weak(matcher):
    assert matcher.claim(view(text="Nestlé and Nestle")) is None


def test_brands_above_max_rank_are_not_claimed():
    assert Matcher(TABLE, max_rank=20).claim(view(title="Netflix - Sign In")) is None
