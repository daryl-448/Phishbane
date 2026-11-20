import polars as pl
import pytest

from antiphish.brands import Claim, Matcher, is_legit

NETFLIX, APPLE, APPLE_RECORDS, AMAZON, RAKUTEN, NESTLE, PAYPAL = "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"

TABLE = pl.DataFrame(
    [
        (NETFLIX, "Netflix", "streaming service", ["Netflix"], ["netflix.com", "nflxext.com"], 30),
        (APPLE, "Apple", "technology company", ["Apple", "Apple Inc.", "iCloud"], ["apple.com", "icloud.com"], 5),
        (APPLE_RECORDS, "Apple Records", "record label", ["Apple", "Apple Records"], ["applerecords.com"], 90000),
        (AMAZON, "Amazon", "online retailer", ["Amazon", "Amazon.com"], ["amazon.com"], 10),
        (RAKUTEN, "Rakuten", "", ["Rakuten", "楽天"], ["rakuten.co.jp"], 400),
        (NESTLE, "Nestlé", "food company", ["Nestlé", "Nestle"], ["nestle.com"], 5000),
        (PAYPAL, "PayPal", "payment service", ["PayPal"], ["paypal.com"], 50),
    ],
    schema={
        "brand": pl.String,
        "name": pl.String,
        "description": pl.String,
        "aliases": pl.List(pl.String),
        "domains": pl.List(pl.String),
        "rank": pl.Int32,
    },
    orient="row",
)


def view(title="", text="", form_actions="", reg_domain="example.org"):
    return {"title": title, "text": text, "form_actions": form_actions, "reg_domain": reg_domain}


# Benign pages that use "apple" and "Nestle" off those brands' domains, and one Apple page on apple.com. With a cap of
# 2, "apple" stops counting in text and form actions (2 pages each) but still counts in titles (1 page), and "nestle"
# stops counting in text.
BENIGN = [
    view(title="Apple pie", text="An apple a day", form_actions="apple-recipes.com", reg_domain="apple-recipes.com"),
    view(text="Apple crumble with apple juice", form_actions="apple-farm.org", reg_domain="apple-farm.org"),
    view(text="Nestle shares rose", reg_domain="news.example"),
    view(text="Nestle and Unilever results", reg_domain="markets.example"),
    view(title="Apple", text="Apple apple apple", form_actions="apple.com", reg_domain="apple.com"),
]
MAX_BENIGN = 2


@pytest.fixture(scope="module")
def matcher():
    return Matcher(TABLE, stats=Matcher(TABLE).alias_stats(BENIGN), max_benign=MAX_BENIGN)


def test_brand_in_title_on_a_foreign_domain_is_claimed_and_not_legit(matcher):
    assert matcher.claim(view(title="Netflix - Sign In", reg_domain="netflix-billing.xyz")) == Claim(NETFLIX, 3.0, False, False)


def test_same_page_on_the_brand_domain_is_legit(matcher):
    assert matcher.claim(view(title="Netflix - Sign In", reg_domain="netflix.com")) == Claim(NETFLIX, 3.0, True, True)


@pytest.mark.parametrize("domain", ["amazon.de", "amazon.co.jp", "amazon.net"])
def test_cctld_and_generic_variants_of_a_brand_domain_are_legit(matcher, domain):
    claim = matcher.claim(view(title="Amazon.com: Sign In", reg_domain=domain))
    assert claim.legit and not claim.owned


@pytest.mark.parametrize("domain", ["amazon.xyz", "amazon.github.io", "amazon-login.de", "evil.com"])
def test_other_domains_are_not_legit(domain):
    assert not is_legit(domain, ["amazon.com"])


def test_a_key_common_in_benign_text_stops_counting_in_text(matcher):
    page = view(title="Grandma's recipes", text="An apple a day: apple pie, apple juice and apple cider.")
    assert Matcher(TABLE).claim(page).brand == APPLE
    assert matcher.claim(page) is None


def test_a_key_rare_in_benign_titles_still_counts_in_the_title_and_ties_go_to_the_lower_rank(matcher):
    assert matcher.claim(view(title="Apple ID - Sign In")).brand == APPLE


def test_a_strong_alias_in_a_form_action_domain_claims(matcher):
    assert matcher.claim(view(form_actions="paypal-verify.top")) == Claim(PAYPAL, 2.0, False, False)


def test_a_key_common_in_benign_form_actions_stops_counting_there(matcher):
    page = view(form_actions="apple-pies.net", reg_domain="apple-pies.net")
    assert Matcher(TABLE).claim(page).brand == APPLE
    assert matcher.claim(page) is None


def test_a_form_posting_to_a_brand_domain_claims_the_brand(matcher):
    assert matcher.claim(view(form_actions="paypal.com")).brand == PAYPAL


def test_two_text_hits_claim_and_one_does_not(matcher):
    assert matcher.claim(view(text="Your iCloud storage is full. Upgrade iCloud now.")) == Claim(APPLE, 1.0, False, False)
    assert matcher.claim(view(text="Your iCloud storage is full.")) is None


def test_a_cjk_alias_matches_inside_text(matcher):
    claim = matcher.claim(view(text="楽天カードをご利用いただきありがとうございます。楽天市場でのお買い物", reg_domain="rakuten-card.top"))
    assert claim == Claim(RAKUTEN, 1.0, False, False)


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


def test_stats_measured_on_one_spelling_apply_to_every_spelling_that_folds_alike(matcher):
    page = view(text="Nestlé and Nestlé")
    assert Matcher(TABLE).claim(page).brand == NESTLE
    assert matcher.claim(page) is None


def test_hits_on_a_domain_of_a_brand_the_key_names_are_not_generic():
    own = [view(title="Apple", reg_domain="apple.com")] * 3
    foreign = [view(title="Apple", reg_domain="fruit.example")] * 3
    page = view(title="Apple ID - Sign In")
    assert Matcher(TABLE, stats=Matcher(TABLE).alias_stats(own), max_benign=1).claim(page).brand == APPLE
    assert Matcher(TABLE, stats=Matcher(TABLE).alias_stats(foreign), max_benign=1).claim(page) is None


def test_brands_above_max_rank_are_not_claimed():
    assert Matcher(TABLE, max_rank=20).claim(view(title="Netflix - Sign In")) is None
