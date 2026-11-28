import pytest

from fetch import VERIFIER_MODEL

pytestmark = pytest.mark.skipif(not VERIFIER_MODEL.exists(), reason="run scripts/fetch.py for the verifier model")

TITLE = "Netflix - Sign In"
TEXT = "Sign In Email or mobile number Password Sign In Remember me Need help? New to Netflix? Sign up now."


@pytest.fixture(scope="module")
def verifier():
    from antiphish.verifier import Verifier

    with Verifier(VERIFIER_MODEL, device="cpu") as v:
        yield v


def test_a_netflix_sign_in_page_scores_high_for_netflix(verifier):
    assert verifier.p_brand(TITLE, TEXT, "Netflix", "American subscription video on-demand streaming service") > 0.8


def test_a_netflix_sign_in_page_scores_low_for_an_unrelated_brand(verifier):
    assert verifier.p_brand(TITLE, TEXT, "DHL", "German logistics company") < 0.5


def test_an_empty_description_falls_back_to_the_name(verifier):
    assert verifier.p_brand(TITLE, TEXT, "Netflix", "") > 0.5


def test_a_sign_in_page_scores_higher_for_sign_in_than_a_recipe(verifier):
    recipe = verifier.p_signin("Banana bread", "Mash three bananas, stir in flour and sugar, and bake for an hour.")
    assert verifier.p_signin(TITLE, TEXT) > recipe
