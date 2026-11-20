import polars as pl

from cascade import OFFSET, cascade

S1 = pl.DataFrame({"sha256": ["flag", "variant", "owned", "none"], "score": [1.0, 2.0, 3.0, 4.0]})
CLAIMS = pl.DataFrame(
    {
        "sha256": ["none", "owned", "variant", "flag"],
        "brand": [None, "Q1", "Q1", "Q1"],
        "legit": [None, True, True, False],
        "owned": [None, True, False, False],
        "p": [None, 0.9, 0.9, 0.9],
    }
)


def test_flag_lifts_foreign_claims_and_allow_needs_the_exact_domain():
    out = cascade(S1, CLAIMS, tau=0.5)
    assert out["sha256"].to_list() == S1["sha256"].to_list()
    assert out["score"].to_list() == [1.0 + OFFSET, 2.0, 3.0 - OFFSET, 4.0]


def test_claims_below_tau_keep_the_stage_1_score():
    assert cascade(S1, CLAIMS, tau=0.95)["score"].to_list() == S1["score"].to_list()
