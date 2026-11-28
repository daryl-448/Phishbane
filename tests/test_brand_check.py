import polars as pl
import pytest

import brand_check

P_BRAND, CALLS = 0.25, []


class FakeVerifier:
    """Answers p_brand with P_BRAND and p_signin with a value read off the text, and records every call."""

    def __init__(self, model_path, device):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def p_brand(self, title, text, name, description):
        CALLS.append(("brand", title, text, name))
        return P_BRAND

    def p_signin(self, title, text):
        CALLS.append(("signin", title, text))
        return signin(text)


def signin(text):
    return 0.5 + len(text) / 100


TABLE = pl.DataFrame(
    {
        "brand": ["Q1", "Q2"],
        "name": ["Netflix", "DHL"],
        "description": ["streaming service", "logistics company"],
        "aliases": [["Netflix"], ["DHL"]],
        "domains": [["netflix.com"], ["dhl.com"]],
        "rank": [100, 200],
    }
)
# Capture rows: a phish's two points hold the same title and text, a benign page is the brand's own, and a recipe
# page names no brand.
PAGES = pl.DataFrame(
    {
        "sha256": ["phish:loaded", "phish:last", "home:loaded", "recipe:loaded"],
        "title": ["Netflix - Sign In", "Netflix - Sign In", "Netflix", "Bread"],
        "text": ["Email Password", "Email Password", "Watch TV shows", "Mix flour and bake"],
        "form_actions": ["", "", "", ""],
        "reg_domain": ["netflix-help.xyz", "netflix-help.xyz", "netflix.com", "bread.example"],
        "y": [1, 1, 0, 0],
    }
)


@pytest.fixture
def env(tmp_path, monkeypatch):
    brands = tmp_path / "brands"
    brands.mkdir()
    TABLE.write_parquet(brands / "brands.parquet")
    pl.DataFrame({"key": [" netflix "], "field": ["title"], "benign": [5]}).write_parquet(brands / "alias_stats.parquet")
    monkeypatch.setattr(brand_check, "BRANDS", brands)
    monkeypatch.setattr(brand_check, "OUT", tmp_path / "runs")
    monkeypatch.setattr(brand_check, "Verifier", FakeVerifier)
    monkeypatch.setattr(brand_check, "require_offline", lambda: None)
    CALLS.clear()
    return tmp_path


def run_features(env, pages=PAGES):
    path = env / "train.parquet"
    pages.write_parquet(path)
    brand_check.main(["features", str(path), "--device", "cpu"])
    return pl.read_parquet(env / "brand-train.parquet")


def test_features_write_one_row_per_input_row_with_its_claim_and_p_signin(env):
    out = run_features(env)
    assert out.columns == ["sha256", "brand", "score", "legit", "owned", "p", "p_signin"]
    assert out["sha256"].to_list() == PAGES["sha256"].to_list()
    assert out["brand"].to_list() == ["Q1", "Q1", "Q1", None]
    assert out["owned"].to_list() == [False, False, True, None]
    assert out["p"].to_list() == [P_BRAND, P_BRAND, P_BRAND, None]
    assert out["p_signin"].to_list() == pytest.approx([signin(t) for t in PAGES["text"]])


def test_rows_with_the_same_inputs_share_one_call_and_a_rerun_makes_none(env):
    run_features(env)
    assert sorted(c[0] for c in CALLS) == ["brand", "brand", "signin", "signin", "signin"]
    CALLS.clear()
    run_features(env)
    assert CALLS == []
    changed = PAGES.with_columns(text=pl.when(pl.col("sha256") == "recipe:loaded").then(pl.lit("Knead"))
                                 .otherwise("text"))
    out = run_features(env, changed)
    assert CALLS == [("signin", "Bread", "Knead")]
    assert out["p_signin"][3] == pytest.approx(signin("Knead"))


def test_val_sweep_reuses_answers_the_features_mode_cached(env, monkeypatch):
    run_features(env)
    CALLS.clear()
    monkeypatch.setattr(brand_check, "load_pages", lambda split: PAGES.select(brand_check.COLUMNS))
    brand_check.main(["val", "--cap", "none", "1", "--max-rank", "10000", "--device", "cpu"])
    assert CALLS == []
    every = pl.read_parquet(brand_check.config_path("val", None, 10_000))
    assert every["brand"].to_list() == ["Q1", "Q1", "Q1", None]
    assert every["p"].to_list() == [P_BRAND, P_BRAND, P_BRAND, None]
    stopped = pl.read_parquet(brand_check.config_path("val", 1, 10_000))  # "netflix" titles too many benign pages
    assert stopped["brand"].is_null().all()
