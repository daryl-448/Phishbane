import numpy as np
import polars as pl
import pytest

from antiphish import c6, c6_models, u5

POINTS = ("loaded", "last")
# Columns of a replayed row that carry the label or the arm, and the times. No model may read one.
PROXIES = ["threat", "y", "source", "kind", "holdings", "cutoff_kind", "crypto", "task_host", "loaded_host", "kit_key",
           "started_at", "point_t", "cutoff_t", "date", "split", "site", "subtype", "target", "outcome", "task_id"]


class FirstColumn:
    def decision_function(self, x):
        return x[:, 0]


def synthetic(n: int, seed: int, wallet: bool = False) -> pl.DataFrame:
    """A point table of n captures, a quarter of them scams. brand_p separates the classes at every point; with wallet,
    so does ev_wallet_connect. The score columns and the events are noise."""
    rng = np.random.default_rng(seed)
    y = np.repeat((np.arange(n) < n // 4).astype(np.int8), 2)
    m = len(y)
    cols = {
        "task_id": np.repeat([f"s{seed}-c{i}" for i in range(n)], 2),
        "point": np.tile(POINTS, n),
        "y": y,
        **{c: rng.normal(size=m) for c in c6_models.SCORES},
        "no_claim": np.zeros(m), "brand_score": np.ones(m), "brand_legit": np.zeros(m), "brand_owned": np.zeros(m),
        "brand_p": y * 3.0 + rng.normal(size=m), "brand_p_signin": rng.random(m),
        **{c: rng.random(m) for c in u5.EVENTS},
        **{c: np.zeros(m) for c in c6_models.WALLET},
    }
    if wallet:
        cols["brand_p"] = rng.normal(size=m)
        cols["ev_wallet_connect"] = y * 3.0 + rng.normal(size=m)
    return pl.DataFrame(cols)


def first_column_selection() -> c6_models.Selection:
    fitted = {name: c6_models.Fitted(name, "logistic", False, FirstColumn()) for name in c6_models.FITTED}
    fitted[c6_models.TWIN] = c6_models.Fitted("event", "logistic", True, FirstColumn())
    return c6_models.Selection(fitted, u5.Fitted("event", "url_html", "trees", True, FirstColumn()))


def test_a_captures_risk_is_its_largest_score_over_its_models_points_and_static_at_load_ignores_last():
    points = pl.DataFrame({
        "task_id": ["a", "a", "b", "b"], "point": ["loaded", "last"] * 2, "y": [1, 1, 0, 0],
        "url_html": [0.1, 0.9, 0.5, 0.2], "c3-crypto": [0.0] * 4, "c3-retrain": [3.0, 7.0, 4.0, 1.0],
        "union": [-1.0, 2.0, 0.5, 0.0],
    }).with_columns(pl.lit(0.0).alias(c) for c in [*u5.BRAND, *u5.EVENTS, *c6_models.WALLET])
    risks = first_column_selection().risks(points)
    assert risks.columns == ["task_id", *c6_models.RISKS]
    assert risks.rows_by_key("task_id", named=True, unique=True) == {
        "a": {"stage1-at-load": 0.1, "union-at-load": -1.0, "retrain-at-load": 3.0, "u5-event": 0.9,
              "static-at-load": 0.1, "static-timeline": 0.9, "event": 0.9, "event-wallet": 0.9, "event-twin": 0.9},
        "b": {"stage1-at-load": 0.5, "union-at-load": 0.5, "retrain-at-load": 4.0, "u5-event": 0.5,
              "static-at-load": 0.5, "static-timeline": 0.5, "event": 0.5, "event-wallet": 0.5, "event-twin": 0.5},
    }


@pytest.fixture(scope="module")
def picked():
    train = synthetic(400, 0)
    picks, info = c6_models.select(train, synthetic(400, 1))
    return train, picks, info


def test_each_pick_is_its_best_val_candidate_and_the_twin_has_the_other_brand_setting(picked):
    _, picks, info = picked
    for name in c6_models.FITTED:
        candidates = info[name]["candidates"]
        assert [(c["family"], c["brand"]) for c in candidates] == [
            (f, b) for f in u5.FAMILIES for b in (False, True)]
        best = max(candidates, key=lambda c: c["val_pauc"])
        assert (picks[name].family, picks[name].brand) == (best["family"], best["brand"]) == (
            info[name]["family"], info[name]["brand"])
    # brand_p separates the classes, so every pick keeps the brand block and the twin drops it.
    assert all(picks[name].brand for name in c6_models.FITTED)
    twin, event = picks[c6_models.TWIN], picks["event"]
    assert (twin.name, twin.family, twin.brand) == ("event", event.family, False)
    same = next(c for c in info["event"]["candidates"] if (c["family"], c["brand"]) == (twin.family, twin.brand))
    assert info[c6_models.TWIN]["val_pauc"] == same["val_pauc"]


def test_a_fit_reads_no_val_row(picked):
    train, picks, _ = picked
    flipped = synthetic(400, 2).with_columns(y=1 - pl.col("y"))
    other, _ = c6_models.select(train, flipped)
    probe = synthetic(50, 3)
    for name, fitted in [*picks.items(), *other.items()]:
        alone = c6_models.fit(fitted.name, fitted.family, fitted.brand, train)
        assert fitted.risk(probe).equals(alone.risk(probe)), name


def test_event_wallet_reads_the_wallet_block_and_the_gate_model_does_not():
    train, val = synthetic(400, 0, wallet=True), synthetic(400, 1, wallet=True)
    picks, info = c6_models.select(train, val)
    assert set(c6_models.WALLET) <= set(picks["event-wallet"].columns)
    assert not set(c6_models.WALLET) & {c for name in ("event", c6_models.TWIN) for c in picks[name].columns}
    assert info["event-wallet"]["val_pauc"] > info["event"]["val_pauc"] + 0.2


def test_no_model_reads_a_label_proxy_or_a_time(picked):
    train, picks, _ = picked
    forbidden = set(PROXIES) | {f.name for f in c6.SCHEMA} - c6_models.ALLOWED
    for spec in c6_models.FITTED.values():
        for brand in (False, True):
            assert set(c6_models.columns(spec, brand)) <= c6_models.ALLOWED
    selection = c6_models.Selection(picks, u5.fit("event", "url_html", "trees", True, train))
    inputs = selection.inputs()
    assert set(inputs) == set(c6_models.RISKS)
    for name, cols in inputs.items():
        assert set(cols) <= c6_models.ALLOWED and not set(cols) & forbidden, name
        assert not [c for c in cols if c.endswith("_t") or c in ("t", "date", "started_at")], name

    # A model reads only its inputs: proxy columns that give the label away change no risk.
    probe = synthetic(60, 4)
    honest = selection.risks(probe)
    leaky = probe.with_columns(**{c: pl.col("y").cast(pl.Float64) * 100 for c in PROXIES if c not in ("y", "task_id")})
    assert selection.risks(leaky).equals(honest)
