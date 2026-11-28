import math
import pickle

import numpy as np
import polars as pl
import pytest
from scipy.sparse.linalg import norm
from sklearn.metrics import roc_auc_score

from antiphish.stage1 import DOM_PATH_FEATURES, KIT_COUNTS, SELECT_MAX_FPR, dom_paths, fit, kit_groups, stack
from antiphish.views import NUMERIC
from train_stage1 import save


def bags(keys, counts):
    return pl.DataFrame(
        {"dom_keys": keys, "dom_counts": counts},
        schema={"dom_keys": pl.List(pl.UInt32), "dom_counts": pl.List(pl.UInt32)},
    )


def test_dom_paths_sums_a_column_before_log1p_and_scales_rows_to_unit_norm():
    last = DOM_PATH_FEATURES - 1
    x = dom_paths(bags([[5, 5 + DOM_PATH_FEATURES, 9, 0xFFFFFFFF], [], [3]], [[1, 2, 7, 1], [], [4]]))

    # Row 0: column 5 holds 1 + 2, so log1p gives ln 4, ln 8 and ln 2 in columns 5, 9 and last: 2, 3, 1 times ln 2.
    assert x.shape == (3, DOM_PATH_FEATURES)
    assert norm(x, axis=1) == pytest.approx([1, 0, 1])
    assert dict(zip(x[0].indices.tolist(), x[0].data)) == pytest.approx(
        {5: 2 / math.sqrt(14), 9: 3 / math.sqrt(14), last: 1 / math.sqrt(14)}
    )
    assert x[1].nnz == 0
    assert dict(zip(x[2].indices.tolist(), x[2].data)) == pytest.approx({3: 1.0})


def pages(n, seed, signal):
    """StaticView rows that share one URL and carry one signal. With "dom_paths", phish pages have a DOM key that benign
    pages lack. With "length", phish pages are mid-sized and benign pages tiny or huge: a linear model on
    log1p(html_length) cannot rank that band, and trees can."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    if signal == "length":
        benign = np.where(rng.random(n) < 0.5, rng.integers(10, 500, n), rng.integers(500_000, 5_000_000, n))
        length = np.where(y == 1, rng.integers(5_000, 50_000, n), benign)
    else:
        length = rng.integers(10, 5_000_000, n)
    return pl.DataFrame(
        {
            "y": y.astype(np.int8),
            **{c: np.zeros(n, np.int32) for c in NUMERIC},
            "html_length": length.astype(np.int32),
            "dom_keys": [[7 if phish and signal == "dom_paths" else 8, 9] for phish in y],
            "dom_counts": [[3, 1]] * n,
        }
    ).with_columns(
        pl.lit("https://example.com/").alias("url"),
        *(pl.lit("").alias(c) for c in ("title", "text", "form_actions", "link_domains", "script_domains")),
    )


def test_url_html_dom_learns_dom_paths_and_its_stack_scores_rows():
    train, val = pages(400, 0, "dom_paths"), pages(200, 1, "dom_paths")
    base, _ = fit("url_html_dom", train, val)
    model, info = stack(base, train, val)
    y, scores = val["y"].to_numpy(), model.decision_function(val)

    assert roc_auc_score(y, base.decision_function(val)) == 1.0
    assert scores.shape == (val.height,)
    assert roc_auc_score(y, scores) == 1.0
    assert info["val_pauc"] == pytest.approx(roc_auc_score(y, scores, max_fpr=SELECT_MAX_FPR))
    assert info["tree_iters"] >= 1
    assert info["folds"] == 5


def test_kit_groups_join_rows_that_share_the_counts_or_the_key_set_transitively():
    counts = [[100, 5, 1, 2, 1], [100, 5, 1, 2, 1], [900, 7, 3, 0, 0], [901, 7, 3, 0, 0], [50, 1, 1, 1, 1]]
    rows = bags([[1, 2], [3, 4], [4, 3], [1, 2, 9], [4]], [[1, 1], [1, 1], [5, 1], [1, 1, 1], [1]]).with_columns(
        **{c: pl.Series([r[i] for r in counts], dtype=pl.Int32) for i, c in enumerate(KIT_COUNTS)}
    )
    kit = kit_groups(rows).tolist()

    # Rows 0 and 1 share every count; rows 1 and 2 share the key set {3, 4} with other counts. Row 3 shares neither
    # (its keys add a 9), and row 4's set {4} is a subset of row 1's, not the same set.
    assert kit[0] == kit[1] == kit[2]
    assert len({kit[0], kit[3], kit[4]}) == 3


def test_a_stack_with_kit_folds_scores_rows_and_says_so():
    # pages() gives every row the same keys, which would make one kit; give each train row its own key instead.
    train, val = pages(400, 0, "length"), pages(200, 1, "length")
    train = train.with_columns(dom_keys=pl.concat_list(pl.int_range(pl.len(), dtype=pl.UInt32), pl.lit(9, pl.UInt32)))
    model, info = stack(fit("url", train, val)[0], train, val, kit_folds=True)

    assert roc_auc_score(val["y"].to_numpy(), model.decision_function(val)) > 0.99
    assert info["kit_folds"] is True


def test_stacked_trees_use_numeric_values_beside_the_base_margin():
    # The url model sees one URL, so its margin is the same for every row. Only html_length can rank these pages.
    train, val = pages(400, 0, "length"), pages(200, 1, "length")
    base, _ = fit("url", train, val)
    model, _ = stack(base, train, val)
    y = val["y"].to_numpy()

    assert roc_auc_score(y, base.decision_function(val)) == 0.5
    assert roc_auc_score(y, model.decision_function(val)) > 0.99


def test_a_saved_stacked_model_loads_and_scores_rows_as_the_fitted_one(tmp_path):
    train, val = pages(400, 0, "length"), pages(200, 1, "length")
    model, _ = stack(fit("url", train, val)[0], train, val)
    save(model, tmp_path / "models" / "url_trees.pkl")
    loaded = pickle.loads((tmp_path / "models" / "url_trees.pkl").read_bytes())

    assert [p.name for p in (tmp_path / "models").iterdir()] == ["url_trees.pkl"]
    np.testing.assert_array_equal(loaded.decision_function(val), model.decision_function(val))
