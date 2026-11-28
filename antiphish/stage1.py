"""Stage 1: hashed linear models on StaticView rows.

Linear and hashed on purpose. Every block is murmurhash3 of a token (a HashingVectorizer, or the DOM path keys that
views.py writes) or a log1p-and-standardize of a DOM count, so the fitted model is a weight vector plus a few means and
scales that JavaScript can evaluate. A stacked run (STACKED) adds boosted trees on a linear model's margin and the raw
DOM counts, so it is not a weight vector.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import polars as pl
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, normalize

from antiphish.views import NUMERIC

C_GRID = (1.0, 3.0, 10.0, 30.0, 100.0)
SELECT_MAX_FPR = 1e-2
DOM_PATH_FEATURES = 1 << 20
STACK_FOLDS = 5
KIT_COUNTS = ["html_length", "n_links", "n_scripts", "n_inputs", "n_forms"]

URL = ("url", HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=1 << 20), "url")
WORDS = HashingVectorizer(n_features=1 << 20)
DOMAINS = HashingVectorizer(token_pattern=r"\S+", lowercase=False, n_features=1 << 18)


def dom_paths(bags: pl.DataFrame) -> sparse.csr_matrix:
    """The dom_keys and dom_counts columns as a matrix: key k counts toward column k mod DOM_PATH_FEATURES, the counts
    in a column are summed, then log1p, then each row is scaled to unit L2 norm. An empty bag is a zero row."""
    keys = bags["dom_keys"].explode(empty_as_null=False).to_numpy()
    counts = bags["dom_counts"].explode(empty_as_null=False).to_numpy().astype(np.float64)
    indptr = np.concatenate([[0], np.cumsum(bags["dom_keys"].list.len().to_numpy())])
    x = sparse.csr_matrix((counts, keys & (DOM_PATH_FEATURES - 1), indptr), shape=(bags.height, DOM_PATH_FEATURES))
    x.sum_duplicates()
    x.data = np.log1p(x.data)
    return normalize(x)


MODELS = {
    "url": [URL],
    "url_html": [
        URL,
        ("title", WORDS, "title"),
        ("text", WORDS, "text"),
        ("form_actions", DOMAINS, "form_actions"),
        ("link_domains", DOMAINS, "link_domains"),
        ("script_domains", DOMAINS, "script_domains"),
        ("dom", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), NUMERIC),
    ],
}
MODELS["url_html_dom"] = [*MODELS["url_html"], ("dom_paths", FunctionTransformer(dom_paths), ["dom_keys", "dom_counts"])]


class Stack(NamedTuple):
    base: str  # a run in MODELS
    kit_folds: bool  # the stacking folds keep each kit (kit_groups) whole


STACKED = {
    "url_html_trees": Stack("url_html", kit_folds=False),
    "url_html_dom_trees": Stack("url_html_dom", kit_folds=False),
    "url_html_dom_trees_kit": Stack("url_html_dom", kit_folds=True),
}


def fit(name: str, train: pl.DataFrame, val: pl.DataFrame) -> tuple[Pipeline, dict]:
    """Fit the named model on train for each C in C_GRID; keep the C with the best val ROC AUC up to FPR 1e-2."""
    features = ColumnTransformer(MODELS[name])
    x_train, x_val = features.fit_transform(train), features.transform(val)
    grid = {}
    for c in C_GRID:
        lr = LogisticRegression(C=c, solver="liblinear", max_iter=1000).fit(x_train, train["y"].to_numpy())
        grid[c] = (roc_auc_score(val["y"].to_numpy(), lr.decision_function(x_val), max_fpr=SELECT_MAX_FPR), lr)
    best = max(grid, key=lambda c: grid[c][0])
    return Pipeline([("features", features), ("lr", grid[best][1])]), {
        "C": best,
        "val_pauc_by_C": {c: auc for c, (auc, _) in grid.items()},
        "n_features": x_train.shape[1],
    }


@dataclass(frozen=True)
class Stacked:
    """Boosted trees on [margin of the base fitted on all of train, raw NUMERIC values]."""

    base: Pipeline
    trees: HistGradientBoostingClassifier

    def decision_function(self, rows: pl.DataFrame) -> np.ndarray:
        return self.trees.decision_function(_tree_inputs(self.base.decision_function(rows), rows))


def _tree_inputs(margin: np.ndarray, rows: pl.DataFrame) -> np.ndarray:
    return np.column_stack([margin, rows.select(NUMERIC).to_numpy()])


def kit_keys(rows: pl.DataFrame) -> list[pl.Series]:
    """The exact kit keys of each row: a hash of its KIT_COUNTS and a hash of its set of DOM path keys. Hashes compare
    only within one process."""
    return [rows.select(KIT_COUNTS).hash_rows(), rows["dom_keys"].list.sort().hash()]


def kit_groups(rows: pl.DataFrame) -> np.ndarray:
    """A kit id for each row. Rows that share either kit key (kit_keys) are one kit, and kits join transitively. The
    registered domain is left out, because on train it joins 16% of the rows into one kit."""
    ids = [k.rank("dense").to_numpy().astype(np.int64) - 1 for k in kit_keys(rows)]
    n, n_counts = rows.height, ids[0].max() + 1
    nodes = np.concatenate([n + ids[0], n + n_counts + ids[1]])  # row i links to one node per key value
    size = n + n_counts + ids[1].max() + 1
    graph = sparse.coo_matrix((np.ones(2 * n), (np.tile(np.arange(n), 2), nodes)), shape=(size, size))
    return connected_components(graph, directed=False)[1][:n]


def stack(base: Pipeline, train: pl.DataFrame, val: pl.DataFrame, kit_folds: bool = False) -> tuple[Stacked, dict]:
    """Fit boosted trees on train's out-of-fold margins and raw NUMERIC values. Each margin comes from a clone of the
    base's regression, same C, refitted on the base's features of the other folds, so the trees learn from margins of
    rows the regression did not see. With kit_folds, no kit spans two folds, so a row's margin also comes from a
    regression that saw none of its kit."""
    x, y = base["features"].transform(train), train["y"].to_numpy()
    if kit_folds:
        folds = StratifiedGroupKFold(STACK_FOLDS, shuffle=True, random_state=0).split(x, y, kit_groups(train))
    else:
        folds = StratifiedKFold(STACK_FOLDS, shuffle=True, random_state=0).split(x, y)
    margin = np.zeros(train.height)
    for fold_train, fold_test in folds:
        margin[fold_test] = clone(base["lr"]).fit(x[fold_train], y[fold_train]).decision_function(x[fold_test])
    trees = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=0,
    ).fit(_tree_inputs(margin, train), y)
    model = Stacked(base, trees)
    return model, {
        "C": base["lr"].C,
        "val_pauc": roc_auc_score(val["y"].to_numpy(), model.decision_function(val), max_fpr=SELECT_MAX_FPR),
        "tree_iters": trees.n_iter_,
        "folds": STACK_FOLDS,
        "kit_folds": kit_folds,
    }
