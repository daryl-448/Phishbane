"""Stage 1: hashed linear models on StaticView rows.

Linear and hashed on purpose. Every block is a HashingVectorizer (murmurhash3 of a token) or a log1p-and-standardize
of a DOM count, so the fitted model is a weight vector plus a few means and scales that JavaScript can evaluate.
"""

import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from antiphish.views import NUMERIC

C_GRID = (1.0, 3.0, 10.0, 30.0, 100.0)
SELECT_MAX_FPR = 1e-2

URL = ("url", HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=1 << 20), "url")
WORDS = HashingVectorizer(n_features=1 << 20)
DOMAINS = HashingVectorizer(token_pattern=r"\S+", lowercase=False, n_features=1 << 18)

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
