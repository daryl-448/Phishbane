"""C3's crypto models and the algebra of its pick (docs/PLAN.md, C3, Protocol).

Four candidates flag a page. `stage1` and `retrain` flag by one model's score. `union` and `union_brand` flag a page
that stage 1 or a crypto model flags, with the val FPR budget split between the two (frontier). The crypto model of
`union_brand` reads url_html's blocks plus BRAND_COLUMNS, from a Matcher over U2's table joined with the crypto brand
rows (crypto_matcher), and log1p of the page's crypto address count (n_addresses).
"""

import re
from typing import Literal, NamedTuple

import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from antiphish.brands import Matcher, _key
from antiphish.stage1 import MODELS

# EVM, Bitcoin bech32, Bitcoin base58 (P2PKH and P2SH), and Tron addresses.
ADDRESS = re.compile(
    r"\b(?:0x[0-9a-fA-F]{40}|bc1[02-9ac-hj-np-z]{11,71}|[13][1-9A-HJ-NP-Za-km-z]{25,34}|T[1-9A-HJ-NP-Za-km-z]{33})\b"
)
CRYPTO_CAP = 10  # the largest finite cap that U2 swept
CRYPTO_C = 100.0  # P1
BRAND_COLUMNS = ["no_claim", "brand_score", "brand_legit", "brand_owned"]  # u5.BRAND without the verifier's two
ADDRESS_COLUMN = "n_addresses"
VIEW = ["title", "text", "form_actions", "reg_domain"]  # the StaticView columns Matcher.claim reads

CRYPTO_BLOCKS = MODELS["url_html"]
CRYPTO_BRAND_BLOCKS = [
    *CRYPTO_BLOCKS,
    ("brand", StandardScaler(), BRAND_COLUMNS),
    ("addresses", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), [ADDRESS_COLUMN]),
]

SETS = ("phreshphish_val", "crypto_val")  # the `set` values of runs/crypto_c3/scores.parquet
MODEL_FILES = {  # every scored model and its pickle in data/models
    "url_html": "url_html.pkl",
    "retrain": "c3-retrain.pkl",
    "crypto": "c3-crypto.pkl",
    "crypto_brand": "c3-crypto_brand.pkl",
}


class Candidate(NamedTuple):
    kind: Literal["single", "union"]  # single: the model's score; union: stage 1 or the crypto model (frontier)
    models: tuple[str, ...]  # keys of MODEL_FILES, stage 1 first for a union


CANDIDATES = {
    "stage1": Candidate("single", ("url_html",)),
    "retrain": Candidate("single", ("retrain",)),
    "union": Candidate("union", ("url_html", "crypto")),
    "union_brand": Candidate("union", ("url_html", "crypto_brand")),
}
ORDER = tuple(CANDIDATES)  # from the simplest; the pick walks this order


def n_addresses(text: str) -> int:
    """The number of distinct crypto addresses in text. An EVM address counts once in any letter case."""
    return len({a.lower() if a.startswith("0x") else a for a in ADDRESS.findall(text)})


def crypto_matcher(main: pl.DataFrame, crypto: pl.DataFrame, fit_benign: pl.DataFrame) -> tuple[Matcher, pl.DataFrame]:
    """One Matcher over main, U2's table already cut to its pick's max rank, joined with the crypto brand rows, and the
    stoplist it applies: key, field, and benign count. A key stops in a field when it names no row of main and hits at
    least CRYPTO_CAP of the fit_benign pages (VIEW columns) there that are legit for none of its brands, by
    Matcher.alias_stats. A key's stats depend only on the brands it names, so a matcher over the crypto rows alone
    counts them."""
    main_keys = {k for aliases in main["aliases"] for a in aliases if (k := _key(a))}
    stats = Matcher(crypto).alias_stats(fit_benign.select(VIEW).iter_rows(named=True))
    stops = stats.filter(~pl.col("key").is_in(list(main_keys)) & (pl.col("benign") >= CRYPTO_CAP))
    return Matcher(pl.concat([main, crypto.select(main.columns)]), stats=stops, max_benign=CRYPTO_CAP), stops


def brand_columns(matcher: Matcher, rows: pl.DataFrame) -> pl.DataFrame:
    """BRAND_COLUMNS for each row, in row order. Without a claim no_claim is 1 and the rest 0, so these are
    antiphish/u5.py's brand_features with the nulls set to 0, for a linear model."""
    out = []
    for view in rows.select(VIEW).iter_rows(named=True):
        c = matcher.claim(view)
        out.append((0.0, c.score, float(c.legit), float(c.owned)) if c else (1.0, 0.0, 0.0, 0.0))
    return pl.DataFrame(out, schema={c: pl.Float64 for c in BRAND_COLUMNS}, orient="row")


def brand_inputs(matcher: Matcher, rows: pl.DataFrame) -> pl.DataFrame:
    """rows with the five columns that CRYPTO_BRAND_BLOCKS reads beyond url_html's."""
    addresses = pl.Series(ADDRESS_COLUMN, [n_addresses(t) for t in rows["text"]], pl.Int64)
    return pl.concat([rows, brand_columns(matcher, rows)], how="horizontal").with_columns(addresses)


def fit_crypto(blocks: list, rows: pl.DataFrame) -> Pipeline:
    """A crypto model: the blocks fitted on rows, then a logistic regression with C = CRYPTO_C, as stage1.fit fits one
    C of its grid."""
    features = ColumnTransformer(blocks)
    x = features.fit_transform(rows)
    lr = LogisticRegression(C=CRYPTO_C, solver="liblinear", max_iter=1000).fit(x, rows["y"].to_numpy())
    return Pipeline([("features", features), ("lr", lr)])


def require_val(shas: pl.Series, split: pl.DataFrame) -> None:
    """Raise unless every imported page in shas has part val in the C3 split (C3, What C3 does not read)."""
    parts = pl.DataFrame({"sha256": shas}).join(split.select("sha256", "part"), on="sha256", how="left")
    if n := parts.filter(pl.col("part").ne_missing("val")).height:
        raise ValueError(f"{n} imported pages to score are not in the crypto val")


def _top(values: np.ndarray, m: int) -> float:
    """The lowest threshold with at most m of values above it, as scripts/evaluate.py's threshold_at_fpr sets it."""
    return float(np.sort(values)[::-1][m]) if m < len(values) else -np.inf


def frontier(s1_benign: np.ndarray, s2_benign: np.ndarray, fpr: float) -> list[tuple[int, float, float]]:
    """(j, t1, t2) for each j from 0 to the val benign pages that FPR fpr allows. t1 lets j benign pages score above
    it on stage 1 (s1), and t2 is the lowest crypto threshold (s2) that keeps the benign pages above either threshold
    within the allowance (C3, Protocol, Thresholds)."""
    allowed = int(fpr * len(s1_benign))
    out = []
    for j in range(allowed + 1):
        t1 = _top(s1_benign, j)
        above = s1_benign > t1
        out.append((j, t1, _top(s2_benign[~above], allowed - int(above.sum()))))
    return out


def union_score(s1: np.ndarray, s2: np.ndarray, t1: float, t2: float) -> np.ndarray:
    """A union candidate's score: positive exactly where stage 1 or the crypto model is above its threshold."""
    return np.maximum(s1 - t1, s2 - t2)


def metric(flags_scam: np.ndarray, flags_legit: np.ndarray, w_scam=None, w_legit=None) -> float:
    """The share of scams flagged minus the share of legitimate pages flagged, each page counted by its weight."""
    return float(np.average(flags_scam, weights=w_scam) - np.average(flags_legit, weights=w_legit))
