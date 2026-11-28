"""U5's four scored models (docs/PLAN.md, U5, Protocol, The four scored models; Choices made on val only).

A point table has one row per (capture, point) with `task_id`, `point` and `y`, one stage-1 score column per run in
STAGE1_RUNS, the BRAND columns, and timeline's `ev_*` columns (EVENTS). `stage1-at-load` is the chosen stage-1 run's
score at `loaded`, unfitted. Each model in CAPTURE_MODELS scores the points it names with one fitted function of the
inputs at that point, so `last` is scored by the same function as `loaded`, and the model never reads which point a
row is. A capture's risk under a model is its largest score over the model's points.

Selection reads val only. The stage-1 run is the one whose `stage1-at-load` scores best, and all models share it.
Each capture model then picks a family in FAMILIES, with or without the BRAND block, by the same score: ROC AUC up to
FPR SELECT_MAX_FPR over capture risks. Models fit on the points of population captures of train.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from antiphish import timeline
from antiphish.stage1 import SELECT_MAX_FPR

STAGE1_RUNS = ("url_html", "url_html_dom_trees", "url_html_dom_trees_kit")
FPRS = (1e-3, 1e-2)  # the operating points; thresholds sit on population benign captures
EVENTS = [f"ev_{name}" for name in timeline.FEATURES]
LOGGED = {f"ev_calls_{c}" for c in timeline.API_CATEGORIES}  # timeline.FEATURES already took their log1p
# no_claim is 1 when the page claims no brand, and the other columns are then null.
BRAND = ["no_claim", "brand_score", "brand_legit", "brand_owned", "brand_p", "brand_p_signin"]
FAMILIES = ("logistic", "trees")


class Spec(NamedTuple):
    points: tuple[str, ...]  # the decision points a capture's risk is the maximum over
    events: bool  # reads EVENTS at each point


CAPTURE_MODELS = {
    "static-at-load": Spec(("loaded",), events=False),
    "static-timeline": Spec(("loaded", "last"), events=False),
    "event": Spec(("loaded", "last"), events=True),
}
STAGE1 = "stage1-at-load"
MODELS = (STAGE1, *CAPTURE_MODELS)


def brand_features(claims: pl.DataFrame) -> pl.DataFrame:
    """sha256 and BRAND from a brand check file: sha256, brand (null without a claim), score, legit, owned, p,
    p_signin."""
    return claims.select(
        "sha256",
        no_claim=pl.col("brand").is_null().cast(pl.Float64),
        brand_score=pl.col("score").cast(pl.Float64),
        brand_legit=pl.col("legit").cast(pl.Float64),
        brand_owned=pl.col("owned").cast(pl.Float64),
        brand_p=pl.col("p").cast(pl.Float64),
        brand_p_signin=pl.col("p_signin").cast(pl.Float64),
    )


def columns(stage1_run: str, spec: Spec, brand: bool) -> list[str]:
    return [stage1_run, *(BRAND if brand else []), *(EVENTS if spec.events else [])]


def _log_counts(x: np.ndarray, counts: np.ndarray) -> np.ndarray:
    x = x.copy()
    x[:, counts] = np.log1p(np.maximum(x[:, counts], 0))
    return x


def estimator(family: str, cols: list[str]):
    """An unfitted model of the family on cols. The logistic model takes log1p of event counts, standardizes every
    column, and sets a missing value (no brand claim, an event that has not happened) to the mean with an indicator.
    The trees read missing values as they are, with stage1.stack's tree settings."""
    if family == "trees":
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                              l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                              random_state=0)
    counts = np.array([c in EVENTS and c not in LOGGED for c in cols])
    return make_pipeline(
        FunctionTransformer(_log_counts, kw_args={"counts": counts}),
        StandardScaler(),
        SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True, keep_empty_features=True),
        LogisticRegression(C=1.0, max_iter=2000),
    )


def capture_risk(task_ids: pl.Series, score: np.ndarray) -> pl.DataFrame:
    """task_id and risk, the largest score over each capture's rows, in order of first appearance."""
    return pl.DataFrame({"task_id": task_ids, "risk": score}).group_by("task_id", maintain_order=True).agg(
        pl.col("risk").max())


def pauc(y: np.ndarray, risk: np.ndarray) -> float:
    return float(roc_auc_score(y, risk, max_fpr=SELECT_MAX_FPR))


@dataclass(frozen=True)
class Fitted:
    """One capture model's pick and its estimator, fitted on the points of train population captures."""

    name: str  # in CAPTURE_MODELS
    stage1_run: str
    family: str
    brand: bool
    model: object

    @property
    def columns(self) -> list[str]:
        return columns(self.stage1_run, CAPTURE_MODELS[self.name], self.brand)

    def risk(self, points: pl.DataFrame) -> pl.DataFrame:
        at = points.filter(pl.col("point").is_in(CAPTURE_MODELS[self.name].points))
        return capture_risk(at["task_id"], self.model.decision_function(_matrix(at, self.columns)))


def _matrix(points: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return points.select(pl.col(cols).cast(pl.Float64)).to_numpy()


def fit(name: str, stage1_run: str, family: str, brand: bool, train: pl.DataFrame) -> Fitted:
    spec = CAPTURE_MODELS[name]
    cols = columns(stage1_run, spec, brand)
    rows = train.filter(pl.col("point").is_in(spec.points))
    return Fitted(name, stage1_run, family, brand, estimator(family, cols).fit(_matrix(rows, cols), rows["y"].to_numpy()))


@dataclass(frozen=True)
class Selection:
    stage1_run: str
    models: dict[str, Fitted]  # keyed by CAPTURE_MODELS name

    def risks(self, points: pl.DataFrame) -> pl.DataFrame:
        """task_id and one risk column per name in MODELS, one row per capture of points."""
        loaded = points.filter(pl.col("point") == "loaded")
        out = loaded.select("task_id", pl.col(self.stage1_run).cast(pl.Float64).alias(STAGE1))
        for name, fitted in self.models.items():
            out = out.join(fitted.risk(points).rename({"risk": name}), on="task_id", how="left", maintain_order="left")
        return out


def _val_pauc(risk: pl.DataFrame, val: pl.DataFrame) -> float:
    y = val.filter(pl.col("point") == "loaded").select("task_id", "y").join(risk, on="task_id")
    return pauc(y["y"].to_numpy(), y["risk"].to_numpy())


def select(train: pl.DataFrame, val: pl.DataFrame) -> tuple[Selection, dict]:
    """The protocol's choices, from point tables of train and val population captures, and the val scores behind
    them. Ties go to the first candidate: the logistic model before the trees, and no BRAND block before it."""
    loaded = val.filter(pl.col("point") == "loaded")
    runs = {run: pauc(loaded["y"].to_numpy(), loaded[run].to_numpy()) for run in STAGE1_RUNS}
    run = max(STAGE1_RUNS, key=runs.get)
    models, report = {}, {STAGE1: {"val_pauc": runs[run]}}
    for name in CAPTURE_MODELS:
        candidates = []
        for family in FAMILIES:
            for brand in (False, True):
                fitted = fit(name, run, family, brand, train)
                candidates.append((_val_pauc(fitted.risk(val), val), fitted))
        auc, best = max(candidates, key=lambda c: c[0])
        models[name] = best
        report[name] = {"family": best.family, "brand": best.brand, "val_pauc": auc, "candidates": [
            {"family": f.family, "brand": f.brand, "val_pauc": a} for a, f in candidates]}
    return Selection(run, models), {"stage1_run": run, "stage1_val_pauc": runs, "models": report}
