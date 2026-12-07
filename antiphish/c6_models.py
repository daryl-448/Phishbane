"""C6's eight models and the twin of its `event` pick (docs/PLAN.md, C6, Protocol, Models; Choices made on val only).

A point table has one row per (capture, point) with `task_id`, `point` and `y`, the SCORES columns of
scripts/c6_score.py, u5.BRAND, u5.EVENTS and WALLET. A capture's risk under a model is its largest score over the
model's points.

Four models are frozen. Each of FROZEN reads one score column at `loaded`, and `u5-event` is U5's fitted `event` from
runs/u5/models.pkl, on U5's own columns at both of C6's points. Four are fitted (FITTED). Each scores the points it
names with one function of STATIC, the optional u5.BRAND block, and its own extra block, so `last` is scored by the
same function as `loaded`, and the model never reads which point a row is.

select() fits each fitted model in each of u5.FAMILIES, with and without u5.BRAND, on the training points it is given,
and picks by u5's rule: ROC AUC up to FPR stage1.SELECT_MAX_FPR over the val points' capture risks. Ties go to the first
candidate, the logistic model before the trees and no BRAND block before it. It also keeps TWIN, the candidate of the
picked `event`'s family with the other brand setting.
"""

from dataclasses import dataclass
from typing import NamedTuple

import polars as pl

from antiphish import c6, u5

SCORES = ("url_html", "c3-crypto", "c3-retrain", "union")  # scripts/c6_score.py's score columns
STATIC = ["url_html", "c3-crypto"]  # what every fitted model reads
WALLET = [f"ev_{name}" for name in c6.WALLET]
FROZEN = {"stage1-at-load": "url_html", "union-at-load": "union", "retrain-at-load": "c3-retrain"}  # column at `loaded`
U5_EVENT = "u5-event"


class Spec(NamedTuple):
    points: tuple[str, ...]  # the decision points a capture's risk is the maximum over
    extra: tuple[str, ...]  # the columns read beyond STATIC and the optional brand block


FITTED = {
    "static-at-load": Spec(("loaded",), ()),
    "static-timeline": Spec(("loaded", "last"), ()),
    "event": Spec(("loaded", "last"), tuple(u5.EVENTS)),
    "event-wallet": Spec(("loaded", "last"), (*u5.EVENTS, *WALLET)),
}
TWIN = "event-twin"
MODELS = (*FROZEN, U5_EVENT, *FITTED)  # the protocol's table
RISKS = (*MODELS, TWIN)  # the risk columns of a scores file
# Every column a model may read. A replayed row also holds label proxies beside the features, such as `threat`,
# `source`, `kind`, `holdings`, `cutoff_kind`, `crypto`, the hosts, `kit_key` and the times, and no model reads them.
ALLOWED = frozenset({*SCORES, *u5.BRAND, *u5.EVENTS, *WALLET})


def columns(spec: Spec, brand: bool) -> list[str]:
    return [*STATIC, *(u5.BRAND if brand else []), *spec.extra]


@dataclass(frozen=True)
class Fitted:
    """One fitted candidate: the FITTED model it is, its family and brand setting, and its estimator."""

    name: str  # in FITTED
    family: str
    brand: bool
    model: object

    @property
    def columns(self) -> list[str]:
        return columns(FITTED[self.name], self.brand)

    def risk(self, points: pl.DataFrame) -> pl.DataFrame:
        at = points.filter(pl.col("point").is_in(FITTED[self.name].points))
        return u5.capture_risk(at["task_id"], self.model.decision_function(u5._matrix(at, self.columns)))


def fit(name: str, family: str, brand: bool, train: pl.DataFrame) -> Fitted:
    cols = columns(FITTED[name], brand)
    rows = train.filter(pl.col("point").is_in(FITTED[name].points))
    return Fitted(name, family, brand, u5.estimator(family, cols).fit(u5._matrix(rows, cols), rows["y"].to_numpy()))


@dataclass(frozen=True)
class Selection:
    """The picks of select() with the twin, and U5's frozen `event`."""

    fitted: dict[str, Fitted]  # keyed by FITTED name and TWIN
    u5_event: u5.Fitted

    def inputs(self) -> dict[str, list[str]]:
        """The columns each model in RISKS reads at a point."""
        return {**{name: [col] for name, col in FROZEN.items()}, U5_EVENT: self.u5_event.columns,
                **{name: f.columns for name, f in self.fitted.items()}}

    def risks(self, points: pl.DataFrame) -> pl.DataFrame:
        """task_id and one risk column per name in RISKS, one row per capture of points."""
        loaded = points.filter(pl.col("point") == "loaded")
        out = loaded.select("task_id", *(pl.col(col).cast(pl.Float64).alias(name) for name, col in FROZEN.items()))
        for name, model in [(U5_EVENT, self.u5_event), *self.fitted.items()]:
            out = out.join(model.risk(points).rename({"risk": name}), on="task_id", how="left", maintain_order="left")
        return out.select("task_id", *RISKS)


def select(train: pl.DataFrame, val: pl.DataFrame) -> tuple[dict[str, Fitted], dict]:
    """The picks and TWIN, fitted on the train points, and each candidate's val score. val holds the points of the
    val population captures."""
    picks, report = {}, {}
    for name in FITTED:
        candidates = []
        for family in u5.FAMILIES:
            for brand in (False, True):
                fitted = fit(name, family, brand, train)
                candidates.append((u5._val_pauc(fitted.risk(val), val), fitted))
        auc, best = max(candidates, key=lambda c: c[0])
        picks[name] = best
        report[name] = {"family": best.family, "brand": best.brand, "val_pauc": auc, "candidates": [
            {"family": f.family, "brand": f.brand, "val_pauc": a} for a, f in candidates]}
        if name == "event":
            auc, twin = next((a, f) for a, f in candidates if f.family == best.family and f.brand != best.brand)
            picks[TWIN] = twin
            report[TWIN] = {"family": twin.family, "brand": twin.brand, "val_pauc": auc}
    return picks, report
