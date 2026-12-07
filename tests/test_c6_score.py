import json
import pickle

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import c6_score
from antiphish import c6, c6_models

T1, T2 = 0.4375, -0.25


class ColumnScore:
    """A stand-in model: one StaticView column times a scale."""

    def __init__(self, column, scale):
        self.column, self.scale = column, scale

    def decision_function(self, rows):
        return rows[self.column].to_numpy().astype(float) * self.scale


MODELS = {"url_html.pkl": ColumnScore("n_links", 0.1), "c3-crypto.pkl": ColumnScore("n_forms", -0.5),
          "c3-retrain.pkl": ColumnScore("html_length", 0.001)}


def row(task_id, point, links, forms, html):
    r = {f.name: None for f in c6.SCHEMA}
    return r | {"task_id": task_id, "point": point, "y": 0, "sha256": f"{task_id}:{point}", "n_links": links,
                "n_forms": forms, "html_length": html}


@pytest.fixture
def world(tmp_path):
    timelines, models, u5, c3 = (tmp_path / d for d in ("timelines", "models", "u5", "c3"))
    for d in (timelines, models, u5, c3):
        d.mkdir()
    rows = [row(t, p, links, forms, html) for t, links, forms, html in
            [("a", 3, 1, 900), ("b", 5, 1, 1200), ("c", 4, 0, 50)] for p in ("loaded", "last")]
    for split in ("train", "test"):
        pq.write_table(pa.Table.from_pylist(rows, schema=c6.SCHEMA), timelines / f"{split}.parquet")
    for name, model in MODELS.items():
        (models / name).write_bytes(pickle.dumps(model))
    (u5 / "select.json").write_text(json.dumps({"stage1_run": "url_html"}))
    (c3 / "select.json").write_text(json.dumps({
        "pick": "union", "models": {"url_html": "data/models/url_html.pkl", "crypto": "data/models/c3-crypto.pkl"},
        "t1": T1, "t2": T2, "threshold": 0.0}))
    args = ["--timelines", str(timelines), "--models", str(models), "--u5", str(u5), "--c3", str(c3)]
    return timelines, args


def test_each_point_gets_each_frozen_models_score_and_the_union_of_c3s_pick(world):
    timelines, args = world
    c6_score.main(["--split", "train", *args])
    out = pl.read_parquet(timelines / "stage1-train.parquet")
    assert out.columns == ["sha256", *c6_models.SCORES]
    assert out["sha256"].to_list() == [f"{t}:{p}" for t in "abc" for p in ("loaded", "last")]
    links, forms, html = (np.repeat(v, 2) for v in ([3, 5, 4], [1, 1, 0], [900, 1200, 50]))
    url, crypto = links * 0.1, forms * -0.5
    assert np.allclose(out["url_html"], url) and np.allclose(out["c3-crypto"], crypto)
    assert np.allclose(out["c3-retrain"], html * 0.001)
    # C3's pick flags a page when stage 1 is above t1 or the crypto model above t2, both read from its select.json.
    assert np.allclose(out["union"], np.maximum(url - T1, crypto - T2))
    assert ((out["union"] > 0).to_numpy() == ((url > T1) | (crypto > T2))).all()
    # a is flagged by neither model, b by stage 1 alone, and c by the crypto model alone.
    assert (out["union"] > 0).to_list() == [False, False, True, True, True, True]


def test_test_needs_allow_test_and_is_scored_once(world):
    timelines, args = world
    with pytest.raises(SystemExit, match="--split test without --allow-test"):
        c6_score.main(["--split", "test", *args])
    assert not (timelines / "stage1-test.parquet").exists()
    c6_score.main(["--split", "test", "--allow-test", *args])
    first = (timelines / "stage1-test.parquet").read_bytes()
    with pytest.raises(SystemExit, match="once"):
        c6_score.main(["--split", "test", "--allow-test", *args])
    assert (timelines / "stage1-test.parquet").read_bytes() == first
    c6_score.main(["--split", "train", *args])
    c6_score.main(["--split", "train", *args])


def test_a_c3_pick_that_is_not_union_is_refused(world):
    timelines, args = world
    c3 = timelines.parent / "c3" / "select.json"
    c3.write_text(json.dumps({**json.loads(c3.read_text()), "pick": "retrain"}))
    with pytest.raises(SystemExit, match="not union"):
        c6_score.main(["--split", "train", *args])
