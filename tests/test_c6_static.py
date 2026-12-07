import datetime
import json

import numpy as np
import polars as pl
import pytest

import c6_static
from antiphish.crypto_model import union_score
from import_pages import page_sha

LEGIT = "dataset/legitimate/cryptocurrency/"


def page(page_id, dataset="scamferret", part="heldout", label="benign", category="cryptocurrency",
         threat="none", drop=None):
    return {"sha256": page_sha(dataset, page_id), "dataset": dataset, "page_id": page_id, "part": part,
            "label": label, "category": category, "threat": threat, "drop": drop}


def pages_file(tmp_path, rows):
    path = tmp_path / "pages.parquet"
    pl.DataFrame(rows).write_parquet(path)
    return path


SHEET = [page(f"{LEGIT}site{i}.com") for i in range(5)]
NOT_ON_SHEET = [
    page(f"{LEGIT}gone.com", drop="dead_page"),
    page("dataset/legitimate/investment/bank.com", category="investment"),
    page("dataset_training/legitimate/cryptocurrency/dev.com", part="dev"),
]


def labels(tmp_path, name, verdicts):
    path = tmp_path / f"labels-{name}.tsv"
    rows = "".join(f"{p['page_id']}\t{v}\tseen\n" for p, v in zip(SHEET, verdicts))
    path.write_text("page_id\tverdict\tnote\n" + rows)
    return path


def join(tmp_path, first, second):
    pages = pages_file(tmp_path, SHEET + NOT_ON_SHEET)
    out = tmp_path / "labels-legit-crypto.tsv"
    c6_static.main(["join-labels", str(labels(tmp_path, "codex", first)), str(labels(tmp_path, "claude", second)),
                    "--pages", str(pages), "--out", str(out)])
    return out


def absent_inputs(tmp_path):
    """Every input of score at a path that does not exist, so a command that reads before refusing raises
    FileNotFoundError, not SystemExit, and no test reads the real data."""
    missing = tmp_path / "missing"
    return ["--pages", str(missing / "pages.parquet"), "--features", str(missing / "features.parquet"),
            "--train-features", str(missing), "--models", str(missing), "--runs", str(missing),
            "--c3", str(missing), "--c2-report", str(missing / "report.json")]


def test_heldout_scoring_refuses_without_the_flag(tmp_path):
    present = tmp_path / "labels-legit-crypto.tsv"
    present.write_text("page_id\tverdict_codex\tverdict_claude\tnote_codex\tnote_claude\n")
    out = tmp_path / "out"

    with pytest.raises(SystemExit):
        c6_static.main(["score", "--part", "heldout", "--labels", str(present), "--out", str(out),
                        *absent_inputs(tmp_path)])
    assert not out.exists()


def test_heldout_scoring_refuses_without_the_joined_labels_even_with_the_flag(tmp_path):
    out = tmp_path / "out"

    with pytest.raises(SystemExit):
        c6_static.main(["score", "--part", "heldout", "--allow-heldout", "--labels", str(tmp_path / "none.tsv"),
                        "--out", str(out), *absent_inputs(tmp_path)])
    assert not out.exists()


def test_heldout_scoring_refuses_joined_labels_with_a_verdict_outside_the_set(tmp_path):
    present = tmp_path / "labels-legit-crypto.tsv"
    present.write_text("page_id\tverdict_codex\tverdict_claude\tnote_codex\tnote_claude\n"
                       f"{LEGIT}site0.com\tok\tunreviewed\t\t\n")
    out = tmp_path / "out"

    with pytest.raises(SystemExit, match="verdict_claude"):
        c6_static.main(["score", "--part", "heldout", "--allow-heldout", "--labels", str(present), "--out", str(out),
                        *absent_inputs(tmp_path)])
    assert not out.exists()


def test_heldout_scoring_refuses_joined_labels_that_hold_one_labeller_twice(tmp_path):
    present = tmp_path / "labels-legit-crypto.tsv"
    present.write_text("page_id\tverdict_codex\tverdict_codex\tnote_codex\tnote_codex\n"
                       f"{LEGIT}site0.com\tok\tok\t\t\n")
    out = tmp_path / "out"

    with pytest.raises(SystemExit, match="two labellers"):
        c6_static.main(["score", "--part", "heldout", "--allow-heldout", "--labels", str(present), "--out", str(out),
                        *absent_inputs(tmp_path)])
    assert not out.exists()


@pytest.mark.parametrize("existing", c6_static.OUTPUTS)
def test_score_refuses_to_overwrite_any_output_before_reading_anything(tmp_path, existing):
    (tmp_path / existing).write_text("earlier")

    with pytest.raises(SystemExit):
        c6_static.main(["score", "--part", "dev", "--out", str(tmp_path), *absent_inputs(tmp_path)])
    assert (tmp_path / existing).read_text() == "earlier"
    assert [p.name for p in tmp_path.iterdir() if p.name != "missing"] == [existing]


def test_sheet_and_join_labels_refuse_to_overwrite(tmp_path):
    sheet = tmp_path / "legit-sheet"
    sheet.mkdir()
    with pytest.raises(SystemExit):
        c6_static.main(["sheet", "--out", str(sheet), "--pages", str(tmp_path / "missing.parquet")])

    verdicts = ["ok", "ok", "scam", "dead", "unclear"]
    out = join(tmp_path, verdicts, verdicts)
    before = out.read_text()
    with pytest.raises(SystemExit):
        join(tmp_path, ["scam"] * 5, ["scam"] * 5)
    assert out.read_text() == before


def test_a_page_drops_by_hand_only_when_both_labellers_agree_on_scam_or_dead(tmp_path):
    out = join(tmp_path, ["scam", "dead", "scam", "scam", "unclear"], ["scam", "dead", "dead", "ok", "unclear"])
    joined = c6_static.read_joined(out)

    assert c6_static.hand_drops(joined) == {SHEET[0]["sha256"]: "hand_scam", SHEET[1]["sha256"]: "hand_dead"}
    agreement = c6_static.agreement(joined)
    assert (agreement["labellers"], agreement["agree"], agreement["pages"]) == (["codex", "claude"], 3, 5)
    assert agreement["drops"] == {"hand_scam": 1, "hand_dead": 1}


def test_heldout_scoring_keeps_hand_dropped_pages_apart_and_leaves_romance_out():
    pages = pl.DataFrame([
        *SHEET[:3],
        page("dataset/phishing/cryptocurrency/x.com", label="phish", threat="investment"),
        page("test/romance/1", dataset="scamweb", label="phish", category="romance", threat="unknown"),
        page("test/benign/2", dataset="scamweb", category="benign", drop="train_domain"),
        page("dataset_training/legitimate/cryptocurrency/d.com", part="dev"),
    ])
    hand = {SHEET[0]["sha256"]: "hand_scam", SHEET[1]["sha256"]: "hand_dead"}

    rows = c6_static.scored_pages(pages, "heldout", hand)

    assert dict(rows.select("page_id", "hand").iter_rows()) == {
        SHEET[0]["page_id"]: "hand_scam", SHEET[1]["page_id"]: "hand_dead", SHEET[2]["page_id"]: None,
        "dataset/phishing/cryptocurrency/x.com": None}


def test_a_development_page_keeps_c2s_hand_drop():
    pages = pl.DataFrame([page("a.com", part="dev", drop="hand_scam"), page("b.com", part="dev", drop="dead_page"),
                          page("c.com", part="dev")])
    rows = c6_static.scored_pages(pages, "dev", {})
    assert dict(rows.select("page_id", "hand").iter_rows()) == {"a.com": "hand_scam", "c.com": None}


def test_join_labels_rejects_a_file_that_misses_a_page_or_has_no_verdict(tmp_path):
    with pytest.raises(SystemExit):
        join(tmp_path, ["ok"] * 4, ["ok"] * 5)
    with pytest.raises(SystemExit):
        join(tmp_path, ["ok"] * 4 + [""], ["ok"] * 5)
    with pytest.raises(SystemExit):
        join(tmp_path, ["ok"] * 4 + ["fine"], ["ok"] * 5)


class Column:
    """A stand-in for a pickled model whose score is one column of the rows."""

    def __init__(self, name):
        self.name = name

    def decision_function(self, rows):
        return rows[self.name].to_numpy()


def test_union_flags_a_page_that_stage1_or_the_crypto_model_puts_above_its_offset():
    t1, t2 = 4.0, -0.6
    rows = pl.DataFrame({"sha256": list("abcdef"), "s1": [5.0, 4.0, 0.0, 0.0, 4.1, -3.0],
                         "s2": [-9.0, -9.0, -0.5, -0.6, 2.0, -1.0]})
    models = {"union": c6_static.Frozen(("stage1.pkl", "crypto.pkl"), 0.0, (t1, t2), "select.json")}

    score = c6_static.model_scores(rows, models, {"stage1.pkl": Column("s1"), "crypto.pkl": Column("s2")})
    flags = score["union"] > models["union"].threshold

    assert flags.tolist() == [True, False, True, False, True, False]
    assert flags.tolist() == (union_score(rows["s1"].to_numpy(), rows["s2"].to_numpy(), t1, t2) > 0).tolist()


def test_each_threshold_comes_from_its_file(tmp_path):
    n = 2000  # FPR 1e-3 lets 2 of the val benign pages score above the threshold
    date = datetime.date(2025, 9, 1)
    pl.DataFrame({"sha256": [f"v{i}" for i in range(n + 1)], "y": [0] * n + [1], "date": [date] * (n + 1)},
                 schema_overrides={"y": pl.Int8}).write_parquet(tmp_path / "train-000.parquet")
    for run, shift in (("url_html", 0.0), ("url_html_dom_trees", 10.0)):
        (tmp_path / run).mkdir()
        pl.DataFrame({"sha256": [f"v{i}" for i in range(n + 1)],
                      "score": [i / n + shift for i in range(n)] + [99.0]}).write_parquet(
            tmp_path / run / "scores-val.parquet")
    c3 = tmp_path / "c3"
    c3.mkdir()
    (c3 / "report.json").write_text(json.dumps({"by_fpr": {"0.001": {"candidates": {"retrain": {"threshold": 1.25}}}}}))
    (c3 / "select.json").write_text(json.dumps({
        "pick": "union", "models": {"url_html": "data/models/url_html.pkl", "crypto": "data/models/c3-crypto.pkl"},
        "t1": 4.5, "t2": -0.25, "threshold": 0.0}))

    models = c6_static.frozen_models(tmp_path, tmp_path, c3)

    assert {name: (m.files, m.threshold, m.offsets) for name, m in models.items()} == {
        "url_html": (("url_html.pkl",), (n - 3) / n, None),
        "url_html_dom_trees": (("url_html_dom_trees.pkl",), (n - 3) / n + 10.0, None),
        "retrain": (("c3-retrain.pkl",), 1.25, None),
        "union": (("url_html.pkl", "c3-crypto.pkl"), 0.0, (4.5, -0.25)),
    }


COPIES = 10  # each toy pattern repeats, so no draw of the page groups misses a side of a dataset


def toy(scam_flags: dict, legit_flags: dict, datasets=None):
    """Rows of scams then legitimate pages, each pattern repeated COPIES times and each page its own group, with the
    flags per model and the replicate weights of 500 draws."""
    n_scam, n_legit = len(next(iter(scam_flags.values()))), len(next(iter(legit_flags.values())))
    dataset = datasets or ["scamferret"] * (n_scam + n_legit)
    rows = pl.DataFrame({"y": ([1] * n_scam + [0] * n_legit) * COPIES, "dataset": dataset * COPIES})
    flags = {m: np.array((scam_flags[m] + legit_flags[m]) * COPIES, float) for m in scam_flags}
    return rows, flags, c6_static.group_weights(np.arange(rows.height), 500)


def test_paired_difference_on_a_case_with_a_known_answer():
    none, every = [0, 0, 0, 0], [1, 1, 1, 1]
    rows, flags, weights = toy({"url_html": none, "url_html_dom_trees": none, "retrain": none, "union": every},
                               {"url_html": [1, 0, 0, 0], "url_html_dom_trees": none, "retrain": [1, 0, 0, 0],
                                "union": [1, 0, 0, 0]})

    out = c6_static.compare(rows, flags, weights)["all"]

    assert out["metric"]["url_html"]["value"] == -0.25
    assert out["metric"]["union"]["value"] == 0.75
    # union flags every scam and the same legitimate page, so every draw gives a difference of exactly 1.
    assert out["differences"]["union - url_html"] == {"value": 1.0, "ci95": [1.0, 1.0]}
    assert out["differences"]["retrain - url_html"] == {"value": 0.0, "ci95": [0.0, 0.0]}


def test_paired_difference_is_never_below_zero_when_one_model_flags_a_superset_of_the_scams():
    rows, flags, weights = toy({"url_html": [1, 1, 0, 0], "url_html_dom_trees": [1, 1, 0, 0],
                                "retrain": [1, 1, 0, 0], "union": [1, 1, 1, 1]},
                               {m: [1, 0, 0, 0] for m in c6_static.MODELS})

    diff = c6_static.compare(rows, flags, weights)["all"]["differences"]

    assert diff["union - url_html"]["value"] == 0.5
    assert 0.0 <= diff["union - url_html"]["ci95"][0] < 0.5 < diff["union - url_html"]["ci95"][1]


def test_each_dataset_gets_its_own_metric_from_its_own_pages():
    rows, flags, weights = toy({m: [1, 0] for m in c6_static.MODELS}, {m: [0, 1] for m in c6_static.MODELS},
                               datasets=["scamferret", "scamweb", "scamferret", "scamweb"])

    out = c6_static.compare(rows, flags, weights)

    assert [out[s]["metric"]["url_html"]["value"] for s in ("all", "scamferret", "scamweb")] == [0.0, 1.0, -1.0]
    assert (out["scamweb"]["scams"], out["scamweb"]["legit"]) == (COPIES, COPIES)


def test_pages_of_one_group_move_together_in_every_replicate():
    groups = np.array(["a", "a", "b", "c", "c", "c"])

    w = c6_static.group_weights(groups, 300, seed=0)

    assert w.shape == (300, 6)
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 3] == w[:, 4]).all() and (w[:, 4] == w[:, 5]).all()
    assert (w[:, 0] + w[:, 2] + w[:, 3] == 3).all()  # each replicate draws three groups
    assert len({tuple(r) for r in w}) > 1
    assert (c6_static.group_weights(groups, 300, seed=0) == w).all()
