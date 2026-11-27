import datetime
import json
import pickle
from dataclasses import dataclass

import polars as pl
import pytest

import score_pages
from capture_review import wilson

DATE = datetime.date(2025, 9, 1)


@dataclass(frozen=True)
class ColumnScore:
    """A stand-in for a saved model: a page's score is one of its StaticView columns."""

    column: str

    def decision_function(self, rows: pl.DataFrame):
        return rows[self.column].to_numpy().astype(float)


def record(n, at_1e3, at_1e2=None, threat="investment", side="scam", other_run=0):
    """A threat slice of n pages. url_html flags at_1e3 of them at val FPR 1e-3 and at_1e2 (default at_1e3) at 1e-2.
    url_html_dom_trees flags other_run at both."""
    runs = {
        "url_html": {"0.01": {"k": at_1e3 if at_1e2 is None else at_1e2}, "0.001": {"k": at_1e3}},
        "url_html_dom_trees": {"0.01": {"k": other_run}, "0.001": {"k": other_run}},
    }
    return {"side": side, "dataset": "scamweb", "by": "threat", "value": threat, "n": n, "runs": runs}


def test_missing_exactly_a_third_of_one_threat_at_fpr_1e3_is_go():
    go = score_pages.go_no_go([record(30, at_1e3=20, at_1e2=30)])

    assert go["verdict"] == "go"
    miss = {"url_html": 1 / 3, "url_html_dom_trees": 1.0}
    assert go["rows"] == [{"dataset": "scamweb", "threat": "investment", "n": 30, "miss": miss, "meets": True}]


def test_missing_less_than_a_third_with_both_runs_is_no_go():
    go = score_pages.go_no_go(
        [record(30, at_1e3=21, other_run=30), record(90, at_1e3=61, threat="credential", other_run=90)]
    )

    assert go["verdict"] == "no-go"
    assert [(r["threat"], r["meets"]) for r in go["rows"]] == [("investment", False), ("credential", False)]


def test_either_run_missing_a_third_is_go():
    assert score_pages.go_no_go([record(30, at_1e3=30, other_run=20)])["verdict"] == "go"


def test_rows_under_30_pages_unknown_threats_and_other_slices_do_not_count():
    ignored = [
        record(29, at_1e3=0),
        record(500, at_1e3=0, threat="unknown"),
        record(500, at_1e3=0, threat="none", side="legit"),
        record(500, at_1e3=0) | {"by": "category", "value": "crypto_investment"},
    ]
    assert score_pages.go_no_go(ignored) == {"verdict": "no-go", "rows": []}


def page(sha, dataset, part, category, label, threat, archive="live", ask="neither", drop=None, html="<p>x</p>"):
    return {
        "sha256": sha, "dataset": dataset, "page_id": sha, "part": part, "category": category, "label": label,
        "threat": threat, "subtype": None, "url": f"https://{sha}.example/", "archive": archive, "date": None,
        "ask": ask, "drop": drop, "near_sim": None, "near_sha": None, "cross_sim": None, "cross_sha": None,
        "html": html,
    }


def view(sha, y, threat, n_forms, n_links, crypto=False):
    return {
        "sha256": sha, "y": y, "threat": threat, "crypto": crypto, "subtype": None, "n_forms": n_forms,
        "n_links": n_links,
    }


def write_inputs(tmp_path, pages, views):
    """Imported pages and views, two saved models, and a val split of 1,000 benign pages scored 0 to 999, so the val
    threshold is 989 at FPR 1e-2 and 998 at FPR 1e-3 for both runs."""
    pl.DataFrame(pages).write_parquet(tmp_path / "pages.parquet")
    pl.DataFrame(views, schema_overrides={"y": pl.Int8}).write_parquet(tmp_path / "features.parquet")
    (tmp_path / "train").mkdir()
    val_ids = [f"v{i}" for i in range(1010)]
    pl.DataFrame({"sha256": val_ids, "y": [0] * 1000 + [1] * 10, "date": [DATE] * 1010}).with_columns(
        pl.col("y").cast(pl.Int8)
    ).write_parquet(tmp_path / "train" / "train-000.parquet")
    (tmp_path / "models").mkdir()
    for run, column in (("url_html", "n_forms"), ("url_html_dom_trees", "n_links")):
        (tmp_path / "runs" / run).mkdir(parents=True)
        pl.DataFrame({"sha256": val_ids, "score": [float(i) for i in range(1000)] + [5000.0] * 10}).write_parquet(
            tmp_path / "runs" / run / "scores-val.parquet"
        )
        (tmp_path / "models" / f"{run}.pkl").write_bytes(pickle.dumps(ColumnScore(column)))


def run_main(tmp_path):
    score_pages.main(
        [
            *("--pages", str(tmp_path / "pages.parquet"), "--features", str(tmp_path / "features.parquet")),
            *("--train-features", str(tmp_path / "train"), "--models", str(tmp_path / "models")),
            *("--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "out")),
        ]
    )
    return json.loads((tmp_path / "out" / "report.json").read_text())


def scamweb_scam(i):
    """Scam page i of 30: url_html (n_forms) catches i < 20 at both FPRs, url_html_dom_trees (n_links) catches all.
    Pages 0 to 14 are live, 0 to 4 ask for a password."""
    archive, ask = "live" if i < 15 else "wayback", "password" if i < 5 else "neither"
    return page(f"w{i}", "scamweb", "dev", "crypto_investment", "phish", "investment", archive, ask), view(
        f"w{i}", 1, "investment", 999 if i < 20 else 0, 999
    )


@pytest.fixture
def report(tmp_path):
    """30 kept ScamWeb scam pages, one dropped and one held out, and 4 kept ScamFerret legit pages. Legit page f0 scores
    990, above url_html's threshold at FPR 1e-2, and f2 scores 989, on it."""
    scams = [scamweb_scam(i) for i in range(30)]
    pages = [p for p, _ in scams] + [
        page("wd", "scamweb", "dev", "crypto_investment", "phish", "investment", drop="near_dup"),
        page("wh", "scamweb", "heldout", "crypto_investment", "phish", "investment"),
        page("fx", "scamferret", "dev", "crypto", "phish", "investment", drop="no_html", html=None),
        *(page(f"f{i}", "scamferret", "dev", "legit", "benign", "none") for i in range(4)),
    ]
    views = [v for _, v in scams] + [
        view("wd", 1, "investment", 0, 0),
        view("wh", 1, "investment", 0, 0),
        view("f0", 0, "none", 990, 0, crypto=True),
        view("f1", 0, "none", 0, 0, crypto=True),
        view("f2", 0, "none", 989, 0),
        view("f3", 0, "none", 0, 0),
    ]
    write_inputs(tmp_path, pages, views)
    return run_main(tmp_path)


def find(report, side, dataset, by, value):
    (s,) = [s for s in report["slices"] if (s["side"], s["dataset"], s["by"], s["value"]) == (side, dataset, by, value)]
    return s


def test_scores_only_kept_development_pages(report, tmp_path):
    for run in score_pages.RUNS:
        scored = pl.read_parquet(tmp_path / "out" / run / "scores-dev.parquet")
        assert scored.columns == ["sha256", "score"]
        assert sorted(scored["sha256"]) == sorted([f"w{i}" for i in range(30)] + [f"f{i}" for i in range(4)])
    assert report["scored_pages"] == 34


def test_thresholds_are_set_on_val_benign_scores(report):
    assert report["thresholds"] == {
        run: {
            "0.01": {"threshold": 989.0, "val_benign": 1000, "val_fpr": 0.01},
            "0.001": {"threshold": 998.0, "val_benign": 1000, "val_fpr": 0.001},
        }
        for run in score_pages.RUNS
    }


def k(s):
    """The pages flagged in slice s, per run and val FPR."""
    return {run: {f: c["k"] for f, c in fprs.items()} for run, fprs in s["runs"].items()}


def test_counts_pages_above_each_val_threshold_per_slice(report):
    investment = find(report, "scam", "scamweb", "threat", "investment")
    assert investment["n"] == 30
    assert k(investment) == {"url_html": {"0.01": 20, "0.001": 20}, "url_html_dom_trees": {"0.01": 30, "0.001": 30}}
    assert find(report, "scam", "scamweb", "category", "crypto_investment")["n"] == 30
    assert [find(report, "scam", "scamweb", "archive", a)["n"] for a in ("live", "wayback")] == [15, 15]
    assert k(find(report, "scam", "scamweb", "archive", "wayback"))["url_html"] == {"0.01": 5, "0.001": 5}
    assert [find(report, "scam", "scamweb", "ask", a)["n"] for a in score_pages.ASKS] == [0, 5, 25]

    legit = find(report, "legit", "scamferret", "category", "legit")
    assert legit["n"] == 4
    assert legit["runs"]["url_html"]["0.01"] == {"k": 1, "rate": 0.25, "ci95": list(wilson(1, 4))}
    assert legit["runs"]["url_html"]["0.001"]["k"] == 0
    crypto = find(report, "legit", "scamferret", "crypto", True)
    assert (crypto["n"], k(crypto)["url_html"]) == (2, {"0.01": 1, "0.001": 0})


def test_lists_empty_slices_with_no_pages(report):
    for side, dataset, by, value in [
        ("scam", "scamferret", "category", "crypto"),
        ("scam", "scamferret", "threat", "drainer"),
        ("scam", "scamweb", "threat", "wallet_secret"),
        ("legit", "scamweb", "crypto", True),
    ]:
        empty = find(report, side, dataset, by, value)
        assert empty["n"] == 0
        assert empty["runs"]["url_html"]["0.001"] == {"k": 0, "rate": None, "ci95": [None, None]}


def test_counts_every_page_by_drop_reason(report):
    assert report["drops"] == [
        {"dataset": "scamferret", "part": "dev", "category": "crypto", "drop": "no_html", "pages": 1},
        {"dataset": "scamferret", "part": "dev", "category": "legit", "drop": "kept", "pages": 4},
        {"dataset": "scamweb", "part": "dev", "category": "crypto_investment", "drop": "kept", "pages": 30},
        {"dataset": "scamweb", "part": "dev", "category": "crypto_investment", "drop": "near_dup", "pages": 1},
        {"dataset": "scamweb", "part": "heldout", "category": "crypto_investment", "drop": "kept", "pages": 1},
    ]


def test_reports_the_verdict_and_its_rows(report, tmp_path):
    assert report["go"]["verdict"] == "go"
    assert [(r["dataset"], r["threat"], r["n"], r["meets"]) for r in report["go"]["rows"]] == [
        ("scamweb", "investment", 30, True)
    ]
    md = (tmp_path / "out" / "report.md").read_text()
    assert "**go.**" in md
    assert "| scamweb | threat=investment | 30 | 20, 0.6667 [" in md


def test_a_kept_development_page_without_a_view_stops_the_run(tmp_path):
    scam_page, scam_view = scamweb_scam(0)
    unviewed = page("w1", "scamweb", "dev", "crypto_investment", "phish", "investment")
    write_inputs(tmp_path, [scam_page, unviewed], [scam_view])
    with pytest.raises(SystemExit, match="1 kept development pages have no StaticView row"):
        run_main(tmp_path)
