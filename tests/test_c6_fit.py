import gzip
import hashlib
import json
import pickle
import zlib

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import c6_fit
from antiphish import c6, c6_models, u5, views
from evaluate import threshold_at_fpr

SPLITS = ("train", "val", "test")
POINTS = ("loaded", "last")


class FirstColumn:
    def decision_function(self, x):
        return x[:, 0]


def row(task_id, point, y, source, kind, host, kit_key=None, status=200, dom=None, loaded_host=None):
    loaded_host = loaded_host or host
    domain = views.reg_domain(host)
    r = {f.name: None for f in c6.SCHEMA}
    return r | {
        "task_id": task_id, "point": point, "y": y, "source": source, "kind": kind, "site": task_id,
        "sha256": f"{task_id}:{point}", "loaded_status": status, "loaded_html_length": 20_000, "html_length": 20_000,
        "loaded_reg_domain": views.reg_domain(loaded_host), "task_reg_domain": domain, "title": "Welcome",
        "text": "Hello " * 100, "url": f"https://{loaded_host}/", "host": loaded_host,
        "reg_domain": views.reg_domain(loaded_host), "task_host": host, "loaded_host": loaded_host,
        "kit_key": kit_key or domain, "cutoff_kind": "end", "holdings": task_id.endswith("0"),
        "dom_keys": dom or [zlib.crc32(task_id.encode()) % 100_000], "dom_counts": [1],
        **{c: 0.0 for c in [*u5.EVENTS, *c6_models.WALLET]},
    }


def captures_of(split):
    """(task_id, y, source, kind, host, extra) of one split: 30 scams, one of them dropped for a 503, and every fifth
    on Google Sites; 40 Tranco and 20 DefiLlama homepages; a Tranco not-found page and a Tranco homepage dropped for a
    503. In val and test, scam1 shares train-scam1's kit key, and in test, scam2's page is train-scam2's."""
    out = []
    for i in range(30):
        task_id = f"{split}-scam{i}"
        extra = {}
        if i % 5 == 0:
            extra = {"host": "sites.google.com", "kit_key": f"sites.google.com/view/{task_id}"}
        if i == 1 and split != "train":
            extra = {"kit_key": "train-scam1.example"}
        if i == 2 and split == "test":
            extra = {"dom": [zlib.crc32(b"train-scam2") % 100_000]}
        out.append((task_id, 1, "chainpatrol", "feed", extra.pop("host", f"{task_id}.example"), extra))
    out.append((f"{split}-scam503", 1, "metamask", "feed", f"{split}-scam503.example", {"status": 503}))
    out += [(f"{split}-tr{i}", 0, "tranco", "home", f"{split}-tr{i}.example", {}) for i in range(40)]
    out += [(f"{split}-dl{i}", 0, "defillama", "home", f"{split}-dl{i}.example", {}) for i in range(20)]
    out.append((f"{split}-nf", 0, "tranco", "notfound", f"{split}-tr0.example", {}))
    out.append((f"{split}-b503", 0, "tranco", "home", f"{split}-b503.example", {"status": 503}))
    return out


def write_world(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    timelines, u5_dir = tmp_path / "timelines", tmp_path / "u5"
    timelines.mkdir()
    u5_dir.mkdir()
    index = []
    for split in SPLITS:
        rows = []
        for task_id, y, source, kind, host, extra in captures_of(split):
            for point in POINTS:
                r = row(task_id, point, y, source, kind, host, **extra)
                if point == "last" and y and task_id.endswith(("3", "6", "9")):
                    r["ev_wallet_probe_ethereum"] = 1.0
                if point == "last" and source == "defillama" and int(task_id[-1]) % 2 == 0:
                    r["ev_wallet_connect"] = float(np.log1p(1))
                rows.append(r)
            index.append({"task_id": task_id, "group": None if y else f"site:{task_id}"})
        for r in rows:
            r |= {c: float(rng.random()) for c in u5.EVENTS}
        pq.write_table(pa.Table.from_pylist(rows, schema=c6.SCHEMA), timelines / f"{split}.parquet")
        y = np.array([r["y"] for r in rows])
        shas = [r["sha256"] for r in rows]
        pl.DataFrame({"sha256": shas, "url_html": 2.0 * y + rng.normal(size=len(y)),
                      "c3-crypto": y + rng.normal(size=len(y)), "c3-retrain": rng.normal(size=len(y)),
                      "union": rng.normal(size=len(y))}).write_parquet(timelines / f"stage1-{split}.parquet")
        claimed = [i % 3 == 0 for i in range(len(shas))]
        pl.DataFrame({
            "sha256": shas, "brand": ["Q1" if c else None for c in claimed],
            "score": [2.0 if c else None for c in claimed], "legit": [False if c else None for c in claimed],
            "owned": [False if c else None for c in claimed], "p": [0.7 if c else None for c in claimed],
            "p_signin": rng.random(len(shas)),
        }, schema_overrides={"brand": pl.String, "score": pl.Float64, "legit": pl.Boolean, "owned": pl.Boolean,
                             "p": pl.Float64}).write_parquet(timelines / f"brand-{split}.parquet")
    # The not-found page belongs to its homepage's site group, as c6.assign gives it.
    index = pl.DataFrame(index, schema={"task_id": pl.String, "group": pl.String})
    index.with_columns(group=pl.col("group").str.replace(r"^site:(\w+)-nf$", "site:${1}-tr0")).write_parquet(
        timelines / "index.parquet")
    event = u5.Fitted("event", "url_html", "trees", True, FirstColumn())
    (u5_dir / "models.pkl").write_bytes(pickle.dumps(u5.Selection("url_html", {"event": event})))
    (u5_dir / "select.json").write_text(json.dumps({"stage1_run": "url_html",
                                                    "models": {"event": {"family": "trees", "brand": True}}}))
    tranco = tmp_path / "tranco.gz"
    tranco.write_bytes(gzip.compress(b"1,google.com\n"))
    return timelines, ["--timelines", str(timelines), "--tranco", str(tranco), "--u5", str(u5_dir),
                       "--out", str(tmp_path / "c6")]


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c6")
    timelines, args = write_world(tmp)
    c6_fit.main(args)
    return tmp, timelines, args


def read_points(timelines, split):
    stage1 = pl.read_parquet(timelines / f"stage1-{split}.parquet")
    return pl.read_parquet(timelines / f"{split}.parquet", columns=["sha256", "task_id", "point", "y", "kind", "source",
                                                                     "loaded_status"]).join(stage1, on="sha256")


def test_the_fit_writes_the_picks_the_thresholds_and_one_row_per_capture(fitted):
    tmp, timelines, _ = fitted
    out = tmp / "c6"
    select = json.loads((out / "select.json").read_text())
    assert set(select["models"]) == {*c6_models.FITTED, c6_models.TWIN}
    assert set(select["thresholds"]) == set(c6_models.RISKS)
    assert select["models_sha256"] == hashlib.sha256((out / "models.pkl").read_bytes()).hexdigest()
    for split in ("train", "val"):
        scores = pl.read_parquet(out / f"scores-{split}.parquet")
        assert scores.columns == [*c6_fit.CAPTURE, *c6_models.RISKS]
        assert scores["task_id"].sort().to_list() == sorted(t for t, *_ in captures_of(split))
        assert scores.select(pl.col(c6_models.RISKS).is_null().any()).row(0) == (False,) * len(c6_models.RISKS)
        # The frozen rows read their column at `loaded`, and U5's event, which here scores url_html, takes the larger
        # of the two points.
        points = read_points(timelines, split)
        loaded = dict(points.filter(pl.col("point") == "loaded").select("task_id", "url_html").iter_rows())
        union = dict(points.filter(pl.col("point") == "loaded").select("task_id", "union").iter_rows())
        top = dict(points.group_by("task_id").agg(pl.col("url_html").max()).iter_rows())
        for task_id, stage1, union_risk, u5_event in scores.select(
                "task_id", "stage1-at-load", "union-at-load", "u5-event").iter_rows():
            assert (stage1, union_risk, u5_event) == (loaded[task_id], union[task_id], top[task_id])


def test_the_training_set_is_the_train_population_scams_and_every_train_benign_capture(fitted):
    tmp, timelines, args = fitted
    captures, _ = c6_fit.read(timelines, ["train", "val"], ["train", "val"], frozenset({"google.com"}), "url_html")
    kept = set(c6_fit.training(captures)["task_id"].to_list())
    train = {t: y for t, y, *_ in captures_of("train")}
    assert kept == set(train) - {"train-scam503"}
    assert {"train-nf", "train-b503"} <= kept and not any(t.startswith("val-") for t in kept)
    select = json.loads((tmp / "c6" / "select.json").read_text())
    assert select["fit_captures"] == {"benign": 62, "benign_groups": 61, "scam": 30, "scam_groups": 30,
                                      "benign_by_drop": {"notfound": 1, "population": 60, "status": 1}}
    assert select["val_population"] == {"benign": 60, "benign_groups": 60, "scam": 30, "scam_groups": 30,
                                        "benign_tranco": 40, "benign_list": 20}


def test_thresholds_sit_on_val_population_benign_captures(tmp_path):
    timelines, args = write_world(tmp_path)
    stage1 = pl.read_parquet(timelines / "stage1-val.parquet")
    loud = pl.col("sha256").str.contains(r"^val-(nf|b503|scam\d+):")
    stage1.with_columns(url_html=pl.when(loud).then(50.0).otherwise("url_html")).write_parquet(
        timelines / "stage1-val.parquet")
    c6_fit.main(args)
    select = json.loads((tmp_path / "c6" / "select.json").read_text())
    points = read_points(timelines, "val").filter((pl.col("point") == "loaded") & (pl.col("y") == 0)
                                                  & (pl.col("kind") != "notfound") & (pl.col("loaded_status") == 200))
    benign = points["url_html"].to_numpy()
    assert len(benign) == 60
    for fpr in u5.FPRS:
        t = select["thresholds"]["stage1-at-load"][f"{fpr:g}"]
        assert t["threshold"] == threshold_at_fpr(benign, fpr) < 50.0
        assert t["benign_above"] == int((benign > t["threshold"]).sum())


def test_the_scores_carry_the_groups_slices_and_drops_of_each_capture(fitted):
    tmp, _, _ = fitted
    val = pl.read_parquet(tmp / "c6" / "scores-val.parquet")
    rows = {r["task_id"]: r for r in val.iter_rows(named=True)}
    assert {t for t, r in rows.items() if r["google_sites"]} == {f"val-scam{i}" for i in range(0, 30, 5)}
    assert {t for t, r in rows.items() if r["wallet_probe"]} == {
        t for t, y, *_ in captures_of("val") if y and t.endswith(("3", "6", "9"))}
    assert {t for t, r in rows.items() if r["wallet_connect"]} == {f"val-dl{i}" for i in range(0, 20, 2)}
    assert {t: r["drop"] for t, r in rows.items() if r["drop"]} == {"val-scam503": "status", "val-nf": "notfound",
                                                                   "val-b503": "status"}
    assert rows["val-nf"]["group"] == rows["val-tr0"]["group"] == "site:val-tr0"
    # val-scam1 shares its kit key with a train scam, so its kit group is not new.
    assert [t for t, r in rows.items() if r["y"] and not r["unseen"]] == ["val-scam1"]
    assert all(r["unseen"] is None for r in rows.values() if not r["y"])
    assert rows["val-scam5"]["kit_key"] == "sites.google.com/view/val-scam5" != rows["val-scam10"]["kit_key"]
    assert rows["val-scam5"]["group"] != rows["val-scam10"]["group"]


def test_test_is_scored_once_with_the_frozen_picks(tmp_path):
    _, args = write_world(tmp_path)
    out = tmp_path / "c6"
    score = [*args, "--split", "test"]
    with pytest.raises(SystemExit, match="select.json"):
        c6_fit.main([*score, "--allow-test"])
    c6_fit.main(args)
    with pytest.raises(SystemExit, match="allow-test"):
        c6_fit.main(score)
    frozen = (out / "models.pkl").read_bytes()
    with (out / "models.pkl").open("rb") as f:
        selection = pickle.load(f)
    swapped = dict(selection.fitted, event=selection.fitted[c6_models.TWIN])
    (out / "models.pkl").write_bytes(pickle.dumps(c6_models.Selection(swapped, selection.u5_event)))
    with pytest.raises(SystemExit, match="SHA-256"):
        c6_fit.main([*score, "--allow-test"])
    assert not (out / "scores-test.parquet").exists()

    (out / "models.pkl").write_bytes(frozen)
    c6_fit.main([*score, "--allow-test"])
    test = pl.read_parquet(out / "scores-test.parquet")
    assert test.columns == [*c6_fit.CAPTURE, *c6_models.RISKS]
    assert test["task_id"].sort().to_list() == sorted(t for t, *_ in captures_of("test"))
    # test-scam1 shares a kit key with train-scam1, and test-scam2's page is train-scam2's.
    assert sorted(test.filter((pl.col("y") == 1) & ~pl.col("unseen"))["task_id"].to_list()) == ["test-scam1",
                                                                                                "test-scam2"]
    first = (out / "scores-test.parquet").read_bytes()
    with pytest.raises(SystemExit, match="once"):
        c6_fit.main([*score, "--allow-test"])
    assert (out / "scores-test.parquet").read_bytes() == first
