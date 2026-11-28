import polars as pl
import pytest

import import_pages
from antiphish import groups
from antiphish import timeline as tl

TRAIN, VAL = tl.SPLITS["train"], tl.SPLITS["val"]
HOUR = 3_600_000.0
KEYS = list(range(1, 11))


def capture(task_id, y=0, kind="home", site=None, loaded="", task="", keys=(), start=TRAIN[0] + HOUR):
    return {"task_id": task_id, "y": y, "kind": kind, "site": site or task_id, "loaded_reg_domain": loaded,
            "task_reg_domain": task, "dom_keys": list(keys), "dom_counts": [1] * len(keys), "start": start}


def assign(*captures):
    rows = pl.DataFrame(list(captures), schema_overrides={"y": pl.Int8, "dom_keys": pl.List(pl.UInt32),
                                                          "dom_counts": pl.List(pl.UInt32)})
    starts = dict(rows.select("task_id", "start").iter_rows())
    out = groups.assign(rows.drop("start"), starts)
    return {r["task_id"]: r for r in out.iter_rows(named=True)}


def same_group(out, *ids):
    return len({out[i]["group"] for i in ids}) == 1


def test_near_dup_is_c2s_rule():
    assert groups.NEAR_DUP == import_pages.NEAR_DUP


def test_a_site_group_joins_tasks_to_their_homepage_and_homepages_that_load_one_domain():
    out = assign(
        capture("h1", loaded="google.com"),
        capture("h2", loaded="google.com"),
        capture("d2", kind="deep", site="h2", loaded="other.org"),
        capture("h3", loaded="other.org"),
        capture("d3", kind="deep", site="h3", loaded="google.com"),
        capture("h4", loaded=""),
        capture("h5", loaded=""),
    )
    assert same_group(out, "h1", "h2", "d2")
    # A task's own loaded domain joins nothing; only homepages join by domain, and an empty domain joins nothing.
    assert same_group(out, "h3", "d3") and not same_group(out, "h1", "h3")
    assert not same_group(out, "h4", "h5") and not same_group(out, "h1", "h4")
    assert all(r["group"].startswith("site:") and r["unseen"] is None for r in out.values())


def test_a_kit_group_joins_phish_by_task_domain_and_near_duplicate_pages_transitively():
    out = assign(
        capture("p1", y=1, kind="feed", task="a.example", keys=[50, 51]),
        capture("p2", y=1, kind="feed", task="a.example", keys=KEYS),
        capture("p3", y=1, kind="feed", task="b.example", keys=KEYS[:9]),  # cosine 0.949 with p2
        capture("p4", y=1, kind="feed", task="c.example", keys=KEYS[:8]),  # 0.894 with p2, 0.943 with p3
        capture("p5", y=1, kind="feed", task="d.example", keys=[60, 61, 62]),
        capture("p6", y=1, kind="feed", task="", keys=[70]),
        capture("p7", y=1, kind="feed", task="", keys=[80]),
        capture("b1", y=0, loaded="a.example", keys=KEYS),
    )
    assert same_group(out, "p1", "p2", "p3", "p4")
    assert not same_group(out, "p1", "p5") and not same_group(out, "p6", "p7")
    assert out["p1"]["group"].startswith("kit:") and not same_group(out, "p2", "b1")


@pytest.mark.parametrize("dense_bytes", [1, 10**9])
def test_near_duplicates_find_every_pair_in_any_chunk_size(monkeypatch, dense_bytes):
    monkeypatch.setattr(groups, "DENSE_BYTES", dense_bytes)
    bags = pl.DataFrame({"dom_keys": [KEYS, KEYS[:9], KEYS[:8], [99]], "dom_counts": [[1] * 10, [1] * 9, [1] * 8, [1]]},
                        schema={"dom_keys": pl.List(pl.UInt32), "dom_counts": pl.List(pl.UInt32)})
    i, j = groups.near_duplicates(bags)
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (1, 2)]


def test_a_benign_group_takes_its_earliest_homepages_split_and_drops_what_starts_after_that_window():
    out = assign(
        capture("h_train", loaded="google.com", start=TRAIN[1] - 2 * HOUR),
        capture("d_train", kind="deep", site="h_train", start=TRAIN[1] - HOUR),
        capture("late_child", kind="login", site="h_train", start=TRAIN[1]),
        capture("h_val", loaded="google.com", start=VAL[0] + HOUR),
        capture("d_val", kind="deep", site="h_val", start=VAL[0] + 2 * HOUR),
        capture("h_val_alone", loaded="example.org", start=VAL[0] + HOUR),
        capture("p_val", y=1, kind="feed", task="kit.example", start=VAL[0] + HOUR),
    )
    assert {i: (out[i]["split"], out[i]["late"]) for i in out} == {
        "h_train": ("train", False),
        "d_train": ("train", False),
        "late_child": ("train", True),
        "h_val": ("train", True),
        "d_val": ("train", True),
        "h_val_alone": ("val", False),
        "p_val": ("val", False),
    }
    assert out["d_val"]["started_at"] == VAL[0] + 2 * HOUR


def test_a_group_whose_earliest_homepage_lies_in_no_window_is_late():
    out = assign(capture("early", start=TRAIN[0] - HOUR), capture("child", kind="deep", site="early"))
    assert out["child"]["split"] is None and out["child"]["late"]


def test_a_phish_is_unseen_when_its_kit_group_holds_no_phish_of_an_earlier_split():
    out = assign(
        capture("p_train", y=1, kind="feed", task="kit.example", start=TRAIN[0] + HOUR),
        capture("p_val", y=1, kind="feed", task="kit.example", start=VAL[0] + HOUR),
        capture("p_new", y=1, kind="feed", task="new.example", start=VAL[0] + HOUR),
    )
    assert (out["p_train"]["unseen"], out["p_val"]["unseen"], out["p_new"]["unseen"]) == (True, False, True)


def test_a_capture_without_a_start_fails():
    rows = pl.DataFrame([capture("h1")]).drop("start").with_columns(pl.col("y").cast(pl.Int8))
    with pytest.raises(pl.exceptions.InvalidOperationError):
        groups.assign(rows, {})
