import polars as pl
import pytest

from crypto_split import assign, draw

KEYS = list(range(1, 11))
SCHEMA = {"dom_keys": pl.List(pl.UInt32), "dom_counts": pl.List(pl.UInt32)}


def page(sha, dataset="scamferret", page_id=None, label="phish", category="investment", threat="investment",
         domain="", keys=()):
    return {"sha256": sha, "dataset": dataset, "page_id": page_id or f"sf/{sha}", "label": label, "category": category,
            "threat": threat, "reg_domain": domain, "dom_keys": list(keys), "dom_counts": [1] * len(keys)}


def scamweb(sha, n, label="phish", category="cryptocurrency_investment", threat="investment", **kw):
    kind = "scam" if label == "phish" else "benign"
    return page(sha, "scamweb", f"{kind}/{n}", label, category, threat, **kw)


# ScamWeb's split file keys scam/17 as 17 and benign/17 as benign_17. Pages 1 to 99 are train, 100 up validation.
SPLIT = {**{str(n): "train" if n < 100 else "validation" for n in range(1, 200)},
         **{f"benign_{n}": "train" if n < 100 else "validation" for n in range(1, 200)}, "999": "test"}


def background(n=10):
    """n ScamFerret pages in each of two strata, each its own group, with distinct one-key bags."""
    return [page(f"bg{label}{i:02d}", label=label, domain=f"{label}{i}.example",
                 keys=[1000 + 100 * (label == "phish") + i])
            for label in ("phish", "benign") for i in range(n)]


def frame(pages) -> pl.DataFrame:
    return pl.DataFrame(pages, schema=dict(pl.DataFrame([page("x")], schema_overrides=SCHEMA).schema))


NO_HELDOUT = frame([]).select("sha256", "reg_domain", "dom_keys", "dom_counts")


def split(*pages, bg=background(), heldout=NO_HELDOUT):
    rows = pl.DataFrame([*pages, *bg], schema_overrides=SCHEMA)
    return {r["sha256"]: r for r in assign(rows, SPLIT, heldout).iter_rows(named=True)}


def same_group(out, *shas):
    return len({out[s]["group"] for s in shas}) == 1


def test_romance_pages_drop_and_join_no_group():
    out = split(
        scamweb("r", 5, category="romance", threat="unknown", domain="love.example", keys=KEYS),
        scamweb("t", 6, domain="love.example", keys=[50]),
        scamweb("v", 105, domain="a.example", keys=KEYS),
    )
    assert (out["r"]["part"], out["r"]["reason"], out["r"]["group"]) == ("drop", "unknown_threat", None)
    # Through the romance page, t would share a group with the validation page v and drop as val_group.
    assert not same_group(out, "t", "v") and (out["t"]["part"], out["v"]["part"]) == ("train", "val")


def test_a_shared_reg_domain_joins_pages_across_datasets():
    out = split(
        scamweb("w", 7, domain="x.example", keys=[50, 51]),
        page("f", domain="x.example", keys=[60, 61]),
        page("g", domain="y.example", keys=[70, 71]),
        page("h", domain="", keys=[80]),
        page("i", domain="", keys=[90]),
    )
    assert same_group(out, "w", "f") and out["w"]["group"] == "f"
    assert not same_group(out, "f", "g") and not same_group(out, "h", "i")


def test_near_duplicates_join_transitively_and_a_cosine_below_090_does_not():
    out = split(
        page("p1", domain="a.example", keys=KEYS),
        scamweb("p2", 8, domain="b.example", keys=KEYS[:9]),  # cosine 0.949 with p1
        page("p3", domain="c.example", keys=KEYS[:8]),  # 0.894 with p1, 0.943 with p2
        page("p4", domain="d.example", keys=KEYS[:5] + [40, 41, 42]),  # 0.559 with p1
    )
    assert same_group(out, "p1", "p2", "p3") and out["p3"]["group"] == "p1"
    assert not same_group(out, "p1", "p4")


def test_a_group_with_a_scamweb_validation_page_is_val_and_drops_its_scamweb_train_pages():
    out = split(
        scamweb("sv", 110, label="benign", category="benign", threat="none", domain="v.example", keys=[50]),
        scamweb("st", 9, label="benign", category="benign", threat="none", domain="v.example", keys=[51]),
        page("sf", label="benign", category="cryptocurrency", threat="none", domain="v.example", keys=[52]),
    )
    assert {s: (out[s]["part"], out[s]["reason"], out[s]["source_split"]) for s in ("sv", "st", "sf")} == {
        "sv": ("val", None, "validation"),
        "st": ("drop", "val_group", "train"),
        "sf": ("val", None, None),
    }
    assert same_group(out, "sv", "st", "sf")


def test_a_scamweb_page_outside_its_dev_splits_fails():
    with pytest.raises(KeyError):
        split(scamweb("x", 999, domain="x.example", keys=[50]))


def test_a_fifth_of_the_scamferret_groups_is_drawn_whole_with_each_stratum_split_alike():
    pairs = [page(f"{label}{i:02d}{k}", label=label, domain=f"{label}{i}.example",
                  keys=[2000 + 10 * i + k + 500 * (label == "phish")])
             for label in ("phish", "benign") for i in range(10) for k in (0, 1)]
    out = split(*pairs, bg=[])
    by_group = pl.DataFrame(list(out.values())).group_by("group").agg(pl.col("part").unique(), pl.col("label").first())
    assert by_group.height == 20 and by_group["part"].list.len().max() == 1
    drawn = by_group.filter(pl.col("part").list.first() == "val")
    assert drawn["label"].value_counts().sort("label").rows() == [("benign", 2), ("phish", 2)]


def test_the_val_draw_runs_over_the_scamferret_pages_of_groups_without_a_scamweb_validation_page():
    strata = [(label, category) for label in ("phish", "benign") for category in ("cryptocurrency", "investment")]
    rest = [page(f"r{s}{i:02d}{k}", label=label, category=category, threat="investment" if label == "phish" else "none",
                 domain=f"r{s}{i}.example", keys=[5000 + 100 * s + 10 * i + k])
            for s, (label, category) in enumerate(strata) for i in range(6) for k in range(1 + i % 3)]
    taken = [page(f"v{i:02d}", label=label, category=category, domain=f"v{i}.example", keys=[6000 + i])
             for i, (label, category) in enumerate(strata * 3)]
    sw_val = [scamweb(f"w{i:02d}", 130 + i, domain=f"v{i}.example", keys=[7000 + i]) for i in range(len(taken))]
    sw_only = [scamweb(f"o{i:02d}", 30 + i, domain=f"o{i}.example", keys=[8000 + i]) for i in range(12)]
    out = split(*rest, *taken, *sw_val, *sw_only, bg=[])
    groups = pl.Series([p["sha256"][:-1] + "0" for p in rest])  # each group is named by its page k = 0
    expected = draw(groups, pl.Series([f"{p['label']}/{p['category']}" for p in rest]))
    drawn = {r["group"] for r in out.values() if r["sha256"].startswith("r") and r["part"] == "val"}
    assert drawn == expected
    assert all(out[p["sha256"]]["part"] == "val" for p in taken)
    assert all(out[p["sha256"]]["part"] == "train" for p in sw_only)


def test_the_draw_is_deterministic_for_a_seed_and_ignores_page_order():
    groups = pl.Series([f"g{i // 2:02d}" for i in range(40)])
    strata = pl.Series(["phish/investment" if i < 20 else "benign/investment" for i in range(40)])
    first = draw(groups, strata, seed=0)
    assert draw(groups, strata, seed=0) == first == draw(groups.reverse(), strata.reverse(), seed=0)
    assert len(first) == 4 and draw(groups, strata, seed=1) != first


def test_group_ids_and_parts_do_not_depend_on_row_order():
    pages = [
        page("m3", domain="m.example", keys=[50]),
        scamweb("m1", 11, domain="m.example", keys=[51]),
        page("m2", domain="n.example", keys=KEYS),
        page("m4", domain="o.example", keys=KEYS[:9]),
        *background(),
    ]
    rows = pl.DataFrame(pages, schema_overrides=SCHEMA)
    forward = assign(rows, SPLIT, NO_HELDOUT).sort("sha256")
    assert forward.equals(assign(rows.reverse(), SPLIT, NO_HELDOUT).sort("sha256"))
    assert forward.equals(assign(rows.sample(fraction=1.0, shuffle=True, seed=3), SPLIT, NO_HELDOUT).sort("sha256"))
    out = {r["sha256"]: r["group"] for r in forward.iter_rows(named=True)}
    assert (out["m3"], out["m1"], out["m2"], out["m4"]) == ("m1", "m1", "m2", "m2")


def test_no_train_page_shares_a_group_with_a_val_page():
    # Every background group also holds a ScamWeb train page, so each drawn group drops one.
    bg = background()
    tied = [scamweb(f"t{p['sha256']}", 20 + i, domain=p["reg_domain"], keys=[3000 + i]) for i, p in enumerate(bg)]
    out = split(*tied, scamweb("v", 120, domain="phish0.example", keys=[4000]), bg=bg)
    frame = pl.DataFrame(list(out.values()))
    parts = frame.group_by("group").agg(pl.col("part").unique().sort())
    assert not parts.filter(pl.col("part").list.contains("train") & pl.col("part").list.contains("val")).height
    drawn = frame.filter((pl.col("dataset") == "scamferret") & (pl.col("part") == "val")
                         & (pl.col("group") != out["v"]["group"]))
    assert drawn.height
    dropped = frame.filter(pl.col("reason") == "val_group")
    assert set(dropped["group"]) == set(drawn["group"]) | {out["v"]["group"]}


def test_a_page_that_shares_a_domain_or_a_near_duplicate_with_a_heldout_page_drops_after_grouping():
    heldout = frame([page("h1", domain="held.example", keys=[60, 61]), page("h2", domain="other.example", keys=KEYS)])
    out = split(
        scamweb("d", 8, domain="held.example", keys=[70]),
        page("n", domain="n.example", keys=KEYS),
        page("near_n", domain="", keys=KEYS[:9]),
        scamweb("v", 130, domain="v.example", keys=[80]),
        page("far", domain="far.example", keys=[90, 91]),
        heldout=heldout.select("sha256", "reg_domain", "dom_keys", "dom_counts"),
    )
    assert {s: (out[s]["part"], out[s]["reason"]) for s in ("d", "n", "near_n", "far")} == {
        "d": ("drop", "heldout_overlap"), "n": ("drop", "heldout_overlap"), "near_n": ("drop", "heldout_overlap"),
        "far": ("train", None)}
    assert same_group(out, "n", "near_n") and (out["v"]["part"], out["v"]["reason"]) == ("val", None)
