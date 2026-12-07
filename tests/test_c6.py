import copy
import hashlib
import math
from itertools import count

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

import capture_review
from antiphish import c6
from antiphish import timeline as tl
from test_timeline import crawler, index, page, timeline

TRAIN, VAL, TEST = c6.SPLITS["train"], c6.SPLITS["val"], c6.SPLITS["test"]
HOUR = 3_600_000.0
S = TRAIN[0] + HOUR
T0 = timeline()["started_at"]  # the fixture record's start; its events are offsets from it


def residue(task_id: str) -> int:
    return int(hashlib.sha256(f"c6-split:{task_id}".encode()).hexdigest(), 16) % 100


def with_residue(n: int) -> str:
    return next(f"id{i}" for i in count() if residue(f"id{i}") == n)


def list_id(split: str, prefix: str = "l") -> str:
    return next(f"{prefix}{i}" for i in count() if c6.hash_split(f"{prefix}{i}") == split)


def test_splits_are_the_protocols_utc_windows():
    assert c6.SPLITS["train"][0] == tl._ms("2026-11-29 22:33:11")
    assert c6.SPLITS["train"][1] == c6.SPLITS["val"][0] == tl._ms("2026-12-04 22:33:11")
    assert c6.SPLITS["val"][1] == c6.SPLITS["test"][0] == tl._ms("2026-12-06 22:33:11")
    assert c6.SPLITS["test"][1] == tl._ms("2026-12-13 22:33:11")
    assert c6.HELD_OUT == {"test"}


def test_the_hash_split_reads_the_sha256_of_the_task_id_modulo_100():
    expected = {0: "train", 39: "train", 40: "val", 49: "val", 50: "test", 99: "test"}
    for n, split in expected.items():
        task_id = with_residue(n)
        assert c6.hash_split(task_id) == split == c6.hash_split(task_id)
    shares = pl.Series([c6.hash_split(f"{i:016x}") for i in range(4000)]).value_counts(normalize=True)
    share = dict(shares.iter_rows())
    assert abs(share["train"] - 0.4) < 0.03 and abs(share["val"] - 0.1) < 0.02 and abs(share["test"] - 0.5) < 0.03


def test_scam_and_tranco_captures_split_by_time_and_list_homepages_by_task_id():
    for source in ("chainpatrol", "tranco"):
        assert c6.candidate_split(source, "x", TRAIN[0]) == "train"
        assert c6.candidate_split(source, "x", VAL[0] - 1) == "train"
        assert c6.candidate_split(source, "x", VAL[0]) == "val"
        assert c6.candidate_split(source, "x", TEST[0]) == "test"
        assert c6.candidate_split(source, "x", TRAIN[0] - 1) is None
        assert c6.candidate_split(source, "x", TEST[1]) is None
        assert c6.candidate_split(source, "x", None) is None
    test_home = list_id("test")
    for source in ("defillama", "esma_casps"):
        for t in (TRAIN[0], VAL[0], None):
            assert c6.candidate_split(source, test_home, t) == "test"


def cap(task_id, label="benign", source="tranco", kind="home", parent=None, start=S, domain="", points=True):
    return {"task_id": task_id, "label": label, "source": source, "kind": kind, "parent": parent,
            "started_at": start, "has_points": points, "loaded_reg_domain": domain if points else None}


def assign(*caps, manifest=None, home_starts=None, **rules):
    df = pl.DataFrame(list(caps), schema={"task_id": pl.String, "label": pl.String, "source": pl.String,
                                          "kind": pl.String, "parent": pl.String, "started_at": pl.Float64,
                                          "has_points": pl.Boolean, "loaded_reg_domain": pl.String})
    homes = {c["task_id"]: c["started_at"] for c in caps if c["kind"] == "home"} | (home_starts or {})
    out = c6.assign(df, homes, manifest, **rules)
    assert out.height == len(caps)
    return {r["task_id"]: r for r in out.iter_rows(named=True)}


def placed(out):
    return {t: (r["split"], r["drop"]) for t, r in out.items()}


def test_a_child_takes_its_homepages_candidate_and_a_scam_its_own_start():
    lt = list_id("test")
    out = assign(
        cap("home", start=VAL[0] - HOUR),
        cap("child", kind="login", parent="home", start=VAL[0] - 1),
        cap(lt, source="defillama", start=S),
        cap("lchild", source="defillama", kind="deep", parent=lt, start=S + 1),
        cap("scam", label="phish", source="metamask", kind="feed", start=VAL[0] + 1),
    )
    assert placed(out) == {"home": ("train", None), "child": ("train", None), lt: ("test", None),
                           "lchild": ("test", None), "scam": ("val", None)}
    assert out["child"]["group"] == out["home"]["group"] and out["lchild"]["group"] == out[lt]["group"]
    assert out["scam"]["group"] is None and out["lchild"]["candidate"] == "test"


def test_a_mixed_tranco_and_list_group_takes_the_earliest_candidate():
    lt, ltr = list_id("test"), list_id("train")
    out = assign(
        # A Tranco homepage of val and a list homepage that hashes to test load one domain: the group is val.
        cap("t-val", start=VAL[0] + HOUR, domain="uniswap.org"),
        cap(lt, source="defillama", start=S, domain="uniswap.org"),
        # A list homepage that hashes to train pulls a Tranco homepage of val into train, where it is late.
        cap("t-late", start=VAL[0] + HOUR, domain="aave.com"),
        cap("t-late-child", kind="deep", parent="t-late", start=VAL[0] + HOUR + 1),
        cap(ltr, source="esma_casps", start=S + HOUR, domain="aave.com"),
    )
    assert out["t-val"]["group"] == out[lt]["group"] and out["t-late"]["group"] == out[ltr]["group"]
    assert out[lt]["candidate"] == "test" and placed(out)[lt] == ("val", None)
    assert placed(out)["t-val"] == ("val", None)
    assert placed(out)[ltr] == ("train", None)
    assert placed(out)["t-late"] == placed(out)["t-late-child"] == (None, "late")


def test_a_homepage_joins_by_its_loaded_domain_only_with_points_and_a_child_only_by_its_homepage():
    out = assign(
        cap("a", domain="shared.com"),
        cap("b", start=VAL[0] + HOUR, domain="shared.com", points=False),
        cap("c", kind="deep", parent="a", domain="other.com"),
        cap("d", start=VAL[0] + HOUR, domain="other.com"),
    )
    assert len({out[t]["group"] for t in "abd"}) == 3 and out["c"]["group"] == out["a"]["group"]
    assert placed(out)["b"] == placed(out)["d"] == ("val", None)


def test_a_tranco_capture_after_its_groups_window_is_late_and_a_list_capture_after_val():
    lt, ltr = list_id("test"), list_id("train")
    out = assign(
        cap("home", start=VAL[0] - HOUR),
        cap("in", kind="deep", parent="home", start=VAL[0] - 1),
        cap("after", kind="deep", parent="home", start=VAL[0]),
        cap(lt, source="defillama", start=S),
        cap("ltest-child", source="defillama", kind="login", parent=lt, start=VAL[1] - 1),
        cap("ltest-late", source="defillama", kind="notfound", parent=lt, start=VAL[1]),
        cap(ltr, source="defillama", start=S),
        cap("ltrain-in-val", source="defillama", kind="deep", parent=ltr, start=VAL[0] + HOUR),
    )
    assert placed(out) == {
        "home": ("train", None), "in": ("train", None), "after": (None, "late"),
        lt: ("test", None), "ltest-child": ("test", None), "ltest-late": (None, "late"),
        ltr: ("train", None), "ltrain-in-val": ("train", None),
    }


def test_a_capture_without_a_known_window_is_dropped():
    out = assign(
        cap("orphan", kind="deep", parent="gone", start=S),
        cap("early", label="phish", source="metamask", kind="feed", start=TRAIN[0] - 1),
        cap("after-test", label="phish", source="metamask", kind="feed", start=TEST[1]),
    )
    assert {r["drop"] for r in out.values()} == {"no_window"} and {r["split"] for r in out.values()} == {None}


def test_the_manifest_fixes_splits_and_drops_test_captures_that_join_a_development_group():
    lt = list_id("test")
    pull = [
        cap("t-train", start=S, domain="dapp.xyz"),
        cap(lt, source="defillama", start=S + HOUR, domain="list-only.org"),
        cap("scam-val", label="phish", source="seal_url", kind="feed", start=VAL[0] + HOUR),
    ]
    manifest = {t: r["split"] for t, r in assign(*pull).items()}
    assert manifest == {"t-train": "train", lt: "test", "scam-val": "val"}
    later = [
        # Shares a domain with a train capture of the manifest.
        cap("t-new", start=TEST[0] + HOUR, domain="dapp.xyz"),
        cap("t-new-child", kind="deep", parent="t-new", start=TEST[0] + 2 * HOUR),
        # Joins only a test capture of the manifest.
        cap("t-list", start=TEST[0] + HOUR, domain="list-only.org"),
        cap("t-alone", start=TEST[0] + HOUR, domain="new.net"),
        # Scams are not dropped for their kit: their split is their start.
        cap("scam-test", label="phish", source="seal_url", kind="feed", start=TEST[0] + HOUR),
        # A record of val that was not in the pull never becomes val.
        cap("t-missed", start=VAL[0] + HOUR, domain="missed.org"),
    ]
    out = assign(*pull, *later, manifest=manifest)
    assert placed(out) == {
        "t-train": ("train", None), lt: ("test", None), "scam-val": ("val", None),
        "t-new": (None, "dev_group"), "t-new-child": (None, "dev_group"), "t-list": ("test", None),
        "t-alone": ("test", None), "scam-test": ("test", None), "t-missed": (None, "not_in_manifest"),
    }

    # A capture of the manifest keeps its split whatever the rules say now.
    moved = assign(*pull, manifest={**manifest, "t-train": "val"})
    assert placed(moved)["t-train"] == ("val", None)


def test_a_new_test_capture_after_the_windows_real_end_drops_and_a_fixed_test_split_takes_no_capture():
    lt = list_id("test")
    pull = [cap(lt, source="defillama", start=S), cap("early", start=TEST[0] + HOUR)]
    manifest = {t: r["split"] for t, r in assign(*pull).items()}
    new = [
        cap("before", start=TEST[0] + 2 * HOUR),
        cap("after", start=TEST[0] + 5 * HOUR),
        cap("child-after", kind="deep", parent="before", start=TEST[0] + 6 * HOUR),
        cap("scam-after", label="phish", source="seal_url", kind="feed", start=TEST[0] + 5 * HOUR),
    ]

    out = placed(assign(*pull, *new, manifest=manifest, test_end=TEST[0] + 5 * HOUR))
    assert out == {
        lt: ("test", None), "early": ("test", None), "before": ("test", None), "after": (None, "after_test_end"),
        "child-after": (None, "after_test_end"), "scam-after": (None, "after_test_end"),
    }

    fixed = placed(assign(*pull, *new, manifest=manifest | {"before": "test"}, test_fixed=True))
    assert fixed["before"] == ("test", None) and fixed[lt] == ("test", None)
    assert {fixed[t] for t in ("after", "child-after", "scam-after")} == {(None, "not_in_manifest")}


def stamps(*starts, label="benign"):
    return [{"label": label, "started_at": float(t)} for t in starts]


def window(rows):
    return c6.window_end(pl.DataFrame(rows, schema={"label": pl.String, "started_at": pl.Float64}))


def hourly(first, last, label):
    return stamps(*range(int(first), int(last), int(HOUR)), label=label)


def test_a_week_with_both_classes_every_day_and_no_long_gap_ends_at_its_nominal_end():
    rows = hourly(TEST[0], TEST[1], "benign") + hourly(TEST[0] + 1, TEST[1], "phish")
    assert window(rows) == (TEST[1], [])


def test_the_window_ends_at_the_last_capture_before_a_gap_and_both_edges_count():
    stop = TEST[0] + 30 * HOUR
    stopped = hourly(TEST[0], stop + 1, "benign") + hourly(TEST[0] + 1, stop, "phish")
    end, why = window(stopped)
    assert end == stop + 1 and len(why) == 1 and "no capture from" in why[0]

    resumed = stopped + hourly(stop + 4 * HOUR, TEST[1], "benign") + hourly(stop + 4 * HOUR, TEST[1], "phish")
    assert window(resumed)[0] == stop + 1

    late_start = hourly(TEST[0] + 3 * HOUR, TEST[1], "benign") + hourly(TEST[0] + 3 * HOUR, TEST[1], "phish")
    assert window(late_start)[0] == TEST[0]
    assert window([])[0] == TEST[0]


def test_the_window_ends_at_the_start_of_the_first_day_without_one_class():
    day = 24 * HOUR
    third = TEST[0] + 3 * day
    rows = hourly(TEST[0], TEST[1], "benign") + hourly(TEST[0] + 1, third, "phish")
    end, why = window(rows)
    assert end == third and "no scam capture" in why[0]


def sensitive(rec, at, event):
    """rec with event inserted before the event at index at."""
    rec["events"].insert(at, event)
    return rec


def untyped():
    rec = timeline()
    del rec["events"][index(rec, "type")]
    return rec


def test_each_cutoff_kind_on_a_fixture_record():
    s = T0
    rec = timeline()
    assert c6.cutoff(rec) == (index(rec, "type"), "type")
    rec = untyped()
    assert c6.cutoff(rec) == (index(rec, "end"), "end")
    no_end = untyped()
    no_end["events"] = [e for e in no_end["events"] if e["type"] != "end"]
    assert c6.cutoff(no_end) == (len(no_end["events"]), "end")

    for method in ("eth_signTypedData_v4", "eth_sendTransaction", "solana:signTransaction", "personal_sign",
                   "eth_sign", "signMessage", "solana:signMessage", "solana:signIn"):
        rec = untyped()
        at = index(rec, "snapshot", "focus") + 1
        sensitive(rec, at, page(s + 45, "wallet_request", surface="ethereum", method=method))
        assert c6.cutoff(rec) == (at, "wallet"), method
        last = c6.points(rec)[1]
        assert (last.stop, last.t, last.snapshot["trigger"]) == (at, s + 45, "focus")

    rec = untyped()
    at = index(rec, "snapshot", "focus") + 1
    sensitive(rec, at, crawler(s + 45, "download", url="https://x.test/a.exe", filename="a.exe", extension="exe"))
    assert c6.cutoff(rec) == (at, "download")


def test_requests_that_do_not_sign_and_malformed_events_do_not_cut():
    s = T0
    rec = untyped()
    at = index(rec, "snapshot", "focus") + 1
    for event in [
        page(s + 41, "wallet_request", surface="ethereum", method=["personal_sign"]),
        page(s + 42, "wallet_request", surface="ethereum", method=None),
        page(s + 43, "wallet_request", surface="ethereum", method="eth_requestAccounts"),
        page(s + 44, "wallet_request", surface="ethereum", method="eth_signTypedData_v2"),
        page(s + 45, "wallet_request", doc=None, method="personal_sign"),
        {"t": s + 46, "src": "stub", "doc": None, "type": "stub_call", "method": "personal_sign", "answer": "result"},
        crawler(s + 47, "wallet_click", step="claim", text="Claim", frame="top"),
    ]:
        sensitive(rec, at, event)
    assert c6.cutoff(rec) == (index(rec, "end"), "end")


def test_a_type_event_before_a_wallet_request_is_the_cutoff_and_after_one_is_not():
    s = T0
    rec = timeline()
    typed = index(rec, "type")
    sensitive(rec, typed + 1, page(s + 55, "wallet_request", surface="solana", method="signTransaction"))
    assert c6.cutoff(rec) == (typed, "type")
    rec = timeline()
    typed = index(rec, "type")
    sensitive(rec, typed, page(s + 45, "wallet_request", surface="solana", method="signTransaction"))
    assert c6.cutoff(rec) == (typed, "wallet")
    rows = c6.replay(rec, "train")
    assert [r["cutoff_kind"] for r in rows] == ["wallet", "wallet"] and rows[1]["cutoff_t"] == 45


def test_a_wallet_request_before_the_loaded_snapshot_leaves_no_decision_point():
    s = T0
    rec = timeline()
    sensitive(rec, index(rec, "snapshot", "loaded"), page(s + 9, "wallet_request", method="personal_sign"))
    assert c6.cutoff(rec)[1] == "wallet" and c6.points(rec) == [] and c6.replay(rec, "train") == []


def wallet_record():
    s = T0
    rec = untyped()
    loaded = index(rec, "snapshot", "loaded")
    rec["events"][loaded:loaded] = [
        page(s + 8.1, "wallet_probe", surface="ethereum"),
        page(s + 8.2, "wallet_probe", doc="frame", surface="ethereum"),
        page(s + 8.3, "wallet_probe", surface="eip6963"),
        page(s + 8.4, "wallet_probe", surface={"not": "a string"}),
        page(s + 8.5, "wallet_request", surface="ethereum", method="eth_chainId"),
        page(s + 8.6, "wallet_request", surface="ethereum", method="eth_accounts"),
        page(s + 8.7, "wallet_request", surface="ethereum", method="net_version"),
        page(s + 8.8, "credential_field", path="g1", kind="wallet_secret", secret="phrase", visible=True, via="parse"),
        page(s + 8.9, "credential_field", path="g2", kind="wallet_secret", secret="phrase", visible=True, via="parse"),
    ]
    focus = index(rec, "snapshot", "focus")
    rec["events"][focus:focus] = [
        page(s + 35, "wallet_request", surface="ethereum", method="eth_requestAccounts"),
        page(s + 36, "wallet_request", surface="standard", method="standard:connect"),
        page(s + 37, "wallet_request", surface="ethereum", method="wallet_switchEthereumChain"),
        page(s + 38, "wallet_request", surface="ethereum", method="wallet_watchAsset"),
        page(s + 39, "wallet_request", surface=["x"], method=12),
        page(s + 39.5, "wallet_probe", surface="wallet_standard"),
        page(s + 39.6, "credential_field", path="p2", kind=["wallet_secret"], visible=True, via="mutation"),
    ]
    end = index(rec, "end")
    rec["events"][end:end] = [page(s + 65, "wallet_request", surface="ethereum", method="personal_sign"),
                              page(s + 66, "wallet_request", surface="ethereum", method="eth_requestAccounts")]
    return rec


def test_the_wallet_block_counts_what_arrived_before_each_point():
    rec = wallet_record()
    loaded, last = c6.points(rec)
    assert c6.cutoff(rec)[1] == "wallet"
    at_loaded, at_last = c6.wallet_features(rec, loaded.stop), c6.wallet_features(rec, last.stop)
    assert at_loaded == {
        "wallet_probe_ethereum": 1.0, "wallet_probe_solana": 0.0, "wallet_probe_eip6963": 1.0,
        "wallet_probe_wallet_standard": 0.0, "wallet_connect": 0.0, "wallet_read": math.log1p(3),
        "wallet_chain": 0.0, "wallet_other": 0.0, "wallet_secret_fields": 2.0,
    }
    assert at_last == {
        "wallet_probe_ethereum": 1.0, "wallet_probe_solana": 0.0, "wallet_probe_eip6963": 1.0,
        "wallet_probe_wallet_standard": 1.0, "wallet_connect": math.log1p(2), "wallet_read": math.log1p(3),
        "wallet_chain": math.log1p(1), "wallet_other": math.log1p(2), "wallet_secret_fields": 2.0,
    }
    rows = c6.replay(rec, "val")
    assert [r["ev_wallet_connect"] for r in rows] == [0.0, math.log1p(2)]
    assert len(c6.WALLET) == 9 and all(f"ev_{name}".startswith("ev_wallet_") for name in c6.WALLET)


def test_the_wallet_method_sets_are_c5s():
    assert c6.REACH_METHODS == capture_review.REACH_METHODS
    assert c6.CONNECTS == capture_review.CONNECTS
    assert c6.READ_ONLY.pattern == capture_review.READ_ONLY.pattern


def comparable(row: dict) -> dict:
    return {k: list(v) if isinstance(v, np.ndarray) else v for k, v in row.items()}


def busy(rec):
    """rec with requests, wallet events, and frame documents, so the event columns are not all zero."""
    s = rec["started_at"]
    rec["requests"] = [
        {"t": s + 2.5, "url": "https://login.example.com/a.js", "method": "GET", "type": "script", "status": 200},
        {"t": s + 2.6, "url": "https://cdn.test/b.css", "method": "GET", "type": "stylesheet", "status": 200},
        {"t": s + 33, "url": "https://collect.test/p", "method": "POST", "type": "fetch", "status": 200},
    ]
    loaded = index(rec, "snapshot", "loaded")
    rec["events"][loaded:loaded] = [
        page(s + 8.5, "wallet_probe", surface="ethereum"),
        page(s + 8.6, "wallet_request", surface="ethereum", method="eth_chainId"),
        page(s + 8.7, "api_first", api="fetch", category="network"),
        page(s + 8.8, "counts", counts={"fetch": 3, "atob": 2}),
    ]
    return rec


@pytest.mark.parametrize("make", [timeline, untyped])
def test_with_a_type_or_end_cutoff_the_points_and_u5_columns_are_timelines(make):
    rec = busy(make())
    assert c6.cutoff(rec)[1] in ("type", "end")
    assert c6.points(rec) == tl.points(rec)
    mine, u5 = c6.replay(rec, "train"), tl.replay(rec, rec["started_at"])
    assert len(mine) == len(u5) == 2
    for p, a, b in zip(tl.points(rec), mine, u5):
        assert {k: a[f"ev_{k}"] for k in tl.FEATURES} == tl.event_features(rec, p.stop)
        assert comparable({k: a[k] for k in tl.SCHEMA.names if k != "split"}) == comparable(
            {k: b[k] for k in tl.SCHEMA.names if k != "split"})
    assert {r["split"] for r in mine} == {"train"}


def test_replay_leaves_out_options_requests():
    rec = busy(timeline())
    clean = copy.deepcopy(rec)
    s = rec["started_at"]
    rec["requests"] += [{"t": s + 2.7, "url": "https://rpc.test/", "method": "OPTIONS", "type": "preflight",
                         "status": 204},
                        {"t": s + 2.8, "url": "https://login.example.com/x", "method": "OPTIONS", "type": "other",
                         "status": 204}]
    rows, expected = c6.replay(rec, "train"), c6.replay(clean, "train")
    assert [r["ev_requests"] for r in rows] == [2, 3]
    assert [comparable(r) for r in rows] == [comparable(r) for r in expected]
    assert len(rec["requests"]) == 5


def test_replay_rows_fit_the_schema_and_carry_the_new_columns():
    rec = wallet_record()
    rec["crawler"] = {"wallet": {"evm": "0x0", "solana": "x", "fake_holdings": True}}
    rec["task"]["url"] = "https://sites.google.com/view/claim-airdrop/home"
    for snap in rec["snapshots"]:
        snap["url"] = "https://accounts.google.com/signin?continue=x"
    rows = c6.replay(rec, "val")
    pa.Table.from_pylist(rows, schema=c6.SCHEMA)
    assert set(rows[0]) == set(c6.SCHEMA.names) and set(tl.SCHEMA.names) < set(c6.SCHEMA.names)
    for r in rows:
        assert (r["cutoff_kind"], r["holdings"], r["task_host"], r["loaded_host"], r["kit_key"]) == (
            "wallet", True, "sites.google.com", "accounts.google.com", "sites.google.com/view/claim-airdrop")
        assert r["task_reg_domain"] == r["loaded_reg_domain"] == "google.com"
    assert c6.holdings(timeline()) is None


def test_kit_key_is_the_registered_domain_or_a_shared_hosts_publisher_path():
    assert c6.kit_key("https://sites.google.com/view/claim-airdrop/home") == "sites.google.com/view/claim-airdrop"
    assert c6.kit_key("https://sites.google.com/view/claim-airdrop") == "sites.google.com/view/claim-airdrop"
    assert c6.kit_key("https://sites.google.com/view/other-site/") == "sites.google.com/view/other-site"
    assert c6.kit_key("https://console.firebase.google.com/") == "console.firebase.google.com"
    assert c6.kit_key("https://app.uniswap-claim.xyz/a/b/c") == "uniswap-claim.xyz"
    assert c6.kit_key("https://mail.google.com/view/x") == "google.com"
    assert c6.kit_key("drive.google.com/file/d/abc/view") == "drive.google.com/file/d/abc/view"
    assert c6.kit_key("https://docs.google.com/forms/d/e/one/viewform") != c6.kit_key("https://docs.google.com/forms/d/e/two/viewform")


def loaded_row(**kw):
    return {"kind": "feed", "loaded_status": 200, "loaded_reg_domain": "google.com", "task_reg_domain": "google.com",
            "loaded_html_length": 5000, "title": "Sign in - Google Accounts", "text": "Email or phone",
            "task_host": "sites.google.com", "loaded_host": "accounts.google.com", **kw}


TRANCO = frozenset({"google.com", "cisco.com", "example.org"})


@pytest.mark.parametrize("kind", ["feed", "home", "deep"])
def test_a_task_on_a_shared_host_must_load_a_page_on_that_host_in_both_classes(kind):
    assert c6.drop_reason(loaded_row(kind=kind), TRANCO) == "shared_host"
    assert c6.drop_reason(loaded_row(kind=kind, loaded_host="sites.google.com"), TRANCO) is None
    # A sign-in page on a site's own identity host stays.
    assert c6.drop_reason(loaded_row(kind=kind, task_host="www.cisco.com", loaded_host="id.cisco.com",
                                     loaded_reg_domain="cisco.com", task_reg_domain="cisco.com"), TRANCO) is None


def test_the_shared_host_rule_comes_right_after_tranco_redirect():
    assert c6.drop_reason(loaded_row(kind="notfound"), TRANCO) == "notfound"
    assert c6.drop_reason(loaded_row(loaded_status=404), TRANCO) == "status"
    assert c6.drop_reason(loaded_row(loaded_reg_domain="example.org"), TRANCO) == "tranco_redirect"
    assert c6.drop_reason(loaded_row(loaded_html_length=10), TRANCO) == "shared_host"
    assert c6.drop_reason(loaded_row(title="Access denied"), TRANCO) == "shared_host"


def test_extra_block_pages_match_as_u5s_do_after_them():
    row = loaded_row(loaded_host="sites.google.com")
    assert c6.drop_reason({**row, "title": "FASTPANEL"}, TRANCO) == "block:hosting_default"
    assert c6.drop_reason({**row, "title": "Home", "text": "Takedown Notice: this site was removed"},
                          TRANCO) == "block:takedown"
    assert c6.drop_reason({**row, "title": "Home", "text": "x" * 400 + "takedown notice"}, TRANCO) is None
    assert c6.drop_reason({**row, "title": "404 Not Found - fastpanel"}, TRANCO) == "block:not_found"
    assert c6.drop_reason({**row, "loaded_html_length": 10, "title": "fastpanel"}, TRANCO) == "short"
    for title, text, name in [
        ("恭喜，站点创建成功！", "", "hosting_default"), ("Site is being set up...", "", "hosting_default"),
        ("Redirecting...", "This domain is available to be registered. Click here to register.", "unused_domain"),
        ("Cloudflare Registrar", "The owner of this domain hasn't put up a website yet.", "unused_domain"),
        ("Security Check - RynGuard", "RynGuard Security check before opening a.test", "gate"),
        ("Google Chrome Can’t Find the Server", "", "browser_error"),
    ]:
        assert c6.drop_reason({**row, "title": title, "text": text}, TRANCO) == f"block:{name}", title
