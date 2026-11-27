import gzip
import quopri
from datetime import date

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import import_pages
from antiphish.views import SCHEMA, static_view
from fetch_crypto import LOCAL, SOURCES
from import_pages import (
    archive_mismatch,
    assign_drops,
    dead_page,
    deduplicate,
    import_page,
    nearest,
    parse_mhtml,
    scamferret_task,
    scamweb_task,
    strip_wayback,
    wayback,
)

WAYBACK_URL = "https://web.archive.org/web/20250513124358/https://shop.example.com/"


def mhtml(location: str, html: str, saved: str = "Sat, 13 Jun 2026 13:49:53 +0800") -> bytes:
    """A Blink-style MHTML snapshot: the page as a quoted-printable text/html part, then a stylesheet part."""
    body = quopri.encodestring(html.encode()).decode()
    return (
        "From: <Saved by Blink>\r\n"
        f"Snapshot-Content-Location: {location}\r\n"
        "Subject: test\r\n"
        f"Date: {saved}\r\n"
        "MIME-Version: 1.0\r\n"
        'Content-Type: multipart/related;\r\n\ttype="text/html";\r\n\tboundary="----B----"\r\n\r\n\r\n'
        "------B----\r\nContent-Type: text/css\r\nContent-Transfer-Encoding: quoted-printable\r\n"
        "Content-Location: https://cdn.example.com/a.css\r\n\r\nbody { color: red; }\r\n"
        "------B----\r\nContent-Type: text/html\r\nContent-Transfer-Encoding: quoted-printable\r\n"
        f"Content-Location: {location}\r\n\r\n{body}\r\n"
        "------B------\r\n"
    ).encode()


LIVE_HTML = '<html><head><title>Shop</title></head><body><a href="https://shop.example.com/a">a</a>Hello there friend</body></html>'
WAYBACK_HTML = (
    '<html><head><script src="//archive.org/includes/athena.js"></script>'
    '<script>__wm.init("https://web.archive.org/web");</script>'
    '<link rel="stylesheet" href="https://web-static.archive.org/_static/css/banner-styles.css?v=1">'
    "<!-- End Wayback Rewrite JS Include -->"
    "<title>Shop</title>"
    '<link rel="icon" href="https://web.archive.org/web/20250513124358im_/https://shop.example.com/favicon.png">'
    '</head><body><!-- BEGIN WAYBACK TOOLBAR INSERT --><div id="wm-ipp-base"><a href="https://web.archive.org/web/">'
    "Wayback</a><form action=\"https://web.archive.org/web/\"></form></div><!-- END WAYBACK TOOLBAR INSERT -->"
    '<a href="https://web.archive.org/web/20250513124358/https://shop.example.com/a">a</a>'
    '<a href="/web/20250513124358/https://partner.example.org/">p</a>'
    '<img src="https://web.archive.org/Public/logo.png">'
    '<form action="https://web.archive.org/web/20250513124358/https://shop.example.com/login"></form>'
    "Hello there friend</body></html>"
    "<!--\n     FILE ARCHIVED ON 12:43:58 May 13, 2025 AND RETRIEVED FROM THE\n     INTERNET ARCHIVE ON 05:49:33 Jun 13, 2026.\n-->"
    "<!--\nplayback timings (ms):\n  captures_list: 0.344\n-->"
)


def shard(tmp_path, rows: list[dict]):
    path = tmp_path / "part-00000.parquet"
    base = {"category": "scam", "title": "Shop", "scam_type": "Cryptocurrency Investment Scam", "language": "English",
            "image_available": True, "mhtml_path": "x.mhtml", "source_row_group": 0, "source_row": 0}
    pq.write_table(pa.Table.from_pylist([{**base, **r} for r in rows], schema=LOCAL), path)
    return path


def test_a_live_snapshot_is_its_saved_html_part():
    saved, saved_on, html = parse_mhtml(mhtml("https://shop.example.com/", LIVE_HTML))

    assert saved == "https://shop.example.com/"
    assert saved_on == date(2026, 6, 13)
    assert html == LIVE_HTML
    assert wayback(saved) is None


def test_a_snapshot_without_html_has_no_page():
    data = mhtml("https://shop.example.com/", "").replace(b"Content-Type: text/html", b"Content-Type: image/png")

    assert parse_mhtml(data)[2] is None


def test_a_wayback_page_loses_the_archive_and_points_at_the_original_urls():
    captured, original = wayback(WAYBACK_URL)
    html = strip_wayback(WAYBACK_HTML, original)
    view = static_view({"sha256": "w", "url": original, "html": html, "label": "phish", "target": None, "date": None})

    assert (captured, original) == (date(2025, 5, 13), "https://shop.example.com/")
    assert "archive.org" not in html
    assert "FILE ARCHIVED ON" not in html and "playback timings" not in html and "Wayback" not in html
    assert 'href="https://shop.example.com/favicon.png"' in html
    assert 'src="https://shop.example.com/Public/logo.png"' in html
    assert view["link_domains"] == "example.com example.org"
    assert view["form_actions"] == "example.com"
    assert (view["n_scripts"], view["n_forms"], view["title"]) == (0, 1, "Shop")


def test_the_import_dates_a_wayback_page_by_its_capture_and_keeps_the_listed_url(tmp_path):
    path = shard(tmp_path, [
        {"sample_id": "scam/1", "url": "shop.example.com", "mhtml_bytes": mhtml("https://shop.example.com/", LIVE_HTML)},
        {"sample_id": "scam/2", "url": "https://shop.example.com", "mhtml_bytes": mhtml(WAYBACK_URL, WAYBACK_HTML)},
        {"sample_id": "benign/3", "category": "benign", "scam_type": None, "url": "https://a.example.com", "mhtml_bytes": None},
    ])
    rows = scamweb_task(path, {"scam/1": "train", "scam/2": "validation", "benign/3": "test"})
    (live, live_view, live_drop), (way, way_view, way_drop), (missing, missing_view, missing_drop) = rows

    assert (live["archive"], live["date"], live["url"], live["part"]) == ("live", date(2026, 6, 13), "shop.example.com", "dev")
    assert (way["archive"], way["date"], way["part"]) == ("wayback", date(2025, 5, 13), "dev")
    assert "archive.org" not in way["html"] and "archive.org" not in way_view["link_domains"]
    assert live_view["url"] == "https://shop.example.com" and live_drop is None and way_drop is None
    assert (missing["part"], missing["html"], missing_view, missing_drop) == ("heldout", None, None, "missing_archive")
    assert (live["label"], live["threat"], live["subtype"]) == ("phish", "investment", "crypto_investment")


def test_an_archive_mismatch_needs_another_domain_and_an_unlike_title():
    assert archive_mismatch("https://shop.example.com", "Crypto Shop", "https://parking.example.net/", "Parked domain")
    assert not archive_mismatch("https://shop.example.com", "Crypto Shop", "https://www.shop.example.com/x", "Parked")
    assert not archive_mismatch("https://shop.example.com", "Crypto Shop", "https://other.example.net/", "crypto shop!")
    assert not archive_mismatch("https://shop.example.com", "Crypto Shop", WAYBACK_URL, "Parked domain")
    assert archive_mismatch("https://shop.example.com", "Crypto Shop",
                            "https://web.archive.org/web/20240101000000/https://other.example.net/", "Parked domain")


@pytest.mark.parametrize("title, text, want", [
    ("ethdep.com", "This webpage was generated by the domain owner using Sedo Domain Parking.", "parked"),
    ("x.test", "This Domain Has Expired, To Renew Please Contact Your Provider", "expired"),
    ("Welcome to nginx!", "If you see this page, the nginx web server is successfully installed.", "hosting_default"),
    ("Page not found – Shop", "Sorry " * 200, "error_title"),
    ("Shop", "Our new store is coming soon.", "maintenance"),
    ("Shop", "Spring catalog coming soon. " + "Shoes and bags for every season. " * 20, None),
    ("Shop", "1 BTC = $74,500 today", None),
    ("", "", "no_text"),
    ("Crypto.com Login | Sign In To My Account", "", None),
])
def test_the_dead_page_rule(title, text, want):
    assert dead_page(title, text) == want


def bag(*keys: int) -> dict:
    return {"dom_keys": np.array(keys, np.uint32), "dom_counts": np.ones(len(keys), np.uint32)}


def page(sha: str, dataset: str, part: str, url: str) -> dict:
    return {"sha256": sha, "dataset": dataset, "part": part, "url": url}


def test_drops_follow_train_and_the_held_out_part():
    pages = pl.DataFrame([
        page("dom", "scamweb", "dev", "https://seen.example.com/"),
        page("near", "scamweb", "dev", "https://a.example.com/"),
        page("host", "scamweb", "dev", "https://www.shared.example.com/"),
        page("cross", "scamweb", "dev", "https://b.example.com/"),
        page("kept", "scamweb", "dev", "https://c.example.com/"),
        page("held_shared", "scamweb", "heldout", "https://shared.example.com/"),
        page("held_twin", "scamweb", "heldout", "https://d.example.com/"),
        page("other_dataset", "scamferret", "dev", "https://e.example.com/"),
        page("dead", "scamweb", "dev", "https://f.example.com/"),
    ])
    bags = {"dom": bag(1), "near": bag(10, 11, 12), "host": bag(20), "cross": bag(30, 31), "kept": bag(40),
            "held_shared": bag(50), "held_twin": bag(30, 31), "other_dataset": bag(30, 31), "dead": bag(10, 11, 12)}
    views = pl.DataFrame([{"sha256": s, "reg_domain": "seen.example.com" if s == "dom" else f"{s}.example.com", **b}
                          for s, b in bags.items()])
    train = pl.DataFrame([{"sha256": "t1", "reg_domain": "seen.example.com", **bag(99)},
                          {"sha256": "t2", "reg_domain": "z.example.com", **bag(10, 11, 12)}])
    dedup = deduplicate(pages, views, train)
    alone = {s: None for s in bags} | {"dead": "dead_page"}
    hand = {"kept": "hand_scam", "dom": "hand_dead"}
    drops = dict(assign_drops(pages, alone, dedup, hand).select("sha256", "drop").iter_rows())
    sims = {r["sha256"]: r for r in dedup.iter_rows(named=True)}

    assert drops == {"dom": "train_domain", "near": "train_near_dup", "host": "cross_part_host",
                     "cross": "cross_part_near_dup", "kept": "hand_scam", "held_shared": None, "held_twin": None,
                     "other_dataset": None, "dead": "dead_page"}
    assert sims["near"]["near_sha"] == "t2" and sims["near"]["near_sim"] == pytest.approx(1.0)
    assert sims["cross"]["cross_sha"] == "held_twin" and sims["cross"]["cross_sim"] == pytest.approx(1.0)
    assert sims["held_twin"]["cross_sim"] is None
    assert sims["other_dataset"]["cross_sim"] is None


@pytest.mark.parametrize("dense_bytes", [import_pages.DENSE_BYTES, 1])
def test_nearest_finds_the_closest_bag_in_any_chunk_size(monkeypatch, dense_bytes):
    monkeypatch.setattr(import_pages, "DENSE_BYTES", dense_bytes)
    queries = pl.DataFrame([{"sha256": "q0", **bag(1, 2, 3)}, {"sha256": "q1", **bag(7, 8)}])
    refs = pl.DataFrame([{"sha256": "r0", **bag(1, 2, 3)}, {"sha256": "r1", **bag(7, 9)}, {"sha256": "r2", **bag(7, 8, 100)}])
    got = nearest(queries, refs)

    assert got["sha"].to_list() == ["r0", "r2"]
    np.testing.assert_allclose(got["sim"].to_numpy(), [1.0, 2 / 6**0.5], rtol=1e-6)


@pytest.mark.parametrize("key", [key for dataset, key in SOURCES if dataset == "scamweb"])
def test_each_scamweb_source_maps_to_its_registry_row(key):
    row, view, _ = import_page("scamweb", "scam/1", "dev", key, "https://x.example.com", LIVE_HTML)
    source = SOURCES[("scamweb", key)]

    assert (row["category"], row["label"], row["threat"], row["subtype"]) == (source.category, source.label, source.threat, source.subtype)
    assert (view["threat"], view["subtype"], view["y"]) == (source.threat, source.subtype, int(source.label == "phish"))


def test_scamferret_sets_are_parts_and_stems_find_their_listed_urls(tmp_path, monkeypatch):
    monkeypatch.setattr(import_pages, "SF_DIR", tmp_path)
    for s, stem in (("dataset_training", "www.coin.example.com"), ("dataset", "solo.example.com")):
        folder = tmp_path / s / "scam_websites" / "cryptocurrency"
        (folder / "toppage_html").mkdir(parents=True)
        (folder / "groundtruth_url.txt").write_text("https://coin.example.com/\nhttp://other.example.com/x")
        (folder / "toppage_html" / f"{stem}.html.gz").write_bytes(gzip.compress(LIVE_HTML.encode("utf-8")))

    (dev, view, _), = scamferret_task("dataset_training/scam_websites/cryptocurrency")
    (held, _, _), = scamferret_task("dataset/scam_websites/cryptocurrency")

    assert (dev["part"], dev["page_id"], dev["url"]) == ("dev", "dataset_training/scam/cryptocurrency/www.coin.example.com", "https://coin.example.com/")
    assert (held["part"], held["url"], held["archive"], held["date"]) == ("heldout", "solo.example.com", "live", None)
    assert (dev["label"], dev["threat"], dev["subtype"], view["reg_domain"]) == ("phish", "investment", None, "example.com")


def test_a_page_in_a_declared_charset_decodes_by_it():
    html = '<html><head><meta charset="windows-1251"><title>Привет</title></head><body>мир</body></html>'

    assert import_pages.decode_html(html.encode("windows-1251")) == html
    assert import_pages.decode_html(html.encode("utf-8")) == html


def test_features_schema_holds_an_imported_view():
    _, view, _ = import_page("scamferret", "dataset/legitimate/investment/x", "heldout", "legitimate/investment",
                             "https://x.example.com", LIVE_HTML)

    assert pa.Table.from_pylist([view], schema=SCHEMA).num_rows == 1


def test_hand_labels_drop_scam_and_dead_pages_only(tmp_path):
    labels = tmp_path / "labels.tsv"
    labels.write_text("page_id\tverdict\tnote\na/scam\tscam\tdaily plans\na/dead\tdead\tblank\na/ok\tok\tan exchange\n"
                      "a/unclear\tunclear\tlogin only\n")

    assert import_pages.hand_drops(labels) == {import_pages.page_sha("scamferret", "a/scam"): "hand_scam",
                                                import_pages.page_sha("scamferret", "a/dead"): "hand_dead"}
