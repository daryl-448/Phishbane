import gzip
import random
from datetime import datetime, timedelta, timezone

import json

import pytest

from livecapture.feeds import derive, home_order, links_of, parse_feed, parse_urlscan, save_snapshot, tranco_sites


def test_parse_feed_keeps_web_urls_once():
    text = "\n".join([
        "  https://a.test/login  ",
        "",
        "http://b.test/x?y=1",
        "https://a.test/login",
        "ftp://c.test/file",
        "javascript:alert(1)",
        "not a url",
        "# comment",
        "https://",
        "http://d.test/has space",
        "hxxp://e.test/",
    ])
    assert parse_feed(text) == ["https://a.test/login", "http://b.test/x?y=1"]


def test_snapshot_written_only_when_content_changes(tmp_path):
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=timezone.utc)
    assert save_snapshot(tmp_path, b"a\n", t0).name == "20261121T120000Z.txt.gz"
    assert save_snapshot(tmp_path, b"a\n", t0 + timedelta(minutes=5)) is None
    changed = save_snapshot(tmp_path, b"a\nb\n", t0 + timedelta(minutes=10))
    assert gzip.decompress(changed.read_bytes()) == b"a\nb\n"
    assert len(list(tmp_path.iterdir())) == 2


def test_tranco_sample_is_seeded_and_capped(tmp_path):
    path = tmp_path / "GQ9JK.csv"
    path.write_text("".join(f"{r},site{r}.test\n" for r in range(1, 100_011)))
    sites = tranco_sites(path)
    assert len(sites) == 100_000 and sites[-1] == (100_000, "site100000.test")
    order = home_order(sites)
    assert order == home_order(list(reversed(sites)))
    assert sorted(order) == sorted(sites) and order[:3] != sites[:3]


HOME = """<html><head><base href="/en/"></head><body>
<a href="#top">Top</a>
<a href="/">Home</a>
<a href="mailto:x@shop.co.uk">Mail</a>
<a href="javascript:void(0)">JS</a>
<a href="https://other.co.uk/sign-in">Sign in elsewhere</a>
<a href="report.pdf">Annual report</a>
<a href="products/42">Product</a>
<a href="https://help.shop.co.uk/faq">Help</a>
<a href="https://www.shop.co.uk/account/login?next=/">Log in</a>
</body></html>"""


def test_links_resolve_against_base():
    links = links_of(HOME, "https://www.shop.co.uk/")
    assert ("https://www.shop.co.uk/en/products/42", "Product") in links
    assert ("https://www.shop.co.uk/en/report.pdf", "Annual report") in links


def test_derive_same_site_deep_login_and_notfound():
    links = links_of(HOME, "https://www.shop.co.uk/")
    kinds = {}
    for seed in range(20):
        for kind, url in derive("https://shop.co.uk/", "https://www.shop.co.uk/", links, random.Random(seed)):
            kinds.setdefault(kind, set()).add(url)
    assert kinds["login"] == {"https://www.shop.co.uk/account/login?next=/"}
    assert kinds["deep"] == {"https://www.shop.co.uk/en/products/42", "https://help.shop.co.uk/faq"}
    assert all(u.startswith("https://www.shop.co.uk/") and len(u.rsplit("/", 1)[1]) == 16 for u in kinds["notfound"])
    assert len(kinds["notfound"]) == 20


def test_derive_is_a_function_of_its_inputs():
    links = links_of(HOME, "https://www.shop.co.uk/")
    run = lambda: derive("https://shop.co.uk/", "https://www.shop.co.uk/", links, random.Random("home-id"))
    assert run() == run()


def test_derive_without_links_gives_only_notfound():
    out = derive("https://a.test/", "https://a.test/", [], random.Random(0))
    assert [k for k, _ in out] == ["notfound"]


def test_parse_urlscan_keeps_each_submitted_web_url_once():
    results = [
        {"task": {"url": "https://a.test/login", "time": "2026-11-21T08:19:13Z"}, "page": {"url": "https://a.test/next"}},
        {"task": {"url": "javascript:alert(1)"}},
        {"task": {"url": "https://a.test/login"}},
        {"task": {}},
        {"page": {"url": "https://no-task.test/"}},
        "junk",
        {"task": {"url": "http://b.test/x?y=1"}},
    ]
    assert parse_urlscan(json.dumps({"results": results, "total": 7})) == ["https://a.test/login", "http://b.test/x?y=1"]


def test_parse_urlscan_rejects_an_error_body():
    with pytest.raises(KeyError):
        parse_urlscan(json.dumps({"message": "rate limited", "status": 429}))
