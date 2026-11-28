import gzip
import json
import logging
import random
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from livecapture.feeds import (
    BENIGN_LISTS, PHISH_FEEDS, Home, by_site, derive, download_coingecko, fetch, home_order, links_of, load_homes,
    parse_domains, parse_feed, parse_tranco, save_snapshot,
)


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


def test_tranco_sample_is_seeded_and_capped():
    sites = parse_tranco("".join(f"{r},site{r}.test\n" for r in range(1, 100_011)))
    assert len(sites) == 100_000 and sites[-1] == Home("https://site100000.test/", 100_000)
    order = home_order(sites, "GQ9JK")
    assert order == home_order(list(reversed(sites)), "GQ9JK")
    assert sorted(order, key=lambda h: h.rank) == sites and order[:3] != sites[:3]
    assert home_order(sites, "defillama") != order
    # U4's walk of ranks 1 to 100, from the protocol version 1 code at 6b7feb2. A C5 run continues it.
    assert [h.rank for h in home_order(sites[:100], "GQ9JK")[:5]] == [48, 10, 84, 89, 41]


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



def test_parse_domains_gives_each_root_once():
    text = "sample-38.test\n\n  sample-39.test \nbad domain\nsample-38.test\n"
    assert parse_domains(text) == ["https://sample-38.test/", "https://sample-39.test/"]


def test_metamask_gives_the_root_of_each_blacklist_domain():
    config = json.dumps({
        "version": 2, "tolerance": 1, "fuzzylist": ["metamask.io"], "whitelist": ["metamask.com"],
        "blacklist": ["sample-40.test", "sample-41.test", "sample-40.test"],
    })
    assert PHISH_FEEDS["metamask"].parse(config) == ["https://sample-40.test/", "https://sample-41.test/"]


def test_seal_lists_give_domain_roots_and_full_urls():
    assert PHISH_FEEDS["seal_domain"].parse("192.0.2.86\nphantom-wallet.test\n") == [
        "https://192.0.2.86/", "https://phantom-wallet.test/",
    ]
    url = "https://hosted.example/sample/subpage/home"
    assert PHISH_FEEDS["seal_url"].parse(f"{url}\n") == [url]


def test_phishdestroy_takes_only_what_the_primary_list_added():
    hotlist = json.dumps({
        "generated_at": "2026-11-28T10:38:26+00:00", "window_start": "2026-11-27T00:00:00+00:00",
        "journal_days": ["2026-11-27", "2026-11-28"],
        "primary": {"added": ["sample-42.test", "sample-43.test"], "removed": ["gone.test"]},
        "community": {"added": ["community.test"], "removed": []},
    })
    assert PHISH_FEEDS["phishdestroy"].parse(hotlist) == ["https://sample-42.test/", "https://sample-43.test/"]


NCASP = "\n".join([
    "﻿ae_competentAuthority,ae_homeMemberState,ae_lei_name,ae_lei,ae_lei_cou_code,ae_commercial_name,ae_website,ae_infrigment",
    "FSMA,BE,Bank Bit,,BE,Bank Bit,sample-44.test,No",
    "CONSOB,IT,Dobibo,,IT,Dobibo,https://sample-45.test|https://sample-46.test,No",
    'CONSOB,IT,"Fameex, Ltd",,IT,Fameex,https://sample-47.test/app |https://sample-45.test,No',
    "CONSOB,IT,Nameless,,IT,Nameless,,No",
    "CONSOB,IT,Placeholder,,IT,Placeholder,N/A | - | None,No",
    "CONSOB,IT,Mail,,IT,Mail,info@example.com | mailto:info@example.com,No",
    "CONSOB,IT,Short",
])


def test_ncasp_gives_every_site_with_a_scheme():
    assert PHISH_FEEDS["esma_ncasp"].parse(NCASP) == [
        "https://sample-44.test/", "https://sample-45.test/", "https://sample-46.test/", "https://sample-47.test/app",
    ]
    assert not PHISH_FEEDS["esma_ncasp"].new_only


CASPS = "\n".join([
    "﻿ae_competentAuthority,ae_homeMemberState,ae_lei_name,ae_lei,ae_lei_cou_code,ae_commercial_name,ae_address,"
    "ae_website,ae_website_platform",
    'FMA,AT,Bitpanda GmbH,X,AT,Bitpanda,"Example Street 1, Vienna",https://www.bitpanda.com,',
    "BaFin,DE,Commerzbank AG,X,DE,Commerzbank,,https://www.commerzbank.de,",
    "BaFin,DE,Some AG,X,DE,Kreissparkasse Koeln,,https://www.ksk-koeln.de,",
    "FMA,AT,RAIFFEISEN Landesbank,X,AT,RLB,,https://www.rlb.at,",
    "BaFin,DE,Volksbank eG,X,DE,VB,,https://www.vb.de,",
    "CySEC,CY,eToro (Europe) Ltd,X,CY,eToro,,www.etoro.com ,https://www.etoro.com/trading \xa0",
    "AMF,FR,Coinhouse,X,FR,Coinhouse,,https://www.coinhouse.com/ | http://app.coinhouse.com/,",
    "CNB,CZ,Anycoin,X,CZ,Anycoin,,www.anycoin.cz;  www.dase.com,",
    'AFM,NL,Perpetuals,X,NL,Perpetuals,,"https://mtf.perpetuals.com/, http://eu.barriers.com/",',
    "AFM,NL,Short Ltd,X,NL,Short,,https://short.example",
])


def test_casps_drops_banks_and_trims_sites():
    homes = BENIGN_LISTS["esma_casps"].parse(CASPS)
    assert [h.url for h in homes] == [
        "https://www.bitpanda.com/", "https://www.etoro.com/", "https://www.etoro.com/trading",
        "https://www.coinhouse.com/", "http://app.coinhouse.com/", "https://www.anycoin.cz/", "https://www.dase.com/",
        "https://mtf.perpetuals.com/", "http://eu.barriers.com/", "https://short.example/",
    ]
    assert all(h.rank is None for h in homes)


def test_defillama_skips_blank_urls():
    protocols = json.dumps([
        {"name": "Binance CEX", "url": "https://www.binance.com"},
        {"name": "Lido", "url": "https://lido.fi/"},
        {"name": "Comma", "url": "https://comma.example/a,b"},
        {"name": "Blank", "url": " "},
        {"name": "Empty", "url": ""},
        {"name": "Missing"},
        {"name": "Null", "url": None},
    ])
    assert BENIGN_LISTS["defillama"].parse(protocols) == [
        Home("https://www.binance.com/"), Home("https://lido.fi/"), Home("https://comma.example/a,b"),
    ]


def test_coingecko_reads_pages_until_an_empty_one():
    pages = {
        1: [{"id": "gdax", "name": "Coinbase", "url": "https://www.coinbase.com/", "trust_score": 10}],
        2: [{"id": "okex", "url": "https://www.okx.com"}, {"id": "none", "url": ""}],
        3: [],
    }
    asked, waits = [], []

    def get(url, timeout=30):
        asked.append(url)
        return json.dumps(pages[int(url.rsplit("page=", 1)[1])]).encode()

    saved = download_coingecko(get, wait=waits.append)
    assert [u.rsplit("=", 1)[1] for u in asked] == ["1", "2", "3"] and len(waits) == 2 and all(w > 0 for w in waits)
    assert "trust_score" not in saved.decode()
    assert BENIGN_LISTS["coingecko"].parse(saved.decode()) == [Home("https://www.coinbase.com/"), Home("https://www.okx.com/")]


def test_a_benign_list_downloads_once_and_is_reused(tmp_path):
    calls = []

    def get(url, timeout=30):
        calls.append(url)
        return json.dumps([{"url": "https://lido.fi/"}]).encode()

    folder = tmp_path / "feeds" / "defillama"
    assert load_homes(folder, BENIGN_LISTS["defillama"], get) == [Home("https://lido.fi/")]
    assert load_homes(folder, BENIGN_LISTS["defillama"], get) == [Home("https://lido.fi/")]
    assert calls == ["https://api.llama.fi/protocols"] and [p.name for p in folder.iterdir()] == ["protocols.json"]


def test_a_download_without_homepages_is_not_kept(tmp_path):
    bodies = [b"<html>Too many requests</html>", b"[]", json.dumps([{"url": "https://lido.fi/"}]).encode()]
    folder = tmp_path / "feeds" / "defillama"
    for _ in range(2):
        with pytest.raises(ValueError):
            load_homes(folder, BENIGN_LISTS["defillama"], lambda url, timeout=30: bodies.pop(0))
        assert not (folder / "protocols.json").exists()
    assert load_homes(folder, BENIGN_LISTS["defillama"], lambda url, timeout=30: bodies.pop(0)) == [Home("https://lido.fi/")]
    assert (folder / "protocols.json").exists()


def test_by_site_keeps_one_home_per_registered_domain_not_yet_held():
    homes = [Home("https://app.uniswap.org/"), Home("https://uniswap.org/"), Home("https://lido.fi/"), Home("https://aave.com/")]
    assert by_site(homes, set()) == [Home("https://app.uniswap.org/"), Home("https://lido.fi/"), Home("https://aave.com/")]
    assert by_site(homes, {"lido.fi"}) == [Home("https://app.uniswap.org/"), Home("https://aave.com/")]


@pytest.fixture
def echo_server():
    class Echo(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0)).decode()
            out = json.dumps({"method": self.command, "path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(out.encode())

        do_GET = do_POST = answer

    server = ThreadingHTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_fetch_gets_or_posts_with_its_user_agent(echo_server):
    got = json.loads(fetch(f"{echo_server}/feed.txt"))
    assert (got["method"], got["path"], got["headers"]["user-agent"]) == ("GET", "/feed.txt", "livecapture/0.1")
    posted = json.loads(fetch(f"{echo_server}/api", data=b'{"a": 1}', headers={"X-API-KEY": "fake-key"}))
    assert (posted["method"], posted["body"], posted["headers"]["x-api-key"]) == ("POST", '{"a": 1}', "fake-key")
    assert posted["headers"]["user-agent"] == "livecapture/0.1"


@pytest.fixture
def redirect_server(echo_server):
    """A server that answers 302 to the echo server, and the headers of each request it got."""
    seen = []

    class Redirect(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self):
            seen.append({k.lower(): v for k, v in self.headers.items()})
            self.rfile.read(int(self.headers.get("content-length") or 0))
            self.send_response(302)
            self.send_header("Location", f"{echo_server}/moved")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = answer

    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()


def test_fetch_sends_the_callers_headers_to_the_url_and_not_across_a_redirect(redirect_server):
    url, first = redirect_server
    headers = {"X-API-KEY": "fake-key", "Content-Type": "application/json"}
    moved = json.loads(fetch(f"{url}/api", data=b'{"a": 1}', headers=headers))
    assert [(h["x-api-key"], h["content-type"], h["user-agent"]) for h in first] == [("fake-key", "application/json", "livecapture/0.1")]
    assert moved["path"] == "/moved" and moved["headers"]["user-agent"] == "livecapture/0.1"
    assert "x-api-key" not in moved["headers"]


@pytest.fixture
def trickle_server():
    """A server whose body at `/<n>` is n bytes sent one every 20 ms, far inside any socket timeout."""

    class Trickle(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            n = int(self.path.strip("/"))
            self.send_response(200)
            self.send_header("Content-Length", str(n))
            self.end_headers()
            try:
                for _ in range(n):
                    self.wfile.write(b"x")
                    time.sleep(0.02)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Trickle)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_fetch_fails_once_the_whole_call_runs_past_its_deadline(trickle_server):
    assert fetch(f"{trickle_server}/5", timeout=5, deadline=5) == b"xxxxx"
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        fetch(f"{trickle_server}/500", timeout=5, deadline=0.5)
    # The whole body would take 10 s.
    assert time.monotonic() - started < 3


CHAINPATROL_NOW = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)


def chainpatrol_asset(id, type, content, blocked_at, **fields):
    return {"id": id, "content": content, "type": type, "status": "BLOCKED", "watchStatus": "ENABLED",
            "livenessStatus": "ALIVE", "blockedAt": blocked_at, "updatedAt": "2026-11-28T06:36:53.888Z", **fields}


def test_chainpatrol_download_sweeps_both_types_page_by_page_and_keeps_two_days_of_blocks():
    pages = {
        ("URL", None): ([
            chainpatrol_asset(1, "URL", "sample-48.test", "2026-11-28T11:59:00.000Z"),
            chainpatrol_asset(2, "URL", "old.test", "2023-11-01T21:34:16.696Z", livenessStatus="DEAD"),
        ], "53876"),
        ("URL", "53876"): ([
            chainpatrol_asset(3, "URL", "edge.test", "2026-11-26T12:00:00.000Z"),
            chainpatrol_asset(4, "URL", "late.test", "2026-11-26T11:59:59.999Z"),
        ], None),
        ("PAGE", None): ([
            chainpatrol_asset(5, "PAGE", "sites.google.com/view/x/home", "2026-11-27T00:00:00.000Z"),
            # Blocked during the sweep, or by a clock a little ahead of the crawler's.
            chainpatrol_asset(6, "PAGE", "drain.test/claim", "2026-11-28T12:00:01.000Z"),
        ], None),
    }
    asked, waits = [], []

    def get(url, data=None, headers=None, timeout=30, deadline=300):
        body = json.loads(data)
        asked.append((url, body, headers))
        assets, cursor = pages[(body["type"], body.get("next_page"))]
        return json.dumps({"assets": assets, "next_page": cursor}).encode()

    saved = PHISH_FEEDS["chainpatrol"].download(get, key="fake-key", now=CHAINPATROL_NOW, wait=waits.append)
    # Two days by blockedAt, asked for with one more day on each side.
    window = {"status": "BLOCKED", "startDate": "2026-11-25", "endDate": "2026-11-29", "per_page": 1000}
    assert [(url, body) for url, body, _ in asked] == [
        ("https://app.chainpatrol.io/api/v2/asset/list", window | {"type": "URL"}),
        ("https://app.chainpatrol.io/api/v2/asset/list", window | {"type": "URL", "next_page": "53876"}),
        ("https://app.chainpatrol.io/api/v2/asset/list", window | {"type": "PAGE"}),
    ]
    assert all(headers == {"X-API-KEY": "fake-key", "Content-Type": "application/json"} for _, _, headers in asked)
    assert not any("fake-key" in url + json.dumps(body) for url, body, _ in asked)
    assert waits == [0.25, 0.25]
    assert "fake-key" not in saved.decode()
    assert json.loads(saved) == [
        {"id": 1, "type": "URL", "content": "sample-48.test", "blockedAt": "2026-11-28T11:59:00.000Z", "livenessStatus": "ALIVE"},
        {"id": 3, "type": "URL", "content": "edge.test", "blockedAt": "2026-11-26T12:00:00.000Z", "livenessStatus": "ALIVE"},
        {"id": 5, "type": "PAGE", "content": "sites.google.com/view/x/home", "blockedAt": "2026-11-27T00:00:00.000Z",
         "livenessStatus": "ALIVE"},
        {"id": 6, "type": "PAGE", "content": "drain.test/claim", "blockedAt": "2026-11-28T12:00:01.000Z",
         "livenessStatus": "ALIVE"},
    ]


def test_chainpatrol_dates_are_utc_days():
    bodies = []

    def get(url, data=None, headers=None, timeout=30, deadline=300):
        bodies.append(json.loads(data))
        return json.dumps({"assets": [], "next_page": None}).encode()

    evening = datetime(2026, 11, 28, 23, 30, tzinfo=timezone(timedelta(hours=-5)))
    PHISH_FEEDS["chainpatrol"].download(get, key="fake-key", now=evening, wait=lambda s: None)
    assert {(b["startDate"], b["endDate"]) for b in bodies} == {("2026-11-26", "2026-11-30")}


def test_chainpatrol_logs_the_pages_and_assets_of_each_type_on_each_sweep(caplog):
    pages = {
        ("URL", None): ([chainpatrol_asset(1, "URL", "a.test", "2026-11-28T11:00:00.000Z"),
                         chainpatrol_asset(2, "URL", "old.test", "2023-11-01T21:34:16.696Z")], "p2"),
        ("URL", "p2"): ([chainpatrol_asset(3, "URL", "b.test", "2026-11-28T11:00:00.000Z")], "p3"),
        ("URL", "p3"): ([], None),
        ("PAGE", None): ([chainpatrol_asset(4, "PAGE", "c.test/claim", "2026-11-28T11:00:00.000Z")], None),
    }

    def get(url, data=None, headers=None, timeout=30, deadline=300):
        body = json.loads(data)
        assets, cursor = pages[(body["type"], body.get("next_page"))]
        return json.dumps({"assets": assets, "next_page": cursor}).encode()

    with caplog.at_level(logging.INFO, logger="livecapture"):
        PHISH_FEEDS["chainpatrol"].download(get, key="fake-key", now=CHAINPATROL_NOW, wait=lambda s: None)
    assert [(r.name, r.levelno, r.getMessage()) for r in caplog.records] == [
        ("livecapture", logging.INFO, "chainpatrol URL sweep: pages 3, assets 3"),
        ("livecapture", logging.INFO, "chainpatrol PAGE sweep: pages 1, assets 1"),
    ]


def test_chainpatrol_download_stops_on_a_repeated_cursor():
    def get(url, data=None, headers=None, timeout=30, deadline=300):
        return json.dumps({"assets": [], "next_page": "7"}).encode()

    with pytest.raises(ValueError):
        PHISH_FEEDS["chainpatrol"].download(get, key="fake-key", now=CHAINPATROL_NOW, wait=lambda s: None)


def endless_pages():
    """A get whose every answer names a new next page, and the bodies it was sent."""
    asked = []

    def get(url, data=None, headers=None, timeout=30, deadline=300):
        asked.append(json.loads(data))
        assert len(asked) <= 60, "the sweep did not stop"
        return json.dumps({"assets": [], "next_page": str(len(asked))}).encode()

    return get, asked


def test_chainpatrol_download_fails_after_50_pages_of_one_type():
    get, asked = endless_pages()
    with pytest.raises(ValueError):
        PHISH_FEEDS["chainpatrol"].download(get, key="fake-key", now=CHAINPATROL_NOW, wait=lambda s: None)
    assert len(asked) == 50 and {b["type"] for b in asked} == {"URL"}


def test_chainpatrol_download_fails_once_the_sweep_has_run_120_s_before_a_request():
    get, asked = endless_pages()
    now = [0.0]

    def wait(s):
        now[0] += 41  # answers are instant, and each wait takes 41 s

    with pytest.raises(TimeoutError):
        PHISH_FEEDS["chainpatrol"].download(get, key="fake-key", now=CHAINPATROL_NOW, wait=wait, clock=lambda: now[0])
    assert len(asked) == 3


def test_chainpatrol_bounds_each_request_by_the_sweeps_time_left_and_fails_on_a_slow_last_page():
    now, asked = [0.0], []

    def get(url, data=None, headers=None, timeout=30, deadline=300):
        kind = json.loads(data)["type"]
        asked.append((kind, timeout, deadline))
        # Four URL pages of 25 s each, then one PAGE page that ends a second past the sweep's 120 s.
        now[0] += 25 if kind == "URL" else 21
        cursor = str(len(asked)) if kind == "URL" and len(asked) < 4 else None
        return json.dumps({"assets": [], "next_page": cursor}).encode()

    with pytest.raises(TimeoutError):
        PHISH_FEEDS["chainpatrol"].download(get, key="fake-key", now=CHAINPATROL_NOW, wait=lambda s: None, clock=lambda: now[0])
    assert asked == [("URL", 30, 30)] * 4 + [("PAGE", 20, 20)]


def test_chainpatrol_download_fails_on_a_page_without_next_page():
    def get(url, data=None, headers=None, timeout=30, deadline=300):
        return json.dumps({"assets": []}).encode()

    with pytest.raises(KeyError):
        PHISH_FEEDS["chainpatrol"].download(get, key="fake-key", now=CHAINPATROL_NOW, wait=lambda s: None)


def test_chainpatrol_gives_each_site_and_page_once_without_listing_pages():
    saved = json.dumps([
        {"id": 1, "type": "URL", "content": "sample-48.test"},
        {"id": 2, "type": "PAGE", "content": "hosted.example/view/sample/home"},
        {"id": 3, "type": "PAGE", "content": "www.oklink.com/ethereum/address/0x00000000000000000000000000000000000000aa"},
        {"id": 4, "type": "PAGE", "content": "eth.blockscout.com/address/0xaa"},
        {"id": 5, "type": "PAGE", "content": "play.google.com/store/apps/details?id=com.fake.wallet"},
        {"id": 6, "type": "PAGE", "content": "apps.apple.com/us/app/fake-wallet/id1"},
        {"id": 7, "type": "PAGE", "content": "apkpure.net/fake-wallet/com.fake.wallet"},
        {"id": 8, "type": "PAGE", "content": "docs.google.com/forms/d/e/x/viewform"},
        {"id": 9, "type": "TWITTER", "content": "x.com/fake_support"},
        {"id": 10, "type": "URL", "content": "sample-48.test"},
        {"id": 11, "type": "PAGE", "content": "evil.test/login?next=https://metamask.io/"},
        {"id": 12, "type": "URL", "content": "*.evil.test"},
        {"id": 13, "type": "PAGE", "content": "https://drain.test/claim"},
        {"id": 14, "type": "URL", "content": "etherscan.io"},
        {"id": 15, "type": "PAGE", "content": "fake-wallet.download.it/android"},
        {"id": 16, "type": "PAGE", "content": "www.memuplay.com/download-en-com.fake.wallet-on-pc.html"},
    ])
    assert PHISH_FEEDS["chainpatrol"].parse(saved) == [
        "https://sample-48.test/", "https://hosted.example/view/sample/home",
        "https://docs.google.com/forms/d/e/x/viewform", "https://evil.test/login?next=https://metamask.io/",
        "https://drain.test/claim",
    ]
    assert not PHISH_FEEDS["chainpatrol"].new_only and list(PHISH_FEEDS)[-1] == "chainpatrol"


def test_chainpatrol_drops_a_page_whose_host_is_a_pattern_and_reads_a_scheme_in_any_case():
    saved = json.dumps([
        {"id": 1, "type": "PAGE", "content": "*.evil.test/claim"},
        {"id": 2, "type": "PAGE", "content": "HTTPS://evil.test/claim"},
        {"id": 3, "type": "PAGE", "content": "Http://plain.test/x"},
    ])
    assert PHISH_FEEDS["chainpatrol"].parse(saved) == ["https://evil.test/claim", "http://plain.test/x"]


def test_chainpatrol_skips_a_listing_host_written_with_a_trailing_dot():
    saved = json.dumps([
        {"id": 1, "type": "PAGE", "content": "play.google.com./store/apps/details?id=com.fake.wallet"},
        {"id": 2, "type": "PAGE", "content": "https://apps.apple.com./us/app/fake-wallet/id1"},
        {"id": 3, "type": "PAGE", "content": "etherscan.io./address/0xaa"},
        {"id": 4, "type": "PAGE", "content": "drain.test./claim"},
    ])
    assert PHISH_FEEDS["chainpatrol"].parse(saved) == ["https://drain.test./claim"]


def test_chainpatrol_lowercases_each_host_and_reads_a_url_asset_with_one_trailing_dot():
    saved = json.dumps([
        {"id": 1, "type": "URL", "content": "Evil.test"},
        {"id": 2, "type": "URL", "content": "evil.test"},
        {"id": 3, "type": "PAGE", "content": "Drain.Test/Claim"},
        {"id": 4, "type": "PAGE", "content": "HTTPS://DRAIN.test/Claim"},
        {"id": 5, "type": "URL", "content": "Dot.test."},
        {"id": 6, "type": "URL", "content": "two.test.."},
        {"id": 7, "type": "URL", "content": "Etherscan.IO."},
    ])
    assert PHISH_FEEDS["chainpatrol"].parse(saved) == ["https://evil.test/", "https://drain.test/Claim", "https://dot.test./"]


def test_chainpatrol_skips_extension_stores_and_trackers_by_host_and_keeps_other_hosts_on_their_domains():
    listings = [
        "chromewebstore.google.com/detail/fake-wallet/abc", "chrome.google.com/webstore/detail/fake-wallet/abc",
        "addons.mozilla.org/en-US/firefox/addon/fake-wallet/", "microsoftedge.microsoft.com/addons/detail/fake/abc",
        "itunes.apple.com/us/app/fake-wallet/id1", "explorer.solana.com/address/S", "dexscreener.com/solana/S",
        "io.dexscreener.com/token/S", "debank.com/profile/0xaa", "testflight.apple.com/join/AbCdEf12",
        "apps.microsoft.com/detail/9nblggh4", "apkcombo.com/fake-wallet/com.fake.wallet/", "wallet.en.aptoide.com/app",
        "fake-wallet.en.softonic.com/android",
    ]
    kept = [
        "sites.google.com/view/claim/home", "docs.google.com/forms/d/e/x/viewform", "solana.com/claim",
        "support.apple.com/claim", "learn.microsoft.com/claim",
    ]
    saved = json.dumps([{"id": i, "type": "PAGE", "content": c} for i, c in enumerate(listings + kept)])
    assert PHISH_FEEDS["chainpatrol"].parse(saved) == [f"https://{c}" for c in kept]
