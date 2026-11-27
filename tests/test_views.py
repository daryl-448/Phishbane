import datetime
import time

import pyarrow as pa
from sklearn.utils import murmurhash3_32

from antiphish.views import SCHEMA, static_view

HTML = """<!doctype html>
<html><head>
  <title>  Sign in
     to Example </title>
  <meta http-equiv="REFRESH" content="30">
  <style>.hidden { display: none }</style>
  <script src="https://www.google-analytics.com/a.js"></script>
</head><body>
  <h1>Welcome back</h1>
  <form action="https://collect.evil-host.com/post.php">
    <input type="text" name="user"><input type="password" name="pw">
  </form>
  <form action="/login"><input TYPE="PASSWORD"><input type="hidden" name="t"></form>
  <a href="https://www.example.co.uk/help">Help</a>
  <a href="//cdn.other.org/x">CDN</a>
  <a href="mailto:x@example.org">Mail</a>
  <a href="#">Top</a>
  <a href="https://foo.github.io/">Pages</a>
  <svg><a xlink:href="https://svg.other.org/"><text>Logo</text></a></svg>
  <script>document.write("script text")</script>
  <script src="/local.js"></script>
  <noscript>Enable JavaScript</noscript>
  <iframe src="https://frame.example.net/"></iframe>
  <p>Enter   your
  password</p>
</body></html>"""


def page(url, html, label="phish", target="example"):
    return {"sha256": "ab" * 32, "url": url, "html": html, "label": label, "target": target, "date": datetime.date(2025, 9, 1)}


def test_fixture_gives_expected_counts_and_domains():
    row = static_view(page("https://login.example.co.uk/path?x=1", HTML))

    assert row["y"] == 1
    assert row["target"] == "example"
    assert row["host"] == "login.example.co.uk"
    assert row["reg_domain"] == "example.co.uk"
    assert row["title"] == "Sign in to Example"
    assert row["text"] == "Welcome back Help CDN Mail Top Pages Logo Enter your password"
    assert row["form_actions"] == "evil-host.com example.co.uk"
    assert row["link_domains"] == "example.co.uk other.org foo.github.io"
    assert row["script_domains"] == "google-analytics.com example.co.uk"
    assert row["n_forms"] == 2
    assert row["n_inputs"] == 4
    assert row["n_password_inputs"] == 2
    assert row["n_external_form_actions"] == 1
    assert row["n_links"] == 6
    assert row["external_link_fraction"] == 3 / 6
    assert row["n_scripts"] == 3
    assert row["n_iframes"] == 1
    assert row["n_meta_refresh"] == 1
    assert row["html_length"] == len(HTML)
    assert pa.Table.from_pylist([row], schema=SCHEMA).num_rows == 1


def test_base_href_resolves_relative_links_to_its_domain():
    html = '<head><base href="https://real-bank.com/"></head><body><a href="/a">a</a><form action="post.php"></form></body>'
    row = static_view(page("https://clone.test-site.com/", html))

    assert row["link_domains"] == "real-bank.com"
    assert row["external_link_fraction"] == 1.0
    assert row["n_external_form_actions"] == 1


def test_ip_host_and_empty_html():
    row = static_view(page("http://192.0.2.7:8080/login", "", label="benign", target=None))

    assert row["y"] == 0
    assert row["host"] == "192.0.2.7"
    assert row["reg_domain"] == "192.0.2.7"
    assert (row["title"], row["text"], row["link_domains"]) == ("", "", "")
    assert row["n_links"] == 0 and row["external_link_fraction"] == 0.0


def test_page_with_many_options_parses_quickly():
    options = "".join(f"<option>{i}</option>" for i in range(40_000))
    start = time.perf_counter()
    row = static_view(page("https://shop.example.com/", f"<form><select>{options}</select></form><p>Pick one</p>"))

    assert time.perf_counter() - start < 2
    assert row["n_forms"] == 1
    assert row["text"].startswith("0 1 2 3") and len(row["text"]) == 2000


def test_empty_form_action_submits_to_the_document_not_the_base():
    html = (
        '<head><base href="https://real-bank.com/"></head><body>'
        '<form></form><form action=""></form><form action="  "></form><form action="post.php"></form></body>'
    )
    row = static_view(page("https://clone.test-site.com/", html))

    assert row["form_actions"] == "test-site.com real-bank.com"
    assert row["n_external_form_actions"] == 1


def test_unicode_and_punycode_hosts_are_the_same_domain():
    html = '<a href="https://bücher.example.de/x">a</a><form action="https://www.bücher.de/login"></form>'
    row = static_view(page("https://xn--bcher-kva.de/", html))

    assert row["reg_domain"] == "xn--bcher-kva.de"
    assert row["form_actions"] == "xn--bcher-kva.de"
    assert row["n_external_form_actions"] == 0
    assert row["link_domains"] == "example.de"


def test_literal_option_text_in_title_and_textarea_is_kept():
    html = "<title>Use <OPTION> tags</title><body><textarea>a </option> b</textarea><select><option>x</option></select>"
    row = static_view(page("https://shop.example.com/", html))

    assert row["title"] == "Use <OPTION> tags"
    assert row["text"] == "a </option> b x"


def test_a_url_without_a_scheme_gets_https_and_its_domain():
    row = static_view(page("www.imdb.com/title/tt0111161/", '<a href="/chart">x</a>', label="benign"))
    assert (row["url"], row["host"], row["reg_domain"]) == ("https://www.imdb.com/title/tt0111161/", "www.imdb.com", "imdb.com")
    assert row["link_domains"] == "imdb.com" and row["external_link_fraction"] == 0.0


def test_a_url_with_a_scheme_is_kept():
    assert static_view(page("http://login.example.net/a", ""))["url"] == "http://login.example.net/a"


def test_dom_paths_count_tag_attribute_and_comment_ngrams():
    html = (
        '<!doctype html><html lang="en"><body><!-- note --><p class="a">x</p><p class="b">y</p>'
        '<select name="s"><option value="1">one</option></select></body></html>'
    )
    row = static_view(page("https://shop.example.com/", html))

    # Lexbor adds the <head>. Text nodes and the doctype give no n-grams.
    expected = {
        "html": 1, "^>html": 1, "^>^>html": 1,
        "@lang": 1, "html>@lang": 1, "^>html>@lang": 1,
        "head": 1, "html>head": 1, "^>html>head": 1,
        "body": 1, "html>body": 1, "^>html>body": 1,
        "#comment": 1, "body>#comment": 1, "html>body>#comment": 1,
        "p": 2, "body>p": 2, "html>body>p": 2,
        "@class": 2, "p>@class": 2, "body>p>@class": 2,
        "select": 1, "body>select": 1, "html>body>select": 1,
        "@name": 1, "select>@name": 1, "body>select>@name": 1,
        "option": 1, "select>option": 1, "body>select>option": 1,
        "@value": 1, "option>@value": 1, "select>option>@value": 1,
    }  # fmt: skip
    assert len(row["dom_keys"]) == len(expected)
    assert dict(zip(row["dom_keys"].tolist(), row["dom_counts"].tolist())) == {
        murmurhash3_32(ngram, positive=True): n for ngram, n in expected.items()
    }
    assert pa.Table.from_pylist([row], schema=SCHEMA).num_rows == 1


def test_a_phreshphish_page_gets_its_threat_from_its_label():
    phish = static_view(page("https://login.example.com/", "<title>Sign in</title>"))
    benign = static_view(page("https://example.com/", "<title>Home</title>", label="benign", target=None))

    assert (phish["threat"], phish["subtype"]) == ("unknown", None)
    assert (benign["threat"], benign["subtype"]) == ("none", None)


def test_an_imported_page_keeps_its_threat_and_subtype():
    row = static_view(page("https://x-trade.example/", "<p>Invest</p>", target=None) | {"threat": "investment", "subtype": "romance"})

    assert (row["y"], row["threat"], row["subtype"]) == (1, "investment", "romance")
    assert pa.Table.from_pylist([row], schema=SCHEMA).num_rows == 1


def test_a_threat_that_contradicts_the_label_is_refused():
    for label, threat in (("benign", "investment"), ("phish", "none"), ("phish", "scam")):
        try:
            static_view(page("https://example.com/", "", label=label) | {"threat": threat})
        except ValueError:
            continue
        raise AssertionError(f"{label} with threat {threat} was accepted")


def test_crypto_follows_the_frozen_rule():
    by_target = static_view(page("https://trezor-start.example/", "<p>Welcome</p>", target="Trezor"))
    by_text = static_view(page("https://news.example/", "<p>Bitcoin and Ethereum prices</p>", label="benign", target=None))
    benign_target = static_view(page("https://trezor.io/", "<p>Welcome</p>", label="benign", target="trezor"))
    plain = static_view(page("https://shop.example/", "<p>Buy shoes</p>", label="benign", target=None))

    assert by_target["crypto"] and by_text["crypto"]
    assert not benign_target["crypto"] and not plain["crypto"]
