"""The extension's JavaScript against the Python it ports (docs/PLAN.md, U6). Needs `scripts/export_extension.py`."""

import json
import random
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.utils import murmurhash3_32

from antiphish import views

MODEL = Path(__file__).resolve().parent.parent / "extension" / "model"
pytestmark = pytest.mark.skipif(not (MODEL / "suffixes.json").exists(), reason="run scripts/export_extension.py")

ALPHABET = "abcXYZ019 _-./:@%\t\n 　éßİΣ中文\U0001f600​﻿́"


def strings(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 24))) for _ in range(n)]


def js(page, module: str, body: str, arg=None):
    return page.evaluate(f"async (arg) => {{ const m = await import('/src/{module}.js'); {body} }}", arg)


@pytest.fixture(scope="module")
def suffixes(ext_page):
    ext_page.evaluate("async () => { const d = await import('/src/domains.js');"
                      " d.loadSuffixes(await (await fetch('/model/suffixes.json')).json()); }")
    return ext_page


def test_murmur3_is_sklearns(ext_page):
    words = strings(500, 1)
    got = js(ext_page, "hashing", "return arg.map((s) => [m.murmur3(s), m.murmur3Positive(s)]);", words)
    assert got == [[murmurhash3_32(s), murmurhash3_32(s, positive=True)] for s in words]


@pytest.mark.parametrize("vectorizer", [
    HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=1 << 20),
    HashingVectorizer(n_features=1 << 20),
    HashingVectorizer(token_pattern=r"\S+", lowercase=False, n_features=1 << 18),
])
def test_hashing_rows_are_sklearns(ext_page, vectorizer):
    docs = strings(300, 2) + ["Sign in to your ACCOUNT", "paypal.com  login.microsoftonline.com", ""]
    kind = "char" if vectorizer.analyzer == "char" else ("word" if vectorizer.lowercase else "space")
    got = js(ext_page, "hashing", """
        const tok = {char: (s) => m.charNgrams(s, 3, 5), word: m.words, space: m.spaceTokens}[arg.kind];
        return arg.docs.map((d) => [...m.hashRow(tok(d), arg.n)].sort((a, b) => a[0] - b[0]));
    """, {"docs": docs, "kind": kind, "n": vectorizer.n_features})
    x = vectorizer.transform(docs)
    for i, row in enumerate(got):
        want = x.getrow(i)
        assert [c for c, _ in row] == sorted(want.indices.tolist()), docs[i]
        assert np.allclose([v for _, v in row], want.toarray()[0, [c for c, _ in row]])


URLS = [
    "https://ExAmple.COM:8080/x", "http://[::1]/", "https://user:pw@Host.com", "https://exa mple.com",
    "http://bücher.de/", "https://a.b.c./", "http://1.2.3.4/", "javascript:alert(1)", "https://%41.com/",
    "www.imdb.com/title/tt1", "//cdn.example.co.uk/a.js", "https://foo.github.io/x", "https://a.b.pages.dev",
    "https://x.city.kawasaki.jp", "https://www.city.kawasaki.jp", "https://shop.公司.cn",
    "https://xn--bcher-kva.de", "http://localhost:3000", "https://login.microsoftonline.com/common",
    "https://evil.com\\@good.com", "HTTPS://WWW.PAYPAL.COM.evil.tk/", "https://foo.bar.ck", "https://www.ck",
]


def test_hosts_and_registered_domains_are_pythons(suffixes):
    got = js(suffixes, "domains", "return arg.map((u) => { const url = m.pageUrl(u), h = m.urlHost(url);"
                                  " return [url, h, h ? m.regDomain(h) : '']; });", URLS)
    for u, (url, host, domain) in zip(URLS, got):
        assert url == views.page_url(u)
        assert host == views.url_host(url), u
        assert domain == (views.reg_domain(host) if host else ""), u


def test_link_domains_are_pythons(suffixes):
    hrefs = ["/a", "#top", "mailto:x@y.z", "//cdn.jsdelivr.net/x", " https://Docs.Google.com/a ", "data:,x",
             "http:\\\\evil.com", "tel:123", "https://sub.example.co.uk/"]
    got = js(suffixes, "domains", "return arg.map((h) => m.linkDomain(h, 'base.com'));", hrefs)
    assert got == [views.link_domain(h, "base.com") for h in hrefs]


def test_static_view_is_pythons(suffixes):
    html = """<!doctype html><html><head><title> Sign  in – Bank </title><base href="https://cdn.x.com/">
    <meta http-equiv=" Refresh " content="0"><script src="/a.js"></script><script>var x</script></head>
    <body><form action=""><input type=PASSWORD><input></form><form action="https://evil.tk/p"></form>
    <a href="/r">r</a><a href="https://y.org">y</a><a href="mailto:z">z</a><template><b>hidden</b></template>
    <noscript><input></noscript><iframe src="/f"></iframe>  tail text <style>.c{}</style></body></html>"""
    url = "https://login.bank.example.com/p"
    got = js(suffixes, "view", "return m.viewOfHtml(arg.url, arg.html);", {"url": url, "html": html})
    want = views.static_view({"sha256": "x", "url": url, "html": html, "label": "benign", "target": None, "date": None})
    for k, v in got.items():
        assert v == pytest.approx(want[k]) if isinstance(v, float) else v == want[k], k


def test_trees_are_sklearns(ext_page):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 5))
    x[rng.random(x.shape) < 0.1] = np.nan
    y = (np.nan_to_num(x[:, 0]) + rng.normal(scale=0.5, size=400) > 0).astype(int)
    model = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(x, y)
    trees = [{k: v for k, v in [
        ("feature", p.nodes["feature_idx"].tolist()), ("threshold", p.nodes["num_threshold"].tolist()),
        ("missing_left", p.nodes["missing_go_to_left"].tolist()), ("left", p.nodes["left"].tolist()),
        ("right", p.nodes["right"].tolist()), ("leaf", p.nodes["is_leaf"].tolist()), ("value", p.nodes["value"].tolist())]}
        for (p,) in model._predictors]
    spec = {"columns": list("abcde"), "baseline": float(model._baseline_prediction.ravel()[0]), "trees": trees,
            "thresholds": {}}
    rows = [[None if np.isnan(v) else v for v in r] for r in x.tolist()]
    got = js(ext_page, "trees", "const t = new m.Trees(arg.spec); return arg.rows.map((r) => t.score(r.map((v) => v === null ? NaN : v)));",
             {"spec": spec, "rows": rows})
    assert np.allclose(got, model.decision_function(x), rtol=0, atol=1e-12)


def test_extension_scores_a_page_and_sends_nothing_off_the_machine(capture_server, playwright_session, unpacked_extension):
    """Loads the unpacked extension, opens the login fixture, and checks the `loaded` and `focus` points. Every
    request that leaves for a host other than the fixture server is aborted and recorded."""
    ext = unpacked_extension
    foreign = []
    with tempfile.TemporaryDirectory() as profile:
        ctx = playwright_session.chromium.launch_persistent_context(profile, channel="chromium", headless=True,
                                                    args=[f"--disable-extensions-except={ext}", f"--load-extension={ext}"])
        ctx.route("**/*", lambda route: route.continue_() if urlsplit(route.request.url).hostname == "127.0.0.1"
                  else (foreign.append(route.request.url), route.abort()))
        sw = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
        # A real interstitial unloads this fixture before focus. Keep the real scorer,
        # changing only its decision threshold for this measurement.
        sw.evaluate("""() => {
          self.__antiphishLog = [];
          const send = chrome.runtime.sendMessage.bind(chrome.runtime);
          chrome.runtime.sendMessage = async msg => ({...await send(msg), threshold: Infinity});
        }""")
        page = ctx.new_page()
        page.goto(f"{capture_server.url}/login.html")
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and not sw.evaluate("self.__antiphishLog.some(l => l.point === 'loaded')"):
            time.sleep(0.2)
        page.focus("#password")
        time.sleep(1)
        log = sw.evaluate("self.__antiphishLog.map(l => ({point: l.point, risk: l.risk, docs: l.out.events.ev_docs,"
                          " cred: l.out.events.ev_cred_password, title: l.out.view.title}))")
        ctx.close()
    points = {entry["point"]: entry for entry in log}
    assert {"loaded", "focus"} <= set(points), log
    assert points["loaded"]["docs"] == 1 and points["loaded"]["cred"] == 1 and points["loaded"]["title"] == "Sign in"
    assert all(isinstance(e["risk"], float) for e in log)
    assert foreign == []
