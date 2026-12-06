"""extension/src/brands.js against antiphish/brands.py: the folding, synthetic tables exported by
scripts/export_brands.py, and U2's pick on a seeded sample of val timeline rows (docs/PLAN.md, U6)."""

import dataclasses
import hashlib
import json
import random
import unicodedata
from pathlib import Path

import polars as pl
import pytest
from test_brands import AMAZON, APPLE, BENIGN, MAX_BENIGN, NETFLIX, RAKUTEN, TABLE, view

import brand_check
from antiphish.brands import Matcher, _words, fold
from export_brands import matcher_spec

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "extension" / "model"
VAL = ROOT / "data" / "timelines" / "val.parquet"
BRANDS_PARQUET = brand_check.BRANDS / "brands.parquet"
PARITY_ROWS, PARITY_SEED = 3000, 6
GO, ZETA_FIRST, ZETA_SECOND, KOREAN, ZETA_BANK = "Q8", "Q9", "Q10", "Q11", "Q12"

LOAD = """async () => {
  const d = await import('/src/domains.js');
  const b = await import('/src/brands.js');
  const get = async (name) => (await fetch('/model/' + name)).json();
  d.loadSuffixes(await get('suffixes.json'));
  b.loadFolding(await get('fold.json'));
}"""

CLAIMS = """async ([spec, views]) => {
  const b = await import('/src/brands.js');
  const m = new b.Matcher(spec);
  return views.map((v) => m.claim(v));
}"""


@pytest.fixture(scope="module")
def page(ext_page):
    if not (MODEL / "fold.json").exists():
        pytest.skip("run scripts/export_brands.py and scripts/export_extension.py first")
    ext_page.evaluate(LOAD)
    return ext_page


def as_dict(claim):
    return dataclasses.asdict(claim) if claim else None


def table(*rows):
    extra = pl.DataFrame(list(rows), schema=TABLE.schema, orient="row")
    return pl.concat([TABLE, extra])


# A brand whose alias repeats a word, two brands that share an alias and a rank (Q9 listed before Q10, which sorts
# first as a string), and
# a Korean brand, and a brand whose alias begins with another brand's alias, after test_brands.TABLE.
WIDE = table(
    (GO, "Go Go", "", ["Go Go"], ["gogo.example"], 70),
    (ZETA_FIRST, "Zeta", "", ["Zeta"], ["zeta.example"], 60),
    (ZETA_SECOND, "Zeta Corp", "", ["Zeta", "Zeta Corp"], ["zetacorp.example"], 60),
    (KOREAN, "Kakao", "", ["\uce74\uce74\uc624"], ["kakao.com"], 300),
    (ZETA_BANK, "Pay Zeta Bank", "", ["Pay Zeta Bank"], ["payzeta.example"], 80),
)


def claims_in_js(page, matcher: Matcher, views: list[dict]) -> list[dict | None]:
    return page.evaluate(CLAIMS, [matcher_spec(matcher), views])


CASES = [
    # Folding: case, diacritics, width, invisible characters, the trademark sign, and underscores.
    (view(title="NETFLIX\u2122 Sign In"), NETFLIX),
    (view(title="N\u00e9tfl\u00edx"), NETFLIX),
    (view(title="\uff2e\uff25\uff34\uff26\uff2c\uff29\uff38"), NETFLIX),
    (view(title="Net\u200bflix"), NETFLIX),
    (view(title="Netflix_Login [Netflix]"), NETFLIX),
    (view(title="Supernetflixer"), None),
    # Unspaced scripts match as substrings, and an alias in another script still needs its own boundary.
    (view(text="\u697d\u5929\u30ab\u30fc\u30c9\u3002\u697d\u5929\u5e02\u5834"), RAKUTEN),
    (view(title="Amazon\u30d7\u30e9\u30a4\u30e0\u4f1a\u54e1"), AMAZON),
    (view(title="\uce74\uce74\uc624\ud1a1 \ub85c\uadf8\uc778"), KOREAN),
    # Overlapping occurrences each count: " go go " is twice in "go go go", worth 0.5 each in text.
    (view(text="go go go"), GO),
    (view(text="go go"), None),
    # Nested keys each count: "Apple Inc." holds " apple " and " apple inc ", and " zeta " ends inside the path of
    # " pay zeta bank ".
    (view(text="Apple Inc."), APPLE),
    (view(title="Pay Zeta"), ZETA_FIRST),
    # Ties go to the lower rank, then to the brand earlier in the table.
    (view(title="Apple"), APPLE),
    (view(title="Zeta"), ZETA_FIRST),
    (view(title="Zeta", text="Zeta Corp"), ZETA_SECOND),
    # A form action's domain names its owner.
    (view(form_actions="x.example  zetacorp.example"), ZETA_SECOND),
]


@pytest.mark.parametrize(("v", "brand"), CASES)
def test_claims_match_python_on_a_synthetic_table(page, v, brand):
    matcher = Matcher(WIDE)
    want = as_dict(matcher.claim(v))
    assert (want or {}).get("brand") == brand
    assert claims_in_js(page, matcher, [v]) == [want]


@pytest.mark.parametrize(("domain", "legit", "owned"), [
    ("amazon.com", True, True), ("amazon.de", True, False), ("amazon.co.jp", True, False), ("amazon.net", True, False),
    ("amazon.xyz", False, False), ("amazon.github.io", False, False), ("amazon-login.de", False, False),
    ("www.amazon.de", False, False),
])
def test_legit_and_owned_match_python(page, domain, legit, owned):
    matcher = Matcher(WIDE)
    v = view(title="Amazon.com: Sign In", reg_domain=domain)
    want = as_dict(matcher.claim(v))
    assert (want["legit"], want["owned"]) == (legit, owned)
    assert claims_in_js(page, matcher, [v]) == [want]
    assert page.evaluate("async ([r, ds]) => (await import('/src/brands.js')).isLegit(r, ds)",
                         [domain, ["amazon.com"]]) is legit


def test_a_stoplisted_matcher_counts_each_key_only_in_its_fields(page):
    matcher = Matcher(TABLE, stats=Matcher(TABLE).alias_stats(BENIGN), max_benign=MAX_BENIGN)
    views = [view(title="Apple ID - Sign In"), view(text="An apple a day: apple pie, apple juice and apple cider."),
             view(form_actions="apple-pies.net", reg_domain="apple-pies.net"), view(text="Nestl\u00e9 and Nestl\u00e9"),
             view(text="Your iCloud storage is full. Upgrade iCloud now.")]
    assert claims_in_js(page, matcher, views) == [as_dict(matcher.claim(v)) for v in views]


def fuzz_strings(n: int, seed: int) -> list[str]:
    """Short strings mixing ASCII, every plane, and the characters folding treats specially."""
    rng = random.Random(seed)
    special = [c for c in range(0x30000) if not 0xD800 <= c < 0xE000 and (
        chr(c).casefold() != chr(c).lower() or unicodedata.combining(chr(c))
        or unicodedata.category(chr(c)) in ("Cf", "Mc", "Me", "Zs") or unicodedata.normalize("NFKD", chr(c)) != chr(c))]
    marked = [0x5F, 0x20, 0x2122, 0x2120, 0x200B, 0xAC01, 0xE01, 0x301, 0xDF, 0x1E9E, 0x3A3, 0x130, 0xFE0F, 0xE0041, 0x20000]
    picks = [lambda: rng.randrange(0x20, 0x7F), lambda: rng.randrange(0x80, 0xD800),
             lambda: rng.randrange(0xE000, 0x110000), lambda: rng.choice(special), lambda: rng.choice(marked)]
    return ["".join(chr(rng.choice(picks)()) for _ in range(rng.randrange(40))) for _ in range(n)]


def test_fold_and_words_match_python(page):
    texts = ["Stra\u00dfe \u1e9e", "\u0130stanbul", "\u03a3\u0391\u03a3", "\ufb01\u2460 \u3392", "\u13a0\uab70"]
    texts += fuzz_strings(3000, 0)
    got = page.evaluate(
        "async (ts) => { const b = await import('/src/brands.js'); return ts.map((t) => [b.fold(t), b.words(t)]); }", texts)
    assert got[0][1] == " strasse ss "
    bad = [(t, want, g) for t, g in zip(texts, got) if g != (want := [fold(t), _words(t)])]
    assert not bad, bad[:5]


needs_data = pytest.mark.skipif(not (VAL.exists() and BRANDS_PARQUET.exists()),
                                reason="needs data/timelines and data/brands")


@pytest.fixture(scope="module")
def exported(page):
    """The model/brands.json claim() uses, checked to come from the current brand table."""
    spec = json.loads((MODEL / "brands.json").read_text())
    if spec["source"] != hashlib.sha256(BRANDS_PARQUET.read_bytes()).hexdigest():
        pytest.fail("extension/model/brands.json is stale; rerun scripts/export_brands.py")
    page.evaluate("async () => (await import('/src/brands.js')).fetchBrands(new URL('/model/', location.href)).then(() => 0)")
    return spec


@needs_data
def test_domain_labels_match_python(page, exported):
    """domains.js's ICANN extract gives brands._label for every brand domain."""
    domains = [d for d, _, _ in exported["domains"]]
    got = page.evaluate("async (ds) => { const b = await import('/src/brands.js'); return ds.map(b.label); }", domains)
    bad = [(d, want, g) for (d, want, _), g in zip(exported["domains"], got) if g != want]
    assert not bad, bad[:10]


@needs_data
def test_claims_match_python_on_val(page, exported):
    pages = pl.read_parquet(VAL, columns=brand_check.COLUMNS).sample(PARITY_ROWS, seed=PARITY_SEED)
    matcher = Matcher(brand_check.load_table(), brand_check.PICK_MAX_RANK, None, brand_check.PICK_CAP)
    want = brand_check.claims_of(matcher, pages)
    views = pages.select("title", "text", "form_actions", "reg_domain").to_dicts()
    got = page.evaluate("async (vs) => { const b = await import('/src/brands.js'); return vs.map(b.claim); }", views)
    want_rows = [None if r["brand"] is None else {k: r[k] for k in ("brand", "score", "legit", "owned")}
                 for r in want.iter_rows(named=True)]
    assert sum(r is not None for r in want_rows) > PARITY_ROWS // 2
    bad = [(sha, w, g) for sha, w, g in zip(pages["sha256"], want_rows, got) if w != g]
    assert not bad, f"{len(bad)} of {PARITY_ROWS} rows differ: {bad[:5]}"
