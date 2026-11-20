"""Which brand a page names, by alias matching, and whether the page's registered domain belongs to it.

Ported from the U1 alias_strict candidate. The brand table (data/brands/brands.parquet) holds facts, the alias
stats (data/brands/alias_stats.parquet, from scripts/fit_aliases.py) measure how generic each key is, and the
matching policy lives here.
"""

import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache

import ahocorasick
import polars as pl
import tldextract

FIELDS = ("title", "form", "text")
TITLE_WEIGHT = 3.0
FORM_WEIGHT = 2.0
TEXT_WEIGHT = 0.5
TEXT_MAX_HITS = 3
MIN_SCORE = 1.0
_GENERIC_SUFFIXES = ("com", "net", "org")

# Scripts written without spaces between words, and Korean, whose particles attach to nouns. An alias in these
# scripts matches as a substring; any other alias needs a word boundary at each end.
_UNSPACED_CLASS = (
    "\u0e00-\u0eff\u1000-\u109f\u1100-\u11ff\u1780-\u17ff\u3040-\u30ff\u3100-\u318f\u31a0-\u31ff"
    "\u3400-\u4dbf\u4e00-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\U00020000-\U0003ffff"
)
_UNSPACED = re.compile(f"[{_UNSPACED_CLASS}]")
_SCRIPT_CHANGE = re.compile(f"(?<=[^ {_UNSPACED_CLASS}])(?=[{_UNSPACED_CLASS}])|(?<=[{_UNSPACED_CLASS}])(?=[^ {_UNSPACED_CLASS}])")


def _char_class(code_points: list[int]) -> str:
    out, i = [], 0
    while i < len(code_points):
        j = i
        while j + 1 < len(code_points) and code_points[j + 1] == code_points[j] + 1:
            j += 1
        out.append(re.escape(chr(code_points[i])) + (f"-{re.escape(chr(code_points[j]))}" if j > i else ""))
        i = j + 1
    return "".join(out)


def _patterns() -> tuple[re.Pattern, re.Pattern]:
    """Characters fold() deletes, and runs of non-word characters. Mostly BMP: re checks each range past U+FFFF
    one by one for every character, so the full Unicode classes ran 6 times slower on page text."""
    invisible, marks = [], []
    for i in range(0x10000):
        c = chr(i)
        cat = unicodedata.category(c)
        # Combining marks, and the format characters and variation selectors that split a word unseen.
        if unicodedata.combining(c) or cat == "Cf" or 0xFE00 <= i <= 0xFE0F:
            invisible.append(i)
        elif cat[0] == "M":
            marks.append(i)  # spacing vowel signs (Devanagari, Thai) belong to their word
    # Past U+FFFF only tag characters and ideographic variation selectors are deleted.
    invisible_class = _char_class(invisible) + "\U000e0000-\U000e007f\U000e0100-\U000e01ef"
    return re.compile(f"[{invisible_class}]+"), re.compile(f"[^\\w{_char_class(marks)}]+")


_INVISIBLE, _NON_WORD = _patterns()
_icann = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=False)


def fold(text: str) -> str:
    """Lowercase, without diacritics, width variants or invisible characters, so 'Nétflix' reads 'netflix'."""
    if text.isascii():
        return text.lower()
    # NFKD would turn the trademark signs into the letters "TM" and "SM".
    text = unicodedata.normalize("NFKD", text.replace("\u2122", " ").replace("\u2120", " "))
    return _INVISIBLE.sub("", text).casefold()


def _words(text: str) -> str:
    """Folded text with each word boundary written as one space, including both ends."""
    text = _NON_WORD.sub(" ", fold(text).replace("_", " "))
    if _UNSPACED.search(text):
        text = _SCRIPT_CHANGE.sub(" ", text)
    return f" {text.strip()} "


def _key(alias: str) -> str | None:
    """Automaton key: the alias's words, with a boundary space on each side that is not in an unspaced script."""
    w = _words(alias).strip()
    if not w:
        return None
    return ("" if _UNSPACED.match(w[0]) else " ") + w + ("" if _UNSPACED.match(w[-1]) else " ")


@lru_cache(maxsize=1 << 16)
def _label(domain: str) -> str:
    """Second-level label of a registered domain under its ICANN suffix; '' when it sits on a private suffix."""
    e = _icann(domain)
    return "" if e.subdomain else e.domain


def is_legit(reg_domain: str, domains: Collection[str]) -> bool:
    """reg_domain is one of the brand's domains, or the same label under com/net/org or a ccTLD (amazon.de, amazon.co.jp)."""
    if reg_domain in domains:
        return True
    e = _icann(reg_domain)
    if e.subdomain or not e.domain:
        return False
    if e.suffix not in _GENERIC_SUFFIXES and len(e.suffix.rsplit(".", 1)[-1]) != 2:
        return False
    return any(_label(d) == e.domain for d in domains)


@dataclass(frozen=True)
class Claim:
    brand: str  # Wikidata QID
    score: float
    legit: bool  # the page's registered domain belongs to the brand, or is a ccTLD or generic variant of one of its domains
    owned: bool  # the page's registered domain is one of the brand's domains


_COLUMN = {"title": "title", "form": "form_actions", "text": "text"}  # StaticView column each field reads


class Matcher:
    """U1 alias_strict scoring over a brand table: title 3, form-action domain 2, text 0.5 per hit up to 3.

    With max_benign set, a key counts in a field only while its benign count there (stats, from fit_aliases.py) is
    below max_benign: "login" (login.gov) titles 1,157 train benign pages off its domain, "paypal" 5. Form actions
    hold the page's own domain when the action is relative, so the form field sees apple-recipes.com on a recipe
    site's search form.
    """

    def __init__(self, table: pl.DataFrame, max_rank: int | None = None, stats: pl.DataFrame | None = None,
                 max_benign: int | None = None):
        if max_rank is not None:
            table = table.filter(pl.col("rank") <= max_rank)
        self._brands: list[str] = table["brand"].to_list()
        self._rank: list[int] = table["rank"].fill_null(sys.maxsize).to_list()
        self._domains = [frozenset(d) for d in table["domains"].to_list()]
        self._by_domain: dict[str, list[int]] = defaultdict(list)
        for i, domains in enumerate(self._domains):
            for d in domains:
                self._by_domain[d].append(i)

        named: dict[str, set[int]] = defaultdict(set)  # variants that fold to one key name every brand of each
        for i, aliases in enumerate(table["aliases"].to_list()):
            for alias in aliases:
                if key := _key(alias):
                    named[key].add(i)
        stopped: set[tuple[str, str]] = set()
        if max_benign is not None:
            stopped = set(stats.filter(pl.col("benign") >= max_benign).select("key", "field").iter_rows())
        # Value per key: (the key, every brand it names, the fields it counts in).
        self._automaton = ahocorasick.Automaton()
        for key, brands in named.items():
            fields = frozenset(f for f in FIELDS if (key, f) not in stopped)
            self._automaton.add_word(key, (key, tuple(sorted(brands)), fields))
        self._automaton.make_automaton()

    def _hits(self, view: Mapping[str, str], field: str):
        return (value for _, value in self._automaton.iter(_words(view[_COLUMN[field]])))

    def alias_stats(self, benign: Iterable[Mapping[str, str]]) -> pl.DataFrame:
        """The stats a stoplisting Matcher takes: per key and field, the number of benign views on which the key hits
        in that field, counted or not, and names no brand the view's domain is legit for. Keys with no such view have
        no row."""
        counts: Counter[tuple[str, str]] = Counter()
        for view in benign:
            for field in FIELDS:
                for key, brands in {key: brands for key, brands, _ in self._hits(view, field)}.items():
                    if not any(is_legit(view["reg_domain"], self._domains[b]) for b in brands):
                        counts[key, field] += 1
        return pl.DataFrame(
            [(k, f, n) for (k, f), n in counts.items()],
            schema={"key": pl.String, "field": pl.String, "benign": pl.Int32},
            orient="row",
        ).sort(["field", "benign", "key"], descending=[False, True, False])

    def claim(self, view: Mapping[str, str]) -> Claim | None:
        """The brand a StaticView row names most strongly, if its score reaches MIN_SCORE. Ties go to the lower rank."""
        score: dict[int, float] = defaultdict(float)
        for b in {b for _, brands, fields in self._hits(view, "title") if "title" in fields for b in brands}:
            score[b] += TITLE_WEIGHT
        form = {b for d in view["form_actions"].split() for b in self._by_domain.get(d, ())}
        form.update(b for _, brands, fields in self._hits(view, "form") if "form" in fields for b in brands)
        for b in form:
            score[b] += FORM_WEIGHT
        hits: dict[int, int] = defaultdict(int)
        for _, brands, fields in self._hits(view, "text"):
            if "text" in fields:
                for b in brands:
                    hits[b] += 1
        for b, n in hits.items():
            score[b] += TEXT_WEIGHT * min(n, TEXT_MAX_HITS)
        if not score:
            return None
        best = min(score, key=lambda b: (-score[b], self._rank[b], b))
        if score[best] < MIN_SCORE:
            return None
        domains = self._domains[best]
        return Claim(self._brands[best], score[best], is_legit(view["reg_domain"], domains), view["reg_domain"] in domains)
