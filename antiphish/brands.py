"""Which brand a page names, by alias matching, and whether the page's registered domain belongs to it.

Ported from the U1 alias_strict candidate. The brand table (data/brands/brands.parquet) holds facts; the
matching policy lives here.
"""

import re
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import lru_cache

import ahocorasick
import polars as pl
import tldextract

WEAK_ZIPF = 3.0  # an alias this common in English (netflix 4.19, apple 4.76) counts only in the title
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
    legit: bool  # the page's registered domain belongs to the brand


class Matcher:
    """U1 alias_strict scoring over a brand table: title 3, form-action domain 2, text 0.5 per strong hit up to 3.

    Weak aliases count only in the title. Form actions hold the page's own domain when the action is relative, so a
    weak alias there (apple-recipes.com) would claim the brand from the site's own search form.
    """

    def __init__(self, table: pl.DataFrame, max_rank: int | None = None):
        if max_rank is not None:
            table = table.filter(pl.col("rank") <= max_rank)
        self._brands: list[str] = table["brand"].to_list()
        self._rank: list[int] = table["rank"].fill_null(sys.maxsize).to_list()
        self._domains = [frozenset(d) for d in table["domains"].to_list()]
        self._by_domain: dict[str, list[int]] = defaultdict(list)
        for i, domains in enumerate(self._domains):
            for d in domains:
                self._by_domain[d].append(i)

        # Variants that fold to one key take the highest zipf: the key matches the common spelling too.
        zipf: dict[str, dict[int, float]] = defaultdict(dict)
        for i, (aliases, zipfs) in enumerate(zip(table["aliases"].to_list(), table["alias_zipf"].to_list())):
            for alias, z in zip(aliases, zipfs):
                if key := _key(alias):
                    zipf[key][i] = max(z, zipf[key].get(i, z))
        # Value per key: (every brand it names, the brands for which it is strong).
        self._automaton = ahocorasick.Automaton()
        for key, by_brand in zipf.items():
            self._automaton.add_word(key, (tuple(by_brand), tuple(i for i, z in by_brand.items() if z < WEAK_ZIPF)))
        self._automaton.make_automaton()

    def claim(self, view: Mapping[str, str]) -> Claim | None:
        """The brand a StaticView row names most strongly, if its score reaches MIN_SCORE. Ties go to the lower rank."""
        score: dict[int, float] = defaultdict(float)
        for b in {b for _, (named, _) in self._automaton.iter(_words(view["title"])) for b in named}:
            score[b] += TITLE_WEIGHT
        actions = view["form_actions"]
        form = {b for d in actions.split() for b in self._by_domain.get(d, ())}
        form.update(b for _, (_, strong) in self._automaton.iter(_words(actions)) for b in strong)
        for b in form:
            score[b] += FORM_WEIGHT
        hits: dict[int, int] = defaultdict(int)
        for _, (_, strong) in self._automaton.iter(_words(view["text"])):
            for b in strong:
                hits[b] += 1
        for b, n in hits.items():
            score[b] += TEXT_WEIGHT * min(n, TEXT_MAX_HITS)
        if not score:
            return None
        best = min(score, key=lambda b: (-score[b], self._rank[b], b))
        if score[best] < MIN_SCORE:
            return None
        return Claim(self._brands[best], score[best], is_legit(view["reg_domain"], self._domains[best]))
