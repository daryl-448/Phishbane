"""Export the brand matcher at U2's pick, and the Python Unicode tables its folding reads, for extension/src/brands.js
(docs/PLAN.md, U6).

    uv run python scripts/export_brands.py [--out extension/model]

Writes:
- brands.json: the Matcher that scripts/brand_check.py features() builds (max_rank PICK_MAX_RANK, max_benign
  PICK_CAP), read from the Matcher itself: each brand's QID and rank; every domain with its ICANN label
  (brands._label, which is_legit compares for ccTLD and generic variants) and the brands that own it; and every
  automaton key with the brands it names and the fields it counts in. Keys are sorted by UTF-16 code unit, the order
  brands.js builds its trie in. The scoring constants of antiphish/brands.py ride along.
- fold.json: what brands.fold() and brands._words() read from Python's Unicode database (Unicode
  unicodedata.unidata_version), over every code point: the characters _NON_WORD, _INVISIBLE and _UNSPACED match and
  the ones str.isspace() accepts, as ranges; str.casefold() where it changes a character; NFKD decompositions (Hangul
  syllables are left to the algorithm) and canonical combining classes. So brands.js reproduces Python whatever
  Unicode version the browser has.
"""

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

from antiphish import brands
from antiphish.brands import Matcher
from brand_check import BRANDS, PICK_CAP, PICK_MAX_RANK, load_table

ROOT = Path(__file__).resolve().parent.parent
FIELD_BITS = {field: 1 << i for i, field in enumerate(brands.FIELDS)}
HANGUL_SYLLABLES = range(0xAC00, 0xD7A4)


def _utf16(key: str) -> bytes:
    return key.encode("utf-16-be", "surrogatepass")


def matcher_spec(matcher: Matcher) -> dict:
    """What brands.js's Matcher needs, read from a Python Matcher: its keys, brands and domains."""
    keys = sorted(matcher._automaton.items(), key=lambda kv: _utf16(kv[0]))
    assert all(key == value[0] for key, value in keys)
    return {
        "weights": {"title": brands.TITLE_WEIGHT, "form": brands.FORM_WEIGHT, "text": brands.TEXT_WEIGHT},
        "text_max_hits": brands.TEXT_MAX_HITS,
        "min_score": brands.MIN_SCORE,
        "generic_suffixes": list(brands._GENERIC_SUFFIXES),
        "field_bits": FIELD_BITS,
        "brands": matcher._brands,
        "rank": matcher._rank,
        "domains": [[d, brands._label(d), matcher._by_domain[d]] for d in sorted(matcher._by_domain)],
        "keys": [key for key, _ in keys],
        "key_brands": [list(value[1]) for _, value in keys],
        "key_fields": [sum(FIELD_BITS[f] for f in value[2]) for _, value in keys],
    }


def _ranges(match) -> list[int]:
    """Code points c where match(chr(c)), as a flat list of inclusive [first, last] pairs."""
    out: list[int] = []
    for c in range(0x110000):
        if match(chr(c)):
            if out and out[-1] == c - 1:
                out[-1] = c
            else:
                out += [c, c]
    return out


def fold_tables() -> dict:
    casefold, nfkd, ccc = [], [], []
    for c in range(0x110000):
        ch = chr(c)
        if (f := ch.casefold()) != ch:
            casefold.append([c, f])
        if c not in HANGUL_SYLLABLES and (d := unicodedata.normalize("NFKD", ch)) != ch:
            nfkd.append([c, [ord(x) for x in d]])
        if k := unicodedata.combining(ch):
            ccc.append([c, k])
    return {
        "unidata_version": unicodedata.unidata_version,
        "python": sys.version.split()[0],
        "non_word": _ranges(brands._NON_WORD.fullmatch),
        "invisible": _ranges(brands._INVISIBLE.fullmatch),
        "unspaced": _ranges(brands._UNSPACED.fullmatch),
        "space": _ranges(str.isspace),
        "casefold": casefold,
        "nfkd": nfkd,
        "ccc": ccc,
    }


def write_json(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "extension" / "model")
    args = ap.parse_args(argv)
    table = load_table()
    spec = matcher_spec(Matcher(table, PICK_MAX_RANK, None, PICK_CAP))
    # The verifier's brand question reads each claimed brand's name and description (brand_check.p_brand).
    about = {b: (n, d) for b, n, d in table.select("brand", "name", "description").iter_rows()}
    spec["names"] = [about[b][0] for b in spec["brands"]]
    spec["descriptions"] = [about[b][1] for b in spec["brands"]]
    spec = {"max_rank": PICK_MAX_RANK, "max_benign": PICK_CAP,
            "source": hashlib.sha256((BRANDS / "brands.parquet").read_bytes()).hexdigest(), **spec}
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(spec, args.out / "brands.json")
    write_json(fold_tables(), args.out / "fold.json")
    sizes = {name: (args.out / name).stat().st_size for name in ("brands.json", "fold.json")}
    print(f"{len(spec['brands'])} brands, {len(spec['keys'])} keys, {len(spec['domains'])} domains; "
          + ", ".join(f"{name} {size / 1e6:.1f} MB" for name, size in sizes.items()))


if __name__ == "__main__":
    main()
