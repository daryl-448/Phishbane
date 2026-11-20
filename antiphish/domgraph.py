"""Page row to DomGraph row: the DOM tree SpecularNet reads, as tokens and parent pointers. No torch, no gensim.

The tree follows parse_dom_tree in stlssg/SpecularNet data_preprocessing.py at 31ae3ba (MIT), so the released weights
see the trees they were trained on. Nodes are in preorder: each tag, then one node per attribute, then its children.
Text and <style> elements are skipped and comments become `comment`. A <script> becomes external_script when it has a
non-empty src, else internal_script. The title and label attributes become title_attr and label_attr. A name that is
not in upstream's vocabulary, or has no Word2Vec vector, becomes unknown_tag or unknown_attr. Tokens index
data/specularnet/vocab.npz `names`.

Deliberate deviations from upstream:
- `domain` is the page host as views.py computes it (scheme-less URLs get https), with `_` replaced by `-` as
  upstream does. Upstream used urlparse(url).netloc, which keeps a port and user info and is empty without a scheme.
- A page with no <html> element gets a synthetic html root over its top-level nodes. Upstream drops such pages, and
  pages with 10 or fewer nodes or edges. We keep both, because every val and benchmark row needs a score.
- The traversal is iterative, so a deeply nested page does not hit Python's recursion limit.

beautifulsoup4 is pinned to 4.12.3, upstream's version. Later versions stop nesting tags under some void elements,
which changed parent pointers on 7 of 500 val pages.
"""

from collections.abc import Mapping
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow as pa
from bs4 import BeautifulSoup, Comment, Tag

from antiphish.views import _LABELS, page_url, url_host

VOCAB = Path(__file__).resolve().parent.parent / "data" / "specularnet" / "vocab.npz"

SCHEMA = pa.schema(
    [
        ("sha256", pa.string()),
        ("y", pa.int8()),
        ("domain", pa.string()),
        ("tokens", pa.list_(pa.uint16())),
        ("parents", pa.list_(pa.int32())),
    ]
)

_ATTR_RENAMES = {"title": "title_attr", "label": "label_attr"}


@cache
def known_names(path: Path = VOCAB) -> dict[str, int]:
    """Token of each vocabulary name that has a Word2Vec vector. A name listed twice keeps its first index."""
    vocab = np.load(path)
    has_vector = ~np.isnan(vocab["tree_vectors"]).any(axis=1)
    known: dict[str, int] = {}
    for i, name in enumerate(vocab["names"].tolist()):
        if has_vector[i]:
            known.setdefault(name, i)
    return known


def dom_tree(html: str, known: Mapping[str, int]) -> tuple[list[int], list[int]]:
    """Tokens in preorder, and the preorder position of each node's parent (-1 for the html root)."""
    soup = BeautifulSoup(html, "html.parser")
    unknown_tag, unknown_attr = known["unknown_tag"], known["unknown_attr"]
    tokens: list[int] = []
    parents: list[int] = []

    root = soup.find("html")
    if root is None:
        tokens.append(known["html"])
        parents.append(-1)
        stack = [(child, 0) for child in reversed(soup.contents)]
    else:
        stack = [(root, -1)]

    while stack:
        node, parent = stack.pop()
        if isinstance(node, Comment):
            tokens.append(known.get("comment", unknown_tag))
            parents.append(parent)
            continue
        if not isinstance(node, Tag) or node.name == "style":
            continue
        if node.name == "script":
            name = "external_script" if node.get("src") else "internal_script"
        else:
            name = node.name
        pos = len(tokens)
        tokens.append(known.get(name, unknown_tag))
        parents.append(parent)
        for attr in node.attrs:
            tokens.append(known.get(_ATTR_RENAMES.get(attr, attr), unknown_attr))
            parents.append(pos)
        stack.extend((child, pos) for child in reversed(node.contents))
    return tokens, parents


def graph_view(page: dict) -> dict:
    """Arrays rather than lists, so a writer buffering thousands of rows holds 6 bytes per node, not 72."""
    tokens, parents = dom_tree(page["html"] or "", known_names())
    return {
        "sha256": page["sha256"],
        "y": _LABELS[page["label"]],
        "domain": url_host(page_url(page["url"])).replace("_", "-"),
        "tokens": np.array(tokens, dtype=np.uint16),
        "parents": np.array(parents, dtype=np.int32),
    }
