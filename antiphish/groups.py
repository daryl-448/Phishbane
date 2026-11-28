"""U5's groups and split rule (docs/PLAN.md, U5, Protocol, Splits and Groups), over the `loaded` rows of every split
at once.

A benign site group joins each capture with its homepage (`site`), and joins homepages whose `loaded` pages share a
registered domain. A phish kit group joins phish captures that share the task URL's registered domain, or whose
`loaded` pages are near-duplicates by C2's rule: the cosine of their stage1.dom_paths vectors is at least NEAR_DUP,
the product that scripts/import_pages.py's `nearest` takes. Both joins are transitive, and an empty domain joins
nothing.

A benign group takes the split of its earliest homepage capture, and a phish capture the split of its own start. A
capture that starts after its split's window ends is late, and the protocol drops it. Start times come from the
crawler's tasks.sqlite, whose `started_at` is the record's own; timeline rows keep only offsets from it.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from antiphish import timeline
from antiphish.stage1 import dom_paths

NEAR_DUP = 0.90  # scripts/import_pages.py's NEAR_DUP; tests/test_groups.py checks that they match
DENSE_BYTES = 500_000_000
COLUMNS = ["task_id", "y", "kind", "site", "loaded_reg_domain", "task_reg_domain", "dom_keys", "dom_counts"]


def task_starts(db: Path) -> dict[str, float]:
    """started_at of every task that the crawler started, from its tasks.sqlite."""
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as c:
        return dict(c.execute("SELECT task_id, started_at FROM tasks WHERE started_at IS NOT NULL"))


def near_duplicates(bags: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row index pairs (i, j), i < j, of the bags (dom_keys, dom_counts) whose cosine is at least NEAR_DUP."""
    left, right = [np.empty(0, np.int64)], [np.empty(0, np.int64)]
    if bags.height:
        x = dom_paths(bags)
        xt = x.T.tocsr()
        step = max(1, DENSE_BYTES // (20 * bags.height))
        for start in range(0, bags.height, step):
            i, j = np.nonzero((x[start:start + step] @ xt).toarray() >= NEAR_DUP)
            i += start
            left.append(i[j > i])
            right.append(j[j > i])
    return np.concatenate(left), np.concatenate(right)


def _components(keys: list[pl.Series], pairs: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """A component per row: rows that share a non-empty value of any key, or that pairs links, are one, transitively."""
    n = len(keys[0])
    rows, nodes, size = [pairs[0]], [pairs[1]], n
    for key in keys:
        has = np.flatnonzero((key.fill_null("") != "").to_numpy())
        values, node = np.unique(key.to_numpy()[has].astype(str), return_inverse=True)
        rows.append(has)
        nodes.append(size + node)
        size += len(values)
    r, c = np.concatenate(rows), np.concatenate(nodes)
    graph = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(size, size))
    return connected_components(graph, directed=False)[1][:n]


def _named(task_ids: pl.Series, component: np.ndarray, prefix: str) -> pl.Series:
    """Each row's group, prefix plus the smallest task_id in its component, so an id does not depend on row order."""
    df = pl.DataFrame({"task_id": task_ids, "c": component})
    return df.select(group=pl.lit(prefix) + pl.col("task_id").min().over("c"))["group"]


def _split_of(t: pl.Expr, splits: dict) -> pl.Expr:
    out = pl.lit(None, pl.String)
    for name, (lo, hi) in splits.items():
        out = pl.when((t >= lo) & (t < hi)).then(pl.lit(name)).otherwise(out)
    return out


def assign(loaded: pl.DataFrame, starts: dict[str, float], splits: dict = timeline.SPLITS) -> pl.DataFrame:
    """task_id, group, split, started_at, late and unseen for each capture of loaded, the COLUMNS of the `loaded` rows
    of every split. starts must hold the start of each capture and each homepage. split is null when the start that
    decides it lies in no window, and such a capture is late. unseen is true for a phish whose kit group holds no
    phish of an earlier split in splits, and null for a benign capture."""
    benign, phish = loaded.filter(pl.col("y") == 0), loaded.filter(pl.col("y") == 1)
    homes = benign.select(pl.when(pl.col("kind") == "home").then("loaded_reg_domain").otherwise(pl.lit(""))).to_series()
    site = _components([benign["site"], homes], (np.empty(0, np.int64), np.empty(0, np.int64)))
    kit = _components([phish["task_reg_domain"]], near_duplicates(phish.select("dom_keys", "dom_counts")))

    def start(column: str) -> pl.Expr:
        return pl.col(column).replace_strict(starts, return_dtype=pl.Float64)

    sites = benign.select("task_id", group=_named(benign["task_id"], site, "site:"), home=start("site"))
    sites = sites.select("task_id", "group", split=_split_of(pl.col("home").min().over("group"), splits))
    kits = phish.select("task_id", group=_named(phish["task_id"], kit, "kit:"), split=_split_of(start("task_id"), splits))
    order = pl.col("split").replace_strict({name: i for i, name in enumerate(splits)}, default=None)
    kits = kits.with_columns(unseen=order.min().over("group") >= order)
    ends = {name: hi for name, (_, hi) in splits.items()}
    out = pl.concat([sites.with_columns(unseen=pl.lit(None, pl.Boolean)), kits]).with_columns(started_at=start("task_id"))
    late = pl.col("split").is_null() | (pl.col("started_at") >= pl.col("split").replace_strict(ends, default=None))
    return out.with_columns(late=late)
