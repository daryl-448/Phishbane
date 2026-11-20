import math

import polars as pl
import pytest
from scipy.sparse.linalg import norm

from antiphish.stage1 import DOM_PATH_FEATURES, dom_paths


def bags(keys, counts):
    return pl.DataFrame(
        {"dom_keys": keys, "dom_counts": counts},
        schema={"dom_keys": pl.List(pl.UInt32), "dom_counts": pl.List(pl.UInt32)},
    )


def test_dom_paths_sums_a_column_before_log1p_and_scales_rows_to_unit_norm():
    last = DOM_PATH_FEATURES - 1
    x = dom_paths(bags([[5, 5 + DOM_PATH_FEATURES, 9, 0xFFFFFFFF], [], [3]], [[1, 2, 7, 1], [], [4]]))

    # Row 0: column 5 holds 1 + 2, so log1p gives ln 4, ln 8 and ln 2 in columns 5, 9 and last: 2, 3, 1 times ln 2.
    assert x.shape == (3, DOM_PATH_FEATURES)
    assert norm(x, axis=1) == pytest.approx([1, 0, 1])
    assert dict(zip(x[0].indices.tolist(), x[0].data)) == pytest.approx(
        {5: 2 / math.sqrt(14), 9: 3 / math.sqrt(14), last: 1 / math.sqrt(14)}
    )
    assert x[1].nnz == 0
    assert dict(zip(x[2].indices.tolist(), x[2].data)) == pytest.approx({3: 1.0})
