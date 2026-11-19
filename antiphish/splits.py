"""The val split every model shares: the last VAL_DAYS days of the loaded train rows."""

from datetime import timedelta

import polars as pl

VAL_DAYS = 30


def split_val(train: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    is_val = pl.col("date") > train["date"].max() - timedelta(days=VAL_DAYS)
    return train.filter(~is_val), train.filter(is_val)
