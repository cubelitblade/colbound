from typing import assert_type

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import colbound as cb


class Order(cb.Schema):
    id: cb.Int64
    price: cb.Field[float | None]
    items: cb.Field[list[int | None] | None]


def test_drop_nulls_checks_whole_cells_and_preserves_layout() -> None:
    df = Order.DataFrame(
        {
            "id": [4, 1, 3, 2, 5],
            "price": [float("nan"), None, 3.0, 0.0, None],
            "items": [[None], [2], None, [], None],
        }
    )
    complete = df.drop_nulls()
    assert_type(complete, cb.Frame[Order])
    assert_type(complete[Order.price], cb.Series[float | None])
    assert_type(complete[Order.items], cb.Series[list[int | None] | None])
    assert complete[Order.id].to_list() == [4, 2]
    assert complete[Order.items].to_list() == [[None], []]
    assert_frame_equal(complete.raw, df.raw[[0, 3]])
    assert_frame_equal(df.drop_nulls(Order.price, Order.items).raw, complete.raw)
    assert df.drop_nulls(Order.price)[Order.id].to_list() == [4, 3, 2]
    assert df.drop_nulls(Order.items)[Order.id].to_list() == [4, 1, 2]
    assert df[Order.id].to_list() == [4, 1, 3, 2, 5]


def test_drop_nulls_preserves_empty_frames() -> None:
    df = Order.DataFrame({"id": [1], "price": [None], "items": [[]]})
    empty = df.drop_nulls(Order.price)
    assert_frame_equal(empty.raw, df.raw.head(0))
    assert_frame_equal(empty.drop_nulls().raw, empty.raw)
    assert empty[Order.items].to_list() == []


def test_drop_nulls_checks_stored_columns_by_identity() -> None:
    df = Order.DataFrame({"id": [1], "price": [None], "items": [[]]})
    foreign = cb.column("id", pl.Int64)
    with pytest.raises(ValueError, match="Unrelated column: id"):
        df.drop_nulls(Order.price, foreign)
    saved = Order.price.alias("cost")
    stored = df.select(saved).col(saved)
    with pytest.raises(KeyError, match="cost"):
        df.drop_nulls(stored)
    with pytest.raises(ValueError, match="Unrelated column: cost"):
        df.select(Order.price.alias("cost")).drop_nulls(stored)
