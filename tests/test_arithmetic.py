from typing import assert_type

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import colbound as cb


class Sale(cb.Schema):
    price = cb.column(pl.Float32)
    qty = cb.column(pl.Int32)
    shipping = cb.column(pl.Float64)


SALES = Sale.DataFrame({"price": [10.5, 15.0, 12.0], "qty": [1, 3, 0], "shipping": [1.0, 2.0, 0.0]})


def test_order_arithmetic() -> None:
    orders = SALES.with_columns(
        (Sale.price * Sale.qty).alias("amount"),
        (Sale.price - 2).alias("discounted_price"),
        (Sale.shipping / Sale.qty).alias("shipping_per_item"),
        (Sale.qty + 1).alias("qty_with_gift"),
    )
    assert_type(orders["amount"], cb.Series[float])
    assert_type(orders["discounted_price"], cb.Series[float])
    assert_type(orders.col("shipping_per_item"), cb.Expr[float])
    assert_type(orders["qty_with_gift"], cb.Series[int])
    price, qty = pl.col("price"), pl.col("qty")
    expected = SALES.raw.with_columns(
        (price * qty).alias("amount"),
        (price - 2).alias("discounted_price"),
        (pl.col("shipping") / qty).alias("shipping_per_item"),
        (qty + 1).alias("qty_with_gift"),
    )
    assert_frame_equal(orders.raw, expected)
    total = orders.select((orders.col("amount") + Sale.shipping).alias("total"))
    assert_type(total["total"].to_list(), list[float])
    assert total["total"].to_list() == [11.5, 47.0, 0.0]


def test_operand_order_and_promotion() -> None:
    qty, price = Sale.qty, Sale.price
    result = SALES.select(
        (2 + qty).alias("sum"),
        (10 - qty).alias("difference"),
        (0.5 * qty).alias("half"),
        (1 / qty).alias("inverse"),
        (qty / 2).alias("ratio"),
        (qty - price).alias("mixed"),
        (qty * qty).alias("square"),
        (qty / qty).alias("normalized"),
    )
    assert_type(result["sum"], cb.Series[int])
    assert_type(result["difference"], cb.Series[int])
    assert_type(result["half"], cb.Series[float])
    assert_type(result["inverse"], cb.Series[float])
    assert_type(result["ratio"], cb.Series[float])
    assert_type(result["mixed"], cb.Series[float])
    assert_type(result["square"], cb.Series[int])
    assert_type(result["normalized"], cb.Series[float])
    q = pl.col("qty")
    expected = SALES.raw.select(
        (2 + q).alias("sum"),
        (10 - q).alias("difference"),
        (0.5 * q).alias("half"),
        (1 / q).alias("inverse"),
        (q / 2).alias("ratio"),
        (q - pl.col("price")).alias("mixed"),
        (q * q).alias("square"),
        (q / q).alias("normalized"),
    )
    assert_frame_equal(result.raw, expected)


def test_nested_arithmetic_checks_both_sources() -> None:
    unrelated = cb.column("qty", pl.Int32)
    with pytest.raises(ValueError, match="Unrelated column: qty"):
        SALES.select((Sale.price * (unrelated + 1)).alias("amount"))
    with pytest.raises(ValueError, match="Unrelated column: qty"):
        SALES.select(((2 / unrelated) - Sale.shipping).alias("difference"))


def test_expressions_reject_python_truth_testing() -> None:
    positive = Sale.qty > 0
    expensive = Sale.price > 12
    with pytest.raises(TypeError, match="truth value"):
        SALES.filter(positive and expensive)
    with pytest.raises(TypeError, match="truth value"):
        SALES.filter(positive or expensive)
    with pytest.raises(TypeError, match="truth value"):
        bool(Sale.qty)
