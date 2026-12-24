from typing import Annotated, assert_type

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import colbound as cb


class Order(cb.Schema):
    shop: cb.String
    quantity: cb.String
    price: cb.Field[float | None]
    paid: cb.Field[bool | None]


def test_parse_fill_and_summarize_orders() -> None:
    raw = pl.DataFrame(
        {
            "shop": ["A", "B", "A", "C", "D"],
            "quantity": ["2", "3", "bad", "1", "2"],
            "price": [14.0, 12.0, 2.0, None, 6.0],
            "paid": [True, True, True, True, None],
        }
    )
    df = Order.DataFrame(raw)
    quantity = Order.quantity.cast(pl.Int64, strict=False).fill_null(0)
    paid = Order.paid.fill_null(value=False)
    price = Order.price.fill_null(0.0)
    average = Order.price.mean().fill_null(0.0)
    assert_type(quantity, cb.Expr[int])
    assert_type(paid, cb.Expr[bool])
    assert_type(price, cb.Expr[float])
    assert_type(average, cb.Expr[float, cb.Scalar])

    orders = df.filter(paid).with_columns((quantity * price).alias("revenue"))
    assert_type(orders[Order.price], cb.Series[float | None])
    assert_type(orders["revenue"], cb.Series[float])
    report = orders.group_by(Order.shop.alias("shop"), maintain_order=True).agg(
        orders.col("revenue").sum().alias("total"), average.alias("average"), quantity.alias("items")
    )
    assert_type(report["shop"], cb.Series[str])
    assert_type(report["total"], cb.Series[float])
    assert_type(report["average"], cb.Series[float])
    assert_type(report["items"], cb.Series[list[int]])
    assert report.raw.rows() == [("A", 28.0, 8.0, [2, 0]), ("B", 36.0, 12.0, [3]), ("C", 0.0, 0.0, [1])]
    assert report.filter(lambda c: c("total") > 0)["shop"].to_list() == ["A", "B"]


def test_fill_before_and_after_aggregation() -> None:
    df = Order.DataFrame({"shop": ["A", "A"], "quantity": ["1", "2"], "price": [1.0, None], "paid": [True, None]})
    before = Order.price.fill_null(0.0).mean().alias("before")
    after = Order.price.mean().fill_null(0.0).alias("after")
    result = df.select(before, after)
    assert_type(result["before"], cb.Series[float | None])
    assert_type(result["after"], cb.Series[float])
    assert result.raw.rows() == [(0.5, 1.0)]
    empty = df.filter(Order.shop == "missing")
    assert empty.select(before, after).raw.rows() == [(None, 0.0)]
    assert empty.group_by(Order.shop).agg(before, after).raw.is_empty()


def test_physical_dtypes_nan_and_literal_strings() -> None:
    class Reading(cb.Schema):
        count: cb.Field[Annotated[int | None, pl.Int8]]
        rate: cb.Field[Annotated[float | None, pl.Float32]]
        label: cb.Field[str | None]

    class Output(cb.Schema):
        count: cb.Int8

    df = Reading.DataFrame({"count": [1, None], "rate": [float("nan"), None], "label": ["x", None]})
    widened = Reading.count.fill_null(300)
    label = Reading.label.fill_null(value="count")
    assert_type(widened, cb.Expr[int])
    assert_type(label, cb.Expr[str])
    result = df.select(widened.alias("count"), Reading.rate.fill_null(0.0).alias("rate"), label.alias("label"))
    assert result.raw.dtypes == [pl.Int16, pl.Float32, pl.String]
    assert_frame_equal(
        result.raw,
        df.raw.select(
            pl.col("count").fill_null(300), pl.col("rate").fill_null(0.0), pl.col("label").fill_null("count")
        ),
    )
    assert result["label"].to_list() == ["x", "count"]
    assert result.raw["rate"].is_nan().to_list() == [True, False]
    assert df.select(Reading.count.fill_null(0).bind(Output.count)).raw.rows() == [(1,), (0,)]
    with pytest.raises(TypeError, match="count requires Int8, got Int16"):
        df.select(widened.bind(Output.count))


def test_fill_checks_numeric_types_even_when_the_checker_allows_them() -> None:
    with pytest.raises(TypeError, match="expected float, got int"):
        Order.price.fill_null(0)
    with pytest.raises(TypeError, match="expected int, got bool"):
        Order.quantity.cast(pl.Int64, strict=False).fill_null(value=False)
    with pytest.raises(TypeError, match="expected float, got bool"):
        Order.price.fill_null(value=True)


def test_fill_on_required_column_preserves_source_identity() -> None:
    df = Order.DataFrame({"shop": ["A"], "quantity": ["1"], "price": [None], "paid": [None]})
    shop = Order.shop.fill_null("unknown")
    assert_type(shop, cb.Expr[str])
    assert df.select(shop.alias("shop"))["shop"].to_list() == ["A"]
    foreign = cb.column("shop", pl.String)
    with pytest.raises(ValueError, match="Unrelated column: shop"):
        df.select(foreign.fill_null("unknown").alias("shop"))
