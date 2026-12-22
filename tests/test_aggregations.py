from typing import assert_type

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

import colbound as cb


class Sale(cb.Schema):
    shop = cb.column(pl.String)
    price = cb.column(pl.Float32)
    units = cb.column(pl.Int16)
    paid = cb.column(pl.Boolean)


@given(st.lists(st.integers(min_value=-1000, max_value=1000), max_size=50))
def test_numeric_summary_preserves_polars_dtypes(values: list[int]) -> None:
    units = cb.column("units", pl.Int16)
    raw = pl.DataFrame({"units": values}, schema={"units": pl.Int16})
    df = cb.from_polars(raw, units)
    summary = df.select(
        units.sum().alias("total"),
        units.mean().alias("average"),
        units.min().alias("smallest"),
        units.max().alias("largest"),
        units.count().alias("present"),
        units.len().alias("rows"),
    )
    assert_type(summary["total"], cb.Series[int])
    assert_type(summary["average"], cb.Series[float | None])
    assert_type(summary["smallest"], cb.Series[int | None])
    assert_type(summary["largest"], cb.Series[int | None])
    assert_type(summary["present"], cb.Series[int])
    assert_type(summary["rows"], cb.Series[int])
    x = pl.col("units")
    assert_frame_equal(
        summary.raw,
        raw.select(total=x.sum(), average=x.mean(), smallest=x.min(), largest=x.max(), present=x.count(), rows=x.len()),
    )


def test_filtered_sales_and_computed_amounts() -> None:
    sales = Sale.DataFrame(
        {"shop": ["A", "B", "A"], "price": [10.0, 15.0, 12.0], "units": [1, 3, 2], "paid": [True, True, False]}
    )
    selected = sales.filter((Sale.shop == "A") & (Sale.units > 0))
    orders = selected.with_columns((Sale.price * Sale.units).alias("amount"))
    amount = orders.col("amount")
    summary = orders.select(
        amount.sum().alias("revenue"),
        amount.mean().alias("average"),
        (amount * 0.1).sum().alias("tax"),
    )
    assert_type(summary["revenue"], cb.Series[float])
    assert_type(summary.col("average"), cb.Expr[float | None])
    assert_type(summary["tax"], cb.Series[float])
    raw = pl.col("amount")
    assert_frame_equal(summary.raw, orders.raw.select(revenue=raw.sum(), average=raw.mean(), tax=(raw * 0.1).sum()))
    assert summary.raw.row(0) == pytest.approx((34.0, 17.0, 3.4))
    assert_type(Sale.shop.min(), cb.Expr[str | None])
    assert_type(Sale.paid.max(), cb.Expr[bool | None])
    assert_type(Sale.paid.sum(), cb.Expr[int])
    assert_type(Sale.paid.mean(), cb.Expr[float | None])
    assert_type(Sale.paid.all(ignore_nulls=False), cb.Expr[bool])
    assert_type((Sale.units > 1).any(), cb.Expr[bool])
    status = selected.select(
        Sale.shop.min().alias("first"),
        Sale.paid.max().alias("max_paid"),
        Sale.paid.sum().alias("paid_count"),
        Sale.paid.mean().alias("paid_share"),
        Sale.paid.all().alias("all_paid"),
        (Sale.units > 1).any().alias("multiple"),
    )
    assert status.raw.row(0) == ("A", True, 1, 0.5, False, True)


def test_empty_summary() -> None:
    empty = Sale.DataFrame({"shop": [], "price": [], "units": [], "paid": []})
    result = empty.select(
        Sale.price.sum().alias("total"),
        Sale.price.mean().alias("average"),
        Sale.shop.max().alias("shop"),
        Sale.units.min().alias("units"),
        Sale.paid.all().alias("all_paid"),
        Sale.paid.any().alias("any_paid"),
    )
    assert result.raw.row(0) == (0.0, None, None, None, True, False)
    assert result.raw.dtypes == [pl.Float32, pl.Float32, pl.String, pl.Int16, pl.Boolean, pl.Boolean]


def test_aggregation_preserves_sources() -> None:
    df = Sale.DataFrame({"shop": ["A"], "price": [10.0], "units": [1], "paid": [True]})
    unrelated = cb.column("units", pl.Int16)
    with pytest.raises(ValueError, match="Unrelated column: units"):
        df.select((Sale.price * unrelated).sum().alias("total"))
    with pytest.raises(ValueError, match="Unrelated column: units"):
        df.filter((unrelated > 0).all())
