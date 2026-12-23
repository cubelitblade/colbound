from typing import Annotated, assert_type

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
    assert_type(Sale.shop.min(), cb.Expr[str | None, cb.Scalar])
    assert_type(Sale.paid.max(), cb.Expr[bool | None, cb.Scalar])
    assert_type(Sale.paid.sum(), cb.Expr[int, cb.Scalar])
    assert_type(Sale.paid.mean(), cb.Expr[float | None, cb.Scalar])
    assert_type(Sale.paid.all(ignore_nulls=False), cb.Expr[bool, cb.Scalar])
    assert_type((Sale.units > 1).any(), cb.Expr[bool, cb.Scalar])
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


@pytest.mark.parametrize("skip", [True, False])
def test_dynamic_null_skipping_survives_projection_and_binding(*, skip: bool) -> None:
    class Payment(cb.Schema):
        shop: cb.String
        paid: cb.Field[bool | None]

    class Summary(cb.Schema):
        complete: cb.Field[bool | None]
        flags: cb.Field[list[bool | None]]

    df = Payment.DataFrame({"shop": ["A", "A", "B", "B"], "paid": [True, None, False, None]})
    paid = Payment.paid
    complete = paid.all(ignore_nulls=skip)
    some = paid.any(ignore_nulls=skip)
    assert_type(complete, cb.Expr[bool | None, cb.Scalar])
    assert_type(some, cb.Expr[bool | None, cb.Scalar])
    assert_type(paid.all(), cb.Expr[bool, cb.Scalar])
    assert_type(paid.any(ignore_nulls=True), cb.Expr[bool, cb.Scalar])
    assert_type(paid.is_null().any(ignore_nulls=skip), cb.Expr[bool, cb.Scalar])

    groups = df.group_by(Payment.shop, maintain_order=True)
    all_paid = complete.alias("all")
    any_paid = some.alias("any")
    assert_type(df.select(all_paid)["all"], cb.Series[bool | None])
    assert_type(df.with_columns(any_paid).col("any"), cb.Expr[bool | None])
    result = groups.agg(all_paid, any_paid, paid.count().alias("known"))
    assert_type(result["all"], cb.Series[bool | None])
    assert_type(result["any"].to_list(), list[bool | None])
    assert result["all"].to_list() == ([True, False] if skip else [None, False])
    assert result["any"].to_list() == ([True, False] if skip else [True, None])

    rebound = result.select(result.col("all").to(Summary.complete))
    assert rebound.raw["complete"].equals(result.raw["all"])
    flags = complete.implode().to(Summary.flags)
    assert df.filter(Payment.shop == "A").select(flags).raw.rows() == [([True if skip else None],)]
    assert groups.agg(complete.to(Summary.complete)).raw["complete"].equals(result.raw["all"])


def test_nullable_binding_still_checks_physical_dtype() -> None:
    class Target(cb.Schema):
        total: cb.Field[Annotated[int | None, pl.Int32]]

    units = cb.column("units", pl.Int64)
    df = cb.from_polars(pl.DataFrame({"units": [1, 2]}), units)
    total = units.sum().to(Target.total)
    with pytest.raises(TypeError, match="total requires Int32, got Int64"):
        df.select(total)


def test_operations_preserve_scalar_results_and_broadcast_against_rows() -> None:
    sales = Sale.DataFrame(
        {"shop": ["A", "A", "B"], "price": [1.0, 2.0, 3.0], "units": [1, 2, 3], "paid": [True, False, True]}
    )
    qty = Sale.units
    total = qty.sum()
    mean = qty.mean()
    rate = total / qty.len()
    active = (total > 2) & ~Sale.paid.all()
    assert_type(qty.count(), cb.Expr[int, cb.Scalar])
    assert_type(qty.len(), cb.Expr[int, cb.Scalar])
    assert_type(rate, cb.Expr[float, cb.Scalar])
    assert_type((total + 2) * 3, cb.Expr[int, cb.Scalar])
    assert_type(10 - total, cb.Expr[int, cb.Scalar])
    assert_type(2 / total, cb.Expr[float, cb.Scalar])
    assert_type(mean.is_null(), cb.Expr[bool, cb.Scalar])
    assert_type(mean.eq_missing(rate), cb.Expr[bool, cb.Scalar])
    assert_type(active, cb.Expr[bool, cb.Scalar])
    assert_type(True | active, cb.Expr[bool, cb.Scalar])
    assert_type(qty - mean, cb.Expr[float | None, cb.Rows | cb.Scalar])
    assert_type(mean - qty, cb.Expr[float | None, cb.Rows | cb.Scalar])
    summary = sales.group_by(Sale.shop, maintain_order=True).agg(rate.alias("rate"), active.alias("active"))
    assert summary.raw.rows() == [("A", 1.5, True), ("B", 3.0, False)]
    assert_type(summary.col("rate"), cb.Expr[float])
    assert_type(summary.col("active"), cb.Expr[bool])
    centered = sales.select((qty - mean).alias("difference"))
    assert centered["difference"].to_list() == [-1.0, 0.0, 1.0]


def test_aggregation_preserves_sources() -> None:
    df = Sale.DataFrame({"shop": ["A"], "price": [10.0], "units": [1], "paid": [True]})
    unrelated = cb.column("units", pl.Int16)
    with pytest.raises(ValueError, match="Unrelated column: units"):
        df.select((Sale.price * unrelated).sum().alias("total"))
    with pytest.raises(ValueError, match="Unrelated column: units"):
        df.filter((unrelated > 0).all())
