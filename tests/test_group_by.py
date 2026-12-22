from typing import assert_type

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

import colbound as cb


class Sale(cb.Schema):
    shop = cb.column(pl.String)
    price = cb.column(pl.Float64)
    qty = cb.column(pl.Int64)


SALES = Sale.DataFrame({"shop": ["A", "B", "A"], "price": [10.0, 15.0, 12.0], "qty": [1, 3, 2]})


def test_group_orders_and_query_summary() -> None:
    orders = SALES.with_columns((Sale.price * Sale.qty).alias("amount"))
    amount = orders.col("amount")
    grouped = orders.group_by(Sale.shop, maintain_order=True)
    summary = grouped.agg(
        amount.sum().alias("revenue"),
        Sale.qty.sum().alias("units"),
        Sale.price.mean().alias("average_price"),
        (Sale.qty > 1).all().alias("all_multi"),
    )
    assert_type(summary["revenue"], cb.Series[float])
    assert_type(summary.col("units"), cb.Expr[int])
    assert_type(summary.col("average_price"), cb.Expr[float | None])
    assert_type(summary["all_multi"], cb.Series[bool])
    expected = orders.raw.group_by("shop", maintain_order=True).agg(
        revenue=pl.col("amount").sum(),
        units=pl.col("qty").sum(),
        average_price=pl.col("price").mean(),
        all_multi=(pl.col("qty") > 1).all(),
    )
    assert_frame_equal(summary.raw, expected)
    assert summary.filter(lambda c: c["revenue"] > 35).raw.rows() == [("B", 45.0, 3, 15.0, True)]
    assert grouped.agg(Sale.qty.mean().alias("avg"))["avg"].to_list() == [1.5, 3.0]
    assert grouped.agg().raw.rows() == [("A",), ("B",)]


@given(st.lists(st.tuples(st.sampled_from(["B", "A", "C"]), st.integers(min_value=0, max_value=10)), max_size=30))
def test_multiple_keys_and_computed_aggregates(rows: list[tuple[str, int]]) -> None:
    shop = cb.column("shop", pl.String)
    qty = cb.column("qty", pl.Int64)
    raw = pl.DataFrame(rows, schema={"shop": pl.String, "qty": pl.Int64}, orient="row")
    df = cb.from_polars(raw, shop, qty)
    result = df.group_by(shop, (qty > 1).alias("multi"), maintain_order=True).agg(
        (qty.sum() / qty.len()).alias("per_order"), qty.len().alias("orders")
    )
    assert_type(result["shop"], cb.Series[str])
    assert_type(result.col("multi"), cb.Expr[bool])
    assert_type(result["per_order"], cb.Series[float])
    assert_type(result["orders"], cb.Series[int])
    q = pl.col("qty")
    expected = raw.group_by("shop", (q > 1).alias("multi"), maintain_order=True).agg(
        per_order=q.sum() / q.len(), orders=q.len()
    )
    assert_frame_equal(result.raw, expected)


def test_key_and_aggregate_names_and_sources() -> None:
    foreign = cb.column("shop", pl.String)
    with pytest.raises(ValueError, match="Unrelated column: shop"):
        SALES.group_by(foreign)
    with pytest.raises(ValueError, match="Unrelated column: shop"):
        SALES.group_by(Sale.shop).agg(foreign.count().alias("orders"))
    with pytest.raises(ValueError, match="Duplicate output: shop"):
        SALES.group_by(Sale.shop, Sale.shop)
    grouped = SALES.group_by(Sale.shop)
    with pytest.raises(ValueError, match="Duplicate output: shop"):
        grouped.agg(Sale.qty.sum().alias("shop"))
    with pytest.raises(ValueError, match="Duplicate output: total"):
        grouped.agg(Sale.qty.sum().alias("total"), Sale.price.mean().alias("total"))
    with pytest.raises(TypeError, match=r"quantities.*list"):
        grouped.agg(Sale.qty.alias("quantities"))


def test_group_by_stored_column_and_read_named_aggregates() -> None:
    shop = Sale.shop.alias("store")
    other = Sale.shop.alias("other")
    orders = SALES.with_columns(shop, other)
    average = Sale.qty.mean().alias("avg")
    total = Sale.qty.sum().alias("total")
    summary = orders.group_by(orders.col(shop), maintain_order=True).agg(average, total)
    assert_type(summary["store"], cb.Series[str])
    assert summary.select(summary.col(shop), summary.col(average)).raw.rows() == [("A", 1.5), ("B", 3.0)]
    combined = summary.select(summary.col(total).sum().alias("combined"))
    assert combined["combined"].to_list() == [6]
