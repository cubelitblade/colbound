from typing import Literal, assert_type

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
    with pytest.raises(ValueError, match="Unrelated column: shop"):
        grouped.agg(foreign.alias("shops"))
    with pytest.raises(ValueError, match="Duplicate output: detail"):
        grouped.agg(Sale.qty.alias("detail"), Sale.qty.implode().alias("detail"))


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


def test_mixed_rows_scalars_and_explicit_collection() -> None:
    qty = Sale.qty
    detail = qty.alias("detail")
    total = qty.sum().alias("total")
    items = qty.implode().alias("items")
    delta = (qty - qty.mean()).alias("delta")
    summary = SALES.group_by(Sale.shop.alias("store"), maintain_order=True).agg(
        detail, total, items, delta, qty.mean().alias("avg"), (qty > 1).alias("flags")
    )
    assert_type(summary["detail"], cb.Series[list[int]])
    assert_type(summary["total"], cb.Series[int])
    assert_type(summary["items"], cb.Series[list[int]])
    assert_type(summary["delta"], cb.Series[list[float | None]])
    assert_type(summary["avg"], cb.Series[float | None])
    assert_type(summary["flags"], cb.Series[list[bool]])
    assert_type(summary.col(detail), cb.Column[Literal["detail"], list[int]])
    assert_type(summary.col(items), cb.Column[Literal["items"], list[int]])
    assert_type(summary.col(delta), cb.Column[Literal["delta"], list[float | None]])
    assert_type(summary.col(total), cb.Column[Literal["total"], int])
    assert summary.raw.rows() == [
        ("A", [1, 2], 3, [1, 2], [-0.5, 0.5], 1.5, [False, True]),
        ("B", [3], 3, [3], [0.0], 3.0, [True]),
    ]
    filtered = summary.filter(lambda c: c(detail).is_not_null() & (c(total) > 0))
    assert filtered.select(filtered.col(detail))["detail"].to_list() == [[1, 2], [3]]
    assert_type(SALES.select(detail).col(detail), cb.Column[Literal["detail"], int])
    with pytest.raises(ValueError, match="Unrelated column: detail"):
        summary.col(qty.alias("detail"))


@given(st.lists(st.tuples(st.sampled_from(["A", "B"]), st.integers(-100, 100)), max_size=30))
def test_implicit_and_explicit_collection_preserve_dtype(rows: list[tuple[str, int]]) -> None:
    shop = cb.column("shop", pl.String)
    qty = cb.column("qty", pl.Int16)
    raw = pl.DataFrame(rows, schema={"shop": pl.String, "qty": pl.Int16}, orient="row")
    df = cb.from_polars(raw, shop, qty)
    output = df.group_by(shop, maintain_order=True).agg(qty.alias("detail"), qty.implode().alias("explicit"))
    expected = raw.group_by("shop", maintain_order=True).agg(detail=pl.col("qty"), explicit=pl.col("qty").implode())
    assert_frame_equal(output.raw, expected)
    assert_type(output["detail"], cb.Series[list[int]])
    assert_type(output["explicit"], cb.Series[list[int]])
    assert output["detail"].to_list() == output["explicit"].to_list()
    assert output.raw.dtypes == [pl.String, pl.List(pl.Int16), pl.List(pl.Int16)]
    assert df.select(qty.implode().alias("all"))["all"].to_list() == [raw["qty"].to_list()]


def test_materialized_list_does_not_rebind_original_scalar_expression() -> None:
    qty = cb.column("qty", pl.Int64)
    shop = cb.column("shop", pl.String)
    raw = SALES.raw.select("shop", "qty")
    df = cb.from_polars(raw, shop, qty)
    original = qty.to(qty)
    out = df.group_by(shop, maintain_order=True).agg(original)
    assert_type(out.col(original), cb.Column[Literal["qty"], list[int]])
    assert out.select(out.col(original))["qty"].to_list() == [[1, 2], [3]]
    with pytest.raises(ValueError, match="Unrelated column: qty"):
        out.select(original)
    with pytest.raises(ValueError, match="Unrelated column: qty"):
        out.select(qty.sum().alias("old_total"))


@pytest.mark.parametrize("collect", [True, False])
def test_conditional_collection(*, collect: bool) -> None:
    qty = Sale.qty
    choice = (qty if collect else qty.sum()).alias("choice")
    total = qty.sum().alias("total")
    groups = SALES.group_by(Sale.shop, maintain_order=True)
    only = groups.agg(choice)
    pair = groups.agg(choice, total)
    reverse = groups.agg(total, choice)
    common = (total, qty.mean().alias("avg"))
    wide = groups.agg(qty.alias("choice"), *common) if collect else groups.agg(qty.sum().alias("choice"), *common)
    assert_type(wide["choice"], cb.Series[list[int]] | cb.Series[int])
    assert_type(wide["total"], cb.Series[int])
    assert_type(wide["avg"], cb.Series[float | None])
    assert wide["choice"].to_list() == pair["choice"].to_list()
    assert_type(only["choice"], cb.Series[list[int]] | cb.Series[int])
    assert_type(pair["choice"], cb.Series[list[int]] | cb.Series[int])
    assert_type(reverse["choice"], cb.Series[list[int]] | cb.Series[int])
    assert_type(pair["total"], cb.Series[int])
    assert pair["choice"].to_list() == ([[1, 2], [3]] if collect else [3, 3])
    assert only["choice"].to_list() == pair["choice"].to_list() == reverse["choice"].to_list()
