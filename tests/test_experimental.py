from typing import assert_type

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from colbound import experimental as cx


class Sale:
    shop = cx.column("shop", pl.String)
    amount = cx.column("amount", pl.Int64)


RAW = pl.DataFrame({"shop": ["A", "B", "C"], "amount": [60, 100, 140]})
SALES = cx.from_polars(RAW, Sale.shop, Sale.amount)


def test_inline_projection_and_filter() -> None:
    projected = SALES.select(Sale.shop, (Sale.amount * 0.1).alias("tax"), (Sale.amount * 0.05).alias("fee"))
    assert_type(projected["shop"].to_list(), list[str])
    assert_type(projected["fee"], cx.Series[float])
    assert_type(projected.col("tax"), cx.Expr[float])
    result = projected.filter(lambda c: c["tax"] > 10)
    assert_type(result["tax"].to_list(), list[float])
    assert result["tax"].to_list() == [14.0]
    assert result["shop"].to_list() == ["C"]
    expected = RAW.select("shop", (pl.col("amount") * 0.1).alias("tax"), (pl.col("amount") * 0.05).alias("fee")).filter(
        pl.col("tax") > 10
    )
    assert_frame_equal(result.raw, expected)


def test_with_columns_and_references() -> None:
    tax = (Sale.amount * 0.1).alias("tax")
    enriched = SALES.with_columns(tax)
    assert_type(enriched["amount"].to_list(), list[int])
    assert_type(enriched["tax"].to_list(), list[float])
    result = enriched.pipe(lambda df: df.with_columns((Sale.amount + df.col("tax")).alias("total")))
    assert_type(result["total"].to_list(), list[float])
    assert result["total"].to_list() == [66.0, 110.0, 154.0]
    only = result.select(Sale.shop, tax.ref)
    assert only.filter(tax.ref > 10)["shop"].to_list() == ["C"]
    with pytest.raises(KeyError, match="amount"):
        only.select(tax)
    assert SALES.raw.columns == ["shop", "amount"]


@pytest.mark.parametrize("values", [[1, 2], [1, 3], []])
def test_mean(values: list[int]) -> None:
    raw = pl.DataFrame({"amount": values}, schema={"amount": pl.Int64})
    df = cx.from_polars(raw, Sale.amount)
    result = df.select(Sale.amount.mean().alias("average"))
    assert_type(result["average"].to_list(), list[float | None])
    assert_frame_equal(result.raw, raw.select(pl.col("amount").mean().alias("average")))
    assert result["average"].to_list() == ([sum(values) / len(values)] if values else [None])


def test_reference_reads_the_saved_value() -> None:
    tax = (Sale.amount * 0.1).alias("tax")
    doubled = (Sale.amount * 2).to(Sale.amount)
    out = SALES.with_columns(tax).select(doubled, tax.ref)
    assert_type(out["amount"].to_list(), list[int])
    assert out["amount"].to_list() == [120, 200, 280]
    assert out.filter(tax.ref > 10)["tax"].to_list() == [14.0]
    assert out.select(tax)["tax"].to_list() == [12.0, 20.0, 28.0]
    assert SALES["amount"].to_list() == [60, 100, 140]


def test_explicit_float_output_and_unusual_names() -> None:
    rate = cx.column("rate", pl.Float64)
    frame = cx.from_polars(pl.DataFrame({"rate": [0.5, 1.5]}), rate)
    total = cx.column("tax paid", pl.Float64)
    result = frame.select((rate * 2).to(total), (rate + rate).alias("filter"))
    assert_type(result["tax paid"].to_list(), list[float])
    assert result["tax paid"].to_list() == [1.0, 3.0]
    assert result.filter(lambda s: s["filter"] > 2)["filter"].to_list() == [3.0]


def test_reject_mismatched_native_input() -> None:
    with pytest.raises(TypeError, match="amount requires Int64"):
        cx.from_polars(RAW.with_columns(pl.col("amount") * 0.1), Sale.shop, Sale.amount)
    with pytest.raises(ValueError, match="in order"):
        cx.from_polars(RAW, Sale.amount, Sale.shop)
    with pytest.raises(ValueError, match="amount contains nulls"):
        cx.from_polars(pl.DataFrame({"amount": [None, 1]}), Sale.amount)


def test_reject_wrong_sources_and_duplicate_names() -> None:
    other = cx.column("amount", pl.Int64)
    with pytest.raises(ValueError, match="Unrelated column"):
        SALES.filter(other > 10)
    tax = (Sale.amount * 0.1).alias("tax")
    with pytest.raises(KeyError, match="tax"):
        SALES.with_columns(tax, (Sale.amount + tax.ref).alias("total"))
    with pytest.raises(ValueError, match="Duplicate output"):
        SALES.with_columns(Sale.amount)
    with pytest.raises(ValueError, match="Duplicate output"):
        SALES.select(tax, tax)


def test_replacing_a_column_keeps_the_original_contract() -> None:
    projected = SALES.select((Sale.amount * 0.1).alias("amount"))
    assert_type(projected.col("amount"), cx.Expr[float])
    assert_type(SALES.col("amount"), cx.Expr[int])
    assert projected["amount"].to_list() == [6.0, 10.0, 14.0]
    with pytest.raises(ValueError, match="Unrelated column"):
        projected.select(Sale.amount)


def test_equal_and_compare_stored_output() -> None:
    small = SALES.filter(Sale.shop.eq("A"))
    assert small["amount"].to_list() == [60]
    doubled = small.select((Sale.amount + Sale.amount).alias("twice"))
    assert_type(doubled["twice"].to_list(), list[int])
    assert doubled["twice"].to_list() == [120]
    assert doubled.filter(doubled.col("twice") > 120).raw.is_empty()
