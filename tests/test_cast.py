from typing import assert_type

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import colbound as cb


class Order(cb.Schema):
    code: cb.String
    quantity: cb.Int64
    price: cb.Field[float | None]


class Output(cb.Schema):
    quantity: cb.Int8
    parsed: cb.Field[int | None]


def test_cast_preserves_input_nulls_and_uses_polars_truncation() -> None:
    df = Order.DataFrame({"code": ["1", "2", "3"], "quantity": [1, 0, -1], "price": [1.9, None, -1.9]})
    truncated = Order.price.cast(pl.Int32)
    assert_type(truncated, cb.Expr[int | None])
    result = df.select(
        truncated.alias("whole"),
        Order.quantity.cast(pl.Boolean()).alias("present"),
        Order.quantity.cast(pl.String).alias("label"),
        Order.code.cast(pl.Float32, strict=True).alias("rate"),
    )
    assert_type(result["whole"], cb.Series[int | None])
    assert_type(result["present"], cb.Series[bool])
    assert_type(result["label"], cb.Series[str])
    assert_type(result["rate"], cb.Series[float])
    assert result["whole"].to_list() == [1, None, -1]
    assert_frame_equal(
        result.raw,
        df.raw.select(
            whole=pl.col("price").cast(pl.Int32),
            present=pl.col("quantity").cast(pl.Boolean),
            label=pl.col("quantity").cast(pl.String),
            rate=pl.col("code").cast(pl.Float32),
        ),
    )


def test_invalid_values_raise_or_become_null() -> None:
    df = Order.DataFrame({"code": ["7", "bad"], "quantity": [128, 1], "price": [None, float("nan")]})
    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.select(Order.code.cast(pl.Int64).alias("parsed"))
    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.select(Order.quantity.cast(pl.Int8).bind(Output.quantity))

    parsed = Order.code.cast(pl.Int64, strict=False)
    assert_type(parsed, cb.Expr[int | None])
    result = df.with_columns(
        parsed.alias("parsed"),
        Order.quantity.cast(pl.Int8(), strict=False).alias("small"),
        Order.price.cast(pl.Int32, strict=False).alias("whole"),
    )
    assert_type(result["small"], cb.Series[int | None])
    assert result["parsed"].to_list() == [7, None]
    assert result["small"].to_list() == [None, 1]
    assert result["whole"].to_list() == [None, None]
    assert df.select(parsed.implode().alias("codes"))["codes"].to_list() == [[7, None]]


@pytest.mark.parametrize("strict", [True, False])
def test_dynamic_strictness_preserves_nullable_output(*, strict: bool) -> None:
    df = Order.DataFrame({"code": ["42"], "quantity": [2], "price": [0.5]})
    parsed = Order.code.cast(pl.Int32, strict=strict)
    total = Order.quantity.sum().cast(pl.Float64, strict=strict)
    assert_type(parsed, cb.Expr[int | None])
    assert_type(total, cb.Expr[float | None, cb.Scalar])
    result = df.select(parsed.alias("number"))
    assert_type(result.col("number"), cb.Expr[int | None])
    assert result.select(result.col("number").bind(Output.parsed)).raw.rows() == [(42,)]
    assert df.select(parsed.bind(Output.parsed)).raw.rows() == [(42,)]


def test_conversion_preserves_shape_and_changes_physical_dtype() -> None:
    df = Order.DataFrame({"code": ["a", "a", "b"], "quantity": [1, 2, 3], "price": [0.5, None, None]})
    small = Order.quantity.cast(pl.Int8)
    total = Order.quantity.sum().cast(pl.Float64)
    mean = Order.price.mean().cast(pl.Int32)
    assert_type(small, cb.Expr[int])
    assert_type(total, cb.Expr[float, cb.Scalar])
    assert_type(mean, cb.Expr[int | None, cb.Scalar])
    with pytest.raises(TypeError, match="quantity requires Int8, got Int64"):
        df.select(Order.quantity.bind(Output.quantity))
    assert df.select(small.bind(Output.quantity)).raw.dtypes == [pl.Int8]
    result = df.group_by(Order.code, maintain_order=True).agg(
        small.alias("items"), total.alias("total"), mean.alias("avg")
    )
    assert_type(result["items"], cb.Series[list[int]])
    assert_type(result["total"], cb.Series[float])
    assert_type(result["avg"], cb.Series[int | None])
    assert result.raw.rows() == [("a", [1, 2], 3.0, 0), ("b", [3], 3.0, None)]
    assert result.raw.dtypes == [pl.String, pl.List(pl.Int8), pl.Float64, pl.Int32]
    assert df.filter(Order.quantity < 0).select(mean.alias("avg")).raw.rows() == [(None,)]


def test_cast_retains_source_identity() -> None:
    df = Order.DataFrame({"code": ["a"], "quantity": [1], "price": [0.5]})
    foreign = cb.column("quantity", pl.Int64)
    with pytest.raises(ValueError, match="Unrelated column: quantity"):
        df.select((Order.quantity + foreign).cast(pl.Float32).alias("amount"))
