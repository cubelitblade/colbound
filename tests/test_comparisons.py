from typing import assert_type

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

import colbound as cb


class Sale(cb.Schema):
    shop = cb.column(pl.String)
    units = cb.column(pl.Int64)
    price = cb.column(pl.Float64)
    active = cb.column(pl.Boolean)


SALES = Sale.DataFrame(
    {"shop": ["A", "B", "A"], "units": [1, 2, 0], "price": [1.0, 1.5, 0.5], "active": [True, True, False]}
)


def test_comparison_operators_and_methods() -> None:
    shop, units, price, active = Sale.shop, Sale.units, Sale.price, Sale.active
    threshold = 1
    operators = SALES.select(
        (shop == "A").alias("local"),
        (units != active).alias("different"),
        (units < price).alias("below"),
        (shop <= "A").alias("first"),
        (threshold < units).alias("multiple"),
        (price >= units).alias("enough"),
    )
    methods = SALES.select(
        shop.eq("A").alias("local"),
        units.ne(active).alias("different"),
        units.lt(price).alias("below"),
        shop.le("A").alias("first"),
        units.gt(threshold).alias("multiple"),
        price.ge(units).alias("enough"),
    )
    assert_type(operators["different"], cb.Series[bool])
    assert_type(methods.col("enough"), cb.Expr[bool])
    expected = SALES.raw.select(
        local=pl.col("shop") == "A",
        different=pl.col("units") != pl.col("active"),
        below=pl.col("units") < pl.col("price"),
        first=pl.col("shop") <= "A",
        multiple=pl.col("units") > threshold,
        enough=pl.col("price") >= pl.col("units"),
    )
    assert_frame_equal(operators.raw, expected)
    assert_frame_equal(methods.raw, expected)


@given(st.lists(st.integers(min_value=-100, max_value=100), max_size=30))
def test_comparing_with_a_nullable_mean(values: list[int]) -> None:
    units = cb.column("units", pl.Int64)
    df = cb.from_polars(pl.DataFrame({"units": values}, schema={"units": pl.Int64}), units)
    avg = units.mean()
    above = units > avg
    assert_type(above, cb.Expr[bool | None, cb.Rows | cb.Scalar])
    assert_type(avg <= units, cb.Expr[bool | None, cb.Rows | cb.Scalar])
    result = df.select(above.alias("above"), avg.eq_missing(avg).alias("same"))
    assert_type(result["above"], cb.Series[bool | None])
    assert_type(result.col("same"), cb.Expr[bool])
    raw = pl.col("units")
    expected = df.raw.select(above=raw > raw.mean(), same=raw.mean().eq_missing(raw.mean()))
    assert_frame_equal(result.raw, expected)
    assert_frame_equal(df.filter(above).raw, df.raw.filter(raw > raw.mean()))
    assert_frame_equal(df.filter(lambda c: c["units"] > avg).raw, df.raw.filter(raw > raw.mean()))


def test_null_literal_keeps_polars_warning_and_filter_semantics() -> None:
    with pytest.warns(UserWarning, match="Comparisons with None"):
        predicate = Sale.units.eq(None)
    assert_type(predicate, cb.Expr[bool | None])
    assert SALES.select(predicate.alias("matches"))["matches"].to_list() == [None, None, None]
    assert SALES.filter(predicate).raw.is_empty()
    with pytest.warns(UserWarning, match="Comparisons with None"):
        unequal = Sale.shop.ne(None)
    assert SALES.filter(unequal).raw.is_empty()


def test_comparisons_validate_both_inputs() -> None:
    unrelated = cb.column("units", pl.Int64)
    with pytest.raises(ValueError, match="Unrelated column: units"):
        SALES.filter(Sale.units == unrelated)
    with pytest.raises(ValueError, match="Unrelated column: units"):
        SALES.filter(unrelated.ne_missing(Sale.units))


def test_comparisons_cannot_be_used_as_python_booleans() -> None:
    units = Sale.units
    assert SALES.filter(units == Sale.units).raw.equals(SALES.raw)
    with pytest.raises(TypeError, match="truth value"):
        bool(units == Sale.units)
    with pytest.raises(TypeError, match="truth value"):
        SALES.filter(0 < units < 3)
    with pytest.raises(TypeError, match="unhashable"):
        hash(units)
