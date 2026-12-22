from typing import assert_type

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

import colbound as cb


class Sale(cb.Schema):
    active = cb.column(pl.Boolean)
    units = cb.column(pl.Int64)


@given(st.lists(st.tuples(st.booleans(), st.integers(min_value=0, max_value=10))))
def test_compound_predicates(rows: list[tuple[bool, int]]) -> None:
    raw = pl.DataFrame(rows, schema={"active": pl.Boolean, "units": pl.Int64}, orient="row")
    sales = Sale.DataFrame(raw)
    active, units = Sale.active, Sale.units
    large = units > units.mean()
    match = (active & large) | (~active & (units > 0))
    assert_type(active & (units > 0), cb.Expr[bool])
    assert_type(large | active, cb.Expr[bool | None, cb.Rows | cb.Scalar])
    assert_type(~large, cb.Expr[bool | None, cb.Rows | cb.Scalar])
    assert_type(match, cb.Expr[bool | None, cb.Rows | cb.Scalar])
    assert_type(sales.filter(match), cb.Frame[Sale])
    flags = sales.select(match.alias("match"), active.not_().alias("inactive"))
    assert_type(flags["match"], cb.Series[bool | None])
    assert_type(flags.col("inactive"), cb.Expr[bool])
    enabled, quantity = pl.col("active"), pl.col("units")
    expected = (enabled & (quantity > quantity.mean())) | (~enabled & (quantity > 0))
    assert_frame_equal(sales.filter(match).raw, raw.filter(expected))
    assert_frame_equal(flags.raw, raw.select(match=expected, inactive=~enabled))
    assert_frame_equal(
        flags.filter(lambda c: c["match"] & ~c["inactive"]).raw,
        flags.raw.filter(pl.col("match") & ~pl.col("inactive")),
    )


@pytest.mark.parametrize("flag", [True, False])
def test_boolean_scalars_in_both_orders(*, flag: bool) -> None:
    sales = Sale.DataFrame({"active": [False, True], "units": [1, 2]})
    active = Sale.active
    above = Sale.units > Sale.units.mean()
    assert_type(flag & active, cb.Expr[bool])
    assert_type(active | flag, cb.Expr[bool])
    assert_type(flag | above, cb.Expr[bool | None, cb.Rows | cb.Scalar])
    assert_type(above & flag, cb.Expr[bool | None, cb.Rows | cb.Scalar])
    actual = sales.select(
        (flag & active).alias("left_and"),
        (active & flag).alias("right_and"),
        (flag | above).alias("left_or"),
        (above | flag).alias("right_or"),
    )
    enabled, units = pl.col("active"), pl.col("units")
    large = units > units.mean()
    expected = sales.raw.select(
        left_and=flag & enabled, right_and=enabled & flag, left_or=flag | large, right_or=large | flag
    )
    assert_frame_equal(actual.raw, expected)


def test_composition_checks_both_sources_even_for_constant_results() -> None:
    sales = Sale.DataFrame({"active": [True], "units": [1]})
    unrelated = cb.column("active", pl.Boolean)
    with pytest.raises(ValueError, match="Unrelated column: active"):
        sales.filter(Sale.active | (False & unrelated))
    with pytest.raises(ValueError, match="Unrelated column: active"):
        sales.select((~unrelated & Sale.active).alias("invalid"))
