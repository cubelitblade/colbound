from typing import Annotated, Literal, assert_type

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

import colbound as cb


class Shipment(cb.Schema):
    quantities: cb.Field[list[int | None]]
    labels: cb.Field[list[str]]


def test_field_and_saved_list_lookup() -> None:
    data = {"quantities": [[1, None], []], "labels": [["a"], []]}
    df = Shipment.DataFrame(data)
    assert_type(df[Shipment.quantities].to_list(), list[list[int | None]])
    assert df[Shipment.quantities].to_list() == data["quantities"]
    saved = Shipment.quantities.alias("saved")
    result = df.select(saved, Shipment.labels.alias("tags"))
    assert_type(result.col(saved), cb.Column[Literal["saved"], list[int | None]])
    assert_type(result.col("tags"), cb.Expr[list[str]])
    assert_type(result["saved"], cb.Series[list[int | None]])
    assert result.select(result.col(saved))["saved"].to_list() == data["quantities"]
    assert result.filter(lambda c: c("saved").is_not_null()).raw.equals(result.raw)
    with pytest.raises(ValueError, match="Unrelated column"):
        result.col(Shipment.quantities.alias("saved"))


class Required(cb.Schema):
    items: cb.Field[list[int]]


class NullableItems(cb.Schema):
    items: cb.Field[list[int | None]]


class NullableList(cb.Schema):
    items: cb.Field[list[int] | None]


class NullableBoth(cb.Schema):
    items: cb.Field[list[int | None] | None]


@given(st.lists(st.none() | st.lists(st.none() | st.integers(-100, 100), max_size=6), max_size=10))
def test_list_and_element_nullability(rows: list[list[int | None] | None]) -> None:
    raw = pl.DataFrame({"items": rows}, schema={"items": pl.List(pl.Int16)})
    for schema, outer, inner in (
        (Required, False, False),
        (NullableItems, False, True),
        (NullableList, True, False),
        (NullableBoth, True, True),
    ):
        if not outer and None in rows:
            with pytest.raises(ValueError, match="items contains nulls"):
                schema.DataFrame(raw)
        elif not inner and any(row is not None and None in row for row in rows):
            with pytest.raises(ValueError, match="items contains null elements"):
                schema.DataFrame(raw)
        else:
            df = schema.DataFrame(raw)
            assert df.raw is raw
            assert_frame_equal(df.select(schema.items.alias("items")).raw, raw)


def test_physical_list_dtypes_and_empty_construction() -> None:
    class Model(cb.Schema):
        flags: cb.Field[list[bool | None] | None]
        costs: cb.Field[Annotated[list[float | None], pl.List(pl.Float32)]]
        counts: cb.Field[list[Annotated[int, pl.Int16]]]

    df = Model.DataFrame({"flags": [None, [None]], "costs": [[], [None]], "counts": [[], []]})
    assert df.raw.dtypes == [pl.List(pl.Boolean), pl.List(pl.Float32), pl.List(pl.Int16)]
    empty = Model.DataFrame({"flags": [], "costs": [], "counts": []})
    assert empty.raw.schema == df.raw.schema
    with pytest.raises(TypeError, match="costs requires"):
        Model.DataFrame(df.raw.cast({"costs": pl.List(pl.Float64)}))

    class Exact(cb.Schema):
        counts: cb.Field[Annotated[list[int], pl.List(pl.Int16)]]

    assert Exact.DataFrame({"counts": [[]]}).raw.dtypes == [pl.List(pl.Int16)]
    with pytest.raises(ValueError, match="null elements"):
        Exact.DataFrame({"counts": [[None]]})


@pytest.mark.parametrize("dtype", [pl.List(pl.Boolean), pl.List(pl.Null), pl.List(pl.List(pl.Int64)), pl.Int64])
def test_reject_wrong_element_type_even_when_empty(dtype: pl.DataType | type[pl.DataType]) -> None:
    raw = pl.DataFrame(schema={"items": dtype})
    with pytest.raises(TypeError, match="items requires"):
        Required.DataFrame(raw)


@pytest.mark.parametrize(
    "annotation",
    [
        cb.Field[list[list[int]]],
        cb.Field[list[int | str]],
        cb.Field[Annotated[list[int], pl.List(pl.Date)]],
        cb.Field[Annotated[list[str], pl.List(pl.Int32)]],
    ],
)
def test_invalid_list_declarations(annotation: object) -> None:
    with pytest.raises(TypeError, match=r"Unsupported|one value type|Incompatible"):
        type("Invalid", (cb.Schema,), {"__annotations__": {"items": annotation}})


def test_mixed_batches_and_group_keys() -> None:
    items = cb.column("items", list[int | None])
    labels = cb.column("labels", list[str])
    rate = cb.column("rate", pl.Float32)
    qty = cb.column("qty", pl.Int16)
    raw = pl.DataFrame(
        {"items": [[None, 1]], "labels": [["A"]], "rate": [3.0], "qty": [1]},
        schema={"items": pl.List(pl.UInt16), "labels": pl.List(pl.String), "rate": pl.Float32, "qty": pl.Int16},
    )
    df = cb.from_polars(raw, items, labels, rate, qty)
    assert_type(df["items"], cb.Series[list[int | None]])
    saved = items.alias("saved")
    extra = df.with_columns(saved, labels.alias("tags"), qty.alias("count"), rate.alias("price"))
    assert_type(extra.col("tags"), cb.Expr[list[str]])
    assert_type(extra.col("count"), cb.Expr[int])
    assert_type(extra.col("items"), cb.Expr[list[int | None]])
    out = extra.select(extra.col(saved), labels, qty, rate)
    assert_type(out.col(saved), cb.Column[Literal["saved"], list[int | None]])
    assert_type(out["rate"], cb.Series[float])
    assert out["saved"].to_list() == [[None, 1]]
    assert out.raw.schema["saved"] == pl.List(pl.UInt16)
    grouped = df.group_by(labels, qty).agg(items.count().alias("present"))
    assert_type(grouped["labels"], cb.Series[list[str]])
    assert_type(grouped["present"], cb.Series[int])
    assert grouped.raw.rows() == [(["A"], 1, 1)]


@pytest.mark.parametrize("rows", [[], [[1, 2], [3]], [[]]])
def test_list_extrema_follow_native_support(rows: list[list[int]]) -> None:
    items = cb.column("items", list[int])
    raw = pl.DataFrame({"items": rows}, schema={"items": pl.List(pl.Int16)})
    df = cb.from_polars(raw, items)

    def extrema() -> pl.DataFrame:
        result = df.select(items.min().alias("low"), items.max().alias("high"))
        assert_type(result["low"], cb.Series[list[int] | None])
        assert result["low"].to_list() == result.raw["low"].to_list()
        return result.raw

    try:
        expected = raw.select(low=pl.col("items").min(), high=pl.col("items").max())
    except pl.exceptions.InvalidOperationError:
        with pytest.raises(pl.exceptions.InvalidOperationError):
            extrema()
    else:
        assert_frame_equal(extrema(), expected)
