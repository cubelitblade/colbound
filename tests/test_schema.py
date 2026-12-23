from typing import Annotated, assert_type

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import colbound as cb


class Sale(cb.Schema):
    shop: cb.Field[str]
    units: cb.Field[int]
    price: cb.Field[Annotated[float | None, pl.Float32]]


class Stock(cb.Schema):
    shop: cb.String
    units: cb.UInt32


def test_construct_and_validate_input() -> None:
    df = Sale.DataFrame({"units": [2], "shop": ["A"], "price": [None]})
    assert df.raw.schema == pl.Schema({"shop": pl.String, "units": pl.Int64, "price": pl.Float32})
    assert df.raw.row(0) == ("A", 2, None)
    assert Sale.DataFrame({"shop": [], "units": [], "price": []}).raw.schema == df.raw.schema
    assert Sale.DataFrame(df.raw).raw is df.raw
    assert Stock.DataFrame({"shop": ["A"], "units": [2]}).raw.dtypes == [pl.String, pl.UInt32]


class Shipment(cb.Schema):
    shop: cb.String
    quantity: cb.Field[int]
    price: cb.Field[Annotated[float | None, pl.Float32]]
    paid: cb.Boolean
    items: cb.Field[list[int | None] | None]


def test_field_annotations_preserve_precision_and_nullability() -> None:
    raw = pl.DataFrame(
        {
            "shop": ["A", "B"],
            "quantity": [2, 4],
            "price": [1.5, None],
            "paid": [True, False],
            "items": [[1, None], None],
        },
        schema_overrides={"quantity": pl.UInt16, "price": pl.Float32},
    )
    df = Shipment.DataFrame(raw)
    assert df.raw is raw
    assert_type(df[Shipment.shop], cb.Series[str])
    assert_type(df[Shipment.quantity], cb.Series[int])
    assert_type(df[Shipment.price], cb.Series[float | None])
    assert_type(df[Shipment.paid], cb.Series[bool])
    assert_type(df[Shipment.items], cb.Series[list[int | None] | None])
    assert df[Shipment.items].to_list() == [[1, None], None]
    priced = df.filter(Shipment.paid).with_columns((Shipment.quantity * Shipment.price).alias("total"))
    assert_type(priced["total"], cb.Series[float | None])
    assert priced["total"].to_list() == [3.0]
    with pytest.raises(TypeError, match="price requires Float32"):
        Shipment.DataFrame(raw.cast({"price": pl.Float64}))


def test_exact_field_aliases() -> None:
    class Numbers(cb.Schema):
        signed: cb.Int8
        unsigned: cb.UInt32
        real: cb.Float64

    df = Numbers.DataFrame({"signed": [-1], "unsigned": [2], "real": [0.5]})
    assert df.raw.dtypes == [pl.Int8, pl.UInt32, pl.Float64]
    assert_type(df[Numbers.signed], cb.Series[int])
    assert_type(df[Numbers.unsigned], cb.Series[int])
    assert_type(df[Numbers.real], cb.Series[float])
    with pytest.raises(TypeError, match="signed requires Int8"):
        Numbers.DataFrame(df.raw.cast({"signed": pl.Int64}))
    with pytest.raises(ValueError, match="real contains nulls"):
        Numbers.DataFrame({"signed": [1], "unsigned": [2], "real": [None]})


def test_field_requires_a_matching_python_value_type() -> None:
    with pytest.raises(TypeError, match="Python value type"):

        class InvalidDtype(cb.Schema):
            qty: cb.Field[pl.Int32]

    with pytest.raises(TypeError, match="Incompatible"):

        class InvalidPrecision(cb.Schema):
            qty: cb.Field[Annotated[int, pl.Float32]]


@pytest.mark.parametrize("dtype", [pl.Int32, pl.UInt64, pl.Int64])
def test_python_types_preserve_native_precision(dtype: type[pl.DataType]) -> None:
    raw = pl.DataFrame({"units": [2, 3], "rate": [0.5, 1.5]}, schema={"units": dtype, "rate": pl.Float32})

    class Trade(cb.Schema):
        units: cb.Field[int]
        rate: cb.Field[float]

    df = Trade.DataFrame(raw)
    assert df.raw is raw
    assert_frame_equal(df.select(Trade.units, Trade.rate).raw, raw)


def test_mismatches_are_not_cast_or_silently_discarded() -> None:
    with pytest.raises(TypeError, match="units requires UInt32"):
        Stock.DataFrame(pl.DataFrame({"shop": ["A"], "units": [1]}))
    with pytest.raises(TypeError, match="price requires Float32"):
        Sale.DataFrame(pl.DataFrame({"shop": ["A"], "units": [1], "price": [1.5]}))
    with pytest.raises(TypeError, match="units requires"):
        Sale.DataFrame(
            pl.DataFrame({"shop": ["A"], "units": [True], "price": [1.5]}, schema_overrides={"price": pl.Float32})
        )
    with pytest.raises(ValueError, match="units contains nulls"):
        Sale.DataFrame({"shop": ["A"], "units": [None], "price": [None]})
    with pytest.raises(ValueError, match="column names"):
        Sale.DataFrame({"shop": ["A"], "units": [1]})
    with pytest.raises(ValueError, match="column names"):
        Stock.DataFrame({"shop": ["A"], "units": [1], "other": [3]})


def test_standalone_columns_preserve_identity_for_names_with_spaces() -> None:
    price = cb.column("unit price", pl.Float32)
    other = cb.column("unit price", pl.Float32)
    raw = pl.DataFrame({"unit price": [3.5]}, schema={"unit price": pl.Float32})
    df = cb.from_polars(raw, price)
    assert_type(df["unit price"], cb.Series[float])
    assert_frame_equal(df.select(price).raw, raw)
    with pytest.raises(ValueError, match="Unrelated column"):
        df.select(other)


def test_reject_invalid_schema() -> None:
    with pytest.raises(TypeError, match="one value type"):

        class Multiple(cb.Schema):
            amount: cb.Field[int | str]

    with pytest.raises(TypeError, match="Unsupported"):

        class Unsupported(cb.Schema):
            amount: cb.Field[bytes]

    with pytest.raises(ValueError, match="at least one"):

        class Empty(cb.Schema):
            pass

    with pytest.raises(ValueError, match="Reserved"):
        type("Invalid", (cb.Schema,), {"__annotations__": {"DataFrame": cb.Int64}})
    with pytest.raises(ValueError, match="default value"):
        type("Invalid", (cb.Schema,), {"__annotations__": {"amount": cb.Int64}, "amount": 1})


class Order(cb.Schema):
    shop: cb.String
    amount: cb.Int64
    quantity: cb.Int64
    paid: cb.Boolean


def test_fields_preserve_input_and_value_types() -> None:
    df = Order.DataFrame({"shop": ["A", "B"], "amount": [120, 40], "quantity": [2, 1], "paid": [True, False]})
    assert_type(df[Order.shop], cb.Series[str])
    assert_type(df[Order.amount].to_list(), list[int])
    assert_type(df[Order.paid], cb.Series[bool])
    assert df[Order.amount].to_list() == [120, 40]
    assert df[Order.quantity].to_list() == [2, 1]
    taxed = df.filter(Order.paid).with_columns((Order.amount * 0.1).alias("tax"))
    assert_type(taxed[Order.quantity], cb.Series[int])
    assert_type(taxed.col("tax"), cb.Expr[float])
    expected = df.raw.filter("paid").with_columns((pl.col("amount") * 0.1).alias("tax"))
    assert_frame_equal(taxed.raw, expected)
    assert_frame_equal(df.select(Order.amount).raw, df.raw.select("amount"))


def test_field_column_identity() -> None:
    class Other(cb.Schema):
        amount: cb.Int64

    df = Order.DataFrame({"shop": ["A"], "amount": [2], "quantity": [1], "paid": [True]})
    assert Order.DataFrame(df.raw)[Order.amount].to_list() == [2]
    with pytest.raises(ValueError, match="Unrelated column"):
        df.filter(Other.amount > 0)
    with pytest.raises(ValueError, match="Unrelated column"):
        df.with_columns((Other.amount * 0.1).alias("tax"))
    with pytest.raises(TypeError, match="requires Int64"):
        Order.DataFrame(df.raw.cast({"amount": pl.Int32}))


@pytest.mark.parametrize("value", [pl.Int64, pl.Int64(), cb.Int64, cb.column("amount", pl.Int64)])
def test_reject_assigned_columns(value: object) -> None:
    with pytest.raises(TypeError, match="Field annotation"):
        type("Invalid", (cb.Schema,), {"__annotations__": {"shop": cb.String}, "amount": value})


def test_require_field_annotations() -> None:
    with pytest.raises(TypeError, match="Field annotation"):

        class Invalid(cb.Schema):
            amount: int
