"""Scalar expressions and named outputs for eager queries."""

from dataclasses import dataclass
from typing import LiteralString, Never, overload

import polars as pl


@dataclass(frozen=True, eq=False)
class Field:
    """Identify a column by declaration, even when names and dtypes coincide."""

    name: str
    dtype: pl.DataType | type
    nullable: bool = False

    @property
    def value_type(self) -> type:
        return self.dtype.to_python() if isinstance(self.dtype, pl.DataType) else self.dtype

    def accepts(self, actual: pl.DataType) -> bool:
        if isinstance(self.dtype, pl.DataType):
            return self.dtype == actual
        if self.dtype is int:
            return actual.is_integer()
        if self.dtype is float:
            return actual.is_float()
        return (self.dtype is str and actual == pl.String) or (self.dtype is bool and actual == pl.Boolean)


@dataclass(frozen=True)
class Plan:
    raw: pl.Expr
    inputs: tuple[Field, ...]
    value_type: type
    nullable: bool = False


@dataclass(frozen=True)
class Expr[Value]:
    """Describe a computation without executing it."""

    plan: Plan

    def eq(self, value: Value) -> Expr[bool]:
        return Expr(Plan(self.plan.raw.eq_missing(pl.lit(value)), self.plan.inputs, bool))

    def __gt__(self: Expr[int] | Expr[float], threshold: float) -> Expr[bool]:
        return Expr(Plan(self.plan.raw > threshold, self.plan.inputs, bool))

    @overload
    def __mul__[V: (int, float)](self: Expr[int], factor: V) -> Expr[V]: ...
    @overload
    def __mul__(self: Expr[float], factor: float) -> Expr[float]: ...
    def __mul__[V: (int, float)](self, factor: V) -> Expr[V] | Expr[float]:
        value_type = int if self.plan.value_type is int and isinstance(factor, int) else float
        return Expr(Plan(self.plan.raw * factor, self.plan.inputs, value_type))

    @overload
    def __add__(self: Expr[int], other: Expr[int]) -> Expr[int]: ...
    @overload
    def __add__(self: Expr[int], other: Expr[float]) -> Expr[float]: ...
    @overload
    def __add__(self: Expr[float], other: Expr[int] | Expr[float]) -> Expr[float]: ...
    def __add__(self, other: Expr[int] | Expr[float]) -> Expr[int] | Expr[float]:
        value_type = int if self.plan.value_type is other.plan.value_type is int else float
        return Expr(Plan(self.plan.raw + other.plan.raw, self.plan.inputs + other.plan.inputs, value_type))

    def to[Name: str](self, target: Column[Name, Value] | BoundColumn[object, Value, Name]) -> Named[Name, Value]:
        field, _ = target.project()
        if field.value_type is not self.plan.value_type or field.nullable != self.plan.nullable:
            raise TypeError(f"Incompatible output: {field.name}")
        return Named(self, field)

    def mean(self: Expr[int] | Expr[float]) -> Expr[float | None]:
        """Compute the arithmetic mean.

        Returns:
            A floating-point expression that yields null on empty input.
        """
        return Expr(Plan(self.plan.raw.mean(), self.plan.inputs, float, nullable=True))

    def alias[Name: LiteralString](self, name: Name) -> Named[Name, Value]:
        """Name the computation.

        Returns:
            A named output whose `.ref` reads the stored result.
        """
        return Named(self, Field(name, self.plan.value_type, self.plan.nullable))


class _Reference[Value](Expr[Value]):
    def project(self) -> tuple[Field, Plan]:
        return self.plan.inputs[0], self.plan


class Column[Name: str, Value](_Reference[Value]):
    """Read an explicitly named column, including a previously stored result."""


class BoundColumn[Owner, Value, Name: str = Never](_Reference[Value]):
    """Read a model field. Only generated stubs know its literal name."""


class Descriptor[Value]:
    """Bind one field identity per declaration, shared by all attribute reads."""

    def __init__(self, dtype: pl.DataType) -> None:
        self.dtype = dtype
        self.field: Field | None = None

    def __set_name__(self, owner: type, name: str) -> None:
        if self.field is not None:
            raise ValueError(f"Reused column descriptor: {owner.__name__}.{name}")
        self.field = Field(name, self.dtype)

    def __get__[Owner](self, instance: Owner | None, owner: type[Owner]) -> BoundColumn[Owner, Value]:
        if self.field is None:
            raise ValueError("Unbound column descriptor")
        return BoundColumn(read(self.field))


@dataclass(frozen=True)
class Named[Name: str, Value]:
    expr: Expr[Value]
    field: Field

    @property
    def plan(self) -> Plan:
        return self.expr.plan

    @property
    def ref(self) -> Column[Name, Value]:
        """Read the stored result without repeating the computation."""
        return Column(read(self.field))

    def project(self) -> tuple[Field, Plan]:
        return self.field, self.plan


def read(field: Field) -> Plan:
    return Plan(pl.col(field.name), (field,), field.value_type, field.nullable)


type _Integer = pl.Int8 | pl.Int16 | pl.Int32 | pl.Int64 | pl.UInt8 | pl.UInt16 | pl.UInt32 | pl.UInt64


@overload
def column(name: type[pl.String], /) -> Descriptor[str]: ...
@overload
def column[Name: LiteralString](name: Name, dtype: type[pl.String]) -> Column[Name, str]: ...
@overload
def column(name: type[_Integer], /) -> Descriptor[int]: ...
@overload
def column[Name: LiteralString](name: Name, dtype: type[_Integer]) -> Column[Name, int]: ...
@overload
def column(name: type[pl.Float32 | pl.Float64], /) -> Descriptor[float]: ...
@overload
def column[Name: LiteralString](name: Name, dtype: type[pl.Float32 | pl.Float64]) -> Column[Name, float]: ...
@overload
def column(name: type[pl.Boolean], /) -> Descriptor[bool]: ...
@overload
def column[Name: LiteralString](name: Name, dtype: type[pl.Boolean]) -> Column[Name, bool]: ...
def column(
    name: str | type[pl.DataType], dtype: type[pl.DataType] | None = None
) -> (
    Descriptor[str]
    | Descriptor[int]
    | Descriptor[float]
    | Descriptor[bool]
    | Column[str, str]
    | Column[str, int]
    | Column[str, float]
    | Column[str, bool]
):
    """Declare an input on a schema or create a standalone named column.

    Returns:
        A descriptor for a dtype alone, or a column for a name and dtype.

    Raises:
        TypeError: If the arguments do not specify exactly one dtype.
    """
    if isinstance(name, str):
        if dtype is None:
            raise TypeError("Specify a dtype after the column name")
        return Column(read(Field(name, dtype())))
    if dtype is not None:
        raise TypeError("Expected a single dtype")
    return Descriptor(name())
