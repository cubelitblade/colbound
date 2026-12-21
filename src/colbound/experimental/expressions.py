"""Scalar expressions and named outputs for the eager prototype."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import LiteralString, Never, overload

import polars as pl


@dataclass(frozen=True, eq=False)
class Field:
    """Identify a column by declaration, even when names and dtypes coincide."""

    name: str
    dtype: pl.DataType
    nullable: bool = False


@dataclass(frozen=True)
class Plan:
    raw: pl.Expr
    inputs: tuple[Field, ...]
    dtype: pl.DataType
    nullable: bool = False


class Output[S: str, I: str, F: str, M: str](ABC):
    """Track names of string, integer, float and nullable float outputs."""

    @abstractmethod
    def project(self) -> tuple[Field, Plan]: ...


@dataclass(frozen=True)
class Expr[T]:
    """Describe a computation without executing it."""

    plan: Plan

    def eq(self, value: T) -> Expr[bool]:
        return Expr(Plan(self.plan.raw.eq_missing(pl.lit(value)), self.plan.inputs, pl.Boolean()))

    def __gt__(self: Expr[int] | Expr[float], threshold: float) -> Expr[bool]:
        return Expr(Plan(self.plan.raw > threshold, self.plan.inputs, pl.Boolean()))

    @overload
    def __mul__[V: (int, float)](self: Expr[int], factor: V) -> Expr[V]: ...
    @overload
    def __mul__(self: Expr[float], factor: float) -> Expr[float]: ...
    def __mul__[V: (int, float)](self, factor: V) -> Expr[V] | Expr[float]:
        dtype = pl.Int64() if self.plan.dtype == pl.Int64 and isinstance(factor, int) else pl.Float64()
        return Expr(Plan(self.plan.raw * factor, self.plan.inputs, dtype))

    @overload
    def __add__(self: Expr[int], other: Expr[int]) -> Expr[int]: ...
    @overload
    def __add__(self: Expr[int], other: Expr[float]) -> Expr[float]: ...
    @overload
    def __add__(self: Expr[float], other: Expr[int] | Expr[float]) -> Expr[float]: ...
    def __add__(self, other: Expr[int] | Expr[float]) -> Expr[int] | Expr[float]:
        dtype = pl.Int64() if self.plan.dtype == other.plan.dtype == pl.Int64 else pl.Float64()
        return Expr(Plan(self.plan.raw + other.plan.raw, self.plan.inputs + other.plan.inputs, dtype))

    def to[S: str, I: str, F: str, M: str](self, target: Column[T, S, I, F, M]) -> Named[T, S, I, F, M]:
        field, _ = target.project()
        if field.dtype != self.plan.dtype or field.nullable != self.plan.nullable:
            raise TypeError(f"Incompatible output: {field.name}")
        return Named(self.plan, field)

    def mean(self: Expr[int] | Expr[float]) -> Expr[float | None]:
        """Compute the arithmetic mean.

        Returns:
            A floating-point expression that yields null on empty input.
        """
        return Expr(Plan(self.plan.raw.mean(), self.plan.inputs, pl.Float64(), nullable=True))

    @overload
    def alias[N: LiteralString](self: Expr[str], name: N) -> Named[str, N, Never, Never, Never]: ...
    @overload
    def alias[N: LiteralString](self: Expr[int], name: N) -> Named[int, Never, N, Never, Never]: ...
    @overload
    def alias[N: LiteralString](self: Expr[float], name: N) -> Named[float, Never, Never, N, Never]: ...
    @overload
    def alias[N: LiteralString](self: Expr[float | None], name: N) -> Named[float | None, Never, Never, Never, N]: ...
    def alias(self, name: str) -> Output[str, str, str, str]:
        """Name the computation.

        Returns:
            A named output whose `.ref` reads the stored result.
        """
        return Named[T, str, str, str, str](self.plan, Field(name, self.plan.dtype, self.plan.nullable))


@dataclass(frozen=True)
class Column[T, S: str, I: str, F: str, M: str](Expr[T], Output[S, I, F, M]):
    """Read an existing column, including a previously written result."""

    def project(self) -> tuple[Field, Plan]:
        return self.plan.inputs[0], self.plan


@dataclass(frozen=True)
class Named[T, S: str, I: str, F: str, M: str](Output[S, I, F, M]):
    plan: Plan
    field: Field

    @property
    def ref(self) -> Column[T, S, I, F, M]:
        """Read the stored result without repeating the computation."""
        return Column(read(self.field))

    def project(self) -> tuple[Field, Plan]:
        return self.field, self.plan


def read(field: Field) -> Plan:
    return Plan(pl.col(field.name), (field,), field.dtype, field.nullable)


@overload
def column[N: LiteralString](name: N, dtype: type[pl.String]) -> Column[str, N, Never, Never, Never]: ...
@overload
def column[N: LiteralString](name: N, dtype: type[pl.Int64]) -> Column[int, Never, N, Never, Never]: ...
@overload
def column[N: LiteralString](name: N, dtype: type[pl.Float64]) -> Column[float, Never, Never, N, Never]: ...
def column(name: str, dtype: type[pl.String | pl.Int64 | pl.Float64]) -> Output[str, str, str, str]:
    """Declare a required input column.

    Returns:
        A reusable reference to the specified input.
    """
    return Column[object, str, str, str, str](read(Field(name, dtype())))
