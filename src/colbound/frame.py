"""Validate native input and build eager queries without implicit casts."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Never, Self, overload

from .expressions import Column, Expr, Field, Output, Plan, read

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import polars as pl


@dataclass(frozen=True)
class Series[T]:
    raw: pl.Series
    value_types: tuple[type[T], ...]

    def to_list(self) -> list[T]:
        result: list[T] = []
        for value in self.raw.to_list():
            if not isinstance(value, self.value_types):
                raise TypeError(f"Unexpected value type in {self.raw.name}")
            result.append(value)
        return result


@dataclass(frozen=True)
class Columns[S: str, I: str, F: str, M: str]:
    fields: tuple[Field, ...]

    def field(self, name: str) -> Field:
        for field in self.fields:
            if field.name == name:
                return field
        raise KeyError(name)

    @overload
    def __getitem__(self, name: S) -> Expr[str]: ...
    @overload
    def __getitem__(self, name: I) -> Expr[int]: ...
    @overload
    def __getitem__(self, name: F) -> Expr[float]: ...
    @overload
    def __getitem__(self, name: M) -> Expr[float | None]: ...
    def __getitem__(self, name: str) -> Expr[str] | Expr[int] | Expr[float] | Expr[float | None]:
        return Expr(read(self.field(name)))


def _validate(raw: pl.DataFrame, fields: tuple[Field, ...]) -> None:
    if raw.columns != [field.name for field in fields]:
        raise ValueError("Expected exactly the declared columns in order")
    for field, series in zip(fields, raw.iter_columns(), strict=True):
        if series.dtype != field.dtype:
            raise TypeError(f"{field.name} requires {field.dtype}, got {series.dtype}")
        if not field.nullable and series.null_count():
            raise ValueError(f"{field.name} contains nulls")


@dataclass(frozen=True)
class Frame[S: str, I: str, F: str, M: str]:
    raw: pl.DataFrame
    columns: Columns[S, I, F, M]

    def __post_init__(self) -> None:
        _validate(self.raw, self.columns.fields)

    @overload
    def __getitem__(self, name: S) -> Series[str]: ...
    @overload
    def __getitem__(self, name: I) -> Series[int]: ...
    @overload
    def __getitem__(self, name: F) -> Series[float]: ...
    @overload
    def __getitem__(self, name: M) -> Series[float | None]: ...
    def __getitem__(
        self, name: str
    ) -> Series[str] | Series[int] | Series[float] | Series[float | None] | Series[object]:
        field = self.columns.field(name)
        value_type = field.dtype.to_python()
        types = (value_type, type(None)) if field.nullable else (value_type,)
        return Series(self.raw.get_column(name), types)

    @overload
    def col(self, name: S) -> Expr[str]: ...
    @overload
    def col(self, name: I) -> Expr[int]: ...
    @overload
    def col(self, name: F) -> Expr[float]: ...
    @overload
    def col(self, name: M) -> Expr[float | None]: ...
    def col(self, name: str) -> Expr[str] | Expr[int] | Expr[float] | Expr[float | None]:
        return Expr(read(self.columns.field(name)))

    def _resolve(self, plan: Plan) -> pl.Expr:
        for field in plan.inputs:
            if self.columns.field(field.name) is not field:
                raise ValueError(f"Unrelated column: {field.name}")
        return plan.raw

    def filter(self, predicate: Expr[bool] | Callable[[Columns[S, I, F, M]], Expr[bool]]) -> Self:
        expr = predicate if isinstance(predicate, Expr) else predicate(self.columns)
        return type(self)(self.raw.filter(self._resolve(expr.plan)), self.columns)

    def pipe[R](self, func: Callable[[Self], R]) -> R:
        return func(self)

    def _project(
        self, outputs: Sequence[Output[str, str, str, str]], *, keep: bool
    ) -> tuple[pl.DataFrame, tuple[Field, ...]]:
        if not outputs:
            raise ValueError("Expected at least one output")
        fields = list(self.columns.fields) if keep else []
        names = {field.name for field in fields}
        exprs: list[pl.Expr] = []
        for output in outputs:
            field, plan = output.project()
            if field.name in names:
                raise ValueError(f"Duplicate output: {field.name}")
            names.add(field.name)
            fields.append(field)
            exprs.append(self._resolve(plan).alias(field.name))
        raw = self.raw.with_columns(exprs) if keep else self.raw.select(exprs)
        return raw, tuple(fields)

    def select[A: str, B: str, C: str, D: str](self, *outputs: Output[A, B, C, D]) -> Frame[A, B, C, D]:
        raw, fields = self._project(outputs, keep=False)
        return Frame(raw, Columns(fields))

    def with_columns[A: str, B: str, C: str, D: str](
        self, *outputs: Output[A, B, C, D]
    ) -> Frame[S | A, I | B, F | C, M | D]:
        raw, fields = self._project(outputs, keep=True)
        return Frame(raw, Columns(fields))


type Input[S: str, I: str, F: str] = (
    Column[str, S, I, F, Never] | Column[int, S, I, F, Never] | Column[float, S, I, F, Never]
)


def from_polars[S: str, I: str, F: str](raw: pl.DataFrame, *columns: Input[S, I, F]) -> Frame[S, I, F, Never]:
    if not columns or not all(isinstance(c, Column) for c in columns):
        raise TypeError("Expected input columns")
    fields = tuple(column.project()[0] for column in columns)
    return Frame(raw, Columns(fields))
