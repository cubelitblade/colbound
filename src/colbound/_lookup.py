"""Resolve literal column names across a variable number of projections."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Never, overload

from .expressions import BoundColumn, Column, Expr, Field, Plan, _OutputKey, read

if TYPE_CHECKING:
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


type _ColumnExpr = (
    Expr[str]
    | Expr[int]
    | Expr[float]
    | Expr[float | None]
    | Expr[str | None]
    | Expr[int | None]
    | Expr[bool]
    | Expr[bool | None]
)


class FieldType[Name: str, Value](tuple[Expr[Value], Name]):
    """Static types of an expression and its literal output name."""

    __slots__ = ()


class Batch[
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str,
    NullableInteger: str,
    Boolean: str,
    NullableBoolean: str,
]:
    """Names grouped by value type for a heterogeneous projection."""


# Match against the tuple base of FieldType. Expr is invariant in its value
# type, so Python's bool -> int -> float subtyping cannot mix the names.
type _Layout[
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str,
    NullableInteger: str,
    Boolean: str,
    NullableBoolean: str,
] = tuple[
    tuple[Expr[str], Text]
    | tuple[Expr[int], Integer]
    | tuple[Expr[float], Real]
    | tuple[Expr[float | None], NullableReal]
    | tuple[Expr[str | None], NullableText]
    | tuple[Expr[int | None], NullableInteger]
    | tuple[Expr[bool], Boolean]
    | tuple[Expr[bool | None], NullableBoolean]
    | Batch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
    | None,
    ...,
]


@dataclass(frozen=True)
class _Expressions[
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str,
    NullableInteger: str,
    Boolean: str,
    NullableBoolean: str,
]:
    columns: Columns[object]

    @overload
    def __call__(self, name: Text) -> Expr[str]: ...
    @overload
    def __call__(self, name: Integer) -> Expr[int]: ...
    @overload
    def __call__(self, name: Real) -> Expr[float]: ...
    @overload
    def __call__(self, name: NullableReal) -> Expr[float | None]: ...
    @overload
    def __call__(self, name: NullableText) -> Expr[str | None]: ...
    @overload
    def __call__(self, name: NullableInteger) -> Expr[int | None]: ...
    @overload
    def __call__(self, name: Boolean) -> Expr[bool]: ...
    @overload
    def __call__(self, name: NullableBoolean) -> Expr[bool | None]: ...
    # Keep the value type in the key too. A descriptor without a stub has
    # name Never, which by itself would match every group of names.
    @overload
    def __call__[Name: str](self, name: _OutputKey[Name, Text, str]) -> Column[Name, str]: ...
    @overload
    def __call__[Name: str](self, name: _OutputKey[Name, Integer, int]) -> Column[Name, int]: ...
    @overload
    def __call__[Name: str](self, name: _OutputKey[Name, Real, float]) -> Column[Name, float]: ...
    @overload
    def __call__[Name: str](self, name: _OutputKey[Name, NullableReal, float | None]) -> Column[Name, float | None]: ...
    @overload
    def __call__[Name: str](self, name: _OutputKey[Name, NullableText, str | None]) -> Column[Name, str | None]: ...
    @overload
    def __call__[Name: str](self, name: _OutputKey[Name, NullableInteger, int | None]) -> Column[Name, int | None]: ...
    @overload
    def __call__[Name: str](self, name: _OutputKey[Name, Boolean, bool]) -> Column[Name, bool]: ...
    @overload
    def __call__[Name: str](
        self, name: _OutputKey[Name, NullableBoolean, bool | None]
    ) -> Column[Name, bool | None]: ...
    def __call__[Value](self, name: str | _OutputKey[str, str, Value]) -> _ColumnExpr | Column[str, Value]:
        if isinstance(name, _OutputKey):
            return Column(read(self.columns.resolve_field(name.field)))
        return Expr(read(self.columns.field(name)))


@dataclass(frozen=True)
class _SeriesLookup[
    Owner,
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str,
    NullableInteger: str,
    Boolean: str,
    NullableBoolean: str,
]:
    raw: pl.DataFrame
    columns: Columns[object]

    @overload
    def __call__[Value](self, name: BoundColumn[Owner, Value, str]) -> Series[Value]: ...
    @overload
    def __call__(self, name: Text) -> Series[str]: ...
    @overload
    def __call__(self, name: Integer) -> Series[int]: ...
    @overload
    def __call__(self, name: Real) -> Series[float]: ...
    @overload
    def __call__(self, name: NullableReal) -> Series[float | None]: ...
    @overload
    def __call__(self, name: NullableText) -> Series[str | None]: ...
    @overload
    def __call__(self, name: NullableInteger) -> Series[int | None]: ...
    @overload
    def __call__(self, name: Boolean) -> Series[bool]: ...
    @overload
    def __call__(self, name: NullableBoolean) -> Series[bool | None]: ...
    def __call__[Value](
        self, name: str | BoundColumn[Owner, Value, str]
    ) -> (
        Series[str]
        | Series[int]
        | Series[float]
        | Series[float | None]
        | Series[str | None]
        | Series[int | None]
        | Series[bool]
        | Series[bool | None]
        | Series[object]
        | Series[Value]
    ):
        if isinstance(name, BoundColumn):
            self.columns.resolve(name.plan)
            name = name.project()[0].name
        field = self.columns.field(name)
        value_type = field.value_type
        types = (value_type, type(None)) if field.nullable else (value_type,)
        return Series[object](self.raw.get_column(name), types)


@dataclass(frozen=True)
class Columns[Layout]:
    fields: tuple[Field, ...]

    def field(self, name: str) -> Field:
        for field in self.fields:
            if field.name == name:
                return field
        raise KeyError(name)

    def resolve_field(self, field: Field) -> Field:
        stored = self.field(field.name)
        if stored is not field:
            raise ValueError(f"Unrelated column: {field.name}")
        return stored

    def resolve(self, plan: Plan) -> pl.Expr:
        for field in plan.inputs:
            self.resolve_field(field)
        return plan.raw

    @property
    def _lookup[
        Text: str = Never,
        Integer: str = Never,
        Real: str = Never,
        NullableReal: str = Never,
        NullableText: str = Never,
        NullableInteger: str = Never,
        Boolean: str = Never,
        NullableBoolean: str = Never,
    ](
        self: Columns[
            _Layout[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
        ],
    ) -> _Expressions[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]:
        return _Expressions(self)

    # Bind names from the receiver before the key can influence inference.
    __getitem__ = _lookup
    __call__ = _lookup
