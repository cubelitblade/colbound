"""Validate native input and build eager queries without implicit casts."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Never, Self, overload

from .expressions import BoundColumn, Column, Expr, Field, Named, Plan, read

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


@dataclass(frozen=True)
class Columns[
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str = Never,
    NullableInteger: str = Never,
    Boolean: str = Never,
    NullableBoolean: str = Never,
]:
    fields: tuple[Field, ...]

    def field(self, name: str) -> Field:
        for field in self.fields:
            if field.name == name:
                return field
        raise KeyError(name)

    @overload
    def __getitem__(self, name: Text) -> Expr[str]: ...
    @overload
    def __getitem__(self, name: Integer) -> Expr[int]: ...
    @overload
    def __getitem__(self, name: Real) -> Expr[float]: ...
    @overload
    def __getitem__(self, name: NullableReal) -> Expr[float | None]: ...
    @overload
    def __getitem__(self, name: NullableText) -> Expr[str | None]: ...
    @overload
    def __getitem__(self, name: NullableInteger) -> Expr[int | None]: ...
    @overload
    def __getitem__(self, name: Boolean) -> Expr[bool]: ...
    @overload
    def __getitem__(self, name: NullableBoolean) -> Expr[bool | None]: ...
    def __getitem__(self, name: str) -> _ColumnExpr:
        return Expr(read(self.field(name)))


def _validate(raw: pl.DataFrame, fields: tuple[Field, ...]) -> None:
    if raw.columns != [field.name for field in fields]:
        raise ValueError("Expected exactly the declared columns in order")
    for field, series in zip(fields, raw.iter_columns(), strict=True):
        if not field.accepts(series.dtype):
            raise TypeError(f"{field.name} requires {field.dtype}, got {series.dtype}")
        if not field.nullable and series.null_count():
            raise ValueError(f"{field.name} contains nulls")


type Input[
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str,
    NullableInteger: str,
    Boolean: str,
    NullableBoolean: str,
] = (
    Column[Text, str]
    | Column[Integer, int]
    | Column[Real, float]
    | Column[NullableReal, float | None]
    | Column[NullableText, str | None]
    | Column[NullableInteger, int | None]
    | Column[Boolean, bool]
    | Column[NullableBoolean, bool | None]
)

type _Output[
    Owner,
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str,
    NullableInteger: str,
    Boolean: str,
    NullableBoolean: str,
] = (
    Input[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
    | BoundColumn[Owner, str, Text]
    | BoundColumn[Owner, int, Integer]
    | BoundColumn[Owner, float, Real]
    | BoundColumn[Owner, float | None, NullableReal]
    | BoundColumn[Owner, str | None, NullableText]
    | BoundColumn[Owner, int | None, NullableInteger]
    | BoundColumn[Owner, bool, Boolean]
    | BoundColumn[Owner, bool | None, NullableBoolean]
    | Named[Text, str]
    | Named[Integer, int]
    | Named[Real, float]
    | Named[NullableReal, float | None]
    | Named[NullableText, str | None]
    | Named[NullableInteger, int | None]
    | Named[Boolean, bool]
    | Named[NullableBoolean, bool | None]
)


@dataclass(frozen=True)
class Frame[
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str = Never,
    NullableInteger: str = Never,
    Boolean: str = Never,
    NullableBoolean: str = Never,
    Owner = None,
]:
    """Group known names by value type and track the intact input model.

    Empty groups default to Never. A projection drops the model because a subset
    of its columns can no longer stand in for the entire input.
    """

    raw: pl.DataFrame
    columns: Columns[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]

    def __post_init__(self) -> None:
        _validate(self.raw, self.columns.fields)

    @overload
    def __getitem__[Value](self, name: BoundColumn[Owner, Value, str]) -> Series[Value]: ...
    @overload
    def __getitem__(self, name: Text) -> Series[str]: ...
    @overload
    def __getitem__(self, name: Integer) -> Series[int]: ...
    @overload
    def __getitem__(self, name: Real) -> Series[float]: ...
    @overload
    def __getitem__(self, name: NullableReal) -> Series[float | None]: ...
    @overload
    def __getitem__(self, name: NullableText) -> Series[str | None]: ...
    @overload
    def __getitem__(self, name: NullableInteger) -> Series[int | None]: ...
    @overload
    def __getitem__(self, name: Boolean) -> Series[bool]: ...
    @overload
    def __getitem__(self, name: NullableBoolean) -> Series[bool | None]: ...
    def __getitem__[Value](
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
            self._resolve(name.plan)
            name = name.project()[0].name
        field = self.columns.field(name)
        value_type = field.value_type
        types = (value_type, type(None)) if field.nullable else (value_type,)
        return Series[object](self.raw.get_column(name), types)

    @overload
    def col(self, name: Text) -> Expr[str]: ...
    @overload
    def col(self, name: Integer) -> Expr[int]: ...
    @overload
    def col(self, name: Real) -> Expr[float]: ...
    @overload
    def col(self, name: NullableReal) -> Expr[float | None]: ...
    @overload
    def col(self, name: NullableText) -> Expr[str | None]: ...
    @overload
    def col(self, name: NullableInteger) -> Expr[int | None]: ...
    @overload
    def col(self, name: Boolean) -> Expr[bool]: ...
    @overload
    def col(self, name: NullableBoolean) -> Expr[bool | None]: ...
    def col(self, name: str) -> _ColumnExpr:
        return Expr(read(self.columns.field(name)))

    def _resolve(self, plan: Plan) -> pl.Expr:
        for field in plan.inputs:
            if self.columns.field(field.name) is not field:
                raise ValueError(f"Unrelated column: {field.name}")
        return plan.raw

    def filter(
        self,
        predicate: Expr[bool]
        | Callable[
            [Columns[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]],
            Expr[bool],
        ],
    ) -> Self:
        expr = predicate if isinstance(predicate, Expr) else predicate(self.columns)
        return type(self)(self.raw.filter(self._resolve(expr.plan)), self.columns)

    def pipe[R](self, func: Callable[[Self], R]) -> R:
        return func(self)

    def _project(
        self, outputs: Sequence[_Output[Owner, str, str, str, str, str, str, str, str]], *, keep: bool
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

    def select[
        NewText: str = Never,
        NewInteger: str = Never,
        NewReal: str = Never,
        NewNullableReal: str = Never,
        NewNullableText: str = Never,
        NewNullableInteger: str = Never,
        NewBoolean: str = Never,
        NewNullableBoolean: str = Never,
    ](
        self,
        *outputs: _Output[
            Owner,
            NewText,
            NewInteger,
            NewReal,
            NewNullableReal,
            NewNullableText,
            NewNullableInteger,
            NewBoolean,
            NewNullableBoolean,
        ],
    ) -> Frame[
        NewText,
        NewInteger,
        NewReal,
        NewNullableReal,
        NewNullableText,
        NewNullableInteger,
        NewBoolean,
        NewNullableBoolean,
    ]:
        raw, fields = self._project(outputs, keep=False)
        return Frame(raw, Columns(fields))

    def with_columns[
        NewText: str = Never,
        NewInteger: str = Never,
        NewReal: str = Never,
        NewNullableReal: str = Never,
        NewNullableText: str = Never,
        NewNullableInteger: str = Never,
        NewBoolean: str = Never,
        NewNullableBoolean: str = Never,
    ](
        self,
        *outputs: _Output[
            Owner,
            NewText,
            NewInteger,
            NewReal,
            NewNullableReal,
            NewNullableText,
            NewNullableInteger,
            NewBoolean,
            NewNullableBoolean,
        ],
    ) -> Frame[
        Text | NewText,
        Integer | NewInteger,
        Real | NewReal,
        NullableReal | NewNullableReal,
        NullableText | NewNullableText,
        NullableInteger | NewNullableInteger,
        Boolean | NewBoolean,
        NullableBoolean | NewNullableBoolean,
        Owner,
    ]:
        raw, fields = self._project(outputs, keep=True)
        return Frame(raw, Columns(fields))


def from_polars[
    Text: str = Never,
    Integer: str = Never,
    Real: str = Never,
    NullableReal: str = Never,
    NullableText: str = Never,
    NullableInteger: str = Never,
    Boolean: str = Never,
    NullableBoolean: str = Never,
](
    raw: pl.DataFrame,
    *columns: Input[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean],
) -> Frame[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]:
    if not columns or not all(isinstance(c, Column) for c in columns):
        raise TypeError("Expected input columns")
    fields = tuple(column.project()[0] for column in columns)
    return Frame(raw, Columns(fields))
