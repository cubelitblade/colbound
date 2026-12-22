"""Validate native input and build eager queries without implicit casts."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Never, Protocol, Self, overload

from ._lookup import Batch, Columns, FieldType, Series, _Expressions, _Layout, _SeriesLookup
from .expressions import BoundColumn, Column, Expr, Field, Named, Plan, _Predicate

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import polars as pl


__all__ = ["Columns", "FieldType", "Frame", "Input", "Series", "from_polars"]


class _Projectable(Protocol):
    def project(self) -> tuple[Field, Plan]: ...


type _Output[Owner, Name: str, Value] = Column[Name, Value] | Named[Name, Value] | BoundColumn[Owner, Value, Name]
type _Outputs[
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
    _Output[Owner, Text, str]
    | _Output[Owner, Integer, int]
    | _Output[Owner, Real, float]
    | _Output[Owner, NullableReal, float | None]
    | _Output[Owner, NullableText, str | None]
    | _Output[Owner, NullableInteger, int | None]
    | _Output[Owner, Boolean, bool]
    | _Output[Owner, NullableBoolean, bool | None]
)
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


def _validate(raw: pl.DataFrame, fields: tuple[Field, ...]) -> None:
    if raw.columns != [field.name for field in fields]:
        raise ValueError("Expected exactly the declared columns in order")
    for field, series in zip(fields, raw.iter_columns(), strict=True):
        if not field.accepts(series.dtype):
            raise TypeError(f"{field.name} requires {field.dtype}, got {series.dtype}")
        if not field.nullable and series.null_count():
            raise ValueError(f"{field.name} contains nulls")


@dataclass(frozen=True)
class _View[Owner, Layout]:
    """Expose the whole layout covariantly for lookup, even though *Fields is invariant."""

    raw: pl.DataFrame
    columns: Columns[object]

    def __post_init__(self) -> None:
        _validate(self.raw, self.columns.fields)


@dataclass(frozen=True)
class Frame[Owner, *Fields](_View[Owner, tuple[None, *Fields]]):
    """Track the intact input model and the fields contributed by each projection.

    Filtering preserves both. A select starts a new layout without the model.
    The leading None keeps the empty layout concrete for type inference.
    """

    columns: Columns[tuple[None, *Fields]]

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
        self: _View[
            Owner, _Layout[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
        ],
    ) -> _SeriesLookup[
        Owner, Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean
    ]:
        return _SeriesLookup(self.raw, self.columns)

    # As with Columns, specialize the lookup before accepting the user's key.
    __getitem__ = _lookup

    @property
    def col[
        Text: str = Never,
        Integer: str = Never,
        Real: str = Never,
        NullableReal: str = Never,
        NullableText: str = Never,
        NullableInteger: str = Never,
        Boolean: str = Never,
        NullableBoolean: str = Never,
    ](
        self: _View[
            Owner, _Layout[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
        ],
    ) -> _Expressions[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]:
        return _Expressions(self.columns)

    def filter(self, predicate: _Predicate | Callable[[Columns[tuple[None, *Fields]]], _Predicate]) -> Self:
        expr = predicate if isinstance(predicate, Expr) else predicate(self.columns)
        return type(self)(self.raw.filter(self.columns.resolve(expr.plan)), self.columns)

    def pipe[R](self, func: Callable[[Self], R]) -> R:
        return func(self)

    def _project(self, outputs: Sequence[_Projectable], *, keep: bool) -> tuple[pl.DataFrame, tuple[Field, ...]]:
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
            exprs.append(self.columns.resolve(plan).alias(field.name))
        raw = self.raw.with_columns(exprs) if keep else self.raw.select(exprs)
        return raw, tuple(fields)

    # Keep small projections explicit. Larger calls group names by value
    # type to avoid a union that grows with the number of outputs.
    @overload
    def select[FirstName: str, FirstValue, SecondName: str, SecondValue](
        self,
        first: _Output[Owner, FirstName, FirstValue],
        second: _Output[Owner, SecondName, SecondValue],
        /,
    ) -> Frame[None, FieldType[FirstName, FirstValue], FieldType[SecondName, SecondValue]]: ...
    @overload
    def select[FirstName: str, FirstValue, SecondName: str, SecondValue, ThirdName: str, ThirdValue](
        self,
        first: _Output[Owner, FirstName, FirstValue],
        second: _Output[Owner, SecondName, SecondValue],
        third: _Output[Owner, ThirdName, ThirdValue],
        /,
    ) -> Frame[
        None, FieldType[FirstName, FirstValue], FieldType[SecondName, SecondValue], FieldType[ThirdName, ThirdValue]
    ]: ...
    @overload
    def select[Name: str, Value](
        self, *outputs: _Output[Owner, Name, Value]
    ) -> Frame[None, FieldType[Name, Value]]: ...
    @overload
    def select[
        Text: str = Never,
        Integer: str = Never,
        Real: str = Never,
        NullableReal: str = Never,
        NullableText: str = Never,
        NullableInteger: str = Never,
        Boolean: str = Never,
        NullableBoolean: str = Never,
    ](
        self,
        *outputs: _Outputs[
            Owner, Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean
        ],
    ) -> Frame[
        None, Batch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
    ]: ...
    def select(self, *outputs: _Projectable) -> _View[None, object]:
        raw, fields = self._project(outputs, keep=False)
        return Frame[None](raw, Columns(fields))

    @overload
    def with_columns[FirstName: str, FirstValue, SecondName: str, SecondValue](
        self,
        first: _Output[Owner, FirstName, FirstValue],
        second: _Output[Owner, SecondName, SecondValue],
        /,
    ) -> Frame[Owner, *Fields, FieldType[FirstName, FirstValue], FieldType[SecondName, SecondValue]]: ...
    @overload
    def with_columns[FirstName: str, FirstValue, SecondName: str, SecondValue, ThirdName: str, ThirdValue](
        self,
        first: _Output[Owner, FirstName, FirstValue],
        second: _Output[Owner, SecondName, SecondValue],
        third: _Output[Owner, ThirdName, ThirdValue],
        /,
    ) -> Frame[
        Owner,
        *Fields,
        FieldType[FirstName, FirstValue],
        FieldType[SecondName, SecondValue],
        FieldType[ThirdName, ThirdValue],
    ]: ...
    @overload
    def with_columns[Name: str, Value](
        self, *outputs: _Output[Owner, Name, Value]
    ) -> Frame[Owner, *Fields, FieldType[Name, Value]]: ...
    @overload
    def with_columns[
        Text: str = Never,
        Integer: str = Never,
        Real: str = Never,
        NullableReal: str = Never,
        NullableText: str = Never,
        NullableInteger: str = Never,
        Boolean: str = Never,
        NullableBoolean: str = Never,
    ](
        self,
        *outputs: _Outputs[
            Owner, Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean
        ],
    ) -> Frame[
        Owner,
        *Fields,
        Batch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean],
    ]: ...
    def with_columns(self, *outputs: _Projectable) -> _View[Owner, object]:
        raw, fields = self._project(outputs, keep=True)
        return type(self)(raw, Columns(fields))


@overload
def from_polars[FirstName: str, FirstValue, SecondName: str, SecondValue](
    raw: pl.DataFrame,
    first: Column[FirstName, FirstValue],
    second: Column[SecondName, SecondValue],
    /,
) -> Frame[None, FieldType[FirstName, FirstValue], FieldType[SecondName, SecondValue]]: ...
@overload
def from_polars[FirstName: str, FirstValue, SecondName: str, SecondValue, ThirdName: str, ThirdValue](
    raw: pl.DataFrame,
    first: Column[FirstName, FirstValue],
    second: Column[SecondName, SecondValue],
    third: Column[ThirdName, ThirdValue],
    /,
) -> Frame[
    None, FieldType[FirstName, FirstValue], FieldType[SecondName, SecondValue], FieldType[ThirdName, ThirdValue]
]: ...
@overload
def from_polars[Name: str, Value](
    raw: pl.DataFrame, *columns: Column[Name, Value]
) -> Frame[None, FieldType[Name, Value]]: ...
@overload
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
) -> Frame[None, Batch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]]: ...
def from_polars(raw: pl.DataFrame, *columns: _Projectable) -> _View[None, object]:
    if not columns or not all(isinstance(c, Column) for c in columns):
        raise TypeError("Expected input columns")
    fields = tuple(column.project()[0] for column in columns)
    return Frame[None](raw, Columns(fields))
