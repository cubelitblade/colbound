"""Validate native input and build eager queries without implicit casts."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Never, Protocol, Self, overload

from ._fields import Field, ListType
from ._lookup import Batch, Columns, FieldType, ListBatch, Series, _Expressions, _Layout, _SeriesLookup
from .expressions import BoundColumn, Column, Expr, Named, Plan, Rows, Scalar, _Predicate

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import polars as pl
    from polars.dataframe.group_by import GroupBy as PolarsGroupBy


__all__ = ["Columns", "FieldType", "Frame", "GroupBy", "Input", "Series", "from_polars"]


class _Projectable(Protocol):
    def project(self) -> tuple[Field, Plan]: ...


# Require an argument without enumerating positions or overlapping agg()'s key-only result.
type _NonEmpty[T] = tuple[T, *tuple[T, ...]]
type _NamedOutput[Name: str, Value] = Named[Name, Value, Rows] | Named[Name, Value, Scalar]
type _FilterPredicate = _Predicate[Rows] | _Predicate[Scalar]
type _Output[Owner, Name: str, Value] = (
    Column[Name, Value] | _NamedOutput[Name, Value] | BoundColumn[Owner, Value, Name]
)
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


type _ListOutputs[
    Owner,
    TextList: str,
    IntegerList: str,
    RealList: str,
    NullableRealList: str,
    NullableTextList: str,
    NullableIntegerList: str,
    BooleanList: str,
    NullableBooleanList: str,
    OptionalTextList: str,
    OptionalIntegerList: str,
    OptionalRealList: str,
    OptionalNullableRealList: str,
    OptionalNullableTextList: str,
    OptionalNullableIntegerList: str,
    OptionalBooleanList: str,
    OptionalNullableBooleanList: str,
] = (
    _Output[Owner, TextList, list[str]]
    | _Output[Owner, IntegerList, list[int]]
    | _Output[Owner, RealList, list[float]]
    | _Output[Owner, NullableRealList, list[float | None]]
    | _Output[Owner, NullableTextList, list[str | None]]
    | _Output[Owner, NullableIntegerList, list[int | None]]
    | _Output[Owner, BooleanList, list[bool]]
    | _Output[Owner, NullableBooleanList, list[bool | None]]
    | _Output[Owner, OptionalTextList, list[str] | None]
    | _Output[Owner, OptionalIntegerList, list[int] | None]
    | _Output[Owner, OptionalRealList, list[float] | None]
    | _Output[Owner, OptionalNullableRealList, list[float | None] | None]
    | _Output[Owner, OptionalNullableTextList, list[str | None] | None]
    | _Output[Owner, OptionalNullableIntegerList, list[int | None] | None]
    | _Output[Owner, OptionalBooleanList, list[bool] | None]
    | _Output[Owner, OptionalNullableBooleanList, list[bool | None] | None]
)

type _ListInputs[
    TextList: str,
    IntegerList: str,
    RealList: str,
    NullableRealList: str,
    NullableTextList: str,
    NullableIntegerList: str,
    BooleanList: str,
    NullableBooleanList: str,
    OptionalTextList: str,
    OptionalIntegerList: str,
    OptionalRealList: str,
    OptionalNullableRealList: str,
    OptionalNullableTextList: str,
    OptionalNullableIntegerList: str,
    OptionalBooleanList: str,
    OptionalNullableBooleanList: str,
] = (
    Column[TextList, list[str]]
    | Column[IntegerList, list[int]]
    | Column[RealList, list[float]]
    | Column[NullableRealList, list[float | None]]
    | Column[NullableTextList, list[str | None]]
    | Column[NullableIntegerList, list[int | None]]
    | Column[BooleanList, list[bool]]
    | Column[NullableBooleanList, list[bool | None]]
    | Column[OptionalTextList, list[str] | None]
    | Column[OptionalIntegerList, list[int] | None]
    | Column[OptionalRealList, list[float] | None]
    | Column[OptionalNullableRealList, list[float | None] | None]
    | Column[OptionalNullableTextList, list[str | None] | None]
    | Column[OptionalNullableIntegerList, list[int | None] | None]
    | Column[OptionalBooleanList, list[bool] | None]
    | Column[OptionalNullableBooleanList, list[bool | None] | None]
)


def _resolve_outputs(
    columns: Columns[object], outputs: Sequence[_Projectable], existing: tuple[Field, ...] = ()
) -> tuple[list[pl.Expr], tuple[Field, ...]]:
    fields = list(existing)
    names = {field.name for field in fields}
    exprs: list[pl.Expr] = []
    for output in outputs:
        if not hasattr(output, "project"):
            raise TypeError("Expected a column or a named expression. Use .alias() to name a computation.")
        field, plan = output.project()
        if field.name in names:
            raise ValueError(f"Duplicate output: {field.name}")
        names.add(field.name)
        fields.append(field)
        exprs.append(columns.resolve(plan).alias(field.name))
    return exprs, tuple(fields)


def _validate(raw: pl.DataFrame, fields: tuple[Field, ...]) -> None:
    if raw.columns != [field.name for field in fields]:
        raise ValueError("Expected exactly the declared columns in order")
    for field, series in zip(fields, raw.iter_columns(), strict=True):
        if not field.accepts(series.dtype):
            raise TypeError(f"{field.name} requires {field.physical}, got {series.dtype}")
        if not field.nullable and series.null_count():
            raise ValueError(f"{field.name} contains nulls")
        # Empty and missing lists have no elements to validate.
        if (
            isinstance(field.dtype, ListType)
            and not field.dtype.nullable
            and series.explode(empty_as_null=False, keep_nulls=False).null_count()
        ):
            raise ValueError(f"{field.name} contains null elements")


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
        TextList: str = Never,
        IntegerList: str = Never,
        RealList: str = Never,
        NullableRealList: str = Never,
        NullableTextList: str = Never,
        NullableIntegerList: str = Never,
        BooleanList: str = Never,
        NullableBooleanList: str = Never,
        OptionalTextList: str = Never,
        OptionalIntegerList: str = Never,
        OptionalRealList: str = Never,
        OptionalNullableRealList: str = Never,
        OptionalNullableTextList: str = Never,
        OptionalNullableIntegerList: str = Never,
        OptionalBooleanList: str = Never,
        OptionalNullableBooleanList: str = Never,
    ](
        self: _View[
            Owner,
            _Layout[
                Text,
                Integer,
                Real,
                NullableReal,
                NullableText,
                NullableInteger,
                Boolean,
                NullableBoolean,
                TextList,
                IntegerList,
                RealList,
                NullableRealList,
                NullableTextList,
                NullableIntegerList,
                BooleanList,
                NullableBooleanList,
                OptionalTextList,
                OptionalIntegerList,
                OptionalRealList,
                OptionalNullableRealList,
                OptionalNullableTextList,
                OptionalNullableIntegerList,
                OptionalBooleanList,
                OptionalNullableBooleanList,
            ],
        ],
    ) -> _SeriesLookup[
        Owner,
        Text,
        Integer,
        Real,
        NullableReal,
        NullableText,
        NullableInteger,
        Boolean,
        NullableBoolean,
        TextList,
        IntegerList,
        RealList,
        NullableRealList,
        NullableTextList,
        NullableIntegerList,
        BooleanList,
        NullableBooleanList,
        OptionalTextList,
        OptionalIntegerList,
        OptionalRealList,
        OptionalNullableRealList,
        OptionalNullableTextList,
        OptionalNullableIntegerList,
        OptionalBooleanList,
        OptionalNullableBooleanList,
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
        TextList: str = Never,
        IntegerList: str = Never,
        RealList: str = Never,
        NullableRealList: str = Never,
        NullableTextList: str = Never,
        NullableIntegerList: str = Never,
        BooleanList: str = Never,
        NullableBooleanList: str = Never,
        OptionalTextList: str = Never,
        OptionalIntegerList: str = Never,
        OptionalRealList: str = Never,
        OptionalNullableRealList: str = Never,
        OptionalNullableTextList: str = Never,
        OptionalNullableIntegerList: str = Never,
        OptionalBooleanList: str = Never,
        OptionalNullableBooleanList: str = Never,
    ](
        self: _View[
            Owner,
            _Layout[
                Text,
                Integer,
                Real,
                NullableReal,
                NullableText,
                NullableInteger,
                Boolean,
                NullableBoolean,
                TextList,
                IntegerList,
                RealList,
                NullableRealList,
                NullableTextList,
                NullableIntegerList,
                BooleanList,
                NullableBooleanList,
                OptionalTextList,
                OptionalIntegerList,
                OptionalRealList,
                OptionalNullableRealList,
                OptionalNullableTextList,
                OptionalNullableIntegerList,
                OptionalBooleanList,
                OptionalNullableBooleanList,
            ],
        ],
    ) -> _Expressions[
        Text,
        Integer,
        Real,
        NullableReal,
        NullableText,
        NullableInteger,
        Boolean,
        NullableBoolean,
        TextList,
        IntegerList,
        RealList,
        NullableRealList,
        NullableTextList,
        NullableIntegerList,
        BooleanList,
        NullableBooleanList,
        OptionalTextList,
        OptionalIntegerList,
        OptionalRealList,
        OptionalNullableRealList,
        OptionalNullableTextList,
        OptionalNullableIntegerList,
        OptionalBooleanList,
        OptionalNullableBooleanList,
    ]:
        return _Expressions(self.columns)

    def filter(self, predicate: _FilterPredicate | Callable[[Columns[tuple[None, *Fields]]], _FilterPredicate]) -> Self:
        expr = predicate if isinstance(predicate, Expr) else predicate(self.columns)
        return type(self)(self.raw.filter(self.columns.resolve(expr.plan)), self.columns)

    def pipe[R](self, func: Callable[[Self], R]) -> R:
        return func(self)

    def _project(self, outputs: Sequence[_Projectable], *, keep: bool) -> tuple[pl.DataFrame, tuple[Field, ...]]:
        if not outputs:
            raise ValueError("Expected at least one output")
        exprs, fields = _resolve_outputs(self.columns, outputs, self.columns.fields if keep else ())
        raw = self.raw.with_columns(exprs) if keep else self.raw.select(exprs)
        return raw, fields

    @overload
    def group_by[Name: str, Value](
        self, *by: *_NonEmpty[_Output[Owner, Name, Value]], maintain_order: bool = False
    ) -> GroupBy[FieldType[Name, Value]]: ...
    @overload
    def group_by[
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
        *by: *_NonEmpty[
            _Outputs[Owner, Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
        ],
        maintain_order: bool = False,
    ) -> GroupBy[Batch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]]: ...
    @overload
    def group_by[
        Text: str = Never,
        Integer: str = Never,
        Real: str = Never,
        NullableReal: str = Never,
        NullableText: str = Never,
        NullableInteger: str = Never,
        Boolean: str = Never,
        NullableBoolean: str = Never,
        TextList: str = Never,
        IntegerList: str = Never,
        RealList: str = Never,
        NullableRealList: str = Never,
        NullableTextList: str = Never,
        NullableIntegerList: str = Never,
        BooleanList: str = Never,
        NullableBooleanList: str = Never,
        OptionalTextList: str = Never,
        OptionalIntegerList: str = Never,
        OptionalRealList: str = Never,
        OptionalNullableRealList: str = Never,
        OptionalNullableTextList: str = Never,
        OptionalNullableIntegerList: str = Never,
        OptionalBooleanList: str = Never,
        OptionalNullableBooleanList: str = Never,
    ](
        self,
        *by: *_NonEmpty[
            _Outputs[Owner, Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
            | _ListOutputs[
                Owner,
                TextList,
                IntegerList,
                RealList,
                NullableRealList,
                NullableTextList,
                NullableIntegerList,
                BooleanList,
                NullableBooleanList,
                OptionalTextList,
                OptionalIntegerList,
                OptionalRealList,
                OptionalNullableRealList,
                OptionalNullableTextList,
                OptionalNullableIntegerList,
                OptionalBooleanList,
                OptionalNullableBooleanList,
            ]
        ],
        maintain_order: bool = False,
    ) -> GroupBy[
        Batch[
            Text,
            Integer,
            Real,
            NullableReal,
            NullableText,
            NullableInteger,
            Boolean,
            NullableBoolean,
            *tuple[
                ListBatch[
                    TextList,
                    IntegerList,
                    RealList,
                    NullableRealList,
                    NullableTextList,
                    NullableIntegerList,
                    BooleanList,
                    NullableBooleanList,
                    OptionalTextList,
                    OptionalIntegerList,
                    OptionalRealList,
                    OptionalNullableRealList,
                    OptionalNullableTextList,
                    OptionalNullableIntegerList,
                    OptionalBooleanList,
                    OptionalNullableBooleanList,
                ],
                ...,
            ],
        ]
    ]: ...
    def group_by(self, *by: _Projectable, maintain_order: bool = False) -> _Grouping:
        if not by:
            raise ValueError("Expected at least one grouping key")
        keys, fields = _resolve_outputs(self.columns, by)
        return GroupBy[object](self.raw.group_by(*keys, maintain_order=maintain_order), self.columns, fields)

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
        TextList: str = Never,
        IntegerList: str = Never,
        RealList: str = Never,
        NullableRealList: str = Never,
        NullableTextList: str = Never,
        NullableIntegerList: str = Never,
        BooleanList: str = Never,
        NullableBooleanList: str = Never,
        OptionalTextList: str = Never,
        OptionalIntegerList: str = Never,
        OptionalRealList: str = Never,
        OptionalNullableRealList: str = Never,
        OptionalNullableTextList: str = Never,
        OptionalNullableIntegerList: str = Never,
        OptionalBooleanList: str = Never,
        OptionalNullableBooleanList: str = Never,
    ](
        self,
        *outputs: _Outputs[
            Owner, Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean
        ]
        | _ListOutputs[
            Owner,
            TextList,
            IntegerList,
            RealList,
            NullableRealList,
            NullableTextList,
            NullableIntegerList,
            BooleanList,
            NullableBooleanList,
            OptionalTextList,
            OptionalIntegerList,
            OptionalRealList,
            OptionalNullableRealList,
            OptionalNullableTextList,
            OptionalNullableIntegerList,
            OptionalBooleanList,
            OptionalNullableBooleanList,
        ],
    ) -> Frame[
        None,
        Batch[
            Text,
            Integer,
            Real,
            NullableReal,
            NullableText,
            NullableInteger,
            Boolean,
            NullableBoolean,
            *tuple[
                ListBatch[
                    TextList,
                    IntegerList,
                    RealList,
                    NullableRealList,
                    NullableTextList,
                    NullableIntegerList,
                    BooleanList,
                    NullableBooleanList,
                    OptionalTextList,
                    OptionalIntegerList,
                    OptionalRealList,
                    OptionalNullableRealList,
                    OptionalNullableTextList,
                    OptionalNullableIntegerList,
                    OptionalBooleanList,
                    OptionalNullableBooleanList,
                ],
                ...,
            ],
        ],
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
        TextList: str = Never,
        IntegerList: str = Never,
        RealList: str = Never,
        NullableRealList: str = Never,
        NullableTextList: str = Never,
        NullableIntegerList: str = Never,
        BooleanList: str = Never,
        NullableBooleanList: str = Never,
        OptionalTextList: str = Never,
        OptionalIntegerList: str = Never,
        OptionalRealList: str = Never,
        OptionalNullableRealList: str = Never,
        OptionalNullableTextList: str = Never,
        OptionalNullableIntegerList: str = Never,
        OptionalBooleanList: str = Never,
        OptionalNullableBooleanList: str = Never,
    ](
        self,
        *outputs: _Outputs[
            Owner, Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean
        ]
        | _ListOutputs[
            Owner,
            TextList,
            IntegerList,
            RealList,
            NullableRealList,
            NullableTextList,
            NullableIntegerList,
            BooleanList,
            NullableBooleanList,
            OptionalTextList,
            OptionalIntegerList,
            OptionalRealList,
            OptionalNullableRealList,
            OptionalNullableTextList,
            OptionalNullableIntegerList,
            OptionalBooleanList,
            OptionalNullableBooleanList,
        ],
    ) -> Frame[
        Owner,
        *Fields,
        Batch[
            Text,
            Integer,
            Real,
            NullableReal,
            NullableText,
            NullableInteger,
            Boolean,
            NullableBoolean,
            *tuple[
                ListBatch[
                    TextList,
                    IntegerList,
                    RealList,
                    NullableRealList,
                    NullableTextList,
                    NullableIntegerList,
                    BooleanList,
                    NullableBooleanList,
                    OptionalTextList,
                    OptionalIntegerList,
                    OptionalRealList,
                    OptionalNullableRealList,
                    OptionalNullableTextList,
                    OptionalNullableIntegerList,
                    OptionalBooleanList,
                    OptionalNullableBooleanList,
                ],
                ...,
            ],
        ],
    ]: ...
    def with_columns(self, *outputs: _Projectable) -> _View[Owner, object]:
        raw, fields = self._project(outputs, keep=True)
        return type(self)(raw, Columns(fields))


type _Aggregates[
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str,
    NullableInteger: str,
    Boolean: str,
    NullableBoolean: str,
] = (
    _NamedOutput[Text, str]
    | _NamedOutput[Integer, int]
    | _NamedOutput[Real, float]
    | _NamedOutput[NullableReal, float | None]
    | _NamedOutput[NullableText, str | None]
    | _NamedOutput[NullableInteger, int | None]
    | _NamedOutput[Boolean, bool]
    | _NamedOutput[NullableBoolean, bool | None]
)


@dataclass(frozen=True)
class _Grouping:
    _groups: PolarsGroupBy
    _columns: Columns[object]
    _keys: tuple[Field, ...]


class GroupBy[*Keys](_Grouping):
    """Resolve aggregates against the input and preserve the grouping keys in the output."""

    @overload
    def agg(self) -> Frame[None, *Keys]: ...
    @overload
    def agg[Name: str, Value](
        self, *aggs: *_NonEmpty[_NamedOutput[Name, Value]]
    ) -> Frame[None, *Keys, FieldType[Name, Value]]: ...
    @overload
    def agg[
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
        *aggs: *_NonEmpty[
            _Aggregates[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
        ],
    ) -> Frame[
        None, *Keys, Batch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
    ]: ...
    def agg(self, *aggs: _Projectable) -> _View[None, object]:
        exprs, fields = _resolve_outputs(self._columns, aggs, self._keys)
        result = self._groups.agg(*exprs)
        # In a group, Polars collects row expressions into lists. A scalar
        # result can also be a calculation over several aggregates.
        schema = result.schema
        for field in fields[len(self._keys) :]:
            dtype = schema[field.name]
            if dtype.is_nested() and not (isinstance(field.dtype, ListType) and field.accepts(dtype)):
                raise TypeError(f"{field.name} produced a list. Use a scalar aggregation such as sum() or mean().")
        return Frame[None](result, Columns(fields))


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
    TextList: str = Never,
    IntegerList: str = Never,
    RealList: str = Never,
    NullableRealList: str = Never,
    NullableTextList: str = Never,
    NullableIntegerList: str = Never,
    BooleanList: str = Never,
    NullableBooleanList: str = Never,
    OptionalTextList: str = Never,
    OptionalIntegerList: str = Never,
    OptionalRealList: str = Never,
    OptionalNullableRealList: str = Never,
    OptionalNullableTextList: str = Never,
    OptionalNullableIntegerList: str = Never,
    OptionalBooleanList: str = Never,
    OptionalNullableBooleanList: str = Never,
](
    raw: pl.DataFrame,
    *columns: Input[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
    | _ListInputs[
        TextList,
        IntegerList,
        RealList,
        NullableRealList,
        NullableTextList,
        NullableIntegerList,
        BooleanList,
        NullableBooleanList,
        OptionalTextList,
        OptionalIntegerList,
        OptionalRealList,
        OptionalNullableRealList,
        OptionalNullableTextList,
        OptionalNullableIntegerList,
        OptionalBooleanList,
        OptionalNullableBooleanList,
    ],
) -> Frame[
    None,
    Batch[
        Text,
        Integer,
        Real,
        NullableReal,
        NullableText,
        NullableInteger,
        Boolean,
        NullableBoolean,
        *tuple[
            ListBatch[
                TextList,
                IntegerList,
                RealList,
                NullableRealList,
                NullableTextList,
                NullableIntegerList,
                BooleanList,
                NullableBooleanList,
                OptionalTextList,
                OptionalIntegerList,
                OptionalRealList,
                OptionalNullableRealList,
                OptionalNullableTextList,
                OptionalNullableIntegerList,
                OptionalBooleanList,
                OptionalNullableBooleanList,
            ],
            ...,
        ],
    ],
]: ...
def from_polars(raw: pl.DataFrame, *columns: _Projectable) -> _View[None, object]:
    if not columns or not all(isinstance(c, Column) for c in columns):
        raise TypeError("Expected input columns")
    fields = tuple(column.project()[0] for column in columns)
    return Frame[None](raw, Columns(fields))
