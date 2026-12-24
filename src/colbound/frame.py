"""Validate native input and build eager queries without implicit casts."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Never, Protocol, Self, overload

import polars as pl

from ._fields import _FieldSpec, _ListType
from ._lookup import Series, _Columns, _ExprLookup, _FieldBatch, _FieldType, _Layout, _ListFieldBatch, _SeriesLookup
from .expressions import (
    Column,
    Expr,
    NamedExpr,
    Rows,
    Scalar,
    _ColumnRef,
    _ExprPlan,
    _ListItem,
    _ModelColumn,
    _plan_of,
    _Predicate,
    _projection_parts,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from polars.dataframe.group_by import GroupBy as PolarsGroupBy


__all__ = ["Frame", "Series", "from_polars"]


class _Projectable(Protocol):
    def _project_type(self) -> object: ...


# Static counterparts of _projection_parts(). Bound columns require the current owner.
# Other outputs contribute Never in that position and can be used with any owner.
class _Projection[Owner, Stored](_Projectable, Protocol):
    def _project_type(self) -> tuple[Owner, Stored]: ...


# A column carries its own plan. A named computation only supplies a projection.
class _StoredColumn[Owner](_Projection[Owner, object], Protocol):
    @property
    def _plan(self) -> _ExprPlan: ...


class _Grouped[Stored](_Projectable, Protocol):
    def _group_type(self) -> Stored: ...


# Require an argument without enumerating positions or overlapping agg()'s key-only result.
type _NonEmpty[T] = tuple[T, *tuple[T, ...]]
type _ThreeOrMore[T] = tuple[T, T, T, *tuple[T, ...]]
type _FourOrMore[T] = tuple[T, T, T, T, *tuple[T, ...]]
type _SevenOrMore[T] = tuple[T, T, T, T, T, T, T, *tuple[T, ...]]
type _NamedOutput[Name: str, Value] = NamedExpr[Name, Value, Rows] | NamedExpr[Name, Value, Scalar]
type _FilterPredicate = _Predicate[Rows] | _Predicate[Scalar]
type _Output[Owner, Name: str, Value] = (
    Column[Name, Value] | _NamedOutput[Name, Value] | _ModelColumn[Owner, Value, Name]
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
type _Inputs[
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
    columns: _Columns[object], outputs: Sequence[_Projectable], existing: tuple[_FieldSpec, ...] = ()
) -> tuple[list[pl.Expr], tuple[_FieldSpec, ...]]:
    fields = list(existing)
    names = {field.name for field in fields}
    exprs: list[pl.Expr] = []
    for output in outputs:
        field, plan = _projection_parts(output)
        if field.name in names:
            raise ValueError(f"Duplicate output: {field.name}")
        names.add(field.name)
        fields.append(field)
        exprs.append(columns.resolve_expr(plan).alias(field.name))
    return exprs, tuple(fields)


def _validate_frame(raw: pl.DataFrame, fields: tuple[_FieldSpec, ...]) -> None:
    if raw.columns != [field.name for field in fields]:
        raise ValueError("Expected exactly the declared columns in order")
    for field, series in zip(fields, raw.iter_columns(), strict=True):
        if not field.accepts(series.dtype):
            raise TypeError(f"{field.name} requires {field.physical_dtype}, got {series.dtype}")
        if not field.nullable and series.null_count():
            raise ValueError(f"{field.name} contains nulls")
        # Empty and missing lists have no elements to validate.
        if (
            isinstance(field.dtype, _ListType)
            and not field.dtype.item_nullable
            and series.explode(empty_as_null=False, keep_nulls=False).null_count()
        ):
            raise ValueError(f"{field.name} contains null elements")


@dataclass(frozen=True)
class _FrameBase[Owner, Layout]:
    """Expose the whole layout covariantly for lookup, even though *Fields is invariant."""

    raw: pl.DataFrame
    _columns: _Columns[object]

    def __post_init__(self) -> None:
        _validate_frame(self.raw, self._columns.fields)


@dataclass(frozen=True)
class Frame[Owner, *Fields](_FrameBase[Owner, tuple[None, *Fields]]):
    """Track the intact input model and the fields contributed by each projection.

    Filtering preserves both. A select starts a new layout without the model.
    The leading None keeps the empty layout concrete for type inference.
    """

    _columns: _Columns[tuple[None, *Fields]]

    @property
    def _series_lookup[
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
        self: _FrameBase[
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
        return _SeriesLookup(self.raw, self._columns)

    # As with _Columns, specialize the lookup before accepting the user's key.
    __getitem__ = _series_lookup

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
        self: _FrameBase[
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
    ) -> _ExprLookup[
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
        return _ExprLookup(self._columns)

    def filter(
        self, predicate: _FilterPredicate | Callable[[_Columns[tuple[None, *Fields]]], _FilterPredicate]
    ) -> Self:
        expr = predicate if isinstance(predicate, Expr) else predicate(self._columns)
        return type(self)(self.raw.filter(self._columns.resolve_expr(_plan_of(expr))), self._columns)

    def drop_nulls(self, *columns: _StoredColumn[Owner]) -> Self:
        """Drop rows with a null in any selected column.

        Args:
            *columns: Column references to check. Omit them to check every column.
                Empty lists, null list elements, and NaN values count as present.

        Returns:
            A frame with the same column types and declared nullability.

        Raises:
            TypeError: If an argument is not a column reference.
        """
        names: list[str] = []
        for column in columns:
            if not isinstance(column, _ColumnRef):
                raise TypeError("Expected a column reference")
            field, _ = _projection_parts(column)
            names.append(self._columns.resolve_field(field).name)
        return type(self)(self.raw.drop_nulls(subset=names or None), self._columns)

    def pipe[R](self, func: Callable[[Self], R]) -> R:
        return func(self)

    def _project(self, outputs: Sequence[_Projectable], *, keep: bool) -> tuple[pl.DataFrame, tuple[_FieldSpec, ...]]:
        if not outputs:
            raise ValueError("Expected at least one output")
        exprs, fields = _resolve_outputs(self._columns, outputs, self._columns.fields if keep else ())
        raw = self.raw.with_columns(exprs) if keep else self.raw.select(exprs)
        return raw, fields

    @overload
    def group_by[Name: str, Value](
        self, *by: *_NonEmpty[_Output[Owner, Name, Value]], maintain_order: bool = False
    ) -> _GroupBy[_FieldType[Name, Value]]: ...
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
    ) -> _GroupBy[
        _FieldBatch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
    ]: ...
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
    ) -> _GroupBy[
        _FieldBatch[
            Text,
            Integer,
            Real,
            NullableReal,
            NullableText,
            NullableInteger,
            Boolean,
            NullableBoolean,
            *tuple[
                _ListFieldBatch[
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
    def group_by(self, *by: _Projectable, maintain_order: bool = False) -> _GroupByBase:
        if not by:
            raise ValueError("Expected at least one grouping key")
        keys, fields = _resolve_outputs(self._columns, by)
        return _GroupBy[object](self.raw.group_by(*keys, maintain_order=maintain_order), self._columns, fields)

    # Keep up to three fields in order. For four to six, infer a union of the
    # stored fields for lookup. Match the batch overloads first for wider calls
    # to keep the union bounded and avoid losing names in large projections.
    @overload
    def select[First](self, first: _Projection[Owner, First], /) -> Frame[None, First]: ...
    @overload
    def select[First, Second](
        self, first: _Projection[Owner, First], second: _Projection[Owner, Second], /
    ) -> Frame[None, First, Second]: ...
    @overload
    def select[First, Second, Third](
        self, first: _Projection[Owner, First], second: _Projection[Owner, Second], third: _Projection[Owner, Third], /
    ) -> Frame[None, First, Second, Third]: ...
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
        *outputs: *_SevenOrMore[
            _Outputs[Owner, Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
        ],
    ) -> Frame[
        None, _FieldBatch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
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
        *outputs: *_SevenOrMore[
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
    ) -> Frame[
        None,
        _FieldBatch[
            Text,
            Integer,
            Real,
            NullableReal,
            NullableText,
            NullableInteger,
            Boolean,
            NullableBoolean,
            *tuple[
                _ListFieldBatch[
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
    @overload
    def select[Stored](self, *outputs: *_FourOrMore[_Projection[Owner, Stored]]) -> Frame[None, Stored]: ...
    def select(self, *outputs: _Projectable) -> _FrameBase[None, object]:
        raw, fields = self._project(outputs, keep=False)
        return Frame[None](raw, _Columns(fields))

    @overload
    def with_columns[First](self, first: _Projection[Owner, First], /) -> Frame[Owner, *Fields, First]: ...
    @overload
    def with_columns[First, Second](
        self, first: _Projection[Owner, First], second: _Projection[Owner, Second], /
    ) -> Frame[Owner, *Fields, First, Second]: ...
    @overload
    def with_columns[First, Second, Third](
        self, first: _Projection[Owner, First], second: _Projection[Owner, Second], third: _Projection[Owner, Third], /
    ) -> Frame[Owner, *Fields, First, Second, Third]: ...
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
        *outputs: *_SevenOrMore[
            _Outputs[Owner, Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
        ],
    ) -> Frame[
        Owner,
        *Fields,
        _FieldBatch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean],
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
        *outputs: *_SevenOrMore[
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
    ) -> Frame[
        Owner,
        *Fields,
        _FieldBatch[
            Text,
            Integer,
            Real,
            NullableReal,
            NullableText,
            NullableInteger,
            Boolean,
            NullableBoolean,
            *tuple[
                _ListFieldBatch[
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
    @overload
    def with_columns[Stored](
        self, *outputs: *_FourOrMore[_Projection[Owner, Stored]]
    ) -> Frame[Owner, *Fields, Stored]: ...
    def with_columns(self, *outputs: _Projectable) -> _FrameBase[Owner, object]:
        raw, fields = self._project(outputs, keep=True)
        return type(self)(raw, _Columns(fields))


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
    NamedExpr[Text, str, Scalar]
    | NamedExpr[Integer, int, Scalar]
    | NamedExpr[Real, float, Scalar]
    | NamedExpr[NullableReal, float | None, Scalar]
    | NamedExpr[NullableText, str | None, Scalar]
    | NamedExpr[NullableInteger, int | None, Scalar]
    | NamedExpr[Boolean, bool, Scalar]
    | NamedExpr[NullableBoolean, bool | None, Scalar]
)


type _Collected[Name: str, Item] = NamedExpr[Name, Item, Rows] | NamedExpr[Name, list[Item], Scalar]


type _ListAggregates[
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
    _Collected[TextList, str]
    | _Collected[IntegerList, int]
    | _Collected[RealList, float]
    | _Collected[NullableRealList, float | None]
    | _Collected[NullableTextList, str | None]
    | _Collected[NullableIntegerList, int | None]
    | _Collected[BooleanList, bool]
    | _Collected[NullableBooleanList, bool | None]
    | NamedExpr[OptionalTextList, list[str] | None, Scalar]
    | NamedExpr[OptionalIntegerList, list[int] | None, Scalar]
    | NamedExpr[OptionalRealList, list[float] | None, Scalar]
    | NamedExpr[OptionalNullableRealList, list[float | None] | None, Scalar]
    | NamedExpr[OptionalNullableTextList, list[str | None] | None, Scalar]
    | NamedExpr[OptionalNullableIntegerList, list[int | None] | None, Scalar]
    | NamedExpr[OptionalBooleanList, list[bool] | None, Scalar]
    | NamedExpr[OptionalNullableBooleanList, list[bool | None] | None, Scalar]
)


def _grouped_field(field: _FieldSpec, dtype: pl.DataType) -> _FieldSpec:
    # Polars determines whether a computation collected its inputs. Preserve
    # declaration identity separately so the original row plan cannot read a list.
    if isinstance(field.dtype, _ListType):
        if isinstance(dtype, pl.List) and isinstance(dtype.inner, pl.List):
            raise TypeError(f"{field.name} produced a nested list")
        return field
    if isinstance(dtype, pl.List):
        return _FieldSpec(field.name, _ListType(field.dtype, field.nullable), collected_from=field)
    return field


@dataclass(frozen=True)
class _GroupByBase:
    _groups: PolarsGroupBy
    _columns: _Columns[object]
    _keys: tuple[_FieldSpec, ...]


class _GroupBy[*Keys](_GroupByBase):
    """Resolve aggregates against the input and preserve the grouping keys in the output."""

    @overload
    def agg(self) -> Frame[None, *Keys]: ...
    # Disjoint arities let checkers distribute a conditional row or scalar
    # over the overloads instead of recording its name in both groups.
    @overload
    def agg[Name: str, Value](
        self, output: NamedExpr[Name, Value, Scalar], /
    ) -> Frame[None, *Keys, _FieldType[Name, Value]]: ...
    @overload
    def agg[Name: str, Item: _ListItem](
        self, output: NamedExpr[Name, Item, Rows], /
    ) -> Frame[None, *Keys, _FieldType[Name, list[Item]]]: ...
    @overload
    def agg[First: str, Left: _ListItem, Second: str, Right: _ListItem](
        self, first: NamedExpr[First, Left, Rows], second: NamedExpr[Second, Right, Rows], /
    ) -> Frame[None, *Keys, _FieldType[First, list[Left]], _FieldType[Second, list[Right]]]: ...
    @overload
    def agg[First: str, Left: _ListItem, Second: str, Right](
        self, first: NamedExpr[First, Left, Rows], second: NamedExpr[Second, Right, Scalar], /
    ) -> Frame[None, *Keys, _FieldType[First, list[Left]], _FieldType[Second, Right]]: ...
    @overload
    def agg[First: str, Left, Second: str, Right: _ListItem](
        self, first: NamedExpr[First, Left, Scalar], second: NamedExpr[Second, Right, Rows], /
    ) -> Frame[None, *Keys, _FieldType[First, Left], _FieldType[Second, list[Right]]]: ...
    @overload
    def agg[First: str, Left, Second: str, Right](
        self, first: NamedExpr[First, Left, Scalar], second: NamedExpr[Second, Right, Scalar], /
    ) -> Frame[None, *Keys, _FieldType[First, Left], _FieldType[Second, Right]]: ...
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
        *aggs: *_SevenOrMore[
            _Aggregates[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
        ],
    ) -> Frame[
        None,
        *Keys,
        _FieldBatch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean],
    ]: ...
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
        *aggs: *_SevenOrMore[
            _Aggregates[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
            | _ListAggregates[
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
    ) -> Frame[
        None,
        *Keys,
        _FieldBatch[
            Text,
            Integer,
            Real,
            NullableReal,
            NullableText,
            NullableInteger,
            Boolean,
            NullableBoolean,
            *tuple[
                _ListFieldBatch[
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
    @overload
    def agg[Stored](self, *aggs: *_ThreeOrMore[_Grouped[Stored]]) -> Frame[None, *Keys, Stored]: ...
    def agg(self, *aggs: _Projectable) -> _FrameBase[None, object]:
        exprs, fields = _resolve_outputs(self._columns, aggs, self._keys)
        result = self._groups.agg(*exprs)
        schema = result.schema
        outputs = tuple(_grouped_field(field, schema[field.name]) for field in fields[len(self._keys) :])
        return Frame[None](result, _Columns(self._keys + outputs))


@overload
def from_polars[FirstName: str, FirstValue, SecondName: str, SecondValue](
    raw: pl.DataFrame,
    first: Column[FirstName, FirstValue],
    second: Column[SecondName, SecondValue],
    /,
) -> Frame[None, _FieldType[FirstName, FirstValue], _FieldType[SecondName, SecondValue]]: ...
@overload
def from_polars[FirstName: str, FirstValue, SecondName: str, SecondValue, ThirdName: str, ThirdValue](
    raw: pl.DataFrame,
    first: Column[FirstName, FirstValue],
    second: Column[SecondName, SecondValue],
    third: Column[ThirdName, ThirdValue],
    /,
) -> Frame[
    None, _FieldType[FirstName, FirstValue], _FieldType[SecondName, SecondValue], _FieldType[ThirdName, ThirdValue]
]: ...
@overload
def from_polars[Name: str, Value](
    raw: pl.DataFrame, *columns: Column[Name, Value]
) -> Frame[None, _FieldType[Name, Value]]: ...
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
    *columns: _Inputs[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean],
) -> Frame[
    None, _FieldBatch[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
]: ...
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
    *columns: _Inputs[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean]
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
    _FieldBatch[
        Text,
        Integer,
        Real,
        NullableReal,
        NullableText,
        NullableInteger,
        Boolean,
        NullableBoolean,
        *tuple[
            _ListFieldBatch[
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
def from_polars(raw: pl.DataFrame, *columns: _Projectable) -> _FrameBase[None, object]:
    if not columns or not all(isinstance(c, Column) for c in columns):
        raise TypeError("Expected input columns")
    fields = tuple(_projection_parts(column)[0] for column in columns)
    return Frame[None](raw, _Columns(fields))
