"""Resolve literal column names across a variable number of projections."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Never, overload

from ._fields import _FieldSpec, _ListType
from .expressions import (
    Column,
    Expr,
    Rows,
    _column_plan,
    _ExprPlan,
    _ModelColumn,
    _OutputCandidate,
    _OutputKey,
    _projection_parts,
)

if TYPE_CHECKING:
    import polars as pl


@dataclass(frozen=True)
class Series[T]:
    raw: pl.Series
    _value_types: tuple[type[T], ...]
    _element_types: tuple[type, ...] = ()

    def to_list(self) -> list[T]:
        result: list[T] = []
        for value in self.raw.to_list():
            if not isinstance(value, self._value_types):
                raise TypeError(f"Unexpected value type in {self.raw.name}")
            if (
                self._element_types
                and isinstance(value, list)
                and any(not isinstance(item, self._element_types) for item in value)
            ):
                raise TypeError(f"Unexpected list element in {self.raw.name}")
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
    | Expr[list[str]]
    | Expr[list[int]]
    | Expr[list[float]]
    | Expr[list[float | None]]
    | Expr[list[str | None]]
    | Expr[list[int | None]]
    | Expr[list[bool]]
    | Expr[list[bool | None]]
    | Expr[list[str] | None]
    | Expr[list[int] | None]
    | Expr[list[float] | None]
    | Expr[list[float | None] | None]
    | Expr[list[str | None] | None]
    | Expr[list[int | None] | None]
    | Expr[list[bool] | None]
    | Expr[list[bool | None] | None]
)


class _FieldType[Name: str, Value](tuple[Expr[Value], Name]):
    """Static types of an expression and its literal output name."""

    __slots__ = ()


class _ListFieldBatch[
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
]:
    """Names grouped by element type and the nullability of each list."""


# An empty variadic tail alone lets Pyright infer Any for list names on
# scalar batches. Seed the tuple with an empty group so typos stay invalid.
type _NoLists = _ListFieldBatch[
    Never, Never, Never, Never, Never, Never, Never, Never, Never, Never, Never, Never, Never, Never, Never, Never
]


class _FieldBatch[
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str,
    NullableInteger: str,
    Boolean: str,
    NullableBoolean: str,
    *Lists,
](tuple[Text, Integer, Real, NullableReal, NullableText, NullableInteger, Boolean, NullableBoolean, _NoLists, *Lists]):
    """Group names by value type. Only mixed list projections add a _ListFieldBatch."""

    # Match the tuple base in _Layout so consecutive batches can contribute
    # different names to the same group. A variadic class alone is invariant.

    __slots__ = ()


# Match against the tuple base of _FieldType. Expr is invariant in its value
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
] = tuple[
    tuple[Expr[str], Text]
    | tuple[Expr[int], Integer]
    | tuple[Expr[float], Real]
    | tuple[Expr[float | None], NullableReal]
    | tuple[Expr[str | None], NullableText]
    | tuple[Expr[int | None], NullableInteger]
    | tuple[Expr[bool], Boolean]
    | tuple[Expr[bool | None], NullableBoolean]
    | tuple[Expr[list[str]], TextList]
    | tuple[Expr[list[int]], IntegerList]
    | tuple[Expr[list[float]], RealList]
    | tuple[Expr[list[float | None]], NullableRealList]
    | tuple[Expr[list[str | None]], NullableTextList]
    | tuple[Expr[list[int | None]], NullableIntegerList]
    | tuple[Expr[list[bool]], BooleanList]
    | tuple[Expr[list[bool | None]], NullableBooleanList]
    | tuple[Expr[list[str] | None], OptionalTextList]
    | tuple[Expr[list[int] | None], OptionalIntegerList]
    | tuple[Expr[list[float] | None], OptionalRealList]
    | tuple[Expr[list[float | None] | None], OptionalNullableRealList]
    | tuple[Expr[list[str | None] | None], OptionalNullableTextList]
    | tuple[Expr[list[int | None] | None], OptionalNullableIntegerList]
    | tuple[Expr[list[bool] | None], OptionalBooleanList]
    | tuple[Expr[list[bool | None] | None], OptionalNullableBooleanList]
    | tuple[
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
    | None,
    ...,
]


# A grouped row expression and an explicit list expression can both
# identify a stored list. Look up its value type on the receiving frame.
type _ListKey[Name: str, Allowed: str, Item, Shape] = (
    _OutputKey[Name, Allowed, Item, Rows] | _OutputKey[Name, Allowed, list[Item], Shape]
)


@dataclass(frozen=True)
class _ExprLookup[
    Text: str,
    Integer: str,
    Real: str,
    NullableReal: str,
    NullableText: str,
    NullableInteger: str,
    Boolean: str,
    NullableBoolean: str,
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
]:
    columns: _Columns[object]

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
    @overload
    def __call__(self, name: TextList) -> Expr[list[str]]: ...
    @overload
    def __call__(self, name: IntegerList) -> Expr[list[int]]: ...
    @overload
    def __call__(self, name: RealList) -> Expr[list[float]]: ...
    @overload
    def __call__(self, name: NullableRealList) -> Expr[list[float | None]]: ...
    @overload
    def __call__(self, name: NullableTextList) -> Expr[list[str | None]]: ...
    @overload
    def __call__(self, name: NullableIntegerList) -> Expr[list[int | None]]: ...
    @overload
    def __call__(self, name: BooleanList) -> Expr[list[bool]]: ...
    @overload
    def __call__(self, name: NullableBooleanList) -> Expr[list[bool | None]]: ...
    @overload
    def __call__(self, name: OptionalTextList) -> Expr[list[str] | None]: ...
    @overload
    def __call__(self, name: OptionalIntegerList) -> Expr[list[int] | None]: ...
    @overload
    def __call__(self, name: OptionalRealList) -> Expr[list[float] | None]: ...
    @overload
    def __call__(self, name: OptionalNullableRealList) -> Expr[list[float | None] | None]: ...
    @overload
    def __call__(self, name: OptionalNullableTextList) -> Expr[list[str | None] | None]: ...
    @overload
    def __call__(self, name: OptionalNullableIntegerList) -> Expr[list[int | None] | None]: ...
    @overload
    def __call__(self, name: OptionalBooleanList) -> Expr[list[bool] | None]: ...
    @overload
    def __call__(self, name: OptionalNullableBooleanList) -> Expr[list[bool | None] | None]: ...
    # Two implicit targets can share a model, input type and shape.
    # Check for both possible stored types before choosing either one.
    @overload
    def __call__[Name: str](
        self, name: _OutputCandidate[Name, Text, TextList, str, Rows]
    ) -> Column[Name, str] | Column[Name, list[str]]: ...
    @overload
    def __call__[Name: str](
        self, name: _OutputCandidate[Name, Integer, IntegerList, int, Rows]
    ) -> Column[Name, int] | Column[Name, list[int]]: ...
    @overload
    def __call__[Name: str](
        self, name: _OutputCandidate[Name, Real, RealList, float, Rows]
    ) -> Column[Name, float] | Column[Name, list[float]]: ...
    @overload
    def __call__[Name: str](
        self, name: _OutputCandidate[Name, NullableReal, NullableRealList, float | None, Rows]
    ) -> Column[Name, float | None] | Column[Name, list[float | None]]: ...
    @overload
    def __call__[Name: str](
        self, name: _OutputCandidate[Name, NullableText, NullableTextList, str | None, Rows]
    ) -> Column[Name, str | None] | Column[Name, list[str | None]]: ...
    @overload
    def __call__[Name: str](
        self, name: _OutputCandidate[Name, NullableInteger, NullableIntegerList, int | None, Rows]
    ) -> Column[Name, int | None] | Column[Name, list[int | None]]: ...
    @overload
    def __call__[Name: str](
        self, name: _OutputCandidate[Name, Boolean, BooleanList, bool, Rows]
    ) -> Column[Name, bool] | Column[Name, list[bool]]: ...
    @overload
    def __call__[Name: str](
        self, name: _OutputCandidate[Name, NullableBoolean, NullableBooleanList, bool | None, Rows]
    ) -> Column[Name, bool | None] | Column[Name, list[bool | None]]: ...
    @overload
    def __call__[Name: str, Shape](self, name: _OutputKey[Name, Text, str, Shape]) -> Column[Name, str]: ...
    @overload
    def __call__[Name: str, Shape](self, name: _OutputKey[Name, Integer, int, Shape]) -> Column[Name, int]: ...
    @overload
    def __call__[Name: str, Shape](self, name: _OutputKey[Name, Real, float, Shape]) -> Column[Name, float]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, NullableReal, float | None, Shape]
    ) -> Column[Name, float | None]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, NullableText, str | None, Shape]
    ) -> Column[Name, str | None]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, NullableInteger, int | None, Shape]
    ) -> Column[Name, int | None]: ...
    @overload
    def __call__[Name: str, Shape](self, name: _OutputKey[Name, Boolean, bool, Shape]) -> Column[Name, bool]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, NullableBoolean, bool | None, Shape]
    ) -> Column[Name, bool | None]: ...
    @overload
    def __call__[Name: str, Shape](self, name: _ListKey[Name, TextList, str, Shape]) -> Column[Name, list[str]]: ...
    @overload
    def __call__[Name: str, Shape](self, name: _ListKey[Name, IntegerList, int, Shape]) -> Column[Name, list[int]]: ...
    @overload
    def __call__[Name: str, Shape](self, name: _ListKey[Name, RealList, float, Shape]) -> Column[Name, list[float]]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _ListKey[Name, NullableRealList, float | None, Shape]
    ) -> Column[Name, list[float | None]]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _ListKey[Name, NullableTextList, str | None, Shape]
    ) -> Column[Name, list[str | None]]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _ListKey[Name, NullableIntegerList, int | None, Shape]
    ) -> Column[Name, list[int | None]]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _ListKey[Name, BooleanList, bool, Shape]
    ) -> Column[Name, list[bool]]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _ListKey[Name, NullableBooleanList, bool | None, Shape]
    ) -> Column[Name, list[bool | None]]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, OptionalTextList, list[str] | None, Shape]
    ) -> Column[Name, list[str] | None]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, OptionalIntegerList, list[int] | None, Shape]
    ) -> Column[Name, list[int] | None]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, OptionalRealList, list[float] | None, Shape]
    ) -> Column[Name, list[float] | None]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, OptionalNullableRealList, list[float | None] | None, Shape]
    ) -> Column[Name, list[float | None] | None]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, OptionalNullableTextList, list[str | None] | None, Shape]
    ) -> Column[Name, list[str | None] | None]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, OptionalNullableIntegerList, list[int | None] | None, Shape]
    ) -> Column[Name, list[int | None] | None]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, OptionalBooleanList, list[bool] | None, Shape]
    ) -> Column[Name, list[bool] | None]: ...
    @overload
    def __call__[Name: str, Shape](
        self, name: _OutputKey[Name, OptionalNullableBooleanList, list[bool | None] | None, Shape]
    ) -> Column[Name, list[bool | None] | None]: ...
    def __call__[Value, Shape](
        self,
        name: str
        | _OutputKey[str, str, Value, Shape]
        | _ListKey[str, str, Value, Shape]
        | _OutputCandidate[str, str, str, Value, Shape],
    ) -> _ColumnExpr | Column[str, Value] | Column[str, list[Value]]:
        match name:
            case _OutputCandidate(_spec=field):
                return Column(_column_plan(self.columns.resolve_field(field, stored_output=True)))
        return Expr(_column_plan(self.columns.field_by_name(name)))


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
]:
    raw: pl.DataFrame
    columns: _Columns[object]

    @overload
    def __call__[Value](self, name: _ModelColumn[Owner, Value, str]) -> Series[Value]: ...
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
    @overload
    def __call__(self, name: TextList) -> Series[list[str]]: ...
    @overload
    def __call__(self, name: IntegerList) -> Series[list[int]]: ...
    @overload
    def __call__(self, name: RealList) -> Series[list[float]]: ...
    @overload
    def __call__(self, name: NullableRealList) -> Series[list[float | None]]: ...
    @overload
    def __call__(self, name: NullableTextList) -> Series[list[str | None]]: ...
    @overload
    def __call__(self, name: NullableIntegerList) -> Series[list[int | None]]: ...
    @overload
    def __call__(self, name: BooleanList) -> Series[list[bool]]: ...
    @overload
    def __call__(self, name: NullableBooleanList) -> Series[list[bool | None]]: ...
    @overload
    def __call__(self, name: OptionalTextList) -> Series[list[str] | None]: ...
    @overload
    def __call__(self, name: OptionalIntegerList) -> Series[list[int] | None]: ...
    @overload
    def __call__(self, name: OptionalRealList) -> Series[list[float] | None]: ...
    @overload
    def __call__(self, name: OptionalNullableRealList) -> Series[list[float | None] | None]: ...
    @overload
    def __call__(self, name: OptionalNullableTextList) -> Series[list[str | None] | None]: ...
    @overload
    def __call__(self, name: OptionalNullableIntegerList) -> Series[list[int | None] | None]: ...
    @overload
    def __call__(self, name: OptionalBooleanList) -> Series[list[bool] | None]: ...
    @overload
    def __call__(self, name: OptionalNullableBooleanList) -> Series[list[bool | None] | None]: ...
    def __call__[Value](
        self, name: str | _ModelColumn[Owner, Value, str]
    ) -> (
        Series[str]
        | Series[int]
        | Series[float]
        | Series[float | None]
        | Series[str | None]
        | Series[int | None]
        | Series[bool]
        | Series[bool | None]
        | Series[list[str]]
        | Series[list[int]]
        | Series[list[float]]
        | Series[list[float | None]]
        | Series[list[str | None]]
        | Series[list[int | None]]
        | Series[list[bool]]
        | Series[list[bool | None]]
        | Series[list[str] | None]
        | Series[list[int] | None]
        | Series[list[float] | None]
        | Series[list[float | None] | None]
        | Series[list[str | None] | None]
        | Series[list[int | None] | None]
        | Series[list[bool] | None]
        | Series[list[bool | None] | None]
        | Series[object]
        | Series[Value]
    ):
        if isinstance(name, _ModelColumn):
            field, plan = _projection_parts(name)
            self.columns.resolve_expr(plan)
            name = field.name
        field = self.columns.field_by_name(name)
        value_type = field.value_type
        elements: tuple[type, ...] = ()
        if isinstance(value_type, _ListType):
            item = value_type.item_type
            elements = (item, type(None)) if value_type.item_nullable else (item,)
            value_type = list
        types = (value_type, type(None)) if field.nullable else (value_type,)
        return Series[object](self.raw.get_column(name), types, elements)


@dataclass(frozen=True)
class _Columns[Layout]:
    fields: tuple[_FieldSpec, ...]

    def field_by_name(self, name: str) -> _FieldSpec:
        for field in self.fields:
            if field.name == name:
                return field
        raise KeyError(name)

    def resolve_field(self, field: _FieldSpec, *, stored_output: bool = False) -> _FieldSpec:
        stored = self.field_by_name(field.name)
        if stored is not field and not (stored_output and stored.collected_from is field):
            raise ValueError(f"Unrelated column: {field.name}")
        return stored

    def resolve_expr(self, plan: _ExprPlan) -> pl.Expr:
        for field in plan.inputs:
            self.resolve_field(field)
        return plan.raw

    @property
    def _expr_lookup[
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
        self: _Columns[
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
            ]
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
        return _ExprLookup(self)

    # Bind names from the receiver before the key can influence inference.
    __getitem__ = _expr_lookup
    __call__ = _expr_lookup
