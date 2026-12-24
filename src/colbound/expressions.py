"""Row and scalar expressions and named outputs for eager queries."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Generic, Literal, LiteralString, Never, TypeVar, overload

import polars as pl

from ._fields import _declare_field, _FieldSpec, _ListType

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._lookup import _FieldType


class Rows:
    """An expression that produces a value per row (the default)."""


class Scalar(Rows):
    """An expression that reduces its input to a single value per group."""


type _RequiredNumericExpr[Shape] = Expr[int, Shape] | Expr[float, Shape]
type _NullableNumericExpr[Shape] = Expr[int | None, Shape] | Expr[float | None, Shape]
type _NumericExpr[Shape] = _RequiredNumericExpr[Shape] | _NullableNumericExpr[Shape]
# Polars also compares Boolean and numeric operands with one another.
type _ComparableNumber[Shape] = _RequiredNumericExpr[Shape] | Expr[bool, Shape]
type _NullableComparableNumber[Shape] = _NullableNumericExpr[Shape] | Expr[bool | None, Shape]
type _NumberOperand[Shape] = float | _ComparableNumber[Shape] | _NullableComparableNumber[Shape] | None
type _TextOperand[Shape] = str | Expr[str, Shape] | Expr[str | None, Shape] | None
type _Predicate[Shape] = Expr[bool, Shape] | Expr[bool | None, Shape]
type _BooleanOperand[Shape] = _Predicate[Shape] | bool

# The same dtype families constrain both overloads and runtime cast targets.
_IntegerDType = pl.Int8 | pl.Int16 | pl.Int32 | pl.Int64 | pl.UInt8 | pl.UInt16 | pl.UInt32 | pl.UInt64
_FloatDType = pl.Float32 | pl.Float64
_CastTarget = _IntegerDType | _FloatDType | pl.Boolean | pl.String
type _DTypeArg[T] = type[T] | T
type _RequiredCastExpr[Shape] = _ComparableNumber[Shape] | Expr[str, Shape]
type _NullableCastExpr[Shape] = _NullableComparableNumber[Shape] | Expr[str | None, Shape]
type _CastExpr[Shape] = _RequiredCastExpr[Shape] | _NullableCastExpr[Shape]

# Expr is invariant. Keep the constrained parameter alongside the concrete
# cases so each implementation accepts every overload without widening to Any.
type _ArithmeticExpr[Number: (int, float), Shape] = (
    _NumericExpr[Shape] | Expr[Number, Shape] | Expr[Number | None, Shape]
)


@dataclass(frozen=True)
class _ExprPlan:
    raw: pl.Expr
    inputs: tuple[_FieldSpec, ...]
    value_type: type | _ListType
    nullable: bool = False

    def bind(self, field: _FieldSpec) -> _ExprPlan:
        source, target = self.value_type, field.value_type
        if isinstance(source, _ListType) and isinstance(target, _ListType):
            compatible = source.item_type is target.item_type and (not source.item_nullable or target.item_nullable)
        else:
            compatible = source is target
        if not compatible or (self.nullable and not field.nullable):
            raise TypeError(f"Incompatible output: {field.name}")
        return replace(self, value_type=target, nullable=field.nullable)


# Arithmetic overloads and frame lookup must distinguish bool, int, float
# and their nullable variants even when no method takes a value directly.
_Value = TypeVar("_Value", infer_variance=False)
# Shape is invariant too. A union with Scalar preserves Rows, but a scalar
# expression cannot be passed where a row expression is required. A Python
# literal contributes no shape, so the other operand defaults to Never.
_Shape = TypeVar("_Shape", default=Rows, infer_variance=False)


@dataclass(frozen=True, eq=False)
class Expr(Generic[_Value, _Shape]):  # ruff: ignore[UP046]  # Inline parameters infer variance from methods.
    """Describe a computation without executing it."""

    _plan: _ExprPlan

    # Expression equality cannot resolve dictionary key collisions.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def _compare(
        self,
        operation: Callable[[pl.Expr | float | str | None], pl.Expr],
        other: object,
        *,
        propagate_nulls: bool = True,
    ) -> _ExprPlan:
        inputs = self._plan.inputs
        if isinstance(other, Expr):
            plan = _plan_of(other)
            operand = plan.raw
            inputs += plan.inputs
            nullable = plan.nullable
        elif other is None or isinstance(other, (str, int, float)):
            # Passing None directly preserves Polars' comparison warning.
            operand = other
            nullable = other is None
        else:
            raise TypeError("Expected a scalar or a comparable expression")
        return _ExprPlan(operation(operand), inputs, bool, propagate_nulls and (self._plan.nullable or nullable))

    @overload
    def __eq__[Other = Never](
        self: _ComparableNumber[_Shape], other: float | _ComparableNumber[Other]
    ) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __eq__[Other = Never](
        self: _ComparableNumber[_Shape], other: _NullableComparableNumber[Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __eq__[Other = Never](
        self: _NullableComparableNumber[_Shape], other: _NumberOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __eq__[Other = Never](self: Expr[str, _Shape], other: str | Expr[str, Other]) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __eq__[Other = Never](
        self: Expr[str, _Shape], other: Expr[str | None, Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __eq__[Other = Never](
        self: Expr[str | None, _Shape], other: _TextOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    # ty: ignore[incompatible-method-override]  # Polars comparisons build expressions instead of scalar bools.
    def __eq__[Other = Never](self, other: _NumberOperand[Other] | _TextOperand[Other]) -> _Predicate[_Shape | Other]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return Expr(self._compare(self._plan.raw.eq, other))

    eq = __eq__

    @overload
    def __ne__[Other = Never](
        self: _ComparableNumber[_Shape], other: float | _ComparableNumber[Other]
    ) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __ne__[Other = Never](
        self: _ComparableNumber[_Shape], other: _NullableComparableNumber[Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __ne__[Other = Never](
        self: _NullableComparableNumber[_Shape], other: _NumberOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __ne__[Other = Never](self: Expr[str, _Shape], other: str | Expr[str, Other]) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __ne__[Other = Never](
        self: Expr[str, _Shape], other: Expr[str | None, Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __ne__[Other = Never](
        self: Expr[str | None, _Shape], other: _TextOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    # ty: ignore[incompatible-method-override]  # Polars comparisons build expressions instead of scalar bools.
    def __ne__[Other = Never](self, other: _NumberOperand[Other] | _TextOperand[Other]) -> _Predicate[_Shape | Other]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return Expr(self._compare(self._plan.raw.ne, other))

    ne = __ne__

    @overload
    def __lt__[Other = Never](
        self: _ComparableNumber[_Shape], other: float | _ComparableNumber[Other]
    ) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __lt__[Other = Never](
        self: _ComparableNumber[_Shape], other: _NullableComparableNumber[Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __lt__[Other = Never](
        self: _NullableComparableNumber[_Shape], other: _NumberOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __lt__[Other = Never](self: Expr[str, _Shape], other: str | Expr[str, Other]) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __lt__[Other = Never](
        self: Expr[str, _Shape], other: Expr[str | None, Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __lt__[Other = Never](
        self: Expr[str | None, _Shape], other: _TextOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    def __lt__[Other = Never](self, other: _NumberOperand[Other] | _TextOperand[Other]) -> _Predicate[_Shape | Other]:
        return Expr(self._compare(self._plan.raw.lt, other))

    lt = __lt__

    @overload
    def __le__[Other = Never](
        self: _ComparableNumber[_Shape], other: float | _ComparableNumber[Other]
    ) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __le__[Other = Never](
        self: _ComparableNumber[_Shape], other: _NullableComparableNumber[Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __le__[Other = Never](
        self: _NullableComparableNumber[_Shape], other: _NumberOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __le__[Other = Never](self: Expr[str, _Shape], other: str | Expr[str, Other]) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __le__[Other = Never](
        self: Expr[str, _Shape], other: Expr[str | None, Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __le__[Other = Never](
        self: Expr[str | None, _Shape], other: _TextOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    def __le__[Other = Never](self, other: _NumberOperand[Other] | _TextOperand[Other]) -> _Predicate[_Shape | Other]:
        return Expr(self._compare(self._plan.raw.le, other))

    le = __le__

    @overload
    def __gt__[Other = Never](
        self: _ComparableNumber[_Shape], other: float | _ComparableNumber[Other]
    ) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __gt__[Other = Never](
        self: _ComparableNumber[_Shape], other: _NullableComparableNumber[Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __gt__[Other = Never](
        self: _NullableComparableNumber[_Shape], other: _NumberOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __gt__[Other = Never](self: Expr[str, _Shape], other: str | Expr[str, Other]) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __gt__[Other = Never](
        self: Expr[str, _Shape], other: Expr[str | None, Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __gt__[Other = Never](
        self: Expr[str | None, _Shape], other: _TextOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    def __gt__[Other = Never](self, other: _NumberOperand[Other] | _TextOperand[Other]) -> _Predicate[_Shape | Other]:
        return Expr(self._compare(self._plan.raw.gt, other))

    gt = __gt__

    @overload
    def __ge__[Other = Never](
        self: _ComparableNumber[_Shape], other: float | _ComparableNumber[Other]
    ) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __ge__[Other = Never](
        self: _ComparableNumber[_Shape], other: _NullableComparableNumber[Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __ge__[Other = Never](
        self: _NullableComparableNumber[_Shape], other: _NumberOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __ge__[Other = Never](self: Expr[str, _Shape], other: str | Expr[str, Other]) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __ge__[Other = Never](
        self: Expr[str, _Shape], other: Expr[str | None, Other] | None
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __ge__[Other = Never](
        self: Expr[str | None, _Shape], other: _TextOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    def __ge__[Other = Never](self, other: _NumberOperand[Other] | _TextOperand[Other]) -> _Predicate[_Shape | Other]:
        return Expr(self._compare(self._plan.raw.ge, other))

    ge = __ge__

    @overload
    def eq_missing[Other = Never](
        self: _ComparableNumber[_Shape] | _NullableComparableNumber[_Shape], other: _NumberOperand[Other]
    ) -> Expr[bool, _Shape | Other]: ...
    @overload
    def eq_missing[Other = Never](
        self: Expr[str, _Shape] | Expr[str | None, _Shape], other: _TextOperand[Other]
    ) -> Expr[bool, _Shape | Other]: ...
    def eq_missing[Other = Never](
        self, other: _NumberOperand[Other] | _TextOperand[Other]
    ) -> Expr[bool, _Shape | Other]:
        return Expr(self._compare(self._plan.raw.eq_missing, other, propagate_nulls=False))

    @overload
    def ne_missing[Other = Never](
        self: _ComparableNumber[_Shape] | _NullableComparableNumber[_Shape], other: _NumberOperand[Other]
    ) -> Expr[bool, _Shape | Other]: ...
    @overload
    def ne_missing[Other = Never](
        self: Expr[str, _Shape] | Expr[str | None, _Shape], other: _TextOperand[Other]
    ) -> Expr[bool, _Shape | Other]: ...
    def ne_missing[Other = Never](
        self, other: _NumberOperand[Other] | _TextOperand[Other]
    ) -> Expr[bool, _Shape | Other]:
        return Expr(self._compare(self._plan.raw.ne_missing, other, propagate_nulls=False))

    # Only a required input with strict=True guarantees a required result.
    # Polars has no direct string-to-Boolean cast, even with strict=False.
    @overload
    def cast(
        self: _ComparableNumber[_Shape], dtype: _DTypeArg[pl.Boolean], *, strict: Literal[True] = True
    ) -> Expr[bool, _Shape]: ...
    @overload
    def cast(
        self: _ComparableNumber[_Shape], dtype: _DTypeArg[pl.Boolean], *, strict: bool
    ) -> Expr[bool | None, _Shape]: ...
    @overload
    def cast(
        self: _NullableComparableNumber[_Shape], dtype: _DTypeArg[pl.Boolean], *, strict: bool = True
    ) -> Expr[bool | None, _Shape]: ...
    @overload
    def cast(
        self: _RequiredCastExpr[_Shape], dtype: _DTypeArg[_IntegerDType], *, strict: Literal[True] = True
    ) -> Expr[int, _Shape]: ...
    @overload
    def cast(
        self: _RequiredCastExpr[_Shape], dtype: _DTypeArg[_IntegerDType], *, strict: bool
    ) -> Expr[int | None, _Shape]: ...
    @overload
    def cast(
        self: _NullableCastExpr[_Shape], dtype: _DTypeArg[_IntegerDType], *, strict: bool = True
    ) -> Expr[int | None, _Shape]: ...
    @overload
    def cast(
        self: _RequiredCastExpr[_Shape], dtype: _DTypeArg[_FloatDType], *, strict: Literal[True] = True
    ) -> Expr[float, _Shape]: ...
    @overload
    def cast(
        self: _RequiredCastExpr[_Shape], dtype: _DTypeArg[_FloatDType], *, strict: bool
    ) -> Expr[float | None, _Shape]: ...
    @overload
    def cast(
        self: _NullableCastExpr[_Shape], dtype: _DTypeArg[_FloatDType], *, strict: bool = True
    ) -> Expr[float | None, _Shape]: ...
    @overload
    def cast(
        self: _RequiredCastExpr[_Shape], dtype: _DTypeArg[pl.String], *, strict: Literal[True] = True
    ) -> Expr[str, _Shape]: ...
    @overload
    def cast(
        self: _RequiredCastExpr[_Shape], dtype: _DTypeArg[pl.String], *, strict: bool
    ) -> Expr[str | None, _Shape]: ...
    @overload
    def cast(
        self: _NullableCastExpr[_Shape], dtype: _DTypeArg[pl.String], *, strict: bool = True
    ) -> Expr[str | None, _Shape]: ...
    def cast(self: _CastExpr[_Shape], dtype: _DTypeArg[_CastTarget], *, strict: bool = True) -> _CastExpr[_Shape]:
        """Convert scalar values using Polars, preserving row or aggregation shape.

        Args:
            dtype: A supported Polars integer, float, Boolean or string dtype class or instance.
            strict: Raise on invalid values during evaluation. False produces nulls for
                invalid values. Both modes allow truncation and precision loss.

        Returns:
            An expression that preserves input nulls and may introduce nulls in non-strict mode.

        Raises:
            TypeError: For unsupported dtypes, list inputs or string-to-Boolean conversions.
        """
        target = dtype if isinstance(dtype, type) else type(dtype)
        if not issubclass(target, _CastTarget):
            raise TypeError(f"Expected a supported Polars scalar dtype, got {dtype!r}")
        if isinstance(self._plan.value_type, _ListType):
            raise TypeError("Cannot cast list expressions")
        if self._plan.value_type is str and target is pl.Boolean:
            raise TypeError("Cannot cast String to Boolean")
        raw = self._plan.raw.cast(dtype, strict=strict)
        return Expr(_ExprPlan(raw, self._plan.inputs, dtype.to_python(), nullable=self._plan.nullable or not strict))

    def fill_null[Value: (bool, int, float, str)](
        self: Expr[Value, _Shape] | Expr[Value | None, _Shape], value: Value
    ) -> Expr[Value, _Shape]:
        """Replace nulls with a scalar of the same Python type, leaving NaN unchanged.

        Args:
            value: A bool, int, float or str matching the expression. Use 0.0 for floats.

        Returns:
            A non-null expression with the original row or aggregation shape.
            Polars may widen the physical integer dtype to hold the replacement.

        Raises:
            TypeError: For list expressions or a replacement of a different type.
        """
        expected = self._plan.value_type
        if isinstance(expected, _ListType):
            raise TypeError("Cannot fill nulls in list expressions")
        # Python permits bool where int is expected and int where float is expected.
        if type(value) is not expected:
            raise TypeError(
                f"fill_null expected {expected.__name__}, got {type(value).__name__}. "
                "Convert the replacement explicitly or cast the expression first."
            )
        return Expr(_ExprPlan(self._plan.raw.fill_null(value), self._plan.inputs, expected))

    def is_null(self) -> Expr[bool, _Shape]:
        return Expr(_ExprPlan(self._plan.raw.is_null(), self._plan.inputs, bool))

    def is_not_null(self) -> Expr[bool, _Shape]:
        return Expr(_ExprPlan(self._plan.raw.is_not_null(), self._plan.inputs, bool))

    def _logical(self, operation: Callable[[pl.Expr | bool], pl.Expr], other: object) -> _ExprPlan:
        if self._plan.value_type is not bool:
            raise TypeError("Expected a Boolean expression")
        inputs = self._plan.inputs
        if isinstance(other, Expr):
            plan = _plan_of(other)
            if plan.value_type is not bool:
                raise TypeError("Expected a Boolean operand")
            operand = plan.raw
            inputs += plan.inputs
            nullable = plan.nullable
        elif isinstance(other, bool):
            operand = other
            nullable = False
        elif other is None:
            # Polars accepts null literals at runtime but excludes None from its operator signatures.
            operand = pl.lit(None, dtype=pl.Boolean)
            nullable = True
        else:
            raise TypeError("Expected a Boolean operand")
        return _ExprPlan(operation(operand), inputs, bool, self._plan.nullable or nullable)

    @overload
    def __and__[Other = Never](
        self: Expr[bool, _Shape], other: bool | Expr[bool, Other]
    ) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __and__[Other = Never](
        self: Expr[bool, _Shape], other: Expr[bool | None, Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __and__[Other = Never](
        self: Expr[bool | None, _Shape], other: _BooleanOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    def __and__[Other = Never](self, other: _BooleanOperand[Other]) -> _Predicate[_Shape | Other]:
        return Expr(self._logical(self._plan.raw.__and__, other))

    @overload
    def __or__[Other = Never](
        self: Expr[bool, _Shape], other: bool | Expr[bool, Other]
    ) -> Expr[bool, _Shape | Other]: ...
    @overload
    def __or__[Other = Never](
        self: Expr[bool, _Shape], other: Expr[bool | None, Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    @overload
    def __or__[Other = Never](
        self: Expr[bool | None, _Shape], other: _BooleanOperand[Other]
    ) -> Expr[bool | None, _Shape | Other]: ...
    def __or__[Other = Never](self, other: _BooleanOperand[Other]) -> _Predicate[_Shape | Other]:
        return Expr(self._logical(self._plan.raw.__or__, other))

    def __rand__[Boolean: (bool, bool | None)](self: Expr[Boolean, _Shape], other: bool, /) -> Expr[Boolean, _Shape]:
        return Expr(self._logical(self._plan.raw.__rand__, other))

    def __ror__[Boolean: (bool, bool | None)](self: Expr[Boolean, _Shape], other: bool, /) -> Expr[Boolean, _Shape]:
        return Expr(self._logical(self._plan.raw.__ror__, other))

    def __invert__[Boolean: (bool, bool | None)](self: Expr[Boolean, _Shape]) -> Expr[Boolean, _Shape]:
        if self._plan.value_type is not bool:
            raise TypeError("Expected a Boolean expression")
        return Expr(_ExprPlan(~self._plan.raw, self._plan.inputs, bool, self._plan.nullable))

    not_ = __invert__

    def __bool__(self) -> Never:
        raise TypeError(
            "The truth value of an expression is ambiguous. Use '&', '|' or '~' with parenthesized comparisons."
        )

    def _arithmetic(
        self,
        operation: Callable[[pl.Expr | float], pl.Expr],
        other: object,
        *,
        division: bool = False,
    ) -> _ExprPlan:
        inputs = self._plan.inputs
        nullable = self._plan.nullable
        if isinstance(other, Expr):
            plan = _plan_of(other)
            operand = plan.raw
            other_type = plan.value_type
            inputs += plan.inputs
            nullable = nullable or plan.nullable
        elif isinstance(other, (int, float)):
            operand = other
            other_type = type(other)
        else:
            raise TypeError("Expected a number or a numeric expression")
        if self._plan.value_type not in (int, float) or other_type not in (int, float):
            raise TypeError("Arithmetic requires numeric operands")
        value_type = float if division or float in (self._plan.value_type, other_type) else int
        return _ExprPlan(operation(operand), inputs, value_type, nullable)

    @overload
    def __add__[Number: (int, float), Other = Never](
        self: Expr[int, _Shape], other: Number | Expr[Number, Other]
    ) -> Expr[Number, _Shape | Other]: ...
    @overload
    def __add__[Other = Never](
        self: Expr[float, _Shape], other: float | _RequiredNumericExpr[Other]
    ) -> Expr[float, _Shape | Other]: ...
    @overload
    def __add__[Other = Never](
        self: Expr[float | None, _Shape], other: float | _RequiredNumericExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __add__[Other = Never](
        self: Expr[float, _Shape] | Expr[float | None, _Shape], other: _NullableNumericExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __add__[Number: (int, float), Other = Never](
        self: Expr[int | None, _Shape], other: Number | Expr[Number, Other]
    ) -> Expr[Number | None, _Shape | Other]: ...
    @overload
    def __add__[Number: (int, float), Other = Never](
        self: Expr[int, _Shape] | Expr[int | None, _Shape], other: Expr[Number | None, Other]
    ) -> Expr[Number | None, _Shape | Other]: ...
    def __add__[Number: (int, float), Other = Never](
        self, other: float | _ArithmeticExpr[Number, Other]
    ) -> _ArithmeticExpr[Number, _Shape | Other]:
        return Expr(self._arithmetic(self._plan.raw.__add__, other))

    @overload
    def __sub__[Number: (int, float), Other = Never](
        self: Expr[int, _Shape], other: Number | Expr[Number, Other]
    ) -> Expr[Number, _Shape | Other]: ...
    @overload
    def __sub__[Other = Never](
        self: Expr[float, _Shape], other: float | _RequiredNumericExpr[Other]
    ) -> Expr[float, _Shape | Other]: ...
    @overload
    def __sub__[Other = Never](
        self: Expr[float | None, _Shape], other: float | _RequiredNumericExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __sub__[Other = Never](
        self: Expr[float, _Shape] | Expr[float | None, _Shape], other: _NullableNumericExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __sub__[Number: (int, float), Other = Never](
        self: Expr[int | None, _Shape], other: Number | Expr[Number, Other]
    ) -> Expr[Number | None, _Shape | Other]: ...
    @overload
    def __sub__[Number: (int, float), Other = Never](
        self: Expr[int, _Shape] | Expr[int | None, _Shape], other: Expr[Number | None, Other]
    ) -> Expr[Number | None, _Shape | Other]: ...
    def __sub__[Number: (int, float), Other = Never](
        self, other: float | _ArithmeticExpr[Number, Other]
    ) -> _ArithmeticExpr[Number, _Shape | Other]:
        return Expr(self._arithmetic(self._plan.raw.__sub__, other))

    @overload
    def __mul__[Number: (int, float), Other = Never](
        self: Expr[int, _Shape], other: Number | Expr[Number, Other]
    ) -> Expr[Number, _Shape | Other]: ...
    @overload
    def __mul__[Other = Never](
        self: Expr[float, _Shape], other: float | _RequiredNumericExpr[Other]
    ) -> Expr[float, _Shape | Other]: ...
    @overload
    def __mul__[Other = Never](
        self: Expr[float | None, _Shape], other: float | _RequiredNumericExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __mul__[Other = Never](
        self: Expr[float, _Shape] | Expr[float | None, _Shape], other: _NullableNumericExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __mul__[Number: (int, float), Other = Never](
        self: Expr[int | None, _Shape], other: Number | Expr[Number, Other]
    ) -> Expr[Number | None, _Shape | Other]: ...
    @overload
    def __mul__[Number: (int, float), Other = Never](
        self: Expr[int, _Shape] | Expr[int | None, _Shape], other: Expr[Number | None, Other]
    ) -> Expr[Number | None, _Shape | Other]: ...
    def __mul__[Number: (int, float), Other = Never](
        self, other: float | _ArithmeticExpr[Number, Other]
    ) -> _ArithmeticExpr[Number, _Shape | Other]:
        return Expr(self._arithmetic(self._plan.raw.__mul__, other))

    @overload
    def __truediv__[Other = Never](
        self: _RequiredNumericExpr[_Shape], other: float | _RequiredNumericExpr[Other]
    ) -> Expr[float, _Shape | Other]: ...
    @overload
    def __truediv__[Other = Never](
        self: _NullableNumericExpr[_Shape], other: float | _NumericExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __truediv__[Other = Never](
        self: _RequiredNumericExpr[_Shape], other: _NullableNumericExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    def __truediv__[Other = Never](
        self, other: float | _NumericExpr[Other]
    ) -> Expr[float, _Shape | Other] | Expr[float | None, _Shape | Other]:
        return Expr(self._arithmetic(self._plan.raw.__truediv__, other, division=True))

    @overload
    def __radd__[Number: (int, float)](self: Expr[int, _Shape], other: Number) -> Expr[Number, _Shape]: ...
    @overload
    def __radd__(self: Expr[float, _Shape], other: float) -> Expr[float, _Shape]: ...
    @overload
    def __radd__(self: Expr[float | None, _Shape], other: float) -> Expr[float | None, _Shape]: ...
    @overload
    def __radd__[Number: (int, float)](
        self: Expr[int | None, _Shape], other: Number
    ) -> Expr[Number | None, _Shape]: ...
    def __radd__[Number: (int, float)](self, other: Number) -> _ArithmeticExpr[Number, _Shape]:
        return Expr(self._arithmetic(self._plan.raw.__radd__, other))

    @overload
    def __rsub__[Number: (int, float)](self: Expr[int, _Shape], other: Number) -> Expr[Number, _Shape]: ...
    @overload
    def __rsub__(self: Expr[float, _Shape], other: float) -> Expr[float, _Shape]: ...
    @overload
    def __rsub__(self: Expr[float | None, _Shape], other: float) -> Expr[float | None, _Shape]: ...
    @overload
    def __rsub__[Number: (int, float)](
        self: Expr[int | None, _Shape], other: Number
    ) -> Expr[Number | None, _Shape]: ...
    def __rsub__[Number: (int, float)](self, other: Number) -> _ArithmeticExpr[Number, _Shape]:
        return Expr(self._arithmetic(self._plan.raw.__rsub__, other))

    @overload
    def __rmul__[Number: (int, float)](self: Expr[int, _Shape], other: Number) -> Expr[Number, _Shape]: ...
    @overload
    def __rmul__(self: Expr[float, _Shape], other: float) -> Expr[float, _Shape]: ...
    @overload
    def __rmul__(self: Expr[float | None, _Shape], other: float) -> Expr[float | None, _Shape]: ...
    @overload
    def __rmul__[Number: (int, float)](
        self: Expr[int | None, _Shape], other: Number
    ) -> Expr[Number | None, _Shape]: ...
    def __rmul__[Number: (int, float)](self, other: Number) -> _ArithmeticExpr[Number, _Shape]:
        return Expr(self._arithmetic(self._plan.raw.__rmul__, other))

    @overload
    def __rtruediv__(self: _RequiredNumericExpr[_Shape], other: float) -> Expr[float, _Shape]: ...
    @overload
    def __rtruediv__(self: _NullableNumericExpr[_Shape], other: float) -> Expr[float | None, _Shape]: ...
    def __rtruediv__(self, other: float) -> Expr[float, _Shape] | Expr[float | None, _Shape]:
        return Expr(self._arithmetic(self._plan.raw.__rtruediv__, other, division=True))

    # A descriptor's missing literal name would match even an empty
    # group of names. Keep its model and shape until the frame is known.
    @overload
    def bind[Owner](
        self, target: _ModelColumn[Owner, _Value]
    ) -> NamedExpr[_ImplicitName[Owner, _Shape], _Value, _Shape]: ...
    @overload
    def bind[Name: str](self, target: Column[Name, _Value]) -> NamedExpr[Name, _Value, _Shape]: ...
    @overload
    def bind[Owner](
        self, target: _ModelColumn[Owner, _Value | None]
    ) -> NamedExpr[_ImplicitName[Owner, _Shape], _Value | None, _Shape]: ...
    @overload
    def bind[Name: str](self, target: Column[Name, _Value | None]) -> NamedExpr[Name, _Value | None, _Shape]: ...
    @overload
    def bind[Owner, Item: _ListItem](
        self: Expr[list[Item], _Shape], target: _ModelColumn[Owner, list[Item | None]]
    ) -> NamedExpr[_ImplicitName[Owner, _Shape], list[Item | None], _Shape]: ...
    @overload
    def bind[Name: str, Item: _ListItem](
        self: Expr[list[Item], _Shape], target: Column[Name, list[Item | None]]
    ) -> NamedExpr[Name, list[Item | None], _Shape]: ...
    @overload
    def bind[Owner, Item: _ListItem](
        self: Expr[list[Item], _Shape] | Expr[list[Item] | None, _Shape],
        target: _ModelColumn[Owner, list[Item | None] | None],
    ) -> NamedExpr[_ImplicitName[Owner, _Shape], list[Item | None] | None, _Shape]: ...
    @overload
    def bind[Name: str, Item: _ListItem](
        self: Expr[list[Item], _Shape] | Expr[list[Item] | None, _Shape],
        target: Column[Name, list[Item | None] | None],
    ) -> NamedExpr[Name, list[Item | None] | None, _Shape]: ...
    def bind[Target](self, target: _ColumnRef[Target]) -> NamedExpr[str, Target, _Shape]:
        """Bind to a declared output without converting any values.

        Returns:
            A named expression with the target's nullability and the original shape.
            The frame checks physical dtypes when it materializes the result.

        Raises:
            TypeError: If the value kind changes or the target disallows possible nulls
                in the column or its list elements.
        """
        field, _ = _projection_parts(target)
        return NamedExpr(Expr(self._plan.bind(field)), field)

    @overload
    def sum(self: _Predicate[_Shape]) -> Expr[int, Scalar]: ...
    @overload
    def sum[Number: (int, float)](self: Expr[Number, _Shape] | Expr[Number | None, _Shape]) -> Expr[Number, Scalar]: ...
    def sum[Number: (int, float)](
        self: _Predicate[_Shape] | Expr[Number, _Shape] | Expr[Number | None, _Shape],
    ) -> Expr[int, Scalar] | Expr[Number, Scalar]:
        # Polars counts true values for Boolean inputs and returns zero for empty sums.
        value_type = float if self._plan.value_type is float else int
        return Expr(_ExprPlan(self._plan.raw.sum(), self._plan.inputs, value_type))

    def min(self) -> Expr[_Value | None, Scalar]:
        return Expr(_ExprPlan(self._plan.raw.min(), self._plan.inputs, self._plan.value_type, nullable=True))

    def max(self) -> Expr[_Value | None, Scalar]:
        return Expr(_ExprPlan(self._plan.raw.max(), self._plan.inputs, self._plan.value_type, nullable=True))

    def mean(self: _NumericExpr[_Shape] | _Predicate[_Shape]) -> Expr[float | None, Scalar]:
        """Compute the arithmetic mean.

        Returns:
            A floating-point expression that yields null on empty or all-null input.
        """
        return Expr(_ExprPlan(self._plan.raw.mean(), self._plan.inputs, float, nullable=True))

    def implode[Item: _ListItem](self: Expr[Item, _Shape]) -> Expr[list[Item], Scalar]:
        """Collect values in order, retaining null elements.

        Returns:
            A single list for the input or for each group.

        Raises:
            TypeError: If the result would contain nested lists.
        """
        item = self._plan.value_type
        if isinstance(item, _ListType):
            raise TypeError("Nested lists are not supported")
        return Expr(_ExprPlan(self._plan.raw.implode(), self._plan.inputs, _ListType(item, self._plan.nullable)))

    def count(self) -> Expr[int, Scalar]:
        """Count non-null values.

        Returns:
            The number of values excluding nulls.
        """
        return Expr(_ExprPlan(self._plan.raw.count(), self._plan.inputs, int))

    def len(self) -> Expr[int, Scalar]:
        """Count all values.

        Returns:
            The number of values including nulls.
        """
        return Expr(_ExprPlan(self._plan.raw.len(), self._plan.inputs, int))

    @overload
    def all(self: Expr[bool, _Shape], *, ignore_nulls: bool = True) -> Expr[bool, Scalar]: ...
    @overload
    def all(self: Expr[bool | None, _Shape], *, ignore_nulls: Literal[True] = True) -> Expr[bool, Scalar]: ...
    @overload
    def all(self: Expr[bool | None, _Shape], *, ignore_nulls: bool) -> Expr[bool | None, Scalar]: ...
    def all(self, *, ignore_nulls: bool = True) -> _Predicate[Scalar]:
        raw = self._plan.raw.all(ignore_nulls=ignore_nulls)
        return Expr(_ExprPlan(raw, self._plan.inputs, bool, nullable=self._plan.nullable and not ignore_nulls))

    @overload
    def any(self: Expr[bool, _Shape], *, ignore_nulls: bool = True) -> Expr[bool, Scalar]: ...
    @overload
    def any(self: Expr[bool | None, _Shape], *, ignore_nulls: Literal[True] = True) -> Expr[bool, Scalar]: ...
    @overload
    def any(self: Expr[bool | None, _Shape], *, ignore_nulls: bool) -> Expr[bool | None, Scalar]: ...
    def any(self, *, ignore_nulls: bool = True) -> _Predicate[Scalar]:
        raw = self._plan.raw.any(ignore_nulls=ignore_nulls)
        return Expr(_ExprPlan(raw, self._plan.inputs, bool, nullable=self._plan.nullable and not ignore_nulls))

    def alias[Name: LiteralString](self, name: Name) -> NamedExpr[Name, _Value, _Shape]:
        """Name the computation.

        Returns:
            A named computation. Pass it to the result frame's `col()` to read the stored value.
        """
        return NamedExpr(self, _FieldSpec(name, self._plan.value_type, self._plan.nullable))


class _ImplicitName[Owner, Shape](str):
    """Type-only marker for a model field target without a literal name."""

    __slots__ = ()


class _ColumnRef[Value](Expr[Value]):
    """Read a single declared input or stored result."""


class Column[Name: str, Value](_ColumnRef[Value]):
    """Read an explicitly named column, including a previously stored result."""

    if TYPE_CHECKING:

        def _project_type(self) -> tuple[Never, _FieldType[Name, Value]]: ...


class _ModelColumn[Owner, Value, Name: str = Never](_ColumnRef[Value]):
    """Read a model field whose name is determined at runtime."""

    if TYPE_CHECKING:

        def _project_type(self) -> tuple[Owner, _FieldType[Name, Value]]: ...


@dataclass(frozen=True)
class Field[Value]:
    """Declare a model field and preserve its identity across attribute reads."""

    _spec: _FieldSpec

    def __get__[Owner](self, instance: Owner | None, owner: type[Owner]) -> _ModelColumn[Owner, Value]:
        return _ModelColumn(_column_plan(self._spec))


@dataclass(frozen=True)
class _OutputCandidate[Name: str, Single: str, Many: str, Value, Shape]:
    """Check membership against two groups when a name could denote both."""

    expr: Expr[Value, Shape]
    _spec: _FieldSpec


class _OutputKey[Name: str, Allowed: str, Value, Shape](_OutputCandidate[Name, Allowed, Allowed, Value, Shape]):
    """Support a single group of names for ordinary lookups."""

    __slots__ = ()


@dataclass(frozen=True)
class NamedExpr[Name: str, Value, Shape = Rows](_OutputKey[Name, Name, Value, Shape]):
    """Pair an expression with its output name and field constraints.

    Pass the named expression to select() or agg() to evaluate it, or to the
    result frame's col() to read the stored column. Use expr for further calculations.
    """

    if TYPE_CHECKING:

        def _project_type(self) -> tuple[Never, _FieldType[Name, Value]]: ...

        # A reduction already produces one cell per group, even for implode().
        # Only row expressions acquire a list, and nested lists are unsupported.
        @overload
        def _group_type(self: NamedExpr[Name, Value, Scalar]) -> _FieldType[Name, Value]: ...
        @overload
        def _group_type[Item: _ListItem](self: NamedExpr[Name, Item, Rows]) -> _FieldType[Name, list[Item]]: ...
        def _group_type(self) -> object: ...


def _plan_of[Value, Shape](expr: Expr[Value, Shape]) -> _ExprPlan:
    match expr:
        case Expr(_plan=plan):
            return plan
        case _:
            raise TypeError("Expected an expression")


def _projection_parts(output: object) -> tuple[_FieldSpec, _ExprPlan]:
    match output:
        case _ColumnRef(_plan=plan):
            return plan.inputs[0], plan
        case NamedExpr(_spec=field, expr=expr):
            return field, _plan_of(expr)
        case _:
            raise TypeError("Expected a column or a named expression. Use .alias() to name a computation.")


def _column_plan(field: _FieldSpec) -> _ExprPlan:
    return _ExprPlan(pl.col(field.name), (field,), field.value_type, field.nullable)


type _ListItem = str | int | float | bool | None


@overload
def column[Name: LiteralString](name: Name, dtype: type[pl.String]) -> Column[Name, str]: ...
@overload
def column[Name: LiteralString](name: Name, dtype: type[_IntegerDType]) -> Column[Name, int]: ...
@overload
def column[Name: LiteralString](name: Name, dtype: type[pl.Float32 | pl.Float64]) -> Column[Name, float]: ...
@overload
def column[Name: LiteralString](name: Name, dtype: type[pl.Boolean]) -> Column[Name, bool]: ...
@overload
def column[Name: LiteralString, Item: _ListItem](name: Name, dtype: type[list[Item]]) -> Column[Name, list[Item]]: ...
def column[Item: _ListItem](
    name: str, dtype: type[pl.DataType | list[Item]]
) -> Column[str, list[Item]] | Column[str, str] | Column[str, int] | Column[str, float] | Column[str, bool]:
    """Declare a standalone named column for use with from_polars() or bind().

    Returns:
        A column with the given name and data type.
    """
    return Column(_column_plan(_declare_field(name, dtype)))
