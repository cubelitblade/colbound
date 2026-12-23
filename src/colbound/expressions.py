"""Row and scalar expressions and named outputs for eager queries."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Generic, Literal, LiteralString, Never, TypeVar, overload

import polars as pl

from ._fields import Field, ListType, declare

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._lookup import FieldType


class Rows:
    """An expression that produces a value per row (the default)."""


class Scalar(Rows):
    """An expression that reduces its input to a single value per group."""


type _NumberExpr[Shape] = Expr[int, Shape] | Expr[float, Shape]
type _NullableNumberExpr[Shape] = Expr[int | None, Shape] | Expr[float | None, Shape]
type _NumericExpr[Shape] = _NumberExpr[Shape] | _NullableNumberExpr[Shape]
# Polars also compares Boolean and numeric operands with one another.
type _ComparableNumber[Shape] = _NumberExpr[Shape] | Expr[bool, Shape]
type _NullableComparableNumber[Shape] = _NullableNumberExpr[Shape] | Expr[bool | None, Shape]
type _NumberOperand[Shape] = float | _ComparableNumber[Shape] | _NullableComparableNumber[Shape] | None
type _TextOperand[Shape] = str | Expr[str, Shape] | Expr[str | None, Shape] | None
type _Predicate[Shape] = Expr[bool, Shape] | Expr[bool | None, Shape]
type _BooleanOperand[Shape] = _Predicate[Shape] | bool
type _Target[Name: str, Value] = Column[Name, Value] | BoundColumn[object, Value, Name]

# The same dtype families constrain both overloads and runtime cast targets.
_Integer = pl.Int8 | pl.Int16 | pl.Int32 | pl.Int64 | pl.UInt8 | pl.UInt16 | pl.UInt32 | pl.UInt64
_Float = pl.Float32 | pl.Float64
_CastType = _Integer | _Float | pl.Boolean | pl.String
type _DType[T] = type[T] | T
type _RequiredValue[Shape] = _ComparableNumber[Shape] | Expr[str, Shape]
type _NullableValue[Shape] = _NullableComparableNumber[Shape] | Expr[str | None, Shape]
type _CastExpr[Shape] = _RequiredValue[Shape] | _NullableValue[Shape]

# Expr is invariant. Keep the constrained parameter alongside the concrete
# cases so each implementation accepts every overload without widening to Any.
type _ArithmeticExpr[Number: (int, float), Shape] = (
    _NumericExpr[Shape] | Expr[Number, Shape] | Expr[Number | None, Shape]
)


@dataclass(frozen=True)
class Plan:
    raw: pl.Expr
    inputs: tuple[Field, ...]
    value_type: type | ListType
    nullable: bool = False

    def bind(self, field: Field) -> Plan:
        source, target = self.value_type, field.value_type
        if isinstance(source, ListType) and isinstance(target, ListType):
            compatible = source.value_type is target.value_type and (not source.nullable or target.nullable)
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

    plan: Plan

    # Expression equality cannot resolve dictionary key collisions.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def _compare(
        self,
        operation: Callable[[pl.Expr | float | str | None], pl.Expr],
        other: object,
        *,
        propagate_nulls: bool = True,
    ) -> Plan:
        inputs = self.plan.inputs
        if isinstance(other, Expr):
            operand = other.plan.raw
            inputs += other.plan.inputs
            nullable = other.plan.nullable
        elif other is None or isinstance(other, (str, int, float)):
            # Passing None directly preserves Polars' comparison warning.
            operand = other
            nullable = other is None
        else:
            raise TypeError("Expected a scalar or a comparable expression")
        return Plan(operation(operand), inputs, bool, propagate_nulls and (self.plan.nullable or nullable))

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
        return Expr(self._compare(self.plan.raw.eq, other))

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
        return Expr(self._compare(self.plan.raw.ne, other))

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
        return Expr(self._compare(self.plan.raw.lt, other))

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
        return Expr(self._compare(self.plan.raw.le, other))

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
        return Expr(self._compare(self.plan.raw.gt, other))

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
        return Expr(self._compare(self.plan.raw.ge, other))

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
        return Expr(self._compare(self.plan.raw.eq_missing, other, propagate_nulls=False))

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
        return Expr(self._compare(self.plan.raw.ne_missing, other, propagate_nulls=False))

    # Only a required input with strict=True guarantees a required result.
    # Polars has no direct string-to-Boolean cast, even with strict=False.
    @overload
    def cast(
        self: _ComparableNumber[_Shape], dtype: _DType[pl.Boolean], *, strict: Literal[True] = True
    ) -> Expr[bool, _Shape]: ...
    @overload
    def cast(
        self: _ComparableNumber[_Shape], dtype: _DType[pl.Boolean], *, strict: bool
    ) -> Expr[bool | None, _Shape]: ...
    @overload
    def cast(
        self: _NullableComparableNumber[_Shape], dtype: _DType[pl.Boolean], *, strict: bool = True
    ) -> Expr[bool | None, _Shape]: ...
    @overload
    def cast(
        self: _RequiredValue[_Shape], dtype: _DType[_Integer], *, strict: Literal[True] = True
    ) -> Expr[int, _Shape]: ...
    @overload
    def cast(self: _RequiredValue[_Shape], dtype: _DType[_Integer], *, strict: bool) -> Expr[int | None, _Shape]: ...
    @overload
    def cast(
        self: _NullableValue[_Shape], dtype: _DType[_Integer], *, strict: bool = True
    ) -> Expr[int | None, _Shape]: ...
    @overload
    def cast(
        self: _RequiredValue[_Shape], dtype: _DType[_Float], *, strict: Literal[True] = True
    ) -> Expr[float, _Shape]: ...
    @overload
    def cast(self: _RequiredValue[_Shape], dtype: _DType[_Float], *, strict: bool) -> Expr[float | None, _Shape]: ...
    @overload
    def cast(
        self: _NullableValue[_Shape], dtype: _DType[_Float], *, strict: bool = True
    ) -> Expr[float | None, _Shape]: ...
    @overload
    def cast(
        self: _RequiredValue[_Shape], dtype: _DType[pl.String], *, strict: Literal[True] = True
    ) -> Expr[str, _Shape]: ...
    @overload
    def cast(self: _RequiredValue[_Shape], dtype: _DType[pl.String], *, strict: bool) -> Expr[str | None, _Shape]: ...
    @overload
    def cast(
        self: _NullableValue[_Shape], dtype: _DType[pl.String], *, strict: bool = True
    ) -> Expr[str | None, _Shape]: ...
    def cast(self: _CastExpr[_Shape], dtype: _DType[_CastType], *, strict: bool = True) -> _CastExpr[_Shape]:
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
        if not issubclass(target, _CastType):
            raise TypeError(f"Expected a supported Polars scalar dtype, got {dtype!r}")
        if isinstance(self.plan.value_type, ListType):
            raise TypeError("Cannot cast list expressions")
        if self.plan.value_type is str and target is pl.Boolean:
            raise TypeError("Cannot cast String to Boolean")
        raw = self.plan.raw.cast(dtype, strict=strict)
        return Expr(Plan(raw, self.plan.inputs, dtype.to_python(), nullable=self.plan.nullable or not strict))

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
        expected = self.plan.value_type
        if isinstance(expected, ListType):
            raise TypeError("Cannot fill nulls in list expressions")
        # Python permits bool where int is expected and int where float is expected.
        if type(value) is not expected:
            raise TypeError(
                f"fill_null expected {expected.__name__}, got {type(value).__name__}. "
                "Convert the replacement explicitly or cast the expression first."
            )
        return Expr(Plan(self.plan.raw.fill_null(value), self.plan.inputs, expected))

    def is_null(self) -> Expr[bool, _Shape]:
        return Expr(Plan(self.plan.raw.is_null(), self.plan.inputs, bool))

    def is_not_null(self) -> Expr[bool, _Shape]:
        return Expr(Plan(self.plan.raw.is_not_null(), self.plan.inputs, bool))

    def _logical(self, operation: Callable[[pl.Expr | bool], pl.Expr], other: object) -> Plan:
        if self.plan.value_type is not bool:
            raise TypeError("Expected a Boolean expression")
        inputs = self.plan.inputs
        if isinstance(other, Expr) and other.plan.value_type is bool:
            operand = other.plan.raw
            inputs += other.plan.inputs
            nullable = other.plan.nullable
        elif isinstance(other, bool):
            operand = other
            nullable = False
        elif other is None:
            # Polars accepts null literals at runtime but excludes None from its operator signatures.
            operand = pl.lit(None, dtype=pl.Boolean)
            nullable = True
        else:
            raise TypeError("Expected a Boolean operand")
        return Plan(operation(operand), inputs, bool, self.plan.nullable or nullable)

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
        return Expr(self._logical(self.plan.raw.__and__, other))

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
        return Expr(self._logical(self.plan.raw.__or__, other))

    def __rand__[Boolean: (bool, bool | None)](self: Expr[Boolean, _Shape], other: bool, /) -> Expr[Boolean, _Shape]:
        return Expr(self._logical(self.plan.raw.__rand__, other))

    def __ror__[Boolean: (bool, bool | None)](self: Expr[Boolean, _Shape], other: bool, /) -> Expr[Boolean, _Shape]:
        return Expr(self._logical(self.plan.raw.__ror__, other))

    def __invert__[Boolean: (bool, bool | None)](self: Expr[Boolean, _Shape]) -> Expr[Boolean, _Shape]:
        if self.plan.value_type is not bool:
            raise TypeError("Expected a Boolean expression")
        return Expr(Plan(~self.plan.raw, self.plan.inputs, bool, self.plan.nullable))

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
    ) -> Plan:
        inputs = self.plan.inputs
        nullable = self.plan.nullable
        if isinstance(other, Expr):
            operand = other.plan.raw
            other_type = other.plan.value_type
            inputs += other.plan.inputs
            nullable = nullable or other.plan.nullable
        elif isinstance(other, (int, float)):
            operand = other
            other_type = type(other)
        else:
            raise TypeError("Expected a number or a numeric expression")
        if self.plan.value_type not in (int, float) or other_type not in (int, float):
            raise TypeError("Arithmetic requires numeric operands")
        value_type = float if division or float in (self.plan.value_type, other_type) else int
        return Plan(operation(operand), inputs, value_type, nullable)

    @overload
    def __add__[Number: (int, float), Other = Never](
        self: Expr[int, _Shape], other: Number | Expr[Number, Other]
    ) -> Expr[Number, _Shape | Other]: ...
    @overload
    def __add__[Other = Never](
        self: Expr[float, _Shape], other: float | _NumberExpr[Other]
    ) -> Expr[float, _Shape | Other]: ...
    @overload
    def __add__[Other = Never](
        self: Expr[float | None, _Shape], other: float | _NumberExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __add__[Other = Never](
        self: Expr[float, _Shape] | Expr[float | None, _Shape], other: _NullableNumberExpr[Other]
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
        return Expr(self._arithmetic(self.plan.raw.__add__, other))

    @overload
    def __sub__[Number: (int, float), Other = Never](
        self: Expr[int, _Shape], other: Number | Expr[Number, Other]
    ) -> Expr[Number, _Shape | Other]: ...
    @overload
    def __sub__[Other = Never](
        self: Expr[float, _Shape], other: float | _NumberExpr[Other]
    ) -> Expr[float, _Shape | Other]: ...
    @overload
    def __sub__[Other = Never](
        self: Expr[float | None, _Shape], other: float | _NumberExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __sub__[Other = Never](
        self: Expr[float, _Shape] | Expr[float | None, _Shape], other: _NullableNumberExpr[Other]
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
        return Expr(self._arithmetic(self.plan.raw.__sub__, other))

    @overload
    def __mul__[Number: (int, float), Other = Never](
        self: Expr[int, _Shape], other: Number | Expr[Number, Other]
    ) -> Expr[Number, _Shape | Other]: ...
    @overload
    def __mul__[Other = Never](
        self: Expr[float, _Shape], other: float | _NumberExpr[Other]
    ) -> Expr[float, _Shape | Other]: ...
    @overload
    def __mul__[Other = Never](
        self: Expr[float | None, _Shape], other: float | _NumberExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __mul__[Other = Never](
        self: Expr[float, _Shape] | Expr[float | None, _Shape], other: _NullableNumberExpr[Other]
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
        return Expr(self._arithmetic(self.plan.raw.__mul__, other))

    @overload
    def __truediv__[Other = Never](
        self: _NumberExpr[_Shape], other: float | _NumberExpr[Other]
    ) -> Expr[float, _Shape | Other]: ...
    @overload
    def __truediv__[Other = Never](
        self: _NullableNumberExpr[_Shape], other: float | _NumericExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    @overload
    def __truediv__[Other = Never](
        self: _NumberExpr[_Shape], other: _NullableNumberExpr[Other]
    ) -> Expr[float | None, _Shape | Other]: ...
    def __truediv__[Other = Never](
        self, other: float | _NumericExpr[Other]
    ) -> Expr[float, _Shape | Other] | Expr[float | None, _Shape | Other]:
        return Expr(self._arithmetic(self.plan.raw.__truediv__, other, division=True))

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
        return Expr(self._arithmetic(self.plan.raw.__radd__, other))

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
        return Expr(self._arithmetic(self.plan.raw.__rsub__, other))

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
        return Expr(self._arithmetic(self.plan.raw.__rmul__, other))

    @overload
    def __rtruediv__(self: _NumberExpr[_Shape], other: float) -> Expr[float, _Shape]: ...
    @overload
    def __rtruediv__(self: _NullableNumberExpr[_Shape], other: float) -> Expr[float | None, _Shape]: ...
    def __rtruediv__(self, other: float) -> Expr[float, _Shape] | Expr[float | None, _Shape]:
        return Expr(self._arithmetic(self.plan.raw.__rtruediv__, other, division=True))

    # A descriptor's missing literal name would match even an empty
    # group of names. Keep its model and shape until the frame is known.
    @overload
    def to[Owner](
        self, target: BoundColumn[Owner, _Value, Never]
    ) -> Named[_Implicit[Owner, _Shape], _Value, _Shape]: ...
    @overload
    def to[Name: str](self, target: _Target[Name, _Value]) -> Named[Name, _Value, _Shape]: ...
    @overload
    def to[Owner](
        self, target: BoundColumn[Owner, _Value | None, Never]
    ) -> Named[_Implicit[Owner, _Shape], _Value | None, _Shape]: ...
    @overload
    def to[Name: str](self, target: _Target[Name, _Value | None]) -> Named[Name, _Value | None, _Shape]: ...
    @overload
    def to[Owner, Item: _ListItem](
        self: Expr[list[Item], _Shape], target: BoundColumn[Owner, list[Item | None], Never]
    ) -> Named[_Implicit[Owner, _Shape], list[Item | None], _Shape]: ...
    @overload
    def to[Name: str, Item: _ListItem](
        self: Expr[list[Item], _Shape], target: _Target[Name, list[Item | None]]
    ) -> Named[Name, list[Item | None], _Shape]: ...
    @overload
    def to[Owner, Item: _ListItem](
        self: Expr[list[Item], _Shape] | Expr[list[Item] | None, _Shape],
        target: BoundColumn[Owner, list[Item | None] | None, Never],
    ) -> Named[_Implicit[Owner, _Shape], list[Item | None] | None, _Shape]: ...
    @overload
    def to[Name: str, Item: _ListItem](
        self: Expr[list[Item], _Shape] | Expr[list[Item] | None, _Shape],
        target: _Target[Name, list[Item | None] | None],
    ) -> Named[Name, list[Item | None] | None, _Shape]: ...
    def to[Target](self, target: _Reference[Target]) -> Named[str, Target, _Shape]:
        """Bind to a declared output without converting any values.

        Returns:
            A named expression with the target's nullability and the original shape.
            The frame checks physical dtypes when it materializes the result.

        Raises:
            TypeError: If the value kind changes or the target disallows possible nulls
                in the column or its list elements.
        """
        field, _ = target.project()
        return Named(Expr(self.plan.bind(field)), field)

    @overload
    def sum(self: _Predicate[_Shape]) -> Expr[int, Scalar]: ...
    @overload
    def sum[Number: (int, float)](self: Expr[Number, _Shape] | Expr[Number | None, _Shape]) -> Expr[Number, Scalar]: ...
    def sum[Number: (int, float)](
        self: _Predicate[_Shape] | Expr[Number, _Shape] | Expr[Number | None, _Shape],
    ) -> Expr[int, Scalar] | Expr[Number, Scalar]:
        # Polars counts true values for Boolean inputs and returns zero for empty sums.
        value_type = float if self.plan.value_type is float else int
        return Expr(Plan(self.plan.raw.sum(), self.plan.inputs, value_type))

    def min(self) -> Expr[_Value | None, Scalar]:
        return Expr(Plan(self.plan.raw.min(), self.plan.inputs, self.plan.value_type, nullable=True))

    def max(self) -> Expr[_Value | None, Scalar]:
        return Expr(Plan(self.plan.raw.max(), self.plan.inputs, self.plan.value_type, nullable=True))

    def mean(self: _NumericExpr[_Shape] | _Predicate[_Shape]) -> Expr[float | None, Scalar]:
        """Compute the arithmetic mean.

        Returns:
            A floating-point expression that yields null on empty or all-null input.
        """
        return Expr(Plan(self.plan.raw.mean(), self.plan.inputs, float, nullable=True))

    def implode[Item: _ListItem](self: Expr[Item, _Shape]) -> Expr[list[Item], Scalar]:
        """Collect values in order, retaining null elements.

        Returns:
            A single list for the input or for each group.

        Raises:
            TypeError: If the result would contain nested lists.
        """
        item = self.plan.value_type
        if isinstance(item, ListType):
            raise TypeError("Nested lists are not supported")
        return Expr(Plan(self.plan.raw.implode(), self.plan.inputs, ListType(item, self.plan.nullable)))

    def count(self) -> Expr[int, Scalar]:
        """Count non-null values.

        Returns:
            The number of values excluding nulls.
        """
        return Expr(Plan(self.plan.raw.count(), self.plan.inputs, int))

    def len(self) -> Expr[int, Scalar]:
        """Count all values.

        Returns:
            The number of values including nulls.
        """
        return Expr(Plan(self.plan.raw.len(), self.plan.inputs, int))

    @overload
    def all(self: Expr[bool, _Shape], *, ignore_nulls: bool = True) -> Expr[bool, Scalar]: ...
    @overload
    def all(self: Expr[bool | None, _Shape], *, ignore_nulls: Literal[True] = True) -> Expr[bool, Scalar]: ...
    @overload
    def all(self: Expr[bool | None, _Shape], *, ignore_nulls: bool) -> Expr[bool | None, Scalar]: ...
    def all(self, *, ignore_nulls: bool = True) -> _Predicate[Scalar]:
        raw = self.plan.raw.all(ignore_nulls=ignore_nulls)
        return Expr(Plan(raw, self.plan.inputs, bool, nullable=self.plan.nullable and not ignore_nulls))

    @overload
    def any(self: Expr[bool, _Shape], *, ignore_nulls: bool = True) -> Expr[bool, Scalar]: ...
    @overload
    def any(self: Expr[bool | None, _Shape], *, ignore_nulls: Literal[True] = True) -> Expr[bool, Scalar]: ...
    @overload
    def any(self: Expr[bool | None, _Shape], *, ignore_nulls: bool) -> Expr[bool | None, Scalar]: ...
    def any(self, *, ignore_nulls: bool = True) -> _Predicate[Scalar]:
        raw = self.plan.raw.any(ignore_nulls=ignore_nulls)
        return Expr(Plan(raw, self.plan.inputs, bool, nullable=self.plan.nullable and not ignore_nulls))

    def alias[Name: LiteralString](self, name: Name) -> Named[Name, _Value, _Shape]:
        """Name the computation.

        Returns:
            A named computation. Pass it to the result frame's `col()` to read the stored value.
        """
        return Named(self, Field(name, self.plan.value_type, self.plan.nullable))


class _Implicit[Owner, Shape](str):
    """Type-only marker for an ungenerated descriptor target."""

    __slots__ = ()


class _Reference[Value](Expr[Value]):
    def project(self) -> tuple[Field, Plan]:
        return self.plan.inputs[0], self.plan


class Column[Name: str, Value](_Reference[Value]):
    """Read an explicitly named column, including a previously stored result."""

    if TYPE_CHECKING:

        def _project_type(self) -> tuple[Never, FieldType[Name, Value]]: ...


class BoundColumn[Owner, Value, Name: str = Never](_Reference[Value]):
    """Read a model field. Only generated stubs know its literal name."""

    if TYPE_CHECKING:

        def _project_type(self) -> tuple[Owner, FieldType[Name, Value]]: ...


class Descriptor[Value]:
    """Bind one field identity per declaration, shared by all attribute reads."""

    def __init__(self, dtype: object) -> None:
        self.dtype = dtype
        self.field: Field | None = None

    def __set_name__(self, owner: type, name: str) -> None:
        if self.field is not None:
            raise ValueError(f"Reused column descriptor: {owner.__name__}.{name}")
        self.field = declare(name, self.dtype)

    def __get__[Owner](self, instance: Owner | None, owner: type[Owner]) -> BoundColumn[Owner, Value]:
        if self.field is None:
            raise ValueError("Unbound column descriptor")
        return BoundColumn(read(self.field))


@dataclass(frozen=True)
class _Candidate[Name: str, Single: str, Many: str, Value, Shape]:
    """Check membership against two groups when a name could denote both."""

    expr: Expr[Value, Shape]
    field: Field


class _OutputKey[Name: str, Allowed: str, Value, Shape](_Candidate[Name, Allowed, Allowed, Value, Shape]):
    """Support a single group of names for ordinary lookups."""

    __slots__ = ()


@dataclass(frozen=True)
class Named[Name: str, Value, Shape = Rows](_OutputKey[Name, Name, Value, Shape]):
    """Evaluate with select() or read the materialized column with col()."""

    if TYPE_CHECKING:

        def _project_type(self) -> tuple[Never, FieldType[Name, Value]]: ...

        # A reduction already produces one cell per group, even for implode().
        # Only row expressions acquire a list, and nested lists are unsupported.
        @overload
        def _group_type(self: Named[Name, Value, Scalar]) -> FieldType[Name, Value]: ...
        @overload
        def _group_type[Item: _ListItem](self: Named[Name, Item, Rows]) -> FieldType[Name, list[Item]]: ...
        def _group_type(self) -> object: ...

    @property
    def plan(self) -> Plan:
        return self.expr.plan

    def project(self) -> tuple[Field, Plan]:
        return self.field, self.plan


def read(field: Field) -> Plan:
    return Plan(pl.col(field.name), (field,), field.value_type, field.nullable)


type _ListItem = str | int | float | bool | None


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
@overload
def column[Item: _ListItem](name: type[list[Item]], /) -> Descriptor[list[Item]]: ...
@overload
def column[Name: LiteralString, Item: _ListItem](name: Name, dtype: type[list[Item]]) -> Column[Name, list[Item]]: ...
def column[Item: _ListItem](
    name: type[pl.DataType | list[Item]] | str, dtype: type[pl.DataType | list[Item]] | None = None
) -> (
    Descriptor[list[Item]]
    | Column[str, list[Item]]
    | Descriptor[str]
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
        return Column(read(declare(name, dtype)))
    if dtype is not None:
        raise TypeError("Expected a single dtype")
    return Descriptor(name)
