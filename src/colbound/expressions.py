"""Scalar expressions and named outputs for eager queries."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Literal, LiteralString, Never, TypeVar, overload

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Callable

type _NumberExpr = Expr[int] | Expr[float]
type _NullableNumberExpr = Expr[int | None] | Expr[float | None]
type _NumericExpr = _NumberExpr | _NullableNumberExpr
# Polars also compares Boolean and numeric operands with one another.
type _ComparableNumber = _NumberExpr | Expr[bool]
type _NullableComparableNumber = _NullableNumberExpr | Expr[bool | None]
type _NumberOperand = float | _ComparableNumber | _NullableComparableNumber | None
type _TextOperand = str | Expr[str] | Expr[str | None] | None
type _Predicate = Expr[bool] | Expr[bool | None]
type _BooleanOperand = _Predicate | bool

# Expr is invariant. Keep the constrained parameter alongside the concrete
# cases so each implementation accepts every overload without widening to Any.
type _ArithmeticExpr[Number: (int, float)] = _NumericExpr | Expr[Number] | Expr[Number | None]


@dataclass(frozen=True, eq=False)
class Field:
    """Identify a column by declaration, even when names and dtypes coincide."""

    name: str
    dtype: pl.DataType | type
    nullable: bool = False

    @property
    def value_type(self) -> type:
        return self.dtype.to_python() if isinstance(self.dtype, pl.DataType) else self.dtype

    def accepts(self, actual: pl.DataType) -> bool:
        if isinstance(self.dtype, pl.DataType):
            return self.dtype == actual
        if self.dtype is int:
            return actual.is_integer()
        if self.dtype is float:
            return actual.is_float()
        return (self.dtype is str and actual == pl.String) or (self.dtype is bool and actual == pl.Boolean)


@dataclass(frozen=True)
class Plan:
    raw: pl.Expr
    inputs: tuple[Field, ...]
    value_type: type
    nullable: bool = False


# Arithmetic overloads and frame lookup must distinguish bool, int, float
# and their nullable variants even when no method takes a value directly.
_Value = TypeVar("_Value", infer_variance=False)


@dataclass(frozen=True, eq=False)
class Expr(Generic[_Value]):  # ruff: ignore[UP046]  # Inline parameters infer variance from methods.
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
    def __eq__(self: _ComparableNumber, other: float | _ComparableNumber) -> Expr[bool]: ...
    @overload
    def __eq__(self: _ComparableNumber, other: _NullableComparableNumber | None) -> Expr[bool | None]: ...
    @overload
    def __eq__(self: _NullableComparableNumber, other: _NumberOperand) -> Expr[bool | None]: ...
    @overload
    def __eq__(self: Expr[str], other: str | Expr[str]) -> Expr[bool]: ...
    @overload
    def __eq__(self: Expr[str], other: Expr[str | None] | None) -> Expr[bool | None]: ...
    @overload
    def __eq__(self: Expr[str | None], other: _TextOperand) -> Expr[bool | None]: ...
    # ty: ignore[incompatible-method-override]  # Polars comparisons build expressions instead of scalar bools.
    def __eq__(self, other: object) -> _Predicate:  # pyright: ignore[reportIncompatibleMethodOverride]
        return Expr(self._compare(self.plan.raw.eq, other))

    eq = __eq__

    @overload
    def __ne__(self: _ComparableNumber, other: float | _ComparableNumber) -> Expr[bool]: ...
    @overload
    def __ne__(self: _ComparableNumber, other: _NullableComparableNumber | None) -> Expr[bool | None]: ...
    @overload
    def __ne__(self: _NullableComparableNumber, other: _NumberOperand) -> Expr[bool | None]: ...
    @overload
    def __ne__(self: Expr[str], other: str | Expr[str]) -> Expr[bool]: ...
    @overload
    def __ne__(self: Expr[str], other: Expr[str | None] | None) -> Expr[bool | None]: ...
    @overload
    def __ne__(self: Expr[str | None], other: _TextOperand) -> Expr[bool | None]: ...
    # ty: ignore[incompatible-method-override]  # Polars comparisons build expressions instead of scalar bools.
    def __ne__(self, other: object) -> _Predicate:  # pyright: ignore[reportIncompatibleMethodOverride]
        return Expr(self._compare(self.plan.raw.ne, other))

    ne = __ne__

    @overload
    def __lt__(self: _ComparableNumber, other: float | _ComparableNumber) -> Expr[bool]: ...
    @overload
    def __lt__(self: _ComparableNumber, other: _NullableComparableNumber | None) -> Expr[bool | None]: ...
    @overload
    def __lt__(self: _NullableComparableNumber, other: _NumberOperand) -> Expr[bool | None]: ...
    @overload
    def __lt__(self: Expr[str], other: str | Expr[str]) -> Expr[bool]: ...
    @overload
    def __lt__(self: Expr[str], other: Expr[str | None] | None) -> Expr[bool | None]: ...
    @overload
    def __lt__(self: Expr[str | None], other: _TextOperand) -> Expr[bool | None]: ...
    def __lt__(self, other: object) -> _Predicate:
        return Expr(self._compare(self.plan.raw.lt, other))

    lt = __lt__

    @overload
    def __le__(self: _ComparableNumber, other: float | _ComparableNumber) -> Expr[bool]: ...
    @overload
    def __le__(self: _ComparableNumber, other: _NullableComparableNumber | None) -> Expr[bool | None]: ...
    @overload
    def __le__(self: _NullableComparableNumber, other: _NumberOperand) -> Expr[bool | None]: ...
    @overload
    def __le__(self: Expr[str], other: str | Expr[str]) -> Expr[bool]: ...
    @overload
    def __le__(self: Expr[str], other: Expr[str | None] | None) -> Expr[bool | None]: ...
    @overload
    def __le__(self: Expr[str | None], other: _TextOperand) -> Expr[bool | None]: ...
    def __le__(self, other: object) -> _Predicate:
        return Expr(self._compare(self.plan.raw.le, other))

    le = __le__

    @overload
    def __gt__(self: _ComparableNumber, other: float | _ComparableNumber) -> Expr[bool]: ...
    @overload
    def __gt__(self: _ComparableNumber, other: _NullableComparableNumber | None) -> Expr[bool | None]: ...
    @overload
    def __gt__(self: _NullableComparableNumber, other: _NumberOperand) -> Expr[bool | None]: ...
    @overload
    def __gt__(self: Expr[str], other: str | Expr[str]) -> Expr[bool]: ...
    @overload
    def __gt__(self: Expr[str], other: Expr[str | None] | None) -> Expr[bool | None]: ...
    @overload
    def __gt__(self: Expr[str | None], other: _TextOperand) -> Expr[bool | None]: ...
    def __gt__(self, other: object) -> _Predicate:
        return Expr(self._compare(self.plan.raw.gt, other))

    gt = __gt__

    @overload
    def __ge__(self: _ComparableNumber, other: float | _ComparableNumber) -> Expr[bool]: ...
    @overload
    def __ge__(self: _ComparableNumber, other: _NullableComparableNumber | None) -> Expr[bool | None]: ...
    @overload
    def __ge__(self: _NullableComparableNumber, other: _NumberOperand) -> Expr[bool | None]: ...
    @overload
    def __ge__(self: Expr[str], other: str | Expr[str]) -> Expr[bool]: ...
    @overload
    def __ge__(self: Expr[str], other: Expr[str | None] | None) -> Expr[bool | None]: ...
    @overload
    def __ge__(self: Expr[str | None], other: _TextOperand) -> Expr[bool | None]: ...
    def __ge__(self, other: object) -> _Predicate:
        return Expr(self._compare(self.plan.raw.ge, other))

    ge = __ge__

    @overload
    def eq_missing(self: _ComparableNumber | _NullableComparableNumber, other: _NumberOperand) -> Expr[bool]: ...
    @overload
    def eq_missing(self: Expr[str] | Expr[str | None], other: _TextOperand) -> Expr[bool]: ...
    def eq_missing(self, other: object) -> Expr[bool]:
        return Expr(self._compare(self.plan.raw.eq_missing, other, propagate_nulls=False))

    @overload
    def ne_missing(self: _ComparableNumber | _NullableComparableNumber, other: _NumberOperand) -> Expr[bool]: ...
    @overload
    def ne_missing(self: Expr[str] | Expr[str | None], other: _TextOperand) -> Expr[bool]: ...
    def ne_missing(self, other: object) -> Expr[bool]:
        return Expr(self._compare(self.plan.raw.ne_missing, other, propagate_nulls=False))

    def is_null(self) -> Expr[bool]:
        return Expr(Plan(self.plan.raw.is_null(), self.plan.inputs, bool))

    def is_not_null(self) -> Expr[bool]:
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
    def __and__(self: Expr[bool], other: bool | Expr[bool]) -> Expr[bool]: ...
    @overload
    def __and__(self: Expr[bool], other: Expr[bool | None]) -> Expr[bool | None]: ...
    @overload
    def __and__(self: Expr[bool | None], other: _BooleanOperand) -> Expr[bool | None]: ...
    def __and__(self, other: object) -> _Predicate:
        return Expr(self._logical(self.plan.raw.__and__, other))

    @overload
    def __or__(self: Expr[bool], other: bool | Expr[bool]) -> Expr[bool]: ...
    @overload
    def __or__(self: Expr[bool], other: Expr[bool | None]) -> Expr[bool | None]: ...
    @overload
    def __or__(self: Expr[bool | None], other: _BooleanOperand) -> Expr[bool | None]: ...
    def __or__(self, other: object) -> _Predicate:
        return Expr(self._logical(self.plan.raw.__or__, other))

    def __rand__[Boolean: (bool, bool | None)](self: Expr[Boolean], other: bool, /) -> Expr[Boolean]:
        return Expr(self._logical(self.plan.raw.__rand__, other))

    def __ror__[Boolean: (bool, bool | None)](self: Expr[Boolean], other: bool, /) -> Expr[Boolean]:
        return Expr(self._logical(self.plan.raw.__ror__, other))

    def __invert__[Boolean: (bool, bool | None)](self: Expr[Boolean]) -> Expr[Boolean]:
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
    def __add__[Number: (int, float)](self: Expr[int], other: Number | Expr[Number]) -> Expr[Number]: ...
    @overload
    def __add__(self: Expr[float], other: float | _NumberExpr) -> Expr[float]: ...
    @overload
    def __add__(self: Expr[float | None], other: float | _NumberExpr) -> Expr[float | None]: ...
    @overload
    def __add__(self: Expr[float] | Expr[float | None], other: _NullableNumberExpr) -> Expr[float | None]: ...
    @overload
    def __add__[Number: (int, float)](self: Expr[int | None], other: Number | Expr[Number]) -> Expr[Number | None]: ...
    @overload
    def __add__[Number: (int, float)](
        self: Expr[int] | Expr[int | None], other: Expr[Number | None]
    ) -> Expr[Number | None]: ...
    def __add__[Number: (int, float)](self, other: float | _ArithmeticExpr[Number]) -> _ArithmeticExpr[Number]:
        return Expr(self._arithmetic(self.plan.raw.__add__, other))

    @overload
    def __sub__[Number: (int, float)](self: Expr[int], other: Number | Expr[Number]) -> Expr[Number]: ...
    @overload
    def __sub__(self: Expr[float], other: float | _NumberExpr) -> Expr[float]: ...
    @overload
    def __sub__(self: Expr[float | None], other: float | _NumberExpr) -> Expr[float | None]: ...
    @overload
    def __sub__(self: Expr[float] | Expr[float | None], other: _NullableNumberExpr) -> Expr[float | None]: ...
    @overload
    def __sub__[Number: (int, float)](self: Expr[int | None], other: Number | Expr[Number]) -> Expr[Number | None]: ...
    @overload
    def __sub__[Number: (int, float)](
        self: Expr[int] | Expr[int | None], other: Expr[Number | None]
    ) -> Expr[Number | None]: ...
    def __sub__[Number: (int, float)](self, other: float | _ArithmeticExpr[Number]) -> _ArithmeticExpr[Number]:
        return Expr(self._arithmetic(self.plan.raw.__sub__, other))

    @overload
    def __mul__[Number: (int, float)](self: Expr[int], other: Number | Expr[Number]) -> Expr[Number]: ...
    @overload
    def __mul__(self: Expr[float], other: float | _NumberExpr) -> Expr[float]: ...
    @overload
    def __mul__(self: Expr[float | None], other: float | _NumberExpr) -> Expr[float | None]: ...
    @overload
    def __mul__(self: Expr[float] | Expr[float | None], other: _NullableNumberExpr) -> Expr[float | None]: ...
    @overload
    def __mul__[Number: (int, float)](self: Expr[int | None], other: Number | Expr[Number]) -> Expr[Number | None]: ...
    @overload
    def __mul__[Number: (int, float)](
        self: Expr[int] | Expr[int | None], other: Expr[Number | None]
    ) -> Expr[Number | None]: ...
    def __mul__[Number: (int, float)](self, other: float | _ArithmeticExpr[Number]) -> _ArithmeticExpr[Number]:
        return Expr(self._arithmetic(self.plan.raw.__mul__, other))

    @overload
    def __truediv__(self: _NumberExpr, other: float | _NumberExpr) -> Expr[float]: ...
    @overload
    def __truediv__(self: _NullableNumberExpr, other: float | _NumericExpr) -> Expr[float | None]: ...
    @overload
    def __truediv__(self: _NumberExpr, other: _NullableNumberExpr) -> Expr[float | None]: ...
    def __truediv__(self, other: float | _NumericExpr) -> Expr[float] | Expr[float | None]:
        return Expr(self._arithmetic(self.plan.raw.__truediv__, other, division=True))

    @overload
    def __radd__[Number: (int, float)](self: Expr[int], other: Number) -> Expr[Number]: ...
    @overload
    def __radd__(self: Expr[float], other: float) -> Expr[float]: ...
    @overload
    def __radd__(self: Expr[float | None], other: float) -> Expr[float | None]: ...
    @overload
    def __radd__[Number: (int, float)](self: Expr[int | None], other: Number) -> Expr[Number | None]: ...
    def __radd__[Number: (int, float)](self, other: Number) -> _ArithmeticExpr[Number]:
        return Expr(self._arithmetic(self.plan.raw.__radd__, other))

    @overload
    def __rsub__[Number: (int, float)](self: Expr[int], other: Number) -> Expr[Number]: ...
    @overload
    def __rsub__(self: Expr[float], other: float) -> Expr[float]: ...
    @overload
    def __rsub__(self: Expr[float | None], other: float) -> Expr[float | None]: ...
    @overload
    def __rsub__[Number: (int, float)](self: Expr[int | None], other: Number) -> Expr[Number | None]: ...
    def __rsub__[Number: (int, float)](self, other: Number) -> _ArithmeticExpr[Number]:
        return Expr(self._arithmetic(self.plan.raw.__rsub__, other))

    @overload
    def __rmul__[Number: (int, float)](self: Expr[int], other: Number) -> Expr[Number]: ...
    @overload
    def __rmul__(self: Expr[float], other: float) -> Expr[float]: ...
    @overload
    def __rmul__(self: Expr[float | None], other: float) -> Expr[float | None]: ...
    @overload
    def __rmul__[Number: (int, float)](self: Expr[int | None], other: Number) -> Expr[Number | None]: ...
    def __rmul__[Number: (int, float)](self, other: Number) -> _ArithmeticExpr[Number]:
        return Expr(self._arithmetic(self.plan.raw.__rmul__, other))

    @overload
    def __rtruediv__(self: _NumberExpr, other: float) -> Expr[float]: ...
    @overload
    def __rtruediv__(self: _NullableNumberExpr, other: float) -> Expr[float | None]: ...
    def __rtruediv__(self, other: float) -> Expr[float] | Expr[float | None]:
        return Expr(self._arithmetic(self.plan.raw.__rtruediv__, other, division=True))

    def to[Name: str](self, target: Column[Name, _Value] | BoundColumn[object, _Value, Name]) -> Named[Name, _Value]:
        field, _ = target.project()
        if field.value_type is not self.plan.value_type or field.nullable != self.plan.nullable:
            raise TypeError(f"Incompatible output: {field.name}")
        return Named(self, field)

    @overload
    def sum(self: _Predicate) -> Expr[int]: ...
    @overload
    def sum[Number: (int, float)](self: Expr[Number] | Expr[Number | None]) -> Expr[Number]: ...
    def sum[Number: (int, float)](self: _Predicate | Expr[Number] | Expr[Number | None]) -> Expr[int] | Expr[Number]:
        # Polars counts true values for Boolean inputs and returns zero for empty sums.
        value_type = float if self.plan.value_type is float else int
        return Expr(Plan(self.plan.raw.sum(), self.plan.inputs, value_type))

    def min(self) -> Expr[_Value | None]:
        return Expr(Plan(self.plan.raw.min(), self.plan.inputs, self.plan.value_type, nullable=True))

    def max(self) -> Expr[_Value | None]:
        return Expr(Plan(self.plan.raw.max(), self.plan.inputs, self.plan.value_type, nullable=True))

    def mean(self: _NumericExpr | _Predicate) -> Expr[float | None]:
        """Compute the arithmetic mean.

        Returns:
            A floating-point expression that yields null on empty or all-null input.
        """
        return Expr(Plan(self.plan.raw.mean(), self.plan.inputs, float, nullable=True))

    def count(self) -> Expr[int]:
        """Count non-null values.

        Returns:
            The number of values excluding nulls.
        """
        return Expr(Plan(self.plan.raw.count(), self.plan.inputs, int))

    def len(self) -> Expr[int]:
        """Count all values.

        Returns:
            The number of values including nulls.
        """
        return Expr(Plan(self.plan.raw.len(), self.plan.inputs, int))

    @overload
    def all(self: Expr[bool], *, ignore_nulls: bool = True) -> Expr[bool]: ...
    @overload
    def all(self: Expr[bool | None], *, ignore_nulls: Literal[True] = True) -> Expr[bool]: ...
    @overload
    def all(self: Expr[bool | None], *, ignore_nulls: Literal[False]) -> Expr[bool | None]: ...
    @overload
    def all(self: Expr[bool | None], *, ignore_nulls: bool) -> _Predicate: ...
    def all(self, *, ignore_nulls: bool = True) -> _Predicate:
        raw = self.plan.raw.all(ignore_nulls=ignore_nulls)
        return Expr(Plan(raw, self.plan.inputs, bool, nullable=self.plan.nullable and not ignore_nulls))

    @overload
    def any(self: Expr[bool], *, ignore_nulls: bool = True) -> Expr[bool]: ...
    @overload
    def any(self: Expr[bool | None], *, ignore_nulls: Literal[True] = True) -> Expr[bool]: ...
    @overload
    def any(self: Expr[bool | None], *, ignore_nulls: Literal[False]) -> Expr[bool | None]: ...
    @overload
    def any(self: Expr[bool | None], *, ignore_nulls: bool) -> _Predicate: ...
    def any(self, *, ignore_nulls: bool = True) -> _Predicate:
        raw = self.plan.raw.any(ignore_nulls=ignore_nulls)
        return Expr(Plan(raw, self.plan.inputs, bool, nullable=self.plan.nullable and not ignore_nulls))

    def alias[Name: LiteralString](self, name: Name) -> Named[Name, _Value]:
        """Name the computation.

        Returns:
            A named computation. Pass it to the result frame's `col()` to read the stored value.
        """
        return Named(self, Field(name, self.plan.value_type, self.plan.nullable))


class _Reference[Value](Expr[Value]):
    def project(self) -> tuple[Field, Plan]:
        return self.plan.inputs[0], self.plan


class Column[Name: str, Value](_Reference[Value]):
    """Read an explicitly named column, including a previously stored result."""


class BoundColumn[Owner, Value, Name: str = Never](_Reference[Value]):
    """Read a model field. Only generated stubs know its literal name."""


class Descriptor[Value]:
    """Bind one field identity per declaration, shared by all attribute reads."""

    def __init__(self, dtype: pl.DataType) -> None:
        self.dtype = dtype
        self.field: Field | None = None

    def __set_name__(self, owner: type, name: str) -> None:
        if self.field is not None:
            raise ValueError(f"Reused column descriptor: {owner.__name__}.{name}")
        self.field = Field(name, self.dtype)

    def __get__[Owner](self, instance: Owner | None, owner: type[Owner]) -> BoundColumn[Owner, Value]:
        if self.field is None:
            raise ValueError("Unbound column descriptor")
        return BoundColumn(read(self.field))


@dataclass(frozen=True)
class _OutputKey[Name: str, Allowed: str, Value]:
    """Capture the exact name while checking it against a frame's names for this value type."""

    expr: Expr[Value]
    field: Field


@dataclass(frozen=True)
class Named[Name: str, Value](_OutputKey[Name, Name, Value]):
    """Evaluate with select() or read the materialized column with col()."""

    @property
    def plan(self) -> Plan:
        return self.expr.plan

    def project(self) -> tuple[Field, Plan]:
        return self.field, self.plan


def read(field: Field) -> Plan:
    return Plan(pl.col(field.name), (field,), field.value_type, field.nullable)


type _Integer = pl.Int8 | pl.Int16 | pl.Int32 | pl.Int64 | pl.UInt8 | pl.UInt16 | pl.UInt32 | pl.UInt64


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
def column(
    name: str | type[pl.DataType], dtype: type[pl.DataType] | None = None
) -> (
    Descriptor[str]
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
        return Column(read(Field(name, dtype())))
    if dtype is not None:
        raise TypeError("Expected a single dtype")
    return Descriptor(name())
