"""Column identity, physical dtypes and Python value contracts."""

from dataclasses import dataclass
from types import UnionType
from typing import Annotated, get_args, get_origin

import polars as pl


def is_dtype(value: object) -> bool:
    return isinstance(value, pl.DataType) or (isinstance(value, type) and issubclass(value, pl.DataType))


def _scalar(value: object) -> pl.DataType:
    if isinstance(value, type) and issubclass(value, pl.DataType):
        value = value()
    if not isinstance(value, (pl.String, pl.Boolean)) and not (
        isinstance(value, pl.DataType) and (value.is_integer() or value.is_float())
    ):
        raise TypeError(f"Unsupported Polars dtype: {value!r}")
    return value


def _python(dtype: pl.DataType | type) -> type:
    return dtype.to_python() if isinstance(dtype, pl.DataType) else dtype


def _accepts(dtype: pl.DataType | type, actual: object) -> bool:
    if isinstance(actual, type) and issubclass(actual, pl.DataType):
        actual = actual()
    if not isinstance(actual, pl.DataType):
        return False
    if isinstance(dtype, pl.DataType):
        return dtype == actual
    if dtype is int:
        return actual.is_integer()
    if dtype is float:
        return actual.is_float()
    return (dtype is str and actual == pl.String) or (dtype is bool and actual == pl.Boolean)


@dataclass(frozen=True)
class ListType:
    """Keep the element contract independent of the list's own nullability."""

    inner: pl.DataType | type
    nullable: bool = False

    @property
    def value_type(self) -> type:
        return _python(self.inner)


@dataclass(frozen=True, eq=False)
class _FieldSpec:
    """Identify a column by declaration, even when names and dtypes coincide."""

    name: str
    dtype: pl.DataType | type | ListType
    nullable: bool = False
    collected_from: _FieldSpec | None = None

    @property
    def value_type(self) -> type | ListType:
        if isinstance(self.dtype, ListType):
            return ListType(self.dtype.value_type, self.dtype.nullable)
        return _python(self.dtype)

    @property
    def physical(self) -> pl.DataType | type:
        return pl.List(self.dtype.inner) if isinstance(self.dtype, ListType) else self.dtype

    def accepts(self, actual: pl.DataType) -> bool:
        if isinstance(self.dtype, ListType):
            return isinstance(actual, pl.List) and _accepts(self.dtype.inner, actual.inner)
        return _accepts(self.dtype, actual)


def _unwrap(name: str, annotation: object) -> tuple[object, bool, object | None]:
    metadata: list[object] = []
    nullable = False
    while get_origin(annotation) in (Annotated, UnionType):
        if get_origin(annotation) is Annotated:
            annotation, *extras = get_args(annotation)
            metadata.extend(option for option in extras if is_dtype(option))
        else:
            values = [arg for arg in get_args(annotation) if arg is not type(None)]
            if len(values) != 1:
                raise TypeError(f"{name} requires one value type and optional None")
            nullable = True
            annotation = values[0]
    if len(metadata) > 1:
        raise TypeError(f"Incompatible Polars dtype for {name}")
    return annotation, nullable, metadata[0] if metadata else None


def _resolve(name: str, annotation: object, dtype: object | None) -> pl.DataType | type:
    if not isinstance(annotation, type) or annotation not in (str, int, float, bool):
        raise TypeError(f"Unsupported annotation for {name}: {annotation!r}")
    if dtype is None:
        return annotation
    exact = _scalar(dtype)
    if exact.to_python() is not annotation:
        raise TypeError(f"Incompatible Polars dtype for {name}")
    return exact


def declare(name: str, annotation: object) -> _FieldSpec:
    if not isinstance(name, str) or not name:
        raise ValueError("Expected a non-empty column name")
    if isinstance(annotation, pl.List):
        return _FieldSpec(name, ListType(_scalar(annotation.inner)))
    if is_dtype(annotation):
        return _FieldSpec(name, _scalar(annotation))
    annotation, nullable, dtype = _unwrap(name, annotation)
    if get_origin(annotation) is not list:
        return _FieldSpec(name, _resolve(name, annotation, dtype), nullable)
    args = get_args(annotation)
    if len(args) != 1:
        raise TypeError(f"{name} requires one list element type")
    item, optional, inner = _unwrap(name, args[0])
    if dtype is not None:
        if not isinstance(dtype, pl.List) or inner is not None:
            raise TypeError(f"Incompatible Polars dtype for {name}")
        inner = dtype.inner
    return _FieldSpec(name, ListType(_resolve(name, item, inner), optional), nullable)
