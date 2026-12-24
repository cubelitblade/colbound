"""Declare input columns once and bind them to native or newly constructed frames."""

from annotationlib import get_annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, get_args, get_origin

import polars as pl

from ._fields import _declare_field, _FieldSpec, _is_polars_dtype
from ._lookup import _Columns
from .expressions import Column, Field
from .frame import Frame

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@dataclass(frozen=True)
class _FrameConstructor[Owner]:
    fields: tuple[_FieldSpec, ...]

    def __call__(self, data: pl.DataFrame | Mapping[str, Sequence[object]]) -> Frame[Owner]:
        if isinstance(data, pl.DataFrame):
            raw = data
        else:
            schema = pl.Schema({field.name: field.physical_dtype for field in self.fields})
            if data.keys() != schema.keys():
                raise ValueError("Expected exactly the declared column names")
            raw = pl.DataFrame(data, schema=schema)
        return Frame[Owner](raw, _Columns(self.fields))


def _parse_model_fields(model: type) -> tuple[_FieldSpec, ...]:
    annotations = get_annotations(model, eval_str=True)
    members = vars(model)
    for name, value in members.items():
        if _is_polars_dtype(value) or isinstance(value, (Column, Field)) or get_origin(value) is Field:
            raise TypeError(f"Use a Field annotation for {name} instead of assigning a column or dtype")
    if not annotations:
        raise ValueError("Expected at least one column")

    fields = []
    for name, annotation in annotations.items():
        if name.startswith("_") or name == "DataFrame" or name in members:
            raise ValueError(f"Reserved column name or default value: {name}")
        if get_origin(annotation) is not Field:
            raise TypeError(f"Declare {name} with a Field annotation or a shorthand such as cb.Int64")
        (value_type,) = get_args(annotation)
        if _is_polars_dtype(value_type):
            raise TypeError(f"{name} requires a Python value type inside Field, got {value_type!r}")
        fields.append(_declare_field(name, value_type))
    return tuple(fields)


@dataclass(frozen=True)
class _FrameConstructorDescriptor:
    fields: tuple[_FieldSpec, ...]

    def __get__[Model: Schema](self, instance: Model | None, owner: type[Model]) -> _FrameConstructor[Model]:
        return _FrameConstructor(self.fields)


class Schema:
    """Declare columns with Field[T] or exact dtype shorthands such as Int64."""

    DataFrame: ClassVar[_FrameConstructorDescriptor]

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if cls.__bases__ != (Schema,):
            raise TypeError("Declare schemas directly on Schema")
        fields = _parse_model_fields(cls)
        cls.DataFrame = _FrameConstructorDescriptor(fields)
        for field in fields:
            setattr(cls, field.name, Field(field))
