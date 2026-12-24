"""Declare input columns once and bind them to native or newly constructed frames."""

from annotationlib import get_annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, get_args, get_origin

import polars as pl

from ._fields import Field, declare, is_dtype
from ._lookup import _Columns
from .expressions import Column, Descriptor
from .frame import Frame

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@dataclass(frozen=True)
class _Constructor[Owner]:
    fields: tuple[Field, ...]

    def __call__(self, data: pl.DataFrame | Mapping[str, Sequence[object]]) -> Frame[Owner]:
        if isinstance(data, pl.DataFrame):
            raw = data
        else:
            schema = pl.Schema({field.name: field.physical for field in self.fields})
            if data.keys() != schema.keys():
                raise ValueError("Expected exactly the declared column names")
            raw = pl.DataFrame(data, schema=schema)
        return Frame[Owner](raw, _Columns(self.fields))


def _model_fields(model: type) -> tuple[Field, ...]:
    annotations = get_annotations(model, eval_str=True)
    members = vars(model)
    for name, value in members.items():
        if is_dtype(value) or isinstance(value, (Column, Descriptor)) or get_origin(value) is Descriptor:
            raise TypeError(f"Use a Field annotation for {name} instead of assigning a column or dtype")
    if not annotations:
        raise ValueError("Expected at least one column")

    fields = []
    for name, annotation in annotations.items():
        if name.startswith("_") or name == "DataFrame" or name in members:
            raise ValueError(f"Reserved column name or default value: {name}")
        if get_origin(annotation) is not Descriptor:
            raise TypeError(f"Declare {name} with a Field annotation or a shorthand such as cb.Int64")
        (value_type,) = get_args(annotation)
        if is_dtype(value_type):
            raise TypeError(f"{name} requires a Python value type inside Field, got {value_type!r}")
        fields.append(declare(name, value_type))
    return tuple(fields)


class _DataFrame:
    def __get__[Model: Schema](self, instance: Model | None, owner: type[Model]) -> _Constructor[Model]:
        return _Constructor(owner.__colbound_fields__)


class Schema:
    """Declare columns with Field[T] or exact dtype shorthands such as Int64."""

    DataFrame = _DataFrame()
    __colbound_fields__: tuple[Field, ...]

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if cls.__bases__ != (Schema,):
            raise TypeError("Declare schemas directly on Schema")
        cls.__colbound_fields__ = _model_fields(cls)
        for field in cls.__colbound_fields__:
            setattr(cls, field.name, Descriptor(field))
