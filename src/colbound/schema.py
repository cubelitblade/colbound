"""Declare input columns once and bind them to native or newly constructed frames."""

from annotationlib import get_annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, Never, get_args, get_origin

import polars as pl

from ._fields import Field, declare, is_dtype
from .expressions import BoundColumn, Column, Descriptor, read
from .frame import Columns, Frame, Input, _ListInputs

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
        return Frame[Owner](raw, Columns(self.fields))


def _field(name: str, annotation: object) -> Field:
    if get_origin(annotation) is Descriptor:
        (annotation,) = get_args(annotation)
        if is_dtype(annotation):
            raise TypeError(f"{name} requires a Python value type inside Field, got {annotation!r}")
    return declare(name, annotation)


def _fields(declarations: Mapping[str, object]) -> tuple[Field, ...]:
    if not declarations:
        raise ValueError("Expected at least one column")
    return tuple(_field(name, value) for name, value in declarations.items())


def _model_fields(model: type) -> tuple[Field, ...]:
    annotations = get_annotations(model, eval_str=True)
    members = vars(model)
    dtypes = {name: value for name, value in members.items() if is_dtype(value)}
    descriptors = {name: value for name, value in members.items() if isinstance(value, Descriptor)}
    if any(isinstance(value, Column) for value in members.values()):
        raise TypeError("Use column(dtype) without an explicit name in a Schema class")
    if sum(map(bool, (annotations, dtypes, descriptors))) > 1:
        raise TypeError("Use one declaration style per model, or Annotated for individual dtypes")
    for name in annotations or dtypes or descriptors:
        if name.startswith("_") or name == "DataFrame" or (annotations and name in members):
            raise ValueError(f"Reserved column name or default value: {name}")
    if descriptors:
        fields = []
        for name, descriptor in descriptors.items():
            field = descriptor.field
            if field is None or field.name != name:
                raise ValueError(f"Unbound column: {name}")
            fields.append(field)
        return tuple(fields)
    return _fields(annotations or dtypes)


class _DataFrame:
    def __get__[Model: Schema](self, instance: Model | None, owner: type[Model]) -> _Constructor[Model]:
        schema = owner if instance is None else instance
        return _Constructor(schema.__colbound_fields__)


type _UnboundColumn = (
    Input[Never, Never, Never, Never, Never, Never, Never, Never]
    | _ListInputs[
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
        Never,
    ]
)


class Schema:
    """Declare model fields on a class, or pass a mapping of names to dtypes."""

    DataFrame = _DataFrame()
    __colbound_fields__: tuple[Field, ...]
    __colbound_generate__ = False

    def __init__(self, fields: Mapping[str, object]) -> None:
        self.__colbound_fields__ = _fields(fields)

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if cls.__bases__ != (Schema,):
            raise TypeError("Declare schemas directly on Schema")
        cls.__colbound_fields__ = _model_fields(cls)
        for field in cls.__colbound_fields__:
            if not isinstance(vars(cls).get(field.name), Descriptor):
                setattr(cls, field.name, BoundColumn(read(field)))

    def __getitem__(self, name: str) -> _UnboundColumn:
        for field in self.__colbound_fields__:
            if field.name == name:
                return Column(read(field))
        raise KeyError(name)


def generate[Model: type[Schema] | Schema](model: Model) -> Model:
    """Opt a schema into stub generation without changing its runtime interface.

    Returns:
        The same class or mapping schema. Run colbound.stubgen to write the stub.

    Raises:
        TypeError: If the target is not a declared model or mapping schema.
    """
    if not isinstance(model, Schema) and not (
        isinstance(model, type) and issubclass(model, Schema) and model is not Schema
    ):
        raise TypeError("Expected a Schema subclass or a mapping schema")
    model.__colbound_generate__ = True
    return model
