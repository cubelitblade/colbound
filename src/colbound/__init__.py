"""Static typing for Polars queries."""

from typing import Annotated

import polars as pl

from .expressions import Column, Expr, Named, Rows, Scalar, column
from .expressions import Descriptor as Field
from .frame import Columns, Frame, GroupBy, Series, from_polars
from .schema import Schema, generate

# Keep the Python value visible to checkers and the exact dtype available to Schema.
Boolean = Field[Annotated[bool, pl.Boolean]]
String = Field[Annotated[str, pl.String]]
Int8 = Field[Annotated[int, pl.Int8]]
Int16 = Field[Annotated[int, pl.Int16]]
Int32 = Field[Annotated[int, pl.Int32]]
Int64 = Field[Annotated[int, pl.Int64]]
UInt8 = Field[Annotated[int, pl.UInt8]]
UInt16 = Field[Annotated[int, pl.UInt16]]
UInt32 = Field[Annotated[int, pl.UInt32]]
UInt64 = Field[Annotated[int, pl.UInt64]]
Float32 = Field[Annotated[float, pl.Float32]]
Float64 = Field[Annotated[float, pl.Float64]]

__all__ = [
    "Boolean",
    "Column",
    "Columns",
    "Expr",
    "Field",
    "Float32",
    "Float64",
    "Frame",
    "GroupBy",
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "Named",
    "Rows",
    "Scalar",
    "Schema",
    "Series",
    "String",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "column",
    "from_polars",
    "generate",
]
