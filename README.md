# Colbound

Colbound adds static type checking to Polars queries. The project is under development.

## Declare a model and query data

In `models.py`, declare fields with `cb.column(dtype)`. Each attribute name becomes a column name.

The optional `@cb.generate` decorator marks a model for type stub generation.
You can omit it and still use the fields in queries.

```python
import polars as pl

import colbound as cb


@cb.generate
class Sale(cb.Schema):
    shop = cb.column(pl.String)
    amount = cb.column(pl.Int64)
    quantity = cb.column(pl.Int64)
```

Import the model in another module. You can read columns, build expressions, and filter rows
without generating any files.

```python
from models import Sale

df = Sale.DataFrame({"shop": ["A", "B"], "amount": [120, 40], "quantity": [2, 1]})
amounts = df[Sale.amount].to_list()  # list[int]
taxed = df.filter(Sale.quantity > 1).with_columns((Sale.amount * 0.1).alias("tax"))
tax = taxed["tax"].to_list()  # list[float] -> [12.0]
```

You can also use `Sale.DataFrame(raw)` to validate an existing Polars DataFrame.
The column names, order, and Polars data types must match the declaration exactly.
Validation leaves the data unchanged.

## Combine filter conditions

Use `&` to require both conditions, `|` to require either or both, and `~` or `.not_()` to negate a condition.
Enclose each comparison in parentheses.

```python
large = (Sale.quantity > 1) & (Sale.amount >= 100)
selected = df.filter(large | (Sale.shop == "B"))
others = df.filter(~large)
flags = df.select(large.alias("large"), (Sale.amount > Sale.amount.mean()).alias("above_average"))
matches = flags.filter(lambda c: c["large"] & c["above_average"])
```

Boolean columns can contain nulls. Polars uses three-valued logic. False AND null is false, true OR null is true,
and negating null yields null. `filter()` keeps only rows where the condition is true.
Python's `and`, `or`, and `not` try to evaluate the truth of the entire expression and raise an exception.

Boolean constants can appear on either side of a binary operator. If a Python variable has type `bool | None`,
handle the `None` case first.

## Optional column name inference

Run these commands from the project root. The generator searches recursively for marked models and writes
a matching `.pyi` file next to each model file. Regenerate the stubs after changing declarations.
Use `--check` to detect missing or outdated stubs.

```sh
uv run python -m colbound.stubgen
uv run python -m colbound.stubgen --check
```

The generator scans source files for top-level uses of `@cb.generate` and `Rates = cb.generate(...)`.
It recognizes direct imports from `colbound` and import aliases. It skips hidden directories, virtual environments,
build directories, and symbolic links.

**Run these commands only in trusted projects.** Both generation and checking execute the selected model modules
and their imports.

To process a single file, pass its path or a dotted module name. All three commands below refer to
`src/playground/models.py` and its stub, `src/playground/models.pyi`. For dotted names, the generator searches
the current directory first, then `src/`.

```sh
uv run python -m colbound.stubgen src/playground/models.py
uv run python -m colbound.stubgen playground.models --check
uv run python -m colbound.stubgen src.playground.models --check
```

Stubs let type checkers identify exact column names in modules that import the model.
Query results stay the same at runtime. With stubs, ty and Pyright can infer the following types.

```python
quantity = df.col("quantity")  # Expr[int]
only = df.select(Sale.amount)
amounts = only["amount"].to_list()  # list[int]
# Accessing only["quantity"] fails type checking.
mixed = df.select(Sale.amount, (Sale.quantity * 2).alias("boxes"))
boxes = mixed["boxes"].to_list()  # list[int]
```

If the model and its queries share one script, omit `@cb.generate` and use field inference directly.
To generate stubs, put marked models in a separate module. Type checkers use the stub for the entire module.
If that module also exposes unmarked public models, functions, or constants, the generator refuses to write
a stub that would hide those definitions.

You can re-export models from other modules. When you remove the last marker from a module, also remove
its previously generated stub.

## Other ways to declare inputs

You can also declare inputs with Python type annotations, Polars data types, or dictionaries.
The following declarations rely on generated stubs for precise static field types.

```python
from typing import Annotated

import polars as pl

import colbound as cb


@cb.generate
class Item(cb.Schema):
    shop: str
    units: int
    discount: Annotated[float | None, pl.Float32]


@cb.generate
class Stock(cb.Schema):
    shop = pl.String
    amount = pl.UInt32


Rates = cb.generate(cb.Schema({"tax rate": pl.Float32}))
```

Use one declaration style per model. When constructing a frame, Colbound uses the default Polars data types
for plain Python types. For existing data, `int` accepts integer columns and `float` accepts floating-point columns,
preserving their original precision. Use `Annotated` to require an exact Polars type.
Adding `| None` allows null values. The column is still required.

Dictionaries support column names with spaces, such as `Rates["tax rate"]`. For the declarations above,
the generated constructors use `TypedDict` to check inputs. Models declared with `cb.column(dtype)`
continue to accept ordinary mappings.

## Current limitations

- After `select()`, read results by column name. A projection drops the full input model.
- Type checkers can catch direct reads or selections of fields from unrelated models.
  Colbound also checks field origins at runtime when evaluating expressions.
- `with_columns()` currently only adds columns. Use native Polars to replace an existing column.
- If a Python conditional expression chooses between nullable and non-nullable Boolean expressions,
  ty and Pyright may infer the wrong column type after projection. Perform the projection and read the result
  in each branch separately, keeping the conditional outside `select()` or `with_columns()`.
- mypy has limited support for alias inference and projections with several columns of the same type.
  It may miss invalid column names.
