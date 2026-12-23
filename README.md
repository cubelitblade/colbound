# Colbound

Colbound adds static type checking to Polars queries. The project is under development.

## Declare a model and query data

In `models.py`, declare fields with `cb.Field[T]`. Each attribute name becomes a column name.
To require an exact Polars data type, use a shorthand such as `cb.Int64` alongside other fields in the same model.

The optional `@cb.generate` decorator marks a model for type stub generation.
You can omit it and still use the fields in queries.

```python
import colbound as cb


@cb.generate
class Sale(cb.Schema):
    shop: cb.String
    amount: cb.Int64
    quantity: cb.Field[int]
```

Import the model in another module. You can read columns, build expressions, and filter rows
without generating any files.

```python
from models import Sale

df = Sale.DataFrame({"shop": ["A", "B"], "amount": [120, 40], "quantity": [2, 1]})
amounts = df[Sale.amount].to_list()  # list[int]
taxed = df.filter(Sale.quantity > 1).with_columns((Sale.amount * 0.1).alias("tax"))
tax_values = taxed["tax"].to_list()  # list[float] -> [12.0]
```

You can also use `Sale.DataFrame(raw)` to validate an existing Polars DataFrame.
The column names and their order must match the declaration. In this example, `quantity` accepts any integer
width, while `amount` requires `Int64`. Validation leaves the data unchanged.

### Field types and nulls

| Declaration | Accepted values in an existing column |
| --- | --- |
| `cb.Field[int]` | Integers of any width, no nulls |
| `cb.Field[float \| None]` | Floating-point values of any precision, including nulls |
| `cb.Float32` | Float32 only, no nulls |
| `cb.Field[Annotated[float \| None, pl.Float32]]` | Float32 only, including nulls |
| `cb.Field[list[int \| None]]` | Lists of integers with nullable elements |

To specify precision with `Annotated`, use `from typing import Annotated` and `import polars as pl`.
Include `None` in the value type inside `Field` to allow nulls. You must still supply the column.
Colbound provides `cb.String`, `cb.Boolean`, `cb.Float32`, `cb.Float64`, and the signed and unsigned integer
types `cb.Int*` and `cb.UInt*` in 8-, 16-, 32-, and 64-bit widths.

You can also declare fields by assignment, as in `amount = cb.column(pl.Int64)`.
Use either annotations or assignments consistently within each model.

### Cast values and fill nulls

Suppose quantities arrive as strings and some unit prices are missing. This query treats unparseable quantities
as zero. It also calculates two average prices. The first treats missing prices as zero, and the second averages
only known prices.

```python
import polars as pl

import colbound as cb


class Order(cb.Schema):
    quantity: cb.String
    price: cb.Field[float | None]


orders = Order.DataFrame({"quantity": ["2", "unknown"], "price": [10.0, None]})
qty = Order.quantity.cast(pl.Int64, strict=False).fill_null(0)
price = Order.price.fill_null(0.0)
amounts = orders.select((qty * price).alias("amount"))
amounts["amount"].to_list()  # list[float] -> [20.0, 0.0]

summary = orders.select(
    price.mean().alias("including_zero"),
    Order.price.mean().fill_null(0.0).alias("known_only"),
)
summary.raw.rows()  # [(5.0, 10.0)]
```

- `cast()` accepts Polars integer types from 8 to 64 bits, floating-point types, Booleans, and strings.
  You can pass a dtype class or instance, such as `pl.Int64` or `pl.Int64()`. By default, an invalid value raises
  an error when the query runs. With `strict=False`, invalid values become null and the result type includes `None`.
  Both modes truncate the fractional part when converting floats to integers.
  Polars cannot cast strings directly to Booleans.
- `fill_null()` takes a single value of the same Python type as the column. Use `0.0` for floats, `0` for integers,
  and `False` for Booleans. Colbound rejects mismatched types when you build the expression, even if a type checker
  accepts them. Existing `NaN` values remain unchanged. Polars may widen an integer column to fit the replacement.
- Filling nulls before `mean()` includes the replacements in the average. An empty frame still yields null.
  Filling nulls after `mean()` supplies a default only when there are no non-null values. The result type is `float`.

## List columns

Use `cb.column(list[T])` to declare a single-level list. Elements can be strings, integers, floats, or Booleans.
You can also allow null elements.

```python
class Parcel(cb.Schema):
    labels = cb.column(list[str])
    weights = cb.column(list[float | None])


parcels = Parcel.DataFrame({"labels": [["A"], []], "weights": [[1.5, None], []]})
weights = parcels[Parcel.weights].to_list()  # list[list[float | None]]
saved = Parcel.weights.alias("measurements")
result = parcels.select(saved)
result.col(saved)  # Column, an Expr subclass that preserves the name and list[float | None] type
result["measurements"].to_list()  # [[1.5, None], []]
```

With annotations or dictionary declarations, the list itself can also be null.
For example, `cb.Schema({"ids": list[int] | None})` allows a missing list but requires every element to be an integer.
Each value in the table represents one row. All four declarations accept an empty list (`[]`).

| Declaration | Accepts `[None]` | Accepts `None` |
| --- | --- | --- |
| `list[int]` | No | No |
| `list[int \| None]` | Yes | No |
| `list[int] \| None` | No | Yes |
| `list[int \| None] \| None` | Yes | Yes |

Existing integer and floating-point elements retain their original precision. To specify a precise element type,
use an annotation such as `Annotated[list[int | None], pl.List(pl.Int16)]`. When importing all-null data from
a Polars DataFrame, specify the element type in Polars to avoid inferring `List(Null)`.

For list columns, `count()` counts non-null lists and `len()` counts rows. Polars 2.0.0 and 2.1.0 raise an exception
when you call `min()` or `max()` on `List(Int16)`. Polars 2.2.0 supports both operations.

## Read saved results

Name a calculation with `alias()`, then pass the named expression to the result frame's `col()` method.
In this example, we calculate tax before doubling the amount. We can then read the original tax or
recalculate it on the doubled amount.

```python
tax = (Sale.amount * 0.1).alias("tax")
taxed = df.with_columns(tax)
doubled = taxed.select((Sale.amount * 2).to(Sale.amount), taxed.col(tax))

saved = doubled.select(doubled.col(tax))  # Read the saved tax amounts [12.0, 4.0]
updated = doubled.select(tax)  # Recalculate tax using the doubled amounts, yielding [24.0, 8.0]
high_tax = doubled.filter(lambda col: col(tax) > 10)
```

If you're migrating from an earlier version, replace `tax.ref` with `taxed.col(tax)`, where `taxed` is the frame
that stores the column. You can still use `taxed.col("tax")` in a calculation. Passing the original named
expression also checks the column's origin and preserves its exact name for `select()` and `group_by()`.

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

## Summarize data

Call aggregation methods on columns or expressions inside `select()`. Selecting only aggregate expressions
produces a single summary row.

```python
orders = df.filter(Sale.quantity > 0)
summary = orders.select(
    Sale.amount.sum().alias("revenue"),
    Sale.amount.mean().alias("average"),
    (Sale.quantity >= 2).sum().alias("multi_orders"),
)
revenue = summary["revenue"].to_list()  # [160]
average = summary["average"].to_list()  # [80.0]
multi_orders = summary["multi_orders"].to_list()  # [1]
```

- `len()` counts all rows. `count()` counts non-null values. On a Boolean column, `sum()` counts true values.
- For an empty frame or an all-null column, `sum()` returns zero and `min()`, `max()`, and `mean()` return null.
- On Boolean expressions, `all()` and `any()` ignore nulls by default.
  If all values are null or the frame is empty, `all()` returns true and `any()` returns false.
  With `ignore_nulls=False`, either operation returns null if the known values do not determine the result.

## Preserve expression types in helper functions

`cb.Expr[int]` is shorthand for `cb.Expr[int, cb.Rows]`. It produces one integer per row.
A reduction such as `sum()` produces one value for the entire frame or one per group.
The sum of an integer column has type `cb.Expr[int, cb.Scalar]`.
A generic type parameter lets a helper accept both shapes and preserve the input shape in its return type.

```python
import colbound as cb


def add_one[Shape](value: cb.Expr[int, Shape]) -> cb.Expr[int, Shape]:
    return value + 1


per_order = add_one(Sale.quantity)  # Expr[int, Rows]
adjusted = add_one(Sale.quantity.sum())  # Expr[int, Scalar]
result = df.select(per_order.alias("each"), adjusted.alias("total"))
result["each"].to_list()  # [3, 2]
result["total"].to_list()  # [4, 4]
result.col("total")  # Expr[int, Rows]
```

Selecting `adjusted` alone produces one row. When you select it alongside a row expression,
Polars broadcasts the aggregate value to every row. Columns read back from the result frame participate
in subsequent calculations as row expressions.

## Group and aggregate data

Pass one or more grouping keys to `group_by()` and name each output in `agg()`. The result contains only
the grouping keys and aggregate columns. You can filter it or use it in further calculations.

```python
by_shop = df.group_by(Sale.shop.alias("shop"), maintain_order=True)
totals = by_shop.agg(
    Sale.amount.sum().alias("revenue"),
    Sale.quantity.mean().alias("avg_qty"),
    (Sale.quantity > 1).any().alias("has_multi"),
)
popular = totals.filter(lambda col: (col("revenue") > 100) & col("has_multi"))
shops = popular["shop"].to_list()  # ["A"]
```

In a `filter()` callback, both `col("revenue")` and `col["revenue"]` return a column expression for the current frame.
We recommend parentheses for better column name completion in editors.

You can group directly by `Sale.shop`. The example uses an alias so type checkers recognize `"shop"` in the
result even without generated stubs. You can add a second key such as `(Sale.quantity > 1).alias("multi")`.

Polars chooses the group order by default. Set `maintain_order=True` to return groups in the order they first
appear in the input. Calling `by_shop.agg()` with no arguments returns only the keys for each group.

### Collect individual values by group

Name a row expression in `agg()` to collect its values into a list for each group.
The same query can calculate totals and each row's deviation from the group mean.

```python
qty = Sale.quantity
detail = qty.alias("detail")
summary = by_shop.agg(
    detail,
    qty.sum().alias("total"),
    (qty - qty.mean()).alias("deviation"),
    qty.implode().alias("items"),
)

summary["detail"].to_list()  # list[list[int]] -> [[2], [1]]
summary["total"].to_list()  # list[int] -> [2, 1]
summary.col("deviation")  # Expr[list[float | None]]
saved = summary.select(summary.col(detail))
```

Even a group with one row produces a list. Null elements stay in the list.
An explicit call to `implode()` already produces a list, so `items` and `detail` have the same values and type.
Using the original expression in `df.select(detail)` preserves the individual integers.
Colbound supports only one level of lists. Collecting a list column into nested lists is unsupported.

On an empty frame, `select(qty.implode().alias("items"))` produces one row containing an empty list.
Grouping an empty frame produces no groups. The result has zero rows and retains the list type.

If an aggregation has at least three outputs and one can be either a list of values or a total,
branch before calling `agg()`. A conditional expression inside a single argument can cause ty and Pyright
to infer a scalar even when the result can be a list.

```python
common = (qty.sum().alias("total"), qty.mean().alias("avg"))
if include_details:
    report = by_shop.agg(qty.alias("value"), *common)
else:
    report = by_shop.agg(qty.sum().alias("value"), *common)
```

Without generated stubs, you can also use `detail = qty.to(Sale.quantity)`. When you read the saved result,
`df.select(detail).col(detail)` yields an integer column and `by_shop.agg(detail).col(detail)` yields a column
of integer lists.

Suppose you use `.to()` to target two integer fields on the same model. One is a grouping key and the other
holds the collected values. Type checkers may infer either an integer or a list of integers for each field.
If you keep only one field, they may also miss an attempt to access the other one.
Colbound still checks the name and origin at runtime.
To distinguish the fields precisely, use an explicit alias such as `.alias("quantity")` or generate stubs.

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
  Without stubs, `df.select(Sale.shop.alias("shop"))` preserves the name for the type checker.
- Type checkers can catch direct reads or selections of fields from unrelated models.
  Colbound also checks field origins at runtime when evaluating expressions.
- `with_columns()` currently only adds columns. Use native Polars to replace an existing column.
- If a Python conditional expression chooses between nullable and non-nullable Boolean expressions,
  ty and Pyright may infer the wrong column type after projection. Perform the projection and read the result
  in each branch separately, keeping the conditional outside `select()` or `with_columns()`.
- mypy has limited support for alias inference and projections with several columns of the same type.
  It may miss invalid column names.
