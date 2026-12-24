# Colbound

Colbound adds static type checking to Polars queries. The project is under development.

## Declare a model and query data

Declare fields with `cb.Field[T]` or an exact Polars data type such as `cb.Int64`.
You can mix both forms in one model. Each attribute name becomes a column name.

```python
import colbound as cb


class Sale(cb.Schema):
    shop: cb.String
    amount: cb.Int64
    quantity: cb.Field[int]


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

### Drop rows with nulls

Use `drop_nulls()` to check every column, or pass column references to check a subset. A row is dropped
if any checked cell is null. The result preserves the row order, all columns, and their declared types.

```python
priced = orders.drop_nulls(Order.price)
priced[Order.price].to_list()  # list[float | None] -> [10.0]

units = Order.quantity.cast(pl.Int64, strict=False).alias("units")
parsed = orders.with_columns(units)
complete = parsed.drop_nulls(parsed.col(units), Order.price)
complete["units"].to_list()  # list[int | None] -> [2]
```

Use model fields, standalone columns, or `frame.col(saved)` for a stored result. To check a computed
expression directly, use `filter(expr.is_not_null())`. A null list drops the row. Empty lists, lists
with null elements, and floating-point `NaN` values count as present.

## List columns

Use `cb.Field[list[T]]` to declare a single-level list. Elements can be strings, integers, floats, or Booleans.
You can also allow null elements.

```python
class Parcel(cb.Schema):
    labels: cb.Field[list[str]]
    weights: cb.Field[list[float | None]]


parcels = Parcel.DataFrame({"labels": [["A"], []], "weights": [[1.5, None], []]})
weights = parcels[Parcel.weights].to_list()  # list[list[float | None]]
saved = Parcel.weights.alias("measurements")
result = parcels.select(saved)
result.col(saved)  # Column, an Expr subclass that preserves the name and list[float | None] type
result["measurements"].to_list()  # [[1.5, None], []]
```

To allow a null list, put `| None` outside `list` and inside `Field`.
For example, `cb.Field[list[int] | None]` allows a missing list but requires every element to be an integer.
Each value in the table represents one row. All four declarations accept an empty list (`[]`).

| Value type inside `cb.Field[...]` | Accepts `[None]` | Accepts `None` |
| --- | --- | --- |
| `list[int]` | No | No |
| `list[int \| None]` | Yes | No |
| `list[int] \| None` | No | Yes |
| `list[int \| None] \| None` | Yes | Yes |

Existing integer and floating-point elements retain their original precision. To specify a precise element type,
use `cb.Field[Annotated[list[int | None], pl.List(pl.Int16)]]`. When importing all-null data from
a Polars DataFrame, specify the element type in Polars to avoid inferring `List(Null)`.

For list columns, `count()` counts non-null lists and `len()` counts rows. Polars 2.0.0 and 2.1.0 raise an exception
when you call `min()` or `max()` on `List(Int16)`. Polars 2.2.0 supports both operations.

## Bind a result to a declared field

Use `alias("name")` to name a calculation. Use `bind(target)` when the result must match a model field
or a standalone column. Binding uses the target's name, identity, and nullability. It leaves the values
unchanged. Use `cast()` first if the data type needs to change.

```python
import polars as pl


class Report(cb.Schema):
    total: cb.Float64


total = Sale.amount.sum().cast(pl.Float64).bind(Report.total)
report = df.select(total)
report.raw.rows()  # [(160.0,)]
```

Colbound checks value types and nullability when you call `bind()`. It checks the physical dtype
when the query runs. A non-nullable result can bind to a nullable field of the same kind.
For lists, the list and its elements have separate nullability requirements.

## Read saved results

Name a calculation with `alias()`, then pass the named expression to the result frame's `col()` method.
In this example, we calculate tax before doubling the amount. We can then read the original tax or
recalculate it on the doubled amount.

```python
tax = (Sale.amount * 0.1).alias("tax")
taxed = df.with_columns(tax)
doubled = taxed.select((Sale.amount * 2).bind(Sale.amount), taxed.col(tax))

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

If a helper also names the output, use `cb.NamedExpr` to preserve the name, value type, and shape.
Use `Literal` for a fixed output name. The default shape is `cb.Rows`.

```python
from typing import Literal


def sales_tax(amount: cb.Expr[int]) -> cb.NamedExpr[Literal["tax"], float]:
    return (amount * 0.1).alias("tax")


fee = sales_tax(Sale.amount)
df.select(fee)["tax"].to_list()  # list[float] -> [12.0, 4.0]
```

For a named reduction, include the shape as in `cb.NamedExpr[Literal["revenue"], int, cb.Scalar]`.
Use `fee.expr` to continue the calculation or pass `fee` directly to `select()` or `agg()`.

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
result. You can add a second key such as `(Sale.quantity > 1).alias("multi")`.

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

You can also use `detail = qty.bind(Sale.quantity)`. When you read the saved result,
`df.select(detail).col(detail)` yields an integer column and `by_shop.agg(detail).col(detail)` yields a column
of integer lists.

Suppose you use `.bind()` to target two integer fields on the same model. One is a grouping key and the other
holds the collected values. Type checkers may infer either an integer or a list of integers for each field.
If you keep only one field, they may also miss an attempt to access the other one.
Colbound still checks the name and origin at runtime.
To distinguish the fields precisely, use an explicit alias such as `.alias("quantity")`.

## Work with standalone columns

Use `cb.column(name, dtype)` and `cb.from_polars()` to validate an existing DataFrame without defining a model.
This also works for column names that contain spaces. Reuse the same column object when building expressions.

```python
import polars as pl

import colbound as cb

price = cb.column("unit price", pl.Float32)
raw = pl.DataFrame({"unit price": [3.5]}, schema={"unit price": pl.Float32})
prices = cb.from_polars(raw, price)
prices.select(price)["unit price"].to_list()  # list[float] -> [3.5]
```

## Column names and type checking

Use the model field to read an input column, as in `df[Sale.amount]`. Type checkers know the field's value
type but cannot infer its literal column name from the annotation. Give projected columns an explicit alias
to make their names available for subsequent lookups.

```python
only = df.select(Sale.amount.alias("amount"))
amounts = only["amount"].to_list()  # list[int]
```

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
