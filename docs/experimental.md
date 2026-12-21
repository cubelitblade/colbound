# Experimental eager queries

Try the prototype with `from colbound import experimental as cx`. Its API may change. The existing
`colbound.DataFrame` and `Shape` APIs are independent of this experiment.

## Declare the input once

Keep column objects together in a plain Python class. Each declaration identifies one source column.
Pass the columns to `from_polars` in storage order. It checks names, order, dtypes and required values.
Use Polars to convert or project input data explicitly before wrapping it.

```python
import polars as pl

from colbound import experimental as cx


class Sale:
    shop = cx.column("shop", pl.String)
    amount = cx.column("amount", pl.Int64)


raw = pl.DataFrame({"shop": ["A", "B", "C"], "amount": [60, 100, 140]})
sales = cx.from_polars(raw, Sale.shop, Sale.amount)
```

## Compute and read columns

Use `select` to choose output columns in order. In a filter callback, the argument exposes the current
columns as expressions. The callback builds a Polars predicate once for the whole query.

```python
result = sales.select(Sale.shop, (Sale.amount * 0.1).alias("tax")).filter(lambda cols: cols["tax"] > 10)
assert result["shop"].to_list() == ["C"]
assert result["tax"].to_list() == [14.0]
```

| Operation | Result |
| --- | --- |
| `result["tax"]` | A stored series, with `to_list()` returning `list[float]` |
| `result.col("tax")` | An expression for further computation |
| `result.raw` | The underlying Polars frame. Treat it as read-only. |

## Reuse a calculation or its result

`with_columns` adds fresh names. All expressions in one call use the same input.
Use another operation for a calculation that depends on a newly added column.

```python
tax = (Sale.amount * 0.1).alias("tax")
enriched = sales.with_columns(tax)
totals = enriched.pipe(lambda frame: frame.with_columns((Sale.amount + frame.col("tax")).alias("total")))
assert totals["total"].to_list() == [66.0, 110.0, 154.0]
```

A named expression recomputes the formula. Its `.ref` reads the stored value.
Use `.to()` to write a compatible result to an existing declaration in a projection.

```python
doubled = enriched.select((Sale.amount * 2).to(Sale.amount), tax.ref)
assert doubled["tax"].to_list() == [6.0, 10.0, 14.0]
assert doubled.select(tax)["tax"].to_list() == [12.0, 20.0, 28.0]
```

## Change the output type

A mean of integers produces a floating-point column. An empty input can yield a null, so the inferred
list type includes `None`.

```python
orders = cx.from_polars(pl.DataFrame({"amount": [1, 2]}), Sale.amount)
average = orders.select(Sale.amount.mean().alias("amount"))
assert average["amount"].to_list() == [1.5]
assert orders["amount"].to_list() == [1, 2]
```

## Prototype boundaries

The prototype accepts non-null String, Int64 and Float64 inputs. It also tracks nullable Float64 outputs
for means. It supports eager queries only. Reuse the same column objects across operations. A different
declaration with the same name and dtype can refer to a different source.

Use individual literal names for aliases. A conditional name such as `"net" if flag else "gross"` may make
both names appear available to a type checker. Runtime lookup still checks the actual output.
The following observations apply to the examples above.

| Case | ty 1.5.0 | Pyright 1.1.414 | mypy 2.5.0 |
| --- | --- | --- | --- |
| Infer a float from an inline alias beside a string column | Yes | Yes | Unreliable |
| Reject a string lookup for an omitted input column | Yes | Yes | Unreliable |
| Distinguish unrelated column objects with the same name | Runtime | Runtime | Runtime |
