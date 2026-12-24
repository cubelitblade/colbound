from importlib.resources import files
from importlib.util import find_spec
from typing import Literal, assert_type, get_origin

import polars as pl

import colbound as cb
from colbound import frame
from colbound._lookup import _FieldType
from colbound.expressions import _ImplicitName


def test_package_declares_inline_types() -> None:
    assert files(cb).joinpath("py.typed").is_file()
    assert not hasattr(cb, "generate")
    assert "NamedExpr" in cb.__all__
    assert not hasattr(cb, "Named")
    assert find_spec("colbound.stubgen") is None


def test_query_helpers_are_private() -> None:
    for name in ("Columns", "GroupBy"):
        assert name not in cb.__all__
        assert not hasattr(cb, name)
    for name in ("FieldType", "Input"):
        assert name not in frame.__all__
        assert not hasattr(frame, name)


def test_installed_field_annotations() -> None:
    class Purchase(cb.Schema):
        quantity: cb.Int64
        price: cb.Field[float]

    assert cb.Field.__name__ == "Field"
    assert get_origin(cb.Int64) is cb.Field
    assert isinstance(vars(Purchase)["price"], cb.Field)
    df = Purchase.DataFrame({"quantity": [2], "price": [1.5]})
    assert_type(df[Purchase.quantity], cb.Series[int])
    priced = df.with_columns((Purchase.quantity * Purchase.price).alias("total"))
    assert_type(priced[Purchase.price], cb.Series[float])
    assert_type(priced["total"], cb.Series[float])
    assert priced["total"].to_list() == [3.0]


def test_public_query_attributes() -> None:
    df = Sale.DataFrame({"amount": [20, 40]})
    amount = Sale.amount
    tax = (amount * 0.1).alias("tax")
    values = df[amount]
    assert df.raw.columns == ["amount"]
    assert values.raw.to_list() == [20, 40]
    assert_type(tax.expr, cb.Expr[float])
    assert df.select((tax.expr * 2).alias("double"))["double"].to_list() == [4.0, 8.0]
    assert not hasattr(df, "columns")
    assert not hasattr(values, "value_types")
    assert not hasattr(values, "element_types")
    assert not hasattr(vars(Sale)["amount"], "field")
    assert not hasattr(tax, "field")
    for output in (amount, tax):
        assert not hasattr(output, "plan")
        assert not hasattr(output, "project")


def test_installed_drop_nulls() -> None:
    class Order(cb.Schema):
        quantity: cb.String
        price: cb.Field[float | None]

    df = Order.DataFrame({"quantity": ["2", "bad", "3"], "price": [1.5, 2.0, None]})
    units = Order.quantity.cast(pl.Int64, strict=False).alias("units")
    parsed = df.with_columns(units)
    clean = parsed.drop_nulls(parsed.col(units), Order.price)
    assert_type(clean[Order.price], cb.Series[float | None])
    assert_type(clean["units"], cb.Series[int | None])
    assert_type(clean.col(units), cb.Column[Literal["units"], int | None])
    assert clean.select(clean.col(units).fill_null(0).alias("qty"))["qty"].to_list() == [2]
    projected = parsed.select(parsed.col(units))
    assert projected.drop_nulls(projected.col(units))["units"].to_list() == [2, 3]
    quantity = cb.column("quantity", pl.String)
    standalone = cb.from_polars(df.raw.select("quantity"), quantity)
    assert standalone.drop_nulls(quantity)["quantity"].to_list() == ["2", "bad", "3"]


def test_installed_query_types() -> None:
    units = cb.column("units", pl.Int64)
    orders = cb.from_polars(pl.DataFrame({"units": [1, 2]}), units)
    totals = orders.select((units * 0.5).alias("cost")).filter(lambda s: s["cost"] > 0.5)
    assert_type(totals["cost"].to_list(), list[float])
    assert totals["cost"].to_list() == [1.0]
    average = orders.select(units.mean().alias("average"))
    assert_type(average["average"].to_list(), list[float | None])
    assert average["average"].to_list() == [1.5]
    converted = orders.select(
        units.cast(pl.Float32).alias("quantity"),
        units.cast(pl.UInt8, strict=False).alias("small"),
    )
    assert_type(converted["quantity"], cb.Series[float])
    assert_type(converted["small"], cb.Series[int | None])
    assert converted.raw.dtypes == [pl.Float32, pl.UInt8]
    filled = converted.select(converted.col("small").fill_null(0).alias("count"))
    assert_type(filled["count"].to_list(), list[int])
    assert filled["count"].to_list() == [1, 2]


def test_installed_list_columns() -> None:
    items = cb.column("items", list[int | None])
    raw = pl.DataFrame({"items": [[1, None], []]}, schema={"items": pl.List(pl.Int16)})
    df = cb.from_polars(raw, items)
    copy = df.col("items").bind(cb.column("copy", list[int | None]))
    result = df.select(copy)
    assert_type(result.col(copy), cb.Column[Literal["copy"], list[int | None]])
    assert_type(result["copy"].to_list(), list[list[int | None]])
    assert result["copy"].to_list() == [[1, None], []]

    required = cb.column("quantities", pl.Int16)
    orders = cb.from_polars(pl.DataFrame({"quantities": [2, 3]}, schema={"quantities": pl.Int16}), required)
    collected = required.implode().bind(items)
    assert_type(collected, cb.NamedExpr[Literal["items"], list[int | None], cb.Scalar])
    output = orders.select(collected)
    assert_type(output["items"], cb.Series[list[int | None]])
    assert output.raw.dtypes == [pl.List(pl.Int16)]
    assert output["items"].to_list() == [[2, 3]]


class Sale(cb.Schema):
    amount: cb.Int64


def test_named_expression_helpers() -> None:
    def tax(amount: cb.Expr[int]) -> cb.NamedExpr[Literal["tax"], float]:
        return (amount * 0.1).alias("tax")

    def revenue(amount: cb.Expr[int]) -> cb.NamedExpr[Literal["revenue"], int, cb.Scalar]:
        return amount.sum().alias("revenue")

    df = Sale.DataFrame({"amount": [10, 20, 30]})
    fees = tax(Sale.amount)
    assert isinstance(fees, cb.NamedExpr)
    selected = df.select(fees)
    assert_type(selected["tax"], cb.Series[float])
    assert selected["tax"].to_list() == [1.0, 2.0, 3.0]
    groups = df.group_by((Sale.amount > 10).alias("large"), maintain_order=True)
    summary = groups.agg(fees, revenue(Sale.amount))
    assert_type(summary["tax"], cb.Series[list[float]])
    assert_type(summary["revenue"], cb.Series[int])
    assert summary.raw.rows() == [(False, [1.0], 10), (True, [2.0, 3.0], 50)]


def test_installed_model_types() -> None:
    df = Sale.DataFrame({"amount": [120, 40]})
    assert_type(df, cb.Frame[Sale])
    assert_type(df[Sale.amount], cb.Series[int])
    filtered = df.filter(Sale.amount > 50)
    assert_type(filtered, cb.Frame[Sale])
    taxed = filtered.with_columns((Sale.amount * 0.1).alias("tax"))
    assert_type(taxed, cb.Frame[Sale, _FieldType[Literal["tax"], float]])
    assert_type(taxed[Sale.amount], cb.Series[int])
    assert_type(taxed["tax"], cb.Series[float])
    assert taxed["tax"].to_list() == [12.0]
    doubled = (Sale.amount * 2).bind(Sale.amount)
    projected = df.select(doubled)
    assert_type(projected.col(doubled), cb.Column[_ImplicitName[Sale, cb.Rows], int])
    assert projected.filter(projected.col(doubled) > 100).raw.rows() == [(240,)]


def test_bind_preserves_target_constraints() -> None:
    class Report(cb.Schema):
        total: cb.Field[float | None]

    df = Sale.DataFrame({"amount": [120, 40]})
    total = Sale.amount.sum().cast(pl.Float64).bind(target=Report.total)
    assert_type(total.expr, cb.Expr[float | None, cb.Scalar])
    report = df.select(total)
    assert_type(report.col(total).is_null(), cb.Expr[bool])
    assert report.raw.rows() == [(160.0,)]
    assert not hasattr(cb.Expr, "to")


def test_implicit_target_in_select_and_group_by() -> None:
    class Order(cb.Schema):
        code: cb.Int64
        quantity: cb.Int64
        total: cb.Int64

    df = Order.DataFrame({"code": [1, 1, 2], "quantity": [3, 4, 5], "total": [0, 0, 0]})
    qty = Order.quantity
    detail = qty.bind(Order.quantity)
    total = qty.sum().bind(Order.total)
    assert_type(df.select(detail).col(detail), cb.Column[_ImplicitName[Order, cb.Rows], int])
    groups = df.group_by(Order.code, maintain_order=True)
    only = groups.agg(detail)
    assert_type(only.col(detail), cb.Column[_ImplicitName[Order, cb.Rows], list[int]])
    result = groups.agg(detail, total, qty.mean().alias("avg"))
    assert_type(result.col(detail), cb.Column[_ImplicitName[Order, cb.Rows], list[int]])
    assert_type(result.col(total), cb.Column[_ImplicitName[Order, cb.Scalar], int])
    assert_type(result.col("avg"), cb.Expr[float | None])
    assert result.filter(lambda c: c(total) > 5).select(result.col(detail)).raw.rows() == [([3, 4],)]

    key = Order.code.bind(Order.code)
    ambiguous = df.group_by(key, maintain_order=True).agg(detail)
    assert_type(
        ambiguous.col(key),
        cb.Column[_ImplicitName[Order, cb.Rows], int] | cb.Column[_ImplicitName[Order, cb.Rows], list[int]],
    )
    assert_type(
        ambiguous.col(detail),
        cb.Column[_ImplicitName[Order, cb.Rows], int] | cb.Column[_ImplicitName[Order, cb.Rows], list[int]],
    )
    assert ambiguous.select(ambiguous.col(key), ambiguous.col(detail)).raw.rows() == [(1, [3, 4]), (2, [5])]


def test_installed_predicates() -> None:
    df = Sale.DataFrame({"amount": [120, 40]})
    above = Sale.amount > Sale.amount.mean()
    assert_type(above, cb.Expr[bool | None, cb.Rows | cb.Scalar])
    assert_type(df.filter(above), cb.Frame[Sale])
    assert df.filter(above)[Sale.amount].to_list() == [120]
    flags = df.select((Sale.amount == 40).alias("match"), above.alias("above"))
    assert_type(flags["match"], cb.Series[bool])
    assert_type(flags.col("above"), cb.Expr[bool | None])
    assert flags.filter(lambda c: c["above"])["match"].to_list() == [False]
    selected = flags.col("above") & ~flags.col("match")
    assert_type(selected, cb.Expr[bool | None])
    assert flags.filter(selected | False)["above"].to_list() == [True]


def test_installed_aggregations() -> None:
    df = Sale.DataFrame({"amount": [120, 40]})
    amount = Sale.amount
    summary = df.select(
        amount.sum().alias("total"),
        amount.max().alias("largest"),
        (amount > 50).any().alias("has_large_order"),
    )
    assert_type(summary["total"], cb.Series[int])
    assert_type(summary["largest"], cb.Series[int | None])
    assert_type(summary.col("has_large_order"), cb.Expr[bool])
    assert summary.raw.row(0) == (160, 120, True)


def add_one[Shape](value: cb.Expr[int, Shape]) -> cb.Expr[int, Shape]:
    return value + 1


def test_expression_shapes_through_a_helper_and_projection() -> None:
    df = Sale.DataFrame({"amount": [120, 40]})
    per_row = add_one(Sale.amount)
    total = add_one(Sale.amount.sum())
    assert_type(per_row, cb.Expr[int])
    assert_type(total, cb.Expr[int, cb.Scalar])
    assert_type(total.bind(Sale.amount), cb.NamedExpr[_ImplicitName[Sale, cb.Scalar], int, cb.Scalar])
    named = total.alias("total")
    assert_type(named, cb.NamedExpr[Literal["total"], int, cb.Scalar])
    only = df.select(named)
    assert only.raw.rows() == [(161,)]
    assert_type(add_one(only.col(named)), cb.Expr[int])
    mixed = df.select(per_row.alias("each"), named)
    assert mixed.raw.rows() == [(121, 161), (41, 161)]
    assert_type(mixed.col("total"), cb.Expr[int, cb.Rows])
    broadcast = df.with_columns(named)
    assert_type(broadcast.col(named) + 1, cb.Expr[int])
    assert broadcast["total"].to_list() == [161, 161]


def test_installed_group_by() -> None:
    df = Sale.DataFrame({"amount": [120, 40, 80]})
    grouped = df.group_by((Sale.amount > 50).alias("large"), maintain_order=True)
    assert_type(grouped.agg(), cb.Frame[None, _FieldType[Literal["large"], bool]])
    total = Sale.amount.sum().alias("total")
    summary = grouped.agg(total)
    assert_type(summary["large"], cb.Series[bool])
    assert_type(summary.col("total"), cb.Expr[int])
    assert summary.raw.rows() == [(True, 200), (False, 40)]
    large = summary.filter(lambda col: col("large") & (assert_type(col(total), cb.Column[Literal["total"], int]) > 100))
    assert large.raw.rows() == [(True, 200)]
    detail = Sale.amount.alias("detail")
    values = grouped.agg(detail, total, Sale.amount.implode().alias("items"))
    assert_type(values.col(detail), cb.Column[Literal["detail"], list[int]])
    assert_type(values["total"], cb.Series[int])
    assert_type(values["items"], cb.Series[list[int]])
    assert values["detail"].to_list() == values["items"].to_list() == [[120, 80], [40]]


type Tax = _FieldType[Literal["tax"], float]
type Twice = _FieldType[Literal["twice"], int]
type Fee = _FieldType[Literal["fee"], float]


def test_small_projections_preserve_name_value_pairs() -> None:
    df = Sale.DataFrame({"amount": [120]})
    tax = (Sale.amount * 0.1).alias("tax")
    twice = (Sale.amount * 2).alias("twice")
    fee = (Sale.amount * 0.5).alias("fee")
    pair = df.with_columns(tax, twice)
    assert_type(pair, cb.Frame[Sale, Tax, Twice])
    triple = df.with_columns(tax, twice, fee)
    assert_type(triple, cb.Frame[Sale, Tax, Twice, Fee])
    assert_type(triple[Sale.amount], cb.Series[int])
    assert_type(triple["tax"], cb.Series[float])
    assert_type(triple.col("twice"), cb.Expr[int])
    assert_type(triple["fee"], cb.Series[float])
    assert_type(triple.col(tax), cb.Column[Literal["tax"], float])
    assert_type(triple.select(triple.col(tax)), cb.Frame[None, Tax])
    projected = pair.select(pair.col(tax), pair.col(twice), fee)
    assert_type(projected, cb.Frame[None, Tax, Twice, Fee])
    stored_tax = projected.col(tax)
    stored_twice = projected.col(twice)
    reversed_pair = projected.select(stored_twice, stored_tax)
    assert_type(reversed_pair, cb.Frame[None, Twice, Tax])
    assert reversed_pair.raw.row(0) == (240, 12.0)
    restored = cb.from_polars(projected.raw, stored_tax, stored_twice, projected.col(fee))
    assert_type(restored, cb.Frame[None, Tax, Twice, Fee])
    assert_type(cb.from_polars(reversed_pair.raw, stored_twice, stored_tax), cb.Frame[None, Twice, Tax])


type Total = _FieldType[Literal["total"], int]
type Average = _FieldType[Literal["avg"], float | None]
type Large = _FieldType[Literal["large"], bool]
type Selected = _FieldType[Literal["detail"], int] | Total | Average | Large
type Collected = _FieldType[Literal["detail"], list[int]] | Total | Average


def test_field_sets_preserve_each_stored_type() -> None:
    df = Sale.DataFrame({"amount": [120, 80, 40]})
    amount = Sale.amount
    detail = amount.alias("detail")
    total = amount.sum().alias("total")
    avg = amount.mean().alias("avg")
    large = (amount > 50).alias("large")
    outputs = (detail, total, avg, large)

    selected = df.select(*outputs)
    assert_type(selected, cb.Frame[None, Selected])
    assert_type(selected.col(detail), cb.Column[Literal["detail"], int])
    assert_type(selected["avg"], cb.Series[float | None])
    assert selected.raw.columns == ["detail", "total", "avg", "large"]

    extended = df.with_columns(*outputs)
    assert_type(extended, cb.Frame[Sale, Selected])
    assert_type(extended[Sale.amount], cb.Series[int])
    filtered = extended.filter(lambda cols: cols("large"))
    assert_type(filtered.col("total"), cb.Expr[int])
    assert filtered["detail"].to_list() == [120, 80]

    grouped = df.group_by(large, maintain_order=True).agg(detail, total, avg)
    assert_type(grouped, cb.Frame[None, Large, Collected])
    assert_type(grouped.col(detail), cb.Column[Literal["detail"], list[int]])
    assert_type(grouped["large"], cb.Series[bool])
    assert_type(grouped.col("avg"), cb.Expr[float | None])
    assert grouped.raw.rows() == [(True, [120, 80], 200, 100.0), (False, [40], 40, 40.0)]


def test_field_sets_and_wide_batches_compose() -> None:
    df = Sale.DataFrame({"amount": [120, 80, 40]})
    amount = Sale.amount
    detail = amount.alias("detail")
    avg = amount.mean().alias("avg")
    large = (amount > 50).alias("large")
    outputs = (
        detail,
        avg,
        large,
        amount.count().alias("n"),
        amount.sum().alias("total"),
        amount.implode().alias("all"),
    )
    extra = (amount + 1).alias("extra")

    six = df.with_columns(*outputs)
    assert_type(six.col(detail), cb.Column[Literal["detail"], int])
    assert_type(six["all"], cb.Series[list[int]])
    assert_type(six.col("avg"), cb.Expr[float | None])
    seven = df.with_columns(*outputs, extra)
    assert_type(seven[Sale.amount], cb.Series[int])
    assert_type(seven["all"], cb.Series[list[int]])
    assert_type(seven.col(extra), cb.Column[Literal["extra"], int])
    assert seven.raw.select(six.raw.columns).equals(six.raw)

    combined = seven.with_columns(
        (seven.col(extra) * 2).alias("twice"),
        seven.col(avg).is_null().alias("missing"),
        seven.col(large).not_().alias("small"),
        seven.col("all").alias("copy"),
    )
    assert_type(combined["twice"], cb.Series[int])
    assert_type(combined.col("copy"), cb.Expr[list[int]])
    assert_type(combined["all"], cb.Series[list[int]])
    assert_type(combined.col(avg), cb.Column[Literal["avg"], float | None])
    assert combined.filter(lambda cols: cols("small"))["twice"].to_list() == [82]

    selected = df.select(*outputs, extra)
    assert_type(selected["large"], cb.Series[bool])
    assert_type(selected["extra"], cb.Series[int])
    assert selected.raw.drop("extra").equals(df.select(*outputs).raw)

    groups = df.group_by((amount > 50).alias("key"), maintain_order=True)
    grouped = groups.agg(*outputs, extra)
    assert_type(grouped["all"], cb.Series[list[int]])
    assert_type(grouped.col(detail), cb.Column[Literal["detail"], list[int]])
    assert_type(grouped["extra"], cb.Series[list[int]])
    assert grouped.raw.drop("extra").equals(groups.agg(*outputs).raw)


if __name__ == "__main__":
    test_package_declares_inline_types()
    test_query_helpers_are_private()
    test_installed_field_annotations()
    test_public_query_attributes()
    test_installed_drop_nulls()
    test_installed_query_types()
    test_installed_list_columns()
    test_named_expression_helpers()
    test_installed_model_types()
    test_bind_preserves_target_constraints()
    test_implicit_target_in_select_and_group_by()
    test_installed_predicates()
    test_installed_aggregations()
    test_expression_shapes_through_a_helper_and_projection()
    test_installed_group_by()
    test_small_projections_preserve_name_value_pairs()
    test_field_sets_preserve_each_stored_type()
    test_field_sets_and_wide_batches_compose()
