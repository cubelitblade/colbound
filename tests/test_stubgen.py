import subprocess
import sys
from pathlib import Path

import pytest

from colbound.stubgen import generate

MODELS = """
from typing import Annotated

import colbound as cb
import polars as pl

@cb.generate
class Sale(cb.Schema):
    shop: str
    units: int
    price: Annotated[float | None, pl.Float32]
    enabled: bool

@cb.generate
class Store(cb.Schema):
    shop = pl.String

@cb.generate
class Stock(cb.Schema):
    units: int
    reserved: int | None
    available: bool
    pending: bool | None

@cb.generate
class Flags(cb.Schema):
    left: bool | None
    right: bool | None

Rates = cb.generate(cb.Schema({"tax rate": pl.Float32, "code": str | None}))

@cb.generate
class Parcel(cb.Schema):
    labels: list[str]
    weights: Annotated[list[float | None], pl.List(pl.Float32)]
    counts: list[int] | None
    flags: list[bool | None] | None

Tags = cb.generate(cb.Schema({"tag ids": list[int | None], "labels": pl.List(pl.String)}))
"""

QUERY = """
from typing import assert_type

import colbound as cb
import polars as pl
from models import Flags, Parcel, Rates, Sale, Stock, Store, Tags

df = Sale.DataFrame({"shop": ["A"], "units": [2], "price": [None], "enabled": [True]})
assert_type(df.col("units"), cb.Expr[int])
assert_type(df["price"].to_list(), list[float | None])
converted = df.select(Sale.units.cast(pl.Float32).to(Sale.price))
assert_type(converted["price"], cb.Series[float | None])
assert converted["price"].to_list() == [2.0]
filled = df.select(Sale.price.fill_null(0.0).alias("price"), Sale.price.mean().fill_null(0.0).alias("avg"))
assert_type(filled["price"], cb.Series[float])
assert_type(filled["avg"], cb.Series[float])
assert filled.raw.rows() == [(0.0, 0.0)]
subtotal = df.select((Sale.units * Sale.price).alias("subtotal"))
assert_type(subtotal["subtotal"].to_list(), list[float | None])
assert subtotal["subtotal"].to_list() == [None]
assert_type(1 / Sale.price, cb.Expr[float | None])
taxed = df.filter(Sale.enabled).with_columns((Sale.units * 0.1).alias("tax"))
assert_type(taxed["tax"].to_list(), list[float])
assert taxed["tax"].to_list() == [0.2]
only = taxed.select(Sale.shop)
assert_type(only.col("shop"), cb.Expr[str])
rates = Rates.DataFrame({"tax rate": [0.5], "code": [None]})
assert_type(rates.select(Rates["tax rate"])["tax rate"].to_list(), list[float])
assert_type(rates.col("code"), cb.Expr[str | None])
renamed = rates.select(Rates["code"].alias("label"))
assert_type(renamed["label"].to_list(), list[str | None])
assert renamed["label"].to_list() == [None]
avg = rates.select(Rates["tax rate"].mean().alias("average"))
assert avg.raw.dtypes == [pl.Float32]
native = Sale.DataFrame(df.raw.cast({"units": pl.Int32}))
doubled = native.select((Sale.units * 2).alias("double"))
assert doubled.raw.dtypes == [pl.Int32]
assert doubled["double"].to_list() == [4]
stock = Stock.DataFrame({"units": [2], "reserved": [None], "available": [True], "pending": [None]})
assert_type(Stock.units + Stock.reserved, cb.Expr[int | None])
flags = stock.select(Stock.available, Stock.pending)
assert_type(flags.col("available"), cb.Expr[bool])
assert_type(flags["pending"], cb.Series[bool | None])
mixed = stock.select(Stock.units, Stock.reserved, Stock.available, Stock.pending)
assert_type(mixed["units"], cb.Series[int])
assert_type(mixed.col("reserved"), cb.Expr[int | None])
assert_type(mixed["available"], cb.Series[bool])
assert_type(mixed.col("pending"), cb.Expr[bool | None])
expanded = mixed.with_columns(
    Stock.units.alias("a"), Stock.reserved.alias("b"), Stock.available.alias("c"), Stock.pending.alias("d")
)
assert_type(expanded.col("a"), cb.Expr[int])
assert_type(expanded["reserved"], cb.Series[int | None])
unknown = Stock.pending
assert_type(unknown == Stock.available, cb.Expr[bool | None])
assert_type(Stock.units != Stock.reserved, cb.Expr[bool | None])
assert_type(Stock.reserved.ge(Stock.units), cb.Expr[bool | None])
assert_type(Stock.reserved.lt(1), cb.Expr[bool | None])
assert_type(unknown.eq_missing(None), cb.Expr[bool])
assert_type(unknown.ne_missing(Stock.available), cb.Expr[bool])
assert_type(Rates["code"] == "A", cb.Expr[bool | None])
assert_type(Rates["code"].ne_missing("A"), cb.Expr[bool])
assert stock.filter(unknown).raw.is_empty()
assert stock.filter(lambda c: c["pending"] == c["available"]).raw.is_empty()
assert stock.filter(unknown.is_null()).raw.equals(stock.raw)
assert stock.filter(unknown.is_not_null()).raw.is_empty()
comparison = stock.select(
    (unknown == Stock.pending).alias("equal"),
    unknown.eq_missing(Stock.pending).alias("same"),
    unknown.ne_missing(Stock.available).alias("different"),
)
assert_type(comparison["equal"], cb.Series[bool | None])
assert_type(comparison["same"], cb.Series[bool])
assert comparison.raw.row(0) == (None, True, True)
flags_df = Flags.DataFrame({
    "left": [True, True, True, False, False, False, None, None, None],
    "right": [True, False, None] * 3,
})
left, right = Flags.left, Flags.right
both = left & right
either = left | right
assert_type(both, cb.Expr[bool | None])
assert_type(either, cb.Expr[bool | None])
assert_type(left.not_(), cb.Expr[bool | None])
logic = flags_df.select(both.alias("both"), either.alias("either"), (~left).alias("negated"))
assert_type(logic["both"], cb.Series[bool | None])
assert logic["both"].to_list() == [True, False, None, False, False, False, None, False, None]
assert logic["either"].to_list() == [True, True, True, True, False, None, True, None, None]
assert logic["negated"].to_list() == [False, False, False, True, True, True, None, None, None]
assert flags_df.filter(lambda c: c["left"] | c["right"]).raw.height == 5
assert flags_df.filter(False & left).raw.is_empty()
assert flags_df.filter(right | True).raw.height == 9
"""

AGGREGATES = """
price = Sale.price
assert_type(price.sum(), cb.Expr[float, cb.Scalar])
assert_type(price.mean(), cb.Expr[float | None, cb.Scalar])
assert_type(Stock.reserved.sum(), cb.Expr[int, cb.Scalar])
assert_type(Stock.reserved.min(), cb.Expr[int | None, cb.Scalar])
assert_type(Rates["code"].max(), cb.Expr[str | None, cb.Scalar])
totals = df.select(
    price.len().alias("rows"),
    price.count().alias("present"),
    price.sum().alias("total"),
    price.mean().alias("average"),
    price.min().alias("low"),
    price.max().alias("high"),
)
assert totals.raw.row(0) == (1, 0, 0.0, None, None, None)
assert totals.raw.dtypes == [pl.UInt32, pl.UInt32, pl.Float32, pl.Float32, pl.Float32, pl.Float32]
assert_type(totals["total"], cb.Series[float])
assert_type(totals["low"], cb.Series[float | None])
assert_type(left.sum(), cb.Expr[int, cb.Scalar])
assert_type(left.mean(), cb.Expr[float | None, cb.Scalar])
assert_type(left.all(), cb.Expr[bool, cb.Scalar])
assert_type(left.any(ignore_nulls=True), cb.Expr[bool, cb.Scalar])
assert_type(left.all(ignore_nulls=False), cb.Expr[bool | None, cb.Scalar])
assert_type(left.any(ignore_nulls=False), cb.Expr[bool | None, cb.Scalar])
for value in (True, False, None):
    sample = Flags.DataFrame({"left": [value, None], "right": [None, None]})
    reduced = sample.select(
        left.all().alias("all_known"),
        left.any().alias("any_known"),
        left.all(ignore_nulls=False).alias("all_strict"),
        left.any(ignore_nulls=False).alias("any_strict"),
    )
    assert_type(reduced["all_known"], cb.Series[bool])
    assert_type(reduced["any_strict"], cb.Series[bool | None])
    assert reduced.raw.row(0) == (
        value is not False, value is True, False if value is False else None, True if value is True else None
    )
"""

GROUPED = """
sales = Sale.DataFrame({
    "shop": ["B", "A", "B"], "units": [1, 3, 2], "price": [1.5, None, 2.5], "enabled": [True, False, True],
})
groups = sales.group_by(Sale.shop, maintain_order=True)
shops = groups.agg()
assert_type(shops["shop"], cb.Series[str])
assert shops["shop"].to_list() == ["B", "A"]
summary = groups.agg(
    Sale.price.mean().alias("avg"), Sale.units.sum().alias("total"),
    Sale.price.count().alias("known"), Sale.price.len().alias("rows"),
)
assert_type(summary["shop"], cb.Series[str])
assert_type(summary.col("avg"), cb.Expr[float | None])
assert_type(summary["total"], cb.Series[int])
assert summary.raw.rows() == [("B", 2.0, 3, 2, 2), ("A", None, 3, 0, 1)]
price_target = Sale.price.to(Sale.price)
by_price = groups.agg(price_target)
assert_type(by_price.col(price_target).is_not_null(), cb.Expr[bool])
assert_type(by_price.select(by_price.col(price_target))["price"], cb.Series[list[float | None]])
assert by_price["price"].to_list() == [[1.5, 2.5], [None]]
detail = Sale.price.alias("detail")
explicit = Sale.price.implode().alias("explicit")
assert_type(Sale.price.implode(), cb.Expr[list[float | None], cb.Scalar])
collected = groups.agg(detail, explicit, Sale.price.sum().alias("sum"), Sale.enabled.alias("flags"))
assert_type(collected["detail"], cb.Series[list[float | None]])
assert_type(collected["explicit"], cb.Series[list[float | None]])
assert_type(collected["flags"], cb.Series[list[bool]])
assert_type(collected["sum"], cb.Series[float])
assert collected["detail"].to_list() == collected["explicit"].to_list() == [[1.5, 2.5], [None]]
assert collected.select(collected.col(detail))["detail"].to_list() == [[1.5, 2.5], [None]]
assert sales.select(explicit)["explicit"].to_list() == [[1.5, None, 2.5]]
empty = Sale.DataFrame(sales.raw.head(0))
assert empty.select(explicit)["explicit"].to_list() == [[]]
assert empty.group_by(Sale.shop).agg(detail, explicit).raw.schema == pl.Schema({
    "shop": pl.String, "detail": pl.List(pl.Float32), "explicit": pl.List(pl.Float32),
})
assert empty.group_by(Sale.shop).agg(detail).raw.is_empty()

assert summary.filter(lambda c: c["avg"].is_null())["shop"].to_list() == ["A"]
known = summary.filter(lambda col: assert_type(col("avg"), cb.Expr[float | None]).is_not_null())
assert known["shop"].to_list() == ["B"]
by_flag = flags_df.group_by(Flags.left, maintain_order=True).agg(
    Flags.right.all(ignore_nulls=False).alias("all_right"),
    Flags.right.any(ignore_nulls=False).alias("any_right"),
)
assert_type(by_flag["left"], cb.Series[bool | None])
assert_type(by_flag["any_right"], cb.Series[bool | None])
assert by_flag.raw.rows() == [(True, False, True), (False, False, True), (None, False, True)]
"""

LISTS = """
parcels = Parcel.DataFrame({
    "labels": [["A"], []], "weights": [[1.5, None], []], "counts": [None, [2]], "flags": [[None], None]
})
assert_type(parcels["labels"].to_list(), list[list[str]])
assert_type(parcels[Parcel.weights], cb.Series[list[float | None]])
assert_type(parcels.col("counts"), cb.Expr[list[int] | None])
assert_type(parcels["flags"].to_list(), list[list[bool | None] | None])
assert parcels["flags"].to_list() == [[None], None]
counts = Parcel.counts.alias("quantities")
details = parcels.select(Parcel.labels, Parcel.weights, counts, Parcel.flags, Parcel.flags.count().alias("n"))
assert_type(details["n"], cb.Series[int])
assert_type(details.col("flags"), cb.Expr[list[bool | None] | None])
assert_type(details["weights"], cb.Series[list[float | None]])
assert_type(details["quantities"], cb.Series[list[int] | None])
present = details.filter(lambda col: col(counts).is_not_null())
assert present["quantities"].to_list() == [[2]]
assert_type(present.select(present.col(counts))["quantities"], cb.Series[list[int] | None])
tags = Tags.DataFrame({"tag ids": [[1, None]], "labels": [["A"]]})
assert_type(tags.col("tag ids"), cb.Expr[list[int | None]])
assert_type(tags.select(Tags["labels"])["labels"], cb.Series[list[str]])
assert tags["tag ids"].to_list() == [[1, None]]
"""

RUNTIME_ONLY = """
for source, replacement, message in [
    (Sale.units, 0.5, "expected int, got float"),
    (Sale.enabled, 1, "expected bool, got int"),
    (Sale.shop, 0, "expected str, got int"),
    (Stock.reserved, None, "expected int, got NoneType"),
    (Stock.reserved, Stock.units, "expected int, got"),
    (Parcel.counts, [], "list expressions"),
]:
    try:
        source.fill_null(replacement)
    except TypeError as exc:
        assert message in str(exc)
    else:
        raise AssertionError("Invalid fill accepted")
for source, dtype, message in [
    (Sale.shop, pl.Boolean, "String to Boolean"),
    (Sale.shop, pl.Boolean(), "String to Boolean"),
    (Parcel.counts, pl.Int64, "list expressions"),
    (Sale.units, pl.List(pl.Int64), "Polars scalar dtype"),
    (Sale.units, pl.Date, "Polars scalar dtype"),
    (Sale.shop, bool, "Polars scalar dtype"),
    (Sale.units, float, "Polars scalar dtype"),
]:
    try:
        source.cast(dtype, strict=False)
    except TypeError as exc:
        assert message in str(exc)
    else:
        raise AssertionError("Unsupported cast accepted")
for source, target in [
    (Stock.reserved, Stock.units),
    (Stock.available, Stock.reserved),
    (Stock.units, Sale.price),
    (Parcel.counts, Tags["tag ids"]),
    (Tags["tag ids"], Parcel.counts),
    (Stock.units.to(Stock.reserved).expr, Stock.units),
]:
    try:
        source.to(target)
    except TypeError as exc:
        assert "Incompatible output" in str(exc)
    else:
        raise AssertionError("Incompatible output accepted")
try:
    parcels.group_by(Parcel.labels).agg(Parcel.weights.alias("nested"))
except TypeError as exc:
    assert "nested list" in str(exc)
else:
    raise AssertionError("Nested list accepted")
try:
    Parcel.weights.implode()
except TypeError as exc:
    assert "Nested lists" in str(exc)
else:
    raise AssertionError("Nested implode accepted")
try:
    df.select(Store.shop)
except ValueError:
    pass
else:
    raise AssertionError("Unrelated column accepted")
"""


def test_stub_consumer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("models.py").write_text(MODELS, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "colbound.stubgen", "models"], check=True)
    generate("models", check=True)
    query = Path("query.py")
    valid = QUERY + AGGREGATES + GROUPED + LISTS
    query.write_text(valid + RUNTIME_ONLY, encoding="utf-8")
    subprocess.run([sys.executable, query], check=True)
    errors = [
        'df.col("tax")',
        "Sale.units.fill_null(0.5)",
        "Sale.enabled.fill_null(1)",
        "Sale.shop.fill_null(0)",
        "Stock.reserved.fill_null(None)",
        "Stock.reserved.fill_null(Stock.units)",
        "Parcel.counts.fill_null([])",
        "Sale.shop.cast(pl.Boolean)",
        "Sale.shop.cast(pl.Boolean(), strict=False)",
        "Sale.shop.cast(bool)",
        "Sale.units.cast(float)",
        "Sale.units.cast(pl.Date)",
        "Sale.units.cast(pl.List(pl.Int64))",
        "Parcel.counts.cast(pl.Int64)",
        "Sale.units.cast(pl.Int8, strict=False).to(Sale.units)",
        "Sale.price.cast(pl.Int64).to(Sale.units)",
        "Sale.units.cast(pl.Float32).to(Sale.units)",
        'details["counts"]',
        'expanded.col("typo")',
        'expanded["typo"]',
        'tags.col("missing")',
        'parcels.col("weights").sum()',
        "Parcel.counts.mean()",
        "Parcel.labels + 1",
        'Tags.DataFrame({"tag ids": [["A"]], "labels": [["A"]]})',
        'Tags.DataFrame({"tag ids": [[1]], "labels": [[None]]})',
        'invalid_list: cb.Expr[list[int]] = details.col("quantities")',
        'invalid_item: cb.Series[list[float]] = details["weights"]',
        'details.col(counts).to(Tags["tag ids"])',
        'Tags["tag ids"].to(Parcel.counts)',
        "Stock.available.to(Stock.reserved)",
        "Stock.units.to(Sale.price)",
        'only.col("units")',
        "Sale.missing",
        "df.select(Store.shop)",
        "df.select(Sale.units, Sale.price, Sale.enabled, Store.shop)",
        'df.with_columns(Sale.units.alias("a"), Sale.price.alias("b"), Sale.enabled.alias("c"), Store.shop)',
        "df.select(Sale.units, Sale.price, Sale.enabled, 1)",
        'mixed.col("missing")',
        "Sale.shop * 3",
        "Sale.units + Sale.shop",
        "Sale.price / Sale.enabled",
        'Store.DataFrame({"shop": [1]})',
        "Store.DataFrame({})",
        'Rates["missing"]',
        'integer: cb.Expr[int] = stock.col("available")',
        'real: cb.Expr[float] = stock.col("units")',
        'optional: cb.Expr[int | None] = stock.col("units")',
        'Sale.units.eq("A")',
        "Sale.shop.ne_missing(Sale.units)",
        "Sale.price > Sale.shop",
        "stock.filter(Stock.reserved)",
        "Stock.available & Stock.units",
        "Stock.units | Stock.pending",
        "1 & Sale.enabled",
        "~Sale.shop",
        "Flags.left | None",
        "Sale.shop.sum()",
        "Sale.shop.mean()",
        "Sale.units.all()",
        "Sale.price.any()",
        "Flags.left.all(False)",
        "wrong_total: cb.Expr[float, cb.Scalar] = Flags.left.sum()",
        "wrong_flag: cb.Expr[bool, cb.Scalar] = Flags.right.any(ignore_nulls=False)",
        "row_as_scalar: cb.Expr[int, cb.Scalar] = Sale.units + 1",
        "scalar_as_row: cb.Expr[int] = Sale.units.sum()",
        "mixed_as_scalar: cb.Expr[int, cb.Scalar] = Sale.units + Sale.units.sum()",
        'stored_as_scalar: cb.Expr[int, cb.Scalar] = summary.col("total")',
        "sales.group_by()",
        "sales.group_by(Store.shop)",
        "groups.agg(Sale.units)",
        "groups.agg(detail, explicit, Sale.units)",
        "groups.agg(detail, explicit, 1)",
        'groups.agg(detail, explicit, Parcel.weights.alias("nested"))',
        'collected.col("typo")',
        'collected.col(Sale.units.alias("missing"))',
        'collected.col("detail").mean()',
        "collected.col(detail).sum()",
        'collected.col("flags").any()',
        'parcels.group_by(Parcel.labels).agg(Parcel.weights.alias("nested"))',
        "Parcel.weights.implode()",
        'wrong_detail: cb.Series[float | None] = collected["detail"]',
        'wrong_explicit: cb.Series[list[list[float | None]]] = collected["explicit"]',
        "groups.agg(Sale.price.mean())",
        'summary["units"]',
        'summary.col("typo")',
        'summary.filter(lambda col: col("typo") > 0)',
        'summary.filter(lambda col: col("units") > 0)',
        "summary[Sale.enabled]",
        'shops["total"]',
    ]
    _check_types(query, valid, errors)


def _check_types(query: Path, valid: str, errors: list[str]) -> None:
    query.write_text(valid, encoding="utf-8")
    checker = [
        sys.executable,
        "-m",
        "ty",
        "check",
        "--python",
        sys.executable,
        "--output-format",
        "concise",
        "query.py",
    ]
    subprocess.run(checker, check=True)
    query.write_text(valid + "\n".join(errors), encoding="utf-8")
    result = subprocess.run(checker, capture_output=True, text=True, check=False)
    assert result.returncode == 1
    for line, _ in enumerate(errors, start=len(valid.splitlines()) + 1):
        assert f"query.py:{line}:" in result.stdout, result.stdout


def test_check_stale_types_and_protect_handwritten_stubs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = Path("models.py")
    model.write_text(MODELS, encoding="utf-8")
    generate("models")
    stub = model.with_suffix(".pyi")
    first = stub.read_bytes()
    model.write_text(MODELS.replace("units", "count"), encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        generate("models", check=True)
    assert stub.read_bytes() == first
    generate("models")
    assert stub.read_bytes() != first
    stub.write_text("class Example: ...", encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        generate("models")
    assert stub.read_text(encoding="utf-8") == "class Example: ..."


DESCRIPTORS = """
import colbound as cb
import polars as pl

@cb.generate
class Sale(cb.Schema):
    shop = cb.column(pl.String)
    amount = cb.column(pl.Int64)
    quantity = cb.column(pl.Int64)

@cb.generate
class Other(cb.Schema):
    amount = cb.column(pl.Int64)

@cb.generate
class Invoice(cb.Schema):
    amount: cb.Int64
    note: cb.Field[str | None]

@cb.generate
class Summary(cb.Schema):
    units: cb.Field[int | None]
    counts: cb.Field[list[int] | None]
    items: cb.Field[list[int | None]]
    optional: cb.Field[list[int | None] | None]
"""

BASIC = """
from typing import Literal, assert_type
import colbound as cb
from models import Invoice, Sale, Other, Summary

invoice = Invoice.DataFrame({"amount": [120], "note": [None]})
assert_type(invoice[Invoice.amount], cb.Series[int])
assert_type(invoice[Invoice.note], cb.Series[str | None])
assert invoice[Invoice.note].to_list() == [None]

data = {"shop": ["a"], "amount": [120], "quantity": [2]}
df = Sale.DataFrame(data)
units = Sale.quantity.to(Summary.units)
assert_type(units.expr, cb.Expr[int | None])
counts = Sale.quantity.implode().to(Summary.counts)
items = Sale.quantity.implode().to(Summary.items)
optional = Sale.quantity.implode().to(Summary.optional)
assert_type(counts.expr, cb.Expr[list[int] | None, cb.Scalar])
assert_type(items.expr, cb.Expr[list[int | None], cb.Scalar])
assert_type(optional.expr, cb.Expr[list[int | None] | None, cb.Scalar])
lists = df.select(counts, items, optional)
assert lists.raw.rows() == [([2], [2], [2])]
assert lists.select(lists.col(counts).to(Summary.optional)).raw.rows() == [([2],)]
by_shop = df.group_by(Sale.shop).agg(units)
assert by_shop.raw.rows() == [("a", [2])]
assert_type(df[Sale.amount], cb.Series[int])
assert_type(df.filter(Sale.quantity > 0)[Sale.shop], cb.Series[str])
taxed = df.with_columns((Sale.amount * 0.1).alias("tax"))
assert_type(taxed[Sale.amount], cb.Series[int])
assert_type(taxed["tax"], cb.Series[float])
only = df.select(Sale.amount)
detail = Sale.quantity.to(Sale.quantity)
subtotal = Sale.amount.sum().to(Sale.amount)
grouped = df.group_by(Sale.shop).agg(detail, subtotal)
assert_type(grouped.col(subtotal).sum(), cb.Expr[int, cb.Scalar])
assert grouped.select(grouped.col(detail), grouped.col(subtotal)).raw.rows() == [([2], 120)]
mixed = df.select(Sale.amount, (Sale.quantity * 2).alias("boxes"))
assert_type(mixed["boxes"], cb.Series[int])
tax = (Sale.amount * 0.1).alias("tax")
boxes = (Sale.quantity * 2).alias("boxes")
fee = (Sale.amount * 0.5).alias("fee")
total = (Sale.amount * 2).alias("total")
pair = df.with_columns(tax, boxes)
four = pair.with_columns(fee, total)
batch = df.select(tax, boxes, fee, total)
assert_type(four["tax"], cb.Series[float])
assert_type(four.col("total"), cb.Expr[int])
assert_type(batch["boxes"], cb.Series[int])
assert_type(batch.col("fee"), cb.Expr[float])
assert_type(batch.col(tax), cb.Column[Literal["tax"], float])
tax_only = batch.select(batch.col(tax))
assert_type(tax_only["tax"], cb.Series[float])
assert tax_only.filter(lambda col: col(tax) > 10).raw.rows() == [(12.0,)]
assert four.filter(lambda c: c["boxes"] > 0)["total"].to_list() == [240]
assert batch.raw.row(0) == (12.0, 4, 60.0, 240)
assert taxed["tax"].to_list() == [12.0]
"""

ENHANCED = """
assert_type(by_shop["units"], cb.Series[list[int | None]])
assert_type(lists["counts"], cb.Series[list[int] | None])
assert_type(lists["items"], cb.Series[list[int | None]])
assert_type(lists["optional"], cb.Series[list[int | None] | None])
assert_type(invoice["amount"], cb.Series[int])
assert_type(invoice.col("note"), cb.Expr[str | None])
assert_type(invoice.select(Invoice.note)["note"], cb.Series[str | None])
assert_type(grouped.col(detail), cb.Column[Literal["quantity"], list[int]])
assert_type(grouped.col(subtotal), cb.Column[Literal["amount"], int])
assert_type(df.col("quantity"), cb.Expr[int])
assert_type(taxed["amount"], cb.Series[int])
assert_type(only["amount"], cb.Series[int])
assert_type(mixed["amount"], cb.Series[int])
assert only["amount"].to_list() == [120]
"""


def test_opt_in_enhances_existing_queries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = Path("models.py")
    model.write_text(DESCRIPTORS, encoding="utf-8")
    query = Path("query.py")
    invalid = [
        "units.expr.to(Sale.quantity)",
        "Summary.units.to(Sale.quantity)",
        "Summary.counts.to(Summary.items)",
        "Summary.items.to(Summary.counts)",
        "invoice[Sale.amount]",
        'invoice["missing"]',
        "df[Other.amount]",
        "grouped.col(detail).sum()",
        "grouped.col(detail).implode()",
        'grouped.col("typo")',
        "grouped.filter(lambda col: col(detail) > 1)",
        "only.col(detail)",
        "df.select(Other.amount)",
        "df.with_columns(tax, Other.amount)",
        "df.select(tax, Other.amount, boxes)",
        "df.with_columns(tax, boxes, 12)",
        'pair["fee"]',
        "pair.col(fee)",
        "tax_only.col(fee)",
        'tax_only["fee"]',
        "tax_only.filter(lambda col: col(fee) > 0)",
        "tax.ref",
        'four.col("missing")',
        "batch[Sale.amount]",
        'df.col("tax")',
        'only["quantity"]',
        'only["typo"]',
        'mixed["quantity"]',
    ]
    _check_types(query, BASIC, [*invalid, 'df.col("quantity")', 'only["amount"]', 'invoice["amount"]'])
    query.write_text(BASIC + ENHANCED, encoding="utf-8")
    subprocess.run([sys.executable, query], check=True)
    generate("models")
    assert model.read_text(encoding="utf-8") == DESCRIPTORS
    subprocess.run([sys.executable, query], check=True)
    _check_types(query, BASIC + ENHANCED, invalid)


def test_wide_projection_and_chained_lookups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("models.py").write_text(DESCRIPTORS, encoding="utf-8")
    # A union of 65 distinct output types can widen to Any in Pyright.
    outputs = ", ".join(f'(Sale.amount * {2 if i % 2 == 0 else 0.5}).alias("n{i}")' for i in range(100))
    valid = (
        BASIC
        + f"""
wide = taxed.with_columns({outputs})
assert_type(wide["n0"], cb.Series[int])
assert_type(wide.col("n49"), cb.Expr[float])
assert_type(wide["n99"], cb.Series[float])
assert_type(wide[Sale.amount], cb.Series[int])
filtered = wide.filter(lambda c: c["n99"] > 0)
assert_type(filtered["tax"], cb.Series[float])
derived = filtered.with_columns((filtered.col("n0") * 2).alias("double"))
assert_type(derived["double"], cb.Series[int])
assert derived["double"].to_list() == [480]
projected = df.select({outputs})
assert_type(projected["n98"], cb.Series[int])
assert_type(projected.col("n99"), cb.Expr[float])
assert projected["n99"].to_list() == [60.0]
"""
    )
    invalid = [
        'wide["n100"]',
        'wide.col("double")',
        'wide.filter(lambda c: c["typo"] > 0)',
        "derived[Other.amount]",
        "projected[Sale.amount]",
        'projected.col("amount")',
    ]
    query = Path("query.py")
    query.write_text(valid, encoding="utf-8")
    subprocess.run([sys.executable, query], check=True)
    _check_types(query, valid, invalid)
    generate("models")
    _check_types(query, valid + ENHANCED, invalid)


@pytest.mark.parametrize(
    "extra",
    [
        "class Stock(cb.Schema):\n    n = cb.column(pl.Int64)",
        "def double(n): return n*2",
        "COUNT = 1",
        'from math import pi\n__all__ = ["Sale", "Other", "pi"]',
        "    def helper(self): return 42",
    ],
)
def test_protect_unmarked_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: str) -> None:
    monkeypatch.chdir(tmp_path)
    model = Path("models.py")
    model.write_text(DESCRIPTORS + extra, encoding="utf-8")
    with pytest.raises(ValueError, match="would hide"):
        generate("models")
    assert not model.with_suffix(".pyi").exists()


def test_unmarked_schemas_are_not_generated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = Path("models.py")
    model.write_text(DESCRIPTORS.replace("@cb.generate", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="marked"):
        generate("models")
    assert not model.with_suffix(".pyi").exists()
