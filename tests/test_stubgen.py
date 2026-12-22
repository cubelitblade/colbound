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
"""

QUERY = """
from typing import assert_type

import colbound as cb
import polars as pl
from models import Flags, Rates, Sale, Stock, Store

df = Sale.DataFrame({"shop": ["A"], "units": [2], "price": [None], "enabled": [True]})
assert_type(df.col("units"), cb.Expr[int])
assert_type(df["price"].to_list(), list[float | None])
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

RUNTIME_ONLY = """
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
    query.write_text(QUERY + RUNTIME_ONLY, encoding="utf-8")
    subprocess.run([sys.executable, query], check=True)
    errors = [
        'df.col("tax")',
        'only.col("units")',
        "Sale.missing",
        "df.select(Store.shop)",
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
    ]
    _check_types(query, QUERY, errors)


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
"""

BASIC = """
from typing import assert_type
import colbound as cb
from models import Sale, Other

data = {"shop": ["a"], "amount": [120], "quantity": [2]}
df = Sale.DataFrame(data)
assert_type(df[Sale.amount], cb.Series[int])
assert_type(df.filter(Sale.quantity > 0)[Sale.shop], cb.Series[str])
taxed = df.with_columns((Sale.amount * 0.1).alias("tax"))
assert_type(taxed[Sale.amount], cb.Series[int])
assert_type(taxed["tax"], cb.Series[float])
only = df.select(Sale.amount)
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
assert four.filter(lambda c: c["boxes"] > 0)["total"].to_list() == [240]
assert batch.raw.row(0) == (12.0, 4, 60.0, 240)
assert taxed["tax"].to_list() == [12.0]
"""

ENHANCED = """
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
        "df[Other.amount]",
        "df.select(Other.amount)",
        "df.with_columns(tax, Other.amount)",
        "df.select(tax, Other.amount, boxes)",
        "df.with_columns(tax, boxes, 12)",
        'pair["fee"]',
        'four.col("missing")',
        "batch[Sale.amount]",
        'df.col("tax")',
        'only["quantity"]',
        'only["typo"]',
        'mixed["quantity"]',
    ]
    _check_types(query, BASIC, [*invalid, 'df.col("quantity")', 'only["amount"]'])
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
