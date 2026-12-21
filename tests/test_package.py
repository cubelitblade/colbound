from importlib.resources import files
from typing import assert_type

import polars as pl

import colbound as cb


def test_package_declares_inline_types() -> None:
    assert files(cb).joinpath("py.typed").is_file()


def test_installed_query_types() -> None:
    units = cb.column("units", pl.Int64)
    orders = cb.from_polars(pl.DataFrame({"units": [1, 2]}), units)
    totals = orders.select((units * 0.5).alias("cost")).filter(lambda s: s["cost"] > 0.5)
    assert_type(totals["cost"].to_list(), list[float])
    assert totals["cost"].to_list() == [1.0]
    average = orders.select(units.mean().alias("average"))
    assert_type(average["average"].to_list(), list[float | None])
    assert average["average"].to_list() == [1.5]


@cb.generate
class Sale(cb.Schema):
    amount = cb.column(pl.Int64)


def test_installed_model_types() -> None:
    df = Sale.DataFrame({"amount": [120, 40]})
    assert_type(df[Sale.amount], cb.Series[int])
    taxed = df.filter(Sale.amount > 50).with_columns((Sale.amount * 0.1).alias("tax"))
    assert_type(taxed[Sale.amount], cb.Series[int])
    assert_type(taxed["tax"], cb.Series[float])
    assert taxed["tax"].to_list() == [12.0]


if __name__ == "__main__":
    test_package_declares_inline_types()
    test_installed_query_types()
    test_installed_model_types()
