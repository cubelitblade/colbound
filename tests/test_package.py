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


if __name__ == "__main__":
    test_package_declares_inline_types()
    test_installed_query_types()
