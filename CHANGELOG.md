# Changelog

This file tracks notable changes to Colbound using the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.
Dates for `.dev` versions indicate when each milestone was completed and verified.
Public releases use their release dates.

## Unreleased

### Added

- `Expr.cast()` converts scalar values to a Polars data type. By default, invalid values raise an error when
  the query runs. Use `strict=False` to turn them into nulls.
- `Expr.fill_null()` replaces nulls with a scalar of the same Python type and leaves `NaN` values unchanged.

## 0.1.0.dev5 - 2026-12-23

### Added

- Declare fields with `cb.Field[T]` or shorthand types such as `cb.Int64` and query them without generating stubs.
- `.to()` now accepts non-nullable values for compatible nullable fields. It checks nullability separately for
  the list and its elements.

### Changed

- Type inference now preserves the association between column names and value types when you select multiple
  columns or aggregate by group.

### Fixed

- For nullable Boolean columns, the inferred return type of `all()` and `any()` now includes `None` when
  the value of `ignore_nulls` is known only at runtime.

## 0.1.0.dev4 - 2026-12-23

### Added

- `Rows` and `Scalar` distinguish row expressions from reductions.
- Colbound now supports single-level lists with nullable elements.
- `agg()` can collect individual values into a list for each group alongside scalar aggregates.
  You can also call `implode()` to collect a list explicitly.

### Changed

- The result frame now determines the type of a saved column. The same expression can produce a single value
  per row in a projection and a list per group in an aggregation.

### Removed

- Removed `Named.ref`. To read a saved result, replace `tax.ref` with `taxed.col(tax)`, where `taxed` is the frame
  that stores the column.

## 0.1.0.dev3 - 2026-12-22

### Added

- Compute summaries in `select()` and aggregate by one or more keys with `group_by().agg()`.
- Look up columns with `col("name")` in a filter callback.

## 0.1.0.dev2 - 2026-12-22

### Added

- Added more arithmetic and comparison operators, Boolean operations, and support for nullable filter predicates.
  Combine conditions with `&`, `|`, and `~`.

### Changed

- `eq()` now propagates nulls. Use `eq_missing()` to keep the previous behavior when comparing nulls.

### Fixed

- Fixed type inference to distinguish Booleans, integers, and their nullable variants.

## 0.1.0.dev1 - 2026-12-22

### Added

- Declare a model with `cb.Schema`, build a frame from a mapping, or validate an existing Polars DataFrame.
- Use `@cb.generate` and `colbound.stubgen` to generate type stubs for code that imports the model.
- Filtering and adding columns preserve the input model. After a projection, Colbound infers the result type
  from the selected fields.

## 0.1.0.dev0 - 2026-12-21

### Added

- Declare typed columns with `cb.column()` and validate an existing Polars DataFrame with `cb.from_polars()`.
- Filter rows, select columns, and add computed columns with inferred result types.
- Name expressions with `.alias()` or bind them to declared columns with `.to()`.
  The original `Named.ref` API let you read a saved value without recomputing it.
