"""Generate sibling .pyi files for marked Colbound schemas in a trusted local project."""

import argparse
import ast
from keyword import iskeyword
from pathlib import Path
from runpy import run_path
from typing import TYPE_CHECKING

from ._discovery import STUB_HEADER, check_exports, check_mixed_module, discover, resolve_source
from .expressions import Descriptor
from .schema import Schema

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .expressions import Field

# Same order as the type parameters of Frame.
_GROUPS = ("str", "int", "float", "float | None", "str | None", "int | None", "bool", "bool | None")


def _value(field: Field) -> str:
    return field.value_type.__name__ + (" | None" if field.nullable else "")


def _names(fields: tuple[Field, ...]) -> str:
    groups = []
    for kind in _GROUPS:
        names = [repr(field.name) for field in fields if _value(field) == kind]
        groups.append(f"_t.Literal[{', '.join(names)}]" if names else "_t.Never")
    return ",\n        ".join(groups)


def _inputs(name: str, fields: tuple[Field, ...]) -> list[str]:
    if all(f.name.isidentifier() and not iskeyword(f.name) for f in fields):
        return [f"class {name}(_t.TypedDict):", *[f"    {f.name}: _abc.Sequence[{_value(f)}]" for f in fields]]
    return [
        f"{name} = _t.TypedDict({name!r}, {{",
        *[f"    {f.name!r}: _abc.Sequence[{_value(f)}]," for f in fields],
        "})",
    ]


def _model(name: str, model: type[Schema] | Schema) -> list[str]:
    fields = model.__colbound_fields__
    members = {key for key in vars(model) if not key.startswith("_")}
    extra = members.difference(field.name for field in fields)
    if extra:
        raise ValueError(f"Stub would hide members of {name}: {', '.join(sorted(extra))}")
    mapping = isinstance(model, Schema)
    # Descriptor users can already pass ordinary mapping variables before generation.
    descriptors = any(isinstance(value, Descriptor) for value in vars(model).values())
    inputs = "_abc.Mapping[str, _abc.Sequence[object]]" if descriptors else f"_{name}Input"
    owner = "None" if mapping else name
    lines = [
        "",
        *([] if descriptors else [*_inputs(inputs, fields), ""]),
        f"class _{name}Factory(_t.Protocol):",
        f"    def __call__(self, data: _PolarsFrame | {inputs}) -> _cb.Frame[",
        f"        {_names(fields)},",
        f"        {owner},",
        "    ]: ...",
        "",
        f"class {'_' if mapping else ''}{name}:",
        f"    DataFrame: _t.ClassVar[_{name}Factory]",
    ]
    for field in fields:
        key = f"_t.Literal[{field.name!r}]"
        if mapping:
            if len(fields) > 1:
                lines.append("    @_t.overload")
            lines.append(f"    def __getitem__(self, name: {key}, /) -> _cb.Column[{key}, {_value(field)}]: ...")
        else:
            lines.append(f"    {field.name}: _t.ClassVar[_BoundColumn[{name}, {_value(field)}, {key}]]")
    if mapping:
        lines.append(f"{name}: _{name}")
    return lines


def _imports(tree: ast.Module) -> set[str]:
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.asname != alias.name:
                    names.add(alias.asname or alias.name.split(".")[0])
    return names


def _render(module: Mapping[str, object], tree: ast.Module) -> str:
    models: list[str] = []
    imports = _imports(tree)
    exported = module.get("__all__", ())
    if isinstance(exported, (tuple, list)):
        imports.difference_update(exported)
    omitted = []
    for name, obj in module.items():
        if name.startswith("_"):
            continue
        if isinstance(obj, Schema) or (
            isinstance(obj, type) and issubclass(obj, Schema) and obj.__module__ == module["__name__"]
        ):
            if obj.__colbound_generate__:
                models.extend(_model(name, obj))
                continue
        elif name in imports:
            continue
        omitted.append(name)
    if not models:
        raise ValueError("No public schemas marked with @colbound.generate")
    check_exports(omitted)
    header = [
        STUB_HEADER,
        "import collections.abc as _abc",
        "import typing as _t",
        "",
        "from polars import DataFrame as _PolarsFrame",
        "",
        "import colbound as _cb",
        "from colbound.expressions import BoundColumn as _BoundColumn",
    ]
    return "\n".join([*header, *models, ""])


def _matches(current: str, expected: str) -> bool:
    # A formatter may have changed wrapping and quoting in the generated file.
    try:
        return ast.compare(ast.parse(current), ast.parse(expected))
    except SyntaxError:
        return False


def _prepare(source: Path, *, check: bool) -> str | None:
    target = source.with_suffix(".pyi")
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError(f"Expected a regular stub path: {target}")
    current = target.read_text(encoding="utf-8") if target.exists() else ""
    if target.exists() and not current.startswith(STUB_HEADER + "\n"):
        raise ValueError(f"Refusing to overwrite an unrelated stub: {target}")
    # Read the source on every check, even after a same-size edit within one timestamp tick.
    module = ".".join(source.relative_to(Path.cwd()).with_suffix("").parts)
    tree = ast.parse(source.read_bytes(), filename=str(source))
    check_mixed_module(tree)
    expected = _render(run_path(str(source), run_name=module), tree)
    if current and _matches(current, expected):
        return None
    if check:
        raise ValueError(f"Missing or stale stub: {target}")
    return expected


def generate(module: str | None = None, *, check: bool = False) -> None:
    """Generate sibling stubs for marked models in a trusted local project.

    Args:
        module: Local .py path or dotted module name. Omit to discover marked files.
        check: If true, report missing or stale types without writing files.

    Raises:
        ValueError: If no models are found or a module or stub is unsuitable.
    """
    root = Path.cwd()
    sources = discover(root) if module is None else [resolve_source(root, module)]
    pending = {}
    for source in sources:
        try:
            expected = _prepare(source, check=check)
        except ValueError as exc:
            raise ValueError(f"{source.relative_to(root)}: {exc}") from exc
        if expected is not None:
            pending[source.with_suffix(".pyi")] = expected
    # Validate every module before replacing any generated file.
    for target, content in pending.items():
        target.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "module", nargs="?", help="Local .py path or dotted module name. Omit to discover and execute marked modules."
    )
    parser.add_argument("--check", action="store_true", help="Check for stale types without writing")
    args = parser.parse_args()
    try:
        generate(args.module, check=args.check)
    except (OSError, SyntaxError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
