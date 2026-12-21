from importlib.resources import files

import colbound


def test_package_declares_inline_types() -> None:
    assert files(colbound).joinpath("py.typed").is_file()


if __name__ == "__main__":
    test_package_declares_inline_types()
