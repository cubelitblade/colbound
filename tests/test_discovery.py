import subprocess
import sys
from pathlib import Path

import pytest

from colbound.stubgen import generate

MODEL = """import colbound as cb

@cb.generate
class Sale(cb.Schema):
    amount: int
"""


def _cli(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "colbound.stubgen", *args], cwd=root, text=True, capture_output=True, check=False
    )


def test_discover_src_layout_and_check(tmp_path: Path) -> None:
    package = tmp_path / "src" / "playground"
    package.mkdir(parents=True)
    source = package / "models.py"
    source.write_text(MODEL)
    (package / "playground.py").write_text('import colbound as cb\nraise RuntimeError("not a model")\n')
    other = tmp_path / "rates.py"
    other.write_text('from colbound import generate as mark, Schema\nRates = mark(Schema({"tax rate": float}))\n')
    stub = source.with_suffix(".pyi")
    assert _cli(tmp_path, "--check").returncode != 0
    assert not stub.exists()
    result = _cli(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "class Sale" in stub.read_text()
    assert "tax rate" in other.with_suffix(".pyi").read_text()
    assert _cli(tmp_path, "--check").returncode == 0
    original = stub.read_bytes()
    source.write_text(MODEL.replace("amount", "price"))
    result = _cli(tmp_path, "--check")
    assert result.returncode != 0
    assert "models.pyi" in result.stderr
    assert stub.read_bytes() == original


def test_file_and_dotted_names_share_a_target(tmp_path: Path) -> None:
    package = tmp_path / "src" / "playground"
    package.mkdir(parents=True)
    source = package / "models.py"
    source.write_text(MODEL)
    (tmp_path / "other.py").write_text(MODEL)
    result = _cli(tmp_path, "./src/playground/models.py")
    assert result.returncode == 0, result.stderr
    assert source.with_suffix(".pyi").is_file()
    assert not (tmp_path / "other.pyi").exists()
    for name in ("src.playground.models", "playground.models", str(source)):
        result = _cli(tmp_path, name, "--check")
        assert result.returncode == 0, result.stderr


def test_discovery_skips_unrelated_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("sales.py").write_text(MODEL.replace("import colbound as cb", "import colbound as lib").replace("cb.", "lib."))
    Path("unused.py").write_text('import colbound as cb\nexample = "@cb.generate"\nraise RuntimeError\n')
    Path("wrong.py").write_text("import unrelated as cb\n@cb.generate\nclass Other: pass\n")
    Path("unmarked.py").write_text(MODEL.replace("@cb.generate", "") + "raise RuntimeError\n")
    Path("linked.py").symlink_to("sales.py")
    for folder in (".venv", "build", "dist", "__pycache__", "venv"):
        Path(folder).mkdir()
        Path(folder, "ignored.py").write_text(MODEL + "raise RuntimeError\n")
    generate()
    assert list(tmp_path.rglob("*.pyi")) == [tmp_path / "sales.pyi"]


def test_discovery_reports_missing_marker(tmp_path: Path) -> None:
    (tmp_path / "models.py").write_text(MODEL.replace("@cb.generate", ""))
    result = _cli(tmp_path)
    assert result.returncode != 0
    assert "@colbound.generate" in result.stderr


def test_reject_file_outside_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    source = tmp_path / "external.py"
    source.write_text(MODEL)
    Path("linked.py").symlink_to(source)
    for name in ("../external.py", str(source), "linked.py", "missing.py"):
        with pytest.raises(ValueError, match="local Python module"):
            generate(name)
    assert not source.with_suffix(".pyi").exists()


def test_batch_does_not_partially_update_on_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("a.py").write_text(MODEL)
    Path("b.py").write_text(MODEL)
    Path("b.pyi").write_text("class Local: ...")
    with pytest.raises(ValueError, match="overwrite"):
        generate()
    assert not Path("a.pyi").exists()
    assert Path("b.pyi").read_text() == "class Local: ..."


def test_check_after_removing_last_marker_in_one_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("a.py").write_text(MODEL)
    Path("b.py").write_text(MODEL)
    generate()
    Path("b.py").write_text(MODEL.replace("@cb.generate", ""))
    with pytest.raises(ValueError, match=r"Stale generated stub b\.pyi"):
        generate(check=True)
    assert Path("b.pyi").is_file()


@pytest.mark.parametrize("args", [(), ("--check",), ("playground.py",)])
def test_mixed_script_is_rejected_before_queries_run(tmp_path: Path, args: tuple[str, ...]) -> None:
    script = tmp_path / "playground.py"
    script.write_text(
        MODEL
        + """
from typing import reveal_type
df = Sale.DataFrame({"amount": [1]})
taxed = df
reveal_type(taxed)
"""
    )
    result = _cli(tmp_path, *args)
    assert result.returncode != 0
    assert "Runtime type is" not in result.stderr
    assert "usage:" not in result.stderr
    assert "playground.py" in result.stderr
    assert "df, taxed" in result.stderr
    assert "models.py" in result.stderr
    assert not script.with_suffix(".pyi").exists()
