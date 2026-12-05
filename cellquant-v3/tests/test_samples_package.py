"""The bundled sample experiment must reach the packaged engine.

scripts/build-engine.ps1 installs the cellquant wheel that hatchling builds from
``[tool.hatch.build.targets.wheel] packages = ["src/cellquant"]``. Hatchling takes every
file under that package that no .gitignore pattern excludes, so the sample is packaged as
long as it lives inside src/cellquant, the wheel target does not narrow the selection and
no ignore rule matches it. The build script also checks the built wheel (README + 18 TIFFs),
and tests/desktop/test_engine_package.py checks the installed engine (slow).
"""
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from cellquant.api.routers import samples

PROJECT = Path(__file__).resolve().parents[1]
PACKAGE = PROJECT / "src" / "cellquant"


def _sample_files() -> list[Path]:
    return sorted(p for p in samples.SAMPLE_ROOT.rglob("*") if p.is_file())


def test_the_sample_is_inside_the_package():
    assert samples.SAMPLE_ROOT.resolve().is_relative_to(PACKAGE.resolve())
    files = _sample_files()
    assert (samples.SAMPLE_ROOT / "README.txt") in files
    assert len([p for p in files if p.suffix == ".tif"]) == 18


def test_the_wheel_target_takes_the_whole_package():
    config = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel = config["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert "src/cellquant" in wheel["packages"]
    # Any of these could drop the sample's TIFFs; if one is added, make it keep samples/.
    for narrowing in ("only-include", "include", "exclude", "artifacts"):
        assert narrowing not in wheel, f"the wheel target sets {narrowing}: check the sample is still packaged"
    build = config["tool"]["hatch"]["build"]
    for narrowing in ("only-include", "include", "exclude"):
        assert narrowing not in build, f"[tool.hatch.build] sets {narrowing}: check the sample is still packaged"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git to read the ignore rules")
def test_no_ignore_rule_drops_a_sample_file():
    # --no-index: the rules as hatchling applies them, whether or not git tracks the file.
    rel = [str(p.relative_to(PROJECT)) for p in _sample_files()]
    out = subprocess.run(["git", "check-ignore", "--no-index", "-v", *rel], cwd=PROJECT,
                         capture_output=True, text=True)
    assert out.returncode == 1, f"ignored, so left out of the wheel:\n{out.stdout}{out.stderr}"
