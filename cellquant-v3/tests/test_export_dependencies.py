"""Every third-party module an export imports at run time must be a declared dependency.

The Excel export once depended on openpyxl (pandas' xlsx writer) without it being declared
anywhere, so a fresh install or the packaged engine answered "not available". This test reads
the export modules' imports (including imports inside functions and pandas writer engines named
as strings) and checks each one against:

* ``pyproject.toml`` ``[project] dependencies`` (what ``pip install cellquant`` brings), and
* ``scripts/engine-requirements.txt`` (the exact closure the desktop engine build installs
  with ``--no-deps``).

It does not import anything, so it also holds in an environment that lacks the module.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "cellquant"

# The modules that build exported files (CSV, Excel, ROI sets, statistics tables).
EXPORT_MODULES = [
    SRC / "api" / "routers" / "export.py",
    SRC / "api" / "statistics.py",
    SRC / "core" / "io" / "roi_export.py",
    *sorted((SRC / "core" / "stats").glob("*.py")),
]

# Import name -> distribution name where the two differ.
DISTRIBUTION = {
    "PIL": "pillow",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "cv2": "opencv-python-headless",
    "yaml": "pyyaml",
    "jose": "python-jose",
    "multipart": "python-multipart",
}

# pandas writer engines named as strings: the module pandas will import for them.
PANDAS_ENGINES = {"openpyxl": "openpyxl", "xlsxwriter": "xlsxwriter", "odf": "odfpy", "pyarrow": "pyarrow"}


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _third_party_imports(path: Path) -> dict[str, int]:
    """Top-level module name -> first line, for every non-stdlib, non-cellquant import."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: dict[str, int] = {}

    def add(module: str, line: int) -> None:
        top = module.split(".")[0]
        if top and top != "cellquant" and top not in sys.stdlib_module_names and top != "__future__":
            found.setdefault(top, line)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(alias.name, node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            add(node.module, node.lineno)
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "engine" and isinstance(kw.value, ast.Constant) and kw.value.value in PANDAS_ENGINES:
                    add(PANDAS_ENGINES[kw.value.value], node.lineno)
    return found


def _pyproject_dependencies() -> set[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {_normalise(re.match(r"[A-Za-z0-9_.\-]+", d).group(0)) for d in data["project"]["dependencies"]}


def _engine_pins() -> set[str]:
    pins = set()
    for line in (ROOT / "scripts" / "engine-requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = re.match(r"([A-Za-z0-9_.\-]+)", line)
        if match:
            pins.add(_normalise(match.group(1)))
    return pins


def _export_imports() -> dict[str, str]:
    """Distribution -> 'file:line' of its first use in an export module."""
    uses: dict[str, str] = {}
    for path in EXPORT_MODULES:
        for module, line in _third_party_imports(path).items():
            dist = _normalise(DISTRIBUTION.get(module, module))
            uses.setdefault(dist, f"{path.relative_to(ROOT).as_posix()}:{line}")
    return uses


# Imported by exports but arriving with a declared dependency rather than declared themselves.
PROVIDED_BY = {"starlette": "fastapi"}


def test_the_scan_sees_the_excel_writer():
    # Guards the test itself: if the scan stopped seeing pandas' engine string it would pass vacuously.
    assert "openpyxl" in _export_imports()
    assert "pandas" in _export_imports()


def test_every_export_import_is_declared_in_pyproject():
    declared = _pyproject_dependencies()
    missing = {
        dist: where for dist, where in _export_imports().items()
        if dist not in declared and PROVIDED_BY.get(dist) not in declared
    }
    assert not missing, f"used by an export but not in pyproject [project] dependencies: {missing}"


def test_every_export_import_is_pinned_for_the_desktop_engine():
    pinned = _engine_pins()
    missing = {dist: where for dist, where in _export_imports().items() if dist not in pinned}
    assert not missing, f"used by an export but not in scripts/engine-requirements.txt: {missing}"


def test_openpyxl_brings_its_one_dependency_into_the_engine():
    # The engine closure is installed with --no-deps; openpyxl needs et-xmlfile.
    assert {"openpyxl", "et-xmlfile"} <= _engine_pins()


# --- the missing-writer case reads as a sentence, not a bare 503 -------------------------------

from tests.editor.conftest import engine_client, tiny_files, tiny_project  # noqa: E402,F401 (fixtures)


def test_a_missing_excel_writer_is_explained_in_a_plain_sentence(tiny_project, monkeypatch):  # noqa: F811
    import pandas as pd
    from cellquant.api.dependencies import get_session_manager

    client, sid, _ = tiny_project
    session = get_session_manager().find_session(sid)
    session.results_df = pd.DataFrame({"Condition": ["A", "B"], "X_CTCF": [1.0, 2.0]})
    monkeypatch.setitem(sys.modules, "openpyxl", None)  # makes `import openpyxl` raise ImportError

    r = client.post(f"/api/v1/export/excel/{sid}")
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert "Excel export is not available in this installation" in detail
    assert "Export as CSV instead" in detail and "Traceback" not in detail
