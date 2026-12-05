"""The packaged engine (scripts/build-engine.ps1 output) must run from anywhere.

Slow tests: they need `dist/engine` (and `dist/models`) built first, and are
deselected by default (`pytest -m slow tests/desktop/test_engine_package.py`).
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]
DIST = PROJECT / "dist"
ENGINE = DIST / "engine"
MODELS = DIST / "models"
ZIP = DIST / "cellquant-engine.zip"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (ENGINE / "python.exe").exists(), reason="build the engine first: scripts/build-engine.ps1"),
    pytest.mark.skipif(sys.platform != "win32", reason="the engine is a Windows package"),
]

PROBE = (
    "import importlib.util, json, sys, cellquant, torch, cellpose; "
    "print(json.dumps({'version': cellquant.__version__, 'cuda': torch.cuda.is_available(), "
    "'prefix': sys.prefix, 'path': sys.path, 'leak': importlib.util.find_spec('user_site_leak_probe') is not None}))"
)


def _clean_env(tmp_path: Path) -> dict:
    """No PATH, no PYTHONPATH, empty user profile: nothing but the engine itself to find."""
    home = tmp_path / "profile"
    # A per-user site directory holding a module: the engine must not see it.
    user_site = home / "AppData" / "Roaming" / "Python" / "Python312" / "site-packages"
    user_site.mkdir(parents=True, exist_ok=True)
    (user_site / "user_site_leak_probe.py").write_text("")
    return {
        "SystemRoot": os.environ["SystemRoot"],
        "USERPROFILE": str(home),
        "USERNAME": "smoke",  # torch._inductor calls getpass.getuser(), which needs it
        "APPDATA": str(home / "AppData" / "Roaming"),
        "TEMP": str(tmp_path),
        "CELLQUANT_DATA_DIR": str(tmp_path / "data"),
        "CELLPOSE_LOCAL_MODELS_PATH": str(MODELS),
    }


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _junction(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


@pytest.fixture
def moved_engine(tmp_path):
    """The engine under a different absolute path that contains a space (and is not the build path)."""
    moved = tmp_path / "Program Files" / "CellQuant" / "engine"
    _junction(moved, ENGINE)
    yield moved
    os.rmdir(moved)  # removes the junction only, never the target


def _probe(python: Path, tmp_path: Path) -> dict:
    out = subprocess.run([str(python), "-c", PROBE], env=_clean_env(tmp_path), capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def _assert_runs_from(root: Path, info: dict) -> None:
    assert info["cuda"] is True
    assert info["leak"] is False, "per-user site-packages leaked into the engine"
    assert Path(info["prefix"]) == root
    # Every import path is inside the moved engine (or is a zip/dll inside it): no other Python leaks in.
    assert all(Path(p).is_relative_to(root) for p in info["path"] if p), info["path"]


def test_engine_runs_from_moved_location(tmp_path, moved_engine):
    info = _probe(moved_engine / "python.exe", tmp_path)
    assert info["version"]
    _assert_runs_from(moved_engine, info)


def test_engine_finds_bundled_weights_offline(tmp_path, moved_engine):
    """The smoke script blocks sockets and refuses to run if ~\\.cellpose exists in the (empty) profile."""
    out = subprocess.run(
        [str(moved_engine / "python.exe"), str(PROJECT / "scripts" / "engine-smoke.py")],
        env=_clean_env(tmp_path), capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert Path(report["weights"]) == MODELS / "cpsam"
    assert not (tmp_path / "profile" / ".cellpose").exists()


def test_engine_serves_health_from_moved_location(tmp_path, moved_engine):
    port = _free_port()
    log = (tmp_path / "engine.log").open("w")
    proc = subprocess.Popen(
        [str(moved_engine / "python.exe"), "-m", "cellquant.cli", "serve", "--port", str(port), "--no-browser"],
        env=_clean_env(tmp_path), stdout=log, stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 180
        status = None
        while time.monotonic() < deadline and status is None:
            assert proc.poll() is None, f"engine exited early:\n{(tmp_path / 'engine.log').read_text()}"
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as r:
                    status = r.status
            except OSError:
                time.sleep(0.5)
        assert status == 200, (tmp_path / "engine.log").read_text()
    finally:
        proc.kill()
        proc.wait(timeout=30)
        log.close()


def test_no_repo_paths_baked_in():
    needles = [str(PROJECT).lower().encode(), str(PROJECT).lower().replace("\\", "/").encode(),
               b"d:\\users\\adb", b"d:/users/adb"]
    metadata = [p for pattern in ("*.pth", "pyvenv.cfg", "*.dist-info/direct_url.json", "*.dist-info/INSTALLER")
                for p in (ENGINE / "Lib" / "site-packages").glob(pattern)]
    assert not (ENGINE / "pyvenv.cfg").exists(), "a full Python is expected, not a venv"
    for path in metadata:
        data = path.read_bytes().lower()
        assert not any(n in data for n in needles), f"{path} mentions the build location"


def test_no_console_script_launchers_with_baked_interpreter():
    assert not list((ENGINE / "Scripts").glob("*.exe")), "launchers embed the build-time python.exe path"


@pytest.mark.skipif(not ZIP.exists(), reason="build with -Zip to test the installer archive")
def test_zip_extracts_with_builtin_tar_and_runs(tmp_path):
    """What the installer does: Windows tar -xf into a path with a space, then run from there."""
    tar = Path(os.environ["SystemRoot"]) / "System32" / "tar.exe"
    target = tmp_path / "Program Files" / "CellQuant"
    target.mkdir(parents=True)
    subprocess.run([str(tar), "-xf", str(ZIP), "-C", str(target)], check=True, timeout=1800)
    assert (target / "engine" / "python.exe").exists() and (target / "models" / "cpsam").exists()
    env = _clean_env(tmp_path)
    env["CELLPOSE_LOCAL_MODELS_PATH"] = str(target / "models")
    out = subprocess.run([str(target / "engine" / "python.exe"), "-c", PROBE], env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    _assert_runs_from(target / "engine", json.loads(out.stdout.strip().splitlines()[-1]))


def test_vc_runtime_is_bundled_app_local():
    """Clean machines may lack the VC++ redistributable: torch must find msvcp140 in the engine."""
    for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        assert (ENGINE / name).exists(), f"{name} missing from the engine"


def test_engine_has_the_sample_images(tmp_path):
    """"Try it with sample images" copies the experiment bundled in the package: it must be in the engine."""
    code = (
        "import json; from cellquant.api.routers.samples import SAMPLE_ROOT as r; "
        "print(json.dumps({'root': str(r), 'readme': (r / 'README.txt').is_file(), "
        "'tiffs': sorted(p.relative_to(r).as_posix() for p in r.rglob('*.tif'))}))"
    )
    out = subprocess.run([str(ENGINE / "python.exe"), "-c", code], env=_clean_env(tmp_path),
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    found = json.loads(out.stdout.strip().splitlines()[-1])
    assert Path(found["root"]).is_relative_to(ENGINE), found["root"]
    assert found["readme"]
    assert len(found["tiffs"]) == 18, found["tiffs"]
