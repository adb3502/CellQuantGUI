"""Run ImageJOracle.java with a Fiji installation, and read what it prints.

Fiji is found from ``CELLQUANT_FIJI_DIR`` (the ``Fiji`` folder holding ``jars`` and
``java``). Only its JDK and ``ij-*.jar`` are used, headless; nothing is started that
opens a window, and nothing is written into the Fiji folder.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "ImageJOracle.java"
FIXTURES = HERE / "fixtures"


def fiji_dir() -> Path | None:
    raw = os.environ.get("CELLQUANT_FIJI_DIR")
    if not raw:
        return None
    path = Path(raw)
    return path if (path / "jars").is_dir() else None


def _java_and_jar(fiji: Path) -> tuple[Path, Path]:
    jars = sorted((fiji / "jars").glob("ij-*.jar"))
    javas = sorted((fiji / "java").rglob("bin/java.exe")) or sorted((fiji / "java").rglob("bin/java"))
    if not jars or not javas:
        raise FileNotFoundError(f"no ij-*.jar or bundled java under {fiji}")
    return javas[0], jars[-1]


def run(fiji: Path, *args: str) -> None:
    java, jar = _java_and_jar(fiji)
    cmd = [str(java), "-Djava.awt.headless=true", "-cp", str(jar), str(SOURCE), *args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"ImageJOracle failed ({r.returncode}): {r.stderr[-2000:]}")


def ij_version(fiji: Path) -> str:
    return _java_and_jar(fiji)[1].stem


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def mask_pixels(record: dict) -> set[tuple[int, int]]:
    """ImageJ's mask of one ROI as a set of (y, x)."""
    out: set[tuple[int, int]] = set()
    for y, x0, x1 in record.get("mask") or []:
        out.update((y, x) for x in range(x0, x1))
    return out


def pixels_of(labels: np.ndarray, value: int, offset=(0, 0)) -> set[tuple[int, int]]:
    ys, xs = np.nonzero(labels == value)
    return set(zip((ys + offset[0]).tolist(), (xs + offset[1]).tolist()))


def mask_digest(pixels: set[tuple[int, int]]) -> str:
    """A short fingerprint of a set of (y, x) pixels, for fixtures too large to keep as runs."""
    import hashlib

    return hashlib.sha1(json.dumps(sorted(pixels), separators=(",", ":")).encode()).hexdigest()


# The fuzz fixture: seed and count of ``ImageJOracle.java fuzz`` behind fixtures/imagej_fuzz.
FUZZ_FIXTURE_SEED, FUZZ_FIXTURE_N = 11, 600
# ROIs of ``fuzz`` seed 7 whose ImageJ mask depends on PolygonFiller's 1e-8 epsilon
# (fixtures/imagej_fuzz/ties RoiSet.zip).
EPSILON_TIES = ("fuzz 833", "fuzz 3023", "fuzz 3929")
