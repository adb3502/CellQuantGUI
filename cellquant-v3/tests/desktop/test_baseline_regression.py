"""Regression against the committed baseline captures in tests/fixtures/baseline/.

A capture is a subfolder holding params.json (see scripts/baseline.py). Until one
is committed these tests skip. Two environment variables point at what a capture
cannot carry itself:

* CELLQUANT_BASELINE_IMAGES: a local copy of the dataset (the folder the capture
  was taken from); the identity test needs the images. If it holds a subfolder
  named like the capture, that one is used.
* CELLQUANT_BASELINE_CANDIDATE: a fresh capture of the same dataset from the engine
  under test (``baseline.py capture`` against it); the slow tolerance test needs it.
* CELLQUANT_BASELINE_CAPTURE: a capture kept outside the repository (the live-app
  capture of 2026-12-04 is 93 MB of masks, too large to commit). Used in addition to
  any capture under tests/fixtures/baseline/.

The captures come from the Docker app (Linux), so identity is checked in
cross-platform mode: exact for every non-float and whole-number column, rtol 1e-10
for the other floats (``baseline.py compare --cross-platform``; why: CROSS_PLATFORM_RTOL).
"""
import importlib.util
import json
import os
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]
FIXTURES = PROJECT / "tests" / "fixtures" / "baseline"

spec = importlib.util.spec_from_file_location("baseline_tool", PROJECT / "scripts" / "baseline.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

CAPTURES = sorted(p for p in FIXTURES.glob("*/") if (p / "params.json").is_file())
_EXTERNAL = os.environ.get("CELLQUANT_BASELINE_CAPTURE")
if _EXTERNAL and (Path(_EXTERNAL) / "params.json").is_file() and Path(_EXTERNAL).resolve() not in [
        p.resolve() for p in CAPTURES]:
    CAPTURES.append(Path(_EXTERNAL))
NO_CAPTURE = pytest.param(
    None,
    marks=pytest.mark.skip(reason="no baseline captured yet: see tests/fixtures/baseline/README.md"),
    id="no-capture",
)
CAPTURE_PARAMS = [pytest.param(p, id=p.name) for p in CAPTURES] or [NO_CAPTURE]


def _under(env_var: str, capture: Path, what: str) -> Path:
    root = os.environ.get(env_var)
    if not root:
        pytest.skip(f"set {env_var} to {what}")
    root = Path(root)
    return root / capture.name if (root / capture.name).is_dir() else root


@pytest.mark.parametrize("capture", CAPTURE_PARAMS)
def test_quantification_is_identical_on_the_baseline_masks(capture, capsys):
    """G7: the same masks and parameters give the same numbers: exactly for ids, counts, areas,
    pixel sums, flags and names; floats to 1e-10 relative, since the capture comes from another
    platform (see CROSS_PLATFORM_RTOL in scripts/baseline.py). The capture's request has no
    background_scope, so this checks the old rule. No GPU needed."""
    images = _under("CELLQUANT_BASELINE_IMAGES", capture, "a local copy of the baseline's dataset")
    code = baseline.main(["compare", "--baseline", str(capture), "--images", str(images), "--check", "identity",
                          "--cross-platform"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0, report["identity"]


@pytest.mark.slow
@pytest.mark.parametrize("capture", CAPTURE_PARAMS)
def test_segmentation_is_within_tolerance_of_the_baseline(capture, capsys):
    candidate = _under("CELLQUANT_BASELINE_CANDIDATE", capture, "a fresh capture from the engine under test")
    code = baseline.main(["compare", "--baseline", str(capture), "--candidate", str(candidate), "--check", "segmentation"])
    report = json.loads(capsys.readouterr().out)
    failing = [row for row in report["segmentation"]["images"] if not row["passed"]]
    assert code == 0, failing
