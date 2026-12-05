"""ROI editor plan Task 13: the ImageJ.JS, napari and tile-server editor paths
are gone. Every capability they gave is in the desktop editor; what other
screens still read (mask stats and the rendered overlay, the channel render,
its size and the thumbnail) still answers."""
import re
from pathlib import Path

import pytest

from tests.editor.conftest import API

ROOT = Path(__file__).resolve().parents[2]
IMG = "c1/A1"

REMOVED = [
    ("PUT", f"masks/{{sid}}/{IMG}/delete-cell"),
    ("PUT", f"masks/{{sid}}/{IMG}/merge-cells"),
    ("PUT", f"masks/{{sid}}/{IMG}/add-cell"),
    ("PUT", f"masks/{{sid}}/{IMG}/add-cell-flood"),
    ("PUT", f"masks/{{sid}}/{IMG}/dilate"),
    ("PUT", f"masks/{{sid}}/{IMG}/erode"),
    ("PUT", f"masks/{{sid}}/{IMG}/smooth"),
    ("PUT", f"masks/{{sid}}/{IMG}/fill-holes"),
    ("PUT", f"masks/{{sid}}/{IMG}/clean-small"),
    ("POST", f"masks/{{sid}}/{IMG}/undo"),
    ("GET", f"masks/{{sid}}/{IMG}/undo-depth"),
    ("GET", "masks/{sid}/edit-status"),
    ("GET", f"masks/{{sid}}/{IMG}/tile/0/0_0.png"),
    ("GET", f"masks/{{sid}}/{IMG}/tiff"),
    ("PUT", f"masks/{{sid}}/{IMG}/tiff"),
    ("GET", f"masks/{{sid}}/{IMG}/png"),
    ("GET", f"masks/{{sid}}/{IMG}/cell-at/1/1"),
    ("GET", f"images/{{sid}}/{IMG}/GFP/tile/0/0_0.png"),
    ("GET", f"images/{{sid}}/{IMG}/GFP/raw"),
    ("GET", f"images/{{sid}}/{IMG}/GFP/png"),
    ("POST", "napari/launch"),
]

KEPT = [
    f"masks/{{sid}}/{IMG}/stats",
    f"masks/{{sid}}/{IMG}/render",
    f"images/{{sid}}/{IMG}/GFP/render",
    # Kept: the Setup screen reads an image's size from it (Ruling in the integration report).
    f"images/{{sid}}/{IMG}/GFP/metadata",
    f"images/{{sid}}/{IMG}/thumbnail",
]


@pytest.mark.parametrize("method,path", REMOVED, ids=[f"{m} {p}" for m, p in REMOVED])
def test_removed_endpoints_are_gone(tiny_project, method, path):
    client, sid, _ = tiny_project
    r = client.request(method, f"{API}/{path.format(sid=sid)}", json={})
    assert r.status_code in (404, 405), (method, path, r.status_code, r.text[:200])


@pytest.mark.parametrize("path", KEPT)
def test_kept_endpoints_still_answer(tiny_project, path):
    client, sid, _ = tiny_project
    r = client.get(f"{API}/{path.format(sid=sid)}")
    assert r.status_code == 200, (path, r.text[:200])


def test_no_napari_or_edit_history_references():
    pattern = re.compile(r"napari|edit_history", re.IGNORECASE)
    files = [ROOT / "pyproject.toml", *(ROOT / "src").rglob("*.py")]
    hits = [f"{p.relative_to(ROOT)}:{i}" for p in files
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if pattern.search(line)]
    assert hits == []


def test_the_old_modules_are_gone():
    for rel in ("api/routers/napari.py", "core/napari_bridge.py",
                "core/segmentation/edit_history.py", "tiles/converter.py"):
        assert not (ROOT / "src" / "cellquant" / rel).exists(), rel
