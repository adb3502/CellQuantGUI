"""M-IJ6: a RoiSet beside a mask that was re-segmented or replaced is never
taken for current.

A re-segmentation (or any engine write other than the editor's commit)
removes the RoiSet CellQuant wrote beside the mask, or sets aside under a
name that is not a ``.zip`` one that someone changed; and the import only
trusts a sidecar written from the mask as it is now, so an old ``Cell_5``
is never kept as an "unchanged" cell that is now another cell."""
import os
import shutil
import subprocess

import numpy as np

from cellquant.editor import mask_writer, roiset
from tests.editor.conftest import API, get_prepare, make_mask
from tests.editor.stale_helpers import mask_file, session_of, wait_task

SEG = {"model_type": "cpsam", "use_gpu": False, "diameter": 30.0, "segmentation_suffixes": ["GFP"]}


def write_roiset(client, sid, cond="c1", base="A1"):
    r = client.post(f"{API}/editor/{sid}/roiset", json={"condition": cond, "base_name": base, "kind": "cell"})
    assert r.status_code == 200, r.text


def roiset_files(out, cond="c1", base="A1"):
    zp = out / "masks" / cond / f"{base}_RoiSet.zip"
    return zp, roiset.index_path(zp)


def outdated(zp):
    return sorted(zp.parent.glob(f"{zp.name}.outdated-*"))


def relabelled() -> np.ndarray:
    """The same three cells under other ids: what a re-segmentation can give."""
    m = make_mask()
    out = np.zeros_like(m)
    for old, new in ((1, 3), (2, 1), (3, 2)):
        out[m == old] = new
    return out


def test_resegmentation_removes_the_roiset_cellquant_wrote(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    write_roiset(client, sid)
    zp, idx = roiset_files(out)
    assert zp.is_file() and idx.is_file()
    r = client.post(f"{API}/segmentation/run", json={"session_id": sid, **SEG})
    assert r.status_code == 200, r.text
    assert wait_task(r.json()["task_id"]).status == "complete"
    assert np.array_equal(np.load(mask_file(out, "c1", "A1")), stub_cellpose.labels())
    assert not os.path.lexists(zp) and not os.path.lexists(idx)
    assert outdated(zp) == [], "nothing of the person's was in it: removed, not kept"


def test_a_roiset_changed_in_fiji_is_set_aside_never_deleted(tiny_project):
    client, sid, out = tiny_project
    write_roiset(client, sid)
    zp, idx = roiset_files(out)
    fiji = zp.read_bytes() + b"saved again by Fiji"
    zp.write_bytes(fiji)
    assert mask_writer.write_generated(session_of(sid), "cell", "c1", "A1", relabelled()) is not None
    assert not os.path.lexists(zp) and not os.path.lexists(idx)
    [aside] = outdated(zp)
    assert aside.read_bytes() == fiji
    assert aside.suffix != ".zip", "the import and Fiji's open dialog never offer it as a RoiSet"
    r = client.post(f"{API}/editor/{sid}/import-rois", json={
        "condition": "c1", "base_name": "A1", "kind": "cell", "path": str(aside), "mode": "replace",
        "fingerprint": get_prepare(client, sid, "c1", "A1")["mask_fingerprint"], "dry_run": True})
    assert r.status_code == 400


def test_a_hand_edit_outside_the_editor_retires_the_roiset(tiny_project):
    client, sid, out = tiny_project
    write_roiset(client, sid)
    zp, idx = roiset_files(out)
    mask_writer.write_hand_edit(session_of(sid), "c1", "A1", relabelled(), "bob")
    assert not os.path.lexists(zp) and not os.path.lexists(idx)


def test_a_write_that_does_not_happen_leaves_the_roiset(tiny_project, monkeypatch):
    client, sid, out = tiny_project
    write_roiset(client, sid)
    zp, idx = roiset_files(out)
    monkeypatch.setattr(mask_writer, "is_edited", lambda *a, **k: True)
    assert mask_writer.write_generated(session_of(sid), "cell", "c1", "A1", relabelled()) is None
    assert zp.is_file() and idx.is_file()


def test_a_link_at_the_roiset_name_is_renamed_not_followed(tiny_project, tmp_path):
    client, sid, out = tiny_project
    zp, idx = roiset_files(out)
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "precious.txt").write_text("keep", encoding="utf-8")
    subprocess.run(["cmd", "/c", "mklink", "/J", str(zp), str(target)], check=True, capture_output=True)
    mask_writer.write_generated(session_of(sid), "cell", "c1", "A1", relabelled())
    assert not os.path.lexists(zp)
    [aside] = outdated(zp)
    assert (target / "precious.txt").read_text(encoding="utf-8") == "keep"
    os.rmdir(aside)


def test_an_old_roiset_never_counts_as_unchanged_cells_of_a_new_mask(tiny_project, tmp_path):
    """Even with the old RoiSet and its sidecar back beside the mask (a write
    that read the old mask just before the re-segmentation and finished
    after it), its cells are drawn as ROIs, never kept as "unchanged"."""
    client, sid, out = tiny_project
    write_roiset(client, sid)
    zp, idx = roiset_files(out)
    saved = tmp_path / "saved"
    saved.mkdir()
    shutil.copy2(zp, saved / zp.name)
    shutil.copy2(idx, saved / idx.name)
    mask_writer.write_generated(session_of(sid), "cell", "c1", "A1", relabelled())
    shutil.copy2(saved / zp.name, zp)
    shutil.copy2(saved / idx.name, idx)
    fiji = tmp_path / "from fiji" / "RoiSet.zip"
    fiji.parent.mkdir()
    shutil.copy2(zp, fiji)
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    r = client.post(f"{API}/editor/{sid}/import-rois", json={
        "condition": "c1", "base_name": "A1", "kind": "cell", "path": str(fiji), "mode": "replace",
        "fingerprint": fp, "dry_run": True})
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["n_unchanged"] == 0 and s["n_changed"] == 3, s
    sha = s["source_sha256"]
    r = client.post(f"{API}/editor/{sid}/import-rois", json={
        "condition": "c1", "base_name": "A1", "kind": "cell", "path": str(fiji), "mode": "replace",
        "fingerprint": fp, "expect_sha256": sha})
    assert r.status_code == 200, r.text
    staged = np.load(r.json()["staged_path"])
    assert np.array_equal(staged, make_mask()), "each ROI is drawn under its own id: the old cells as drawn"


def test_the_roiset_of_the_current_mask_still_counts_as_unchanged(tiny_project, tmp_path):
    client, sid, out = tiny_project
    write_roiset(client, sid)
    zp, _idx = roiset_files(out)
    fiji = tmp_path / "from fiji" / "RoiSet.zip"
    fiji.parent.mkdir()
    shutil.copy2(zp, fiji)
    r = client.post(f"{API}/editor/{sid}/import-rois", json={
        "condition": "c1", "base_name": "A1", "kind": "cell", "path": str(fiji), "mode": "replace",
        "fingerprint": get_prepare(client, sid, "c1", "A1")["mask_fingerprint"], "dry_run": True})
    assert r.status_code == 200, r.text
    assert r.json()["n_unchanged"] == 3
