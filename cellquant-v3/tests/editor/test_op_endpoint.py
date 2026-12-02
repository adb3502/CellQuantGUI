"""POST /editor/{session}/op: a Mask-menu operation run on the committed mask,
its result staged as a file in the per-user cache for the editor to diff."""
import os
import re
import time
from pathlib import Path

import numpy as np
import pytest

from cellquant import paths
from cellquant.api.dependencies import get_session_manager
from cellquant.editor.ops import apply_op
from tests.editor.conftest import API, get_prepare, make_mask
from tests.editor.test_commit import fingerprint, mask_path

pytestmark = [
    pytest.mark.filterwarnings("ignore:.*binary_(dilation|erosion).*:FutureWarning"),
    pytest.mark.filterwarnings("ignore:Parameter `min_size` is deprecated:FutureWarning"),  # remove_small_objects
]

STAGED = re.compile(r"^[0-9a-f]{32}\.npy$")


def post_op(client, sid, *, fp, op="dilate", cond="c1", base="A1", kind="cell", **body):
    payload = {"condition": cond, "base_name": base, "kind": kind, "op": op, "cell_ids": [],
               "fingerprint": fp, **body}
    return client.post(f"{API}/editor/{sid}/op", json=payload)


def test_op_stages_the_result_in_the_user_cache_and_touches_nothing_else(tiny_project):
    client, sid, out = tiny_project
    mask = mask_path(out)
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    before = mask.read_bytes()
    r = post_op(client, sid, fp=fp, op="dilate", iterations=2)
    assert r.status_code == 200, r.text
    staged = Path(r.json()["staged_path"])
    assert staged.parent == paths.staged_dir(), "in the per-user cache, never the project's output folder"
    assert STAGED.match(staged.name)
    expected = apply_op(make_mask(), "dilate", [], iterations=2)
    got = np.load(staged)
    assert np.array_equal(got, expected) and got.dtype == make_mask().dtype
    assert mask.read_bytes() == before, "the mask file is not written"
    assert np.array_equal(np.load(mask), make_mask())
    assert not any(p.name.startswith(".") and p.suffix == ".tmp" for p in mask.parent.iterdir())


def test_op_with_a_selection_and_parameters(tiny_project):
    client, sid, out = tiny_project
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    r = post_op(client, sid, fp=fp, op="clean_small", cell_ids=[1, 2], min_size=1300)
    assert r.status_code == 200, r.text
    got = np.load(r.json()["staged_path"])
    assert np.array_equal(got, apply_op(make_mask(), "clean_small", [1, 2], min_size=1300))
    assert (got == 1).sum() == 0 and (got == 2).sum() > 0 and (got == 3).sum() > 0


def test_op_stale_fingerprint_is_409_with_the_current_one_and_stages_nothing(tiny_project):
    client, sid, out = tiny_project
    mask = mask_path(out)
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    resegmented = make_mask()
    resegmented[resegmented == 1] = 7
    time.sleep(0.02)
    np.save(mask, resegmented)
    r = post_op(client, sid, fp=fp)
    assert r.status_code == 409, r.text
    assert r.json()["current"] == fingerprint(mask)
    assert list(paths.staged_dir().iterdir()) == []


def test_op_on_a_read_only_session_is_423(tiny_project_read_only):
    client, sid, out = tiny_project_read_only
    mask = mask_path(out)
    r = post_op(client, sid, fp=fingerprint(mask))
    assert r.status_code == 423, r.text
    assert list(paths.staged_dir().iterdir()) == []


def test_op_without_a_mask_is_404(tiny_project):
    client, sid, _ = tiny_project
    r = post_op(client, sid, fp={"size": 1, "mtime_ns": 1}, base="A2")
    assert r.status_code == 404, r.text


def test_op_on_a_tracked_mask_is_refused(tiny_project):
    client, sid, out = tiny_project
    r = post_op(client, sid, fp=fingerprint(mask_path(out)), kind="tracked")
    assert r.status_code == 400, r.text


@pytest.mark.parametrize("bad", [
    {"op": "sharpen"}, {"iterations": 0}, {"iterations": 500}, {"sigma": 0}, {"sigma": 99},
    {"min_size": -1}, {"max_hole_size": -3}, {"cell_ids": [0]}, {"cell_ids": [-4]},
])
def test_op_rejects_bad_parameters(tiny_project, bad):
    client, sid, out = tiny_project
    r = post_op(client, sid, fp=fingerprint(mask_path(out)), **bad)
    assert r.status_code == 422, r.text
    assert list(paths.staged_dir().iterdir()) == []


def test_op_refuses_a_mask_that_is_not_a_label_image(tiny_project):
    client, sid, out = tiny_project
    mask = mask_path(out)
    np.save(mask, make_mask().astype(np.float32))
    r = post_op(client, sid, fp=fingerprint(mask))
    assert r.status_code == 422, r.text


def test_op_result_dtype_is_one_the_editor_reads(tiny_project):
    client, sid, out = tiny_project
    mask = mask_path(out)
    np.save(mask, make_mask().astype(np.uint16))
    r = post_op(client, sid, fp=fingerprint(mask), op="clean_small", min_size=10)
    assert r.status_code == 200, r.text
    assert np.load(r.json()["staged_path"]).dtype.kind in "iu"


def test_op_clears_staged_results_that_nobody_collected(tiny_project):
    client, sid, out = tiny_project
    staged = paths.staged_dir()
    old, fresh, other = staged / ("a" * 32 + ".npy"), staged / ("b" * 32 + ".npy"), staged / "cq-base-1-0123456789abcdef.npy"
    for p in (old, fresh, other):
        p.write_bytes(b"x")
    long_ago = time.time() - 7200
    os.utime(old, (long_ago, long_ago))
    os.utime(other, (long_ago, long_ago))
    r = post_op(client, sid, fp=fingerprint(mask_path(out)))
    assert r.status_code == 200, r.text
    assert not old.exists(), "a stale staged result is removed"
    assert fresh.exists() and other.exists(), "a recent one, and a file that is not a staged result, are kept"


def test_op_leaves_the_sessions_in_memory_mask_alone(tiny_project):
    client, sid, out = tiny_project
    session = get_session_manager().find_session(sid)
    session.masks.setdefault("c1", {})["A1"] = make_mask()
    before = session.masks["c1"]["A1"].copy()
    assert post_op(client, sid, fp=fingerprint(mask_path(out))).status_code == 200
    assert np.array_equal(session.masks["c1"]["A1"], before)


def test_op_refuses_negative_labels(tiny_project):
    client, sid, out = tiny_project
    mask = mask_path(out)
    bad = make_mask()
    bad[0, 0] = -1
    np.save(mask, bad)
    assert post_op(client, sid, fp=fingerprint(mask)).status_code == 422
