"""Menu operations work on masks and parameters from shared folders: nothing they allocate
follows a parameter or the largest label value."""
import time
import tracemalloc

import numpy as np
import pytest

from cellquant.core.segmentation import mask_utils
from cellquant.core.segmentation.mask_utils import DENSE_LABELS_ABOVE, cell_bounding_boxes, smooth_boundaries
from cellquant.editor.ops import apply_op
from tests.editor.conftest import API
from tests.editor.test_commit import fingerprint, mask_path
from tests.editor.test_op_endpoint import post_op

pytestmark = [
    pytest.mark.filterwarnings("ignore:.*binary_(dilation|erosion).*:FutureWarning"),
    pytest.mark.filterwarnings("ignore:Parameter `min_size` is deprecated:FutureWarning"),
]

OPS = [("dilate", dict(iterations=2)), ("erode", dict(iterations=1)), ("smooth", dict(sigma=2.0)),
       ("fill_holes", {}), ("clean_small", dict(min_size=50))]


def sparse(dtype, big):
    m = np.zeros((64, 64), dtype)
    m[4:20, 4:20] = 1
    m[3:6, 3:6] = 0
    m[30:50, 30:50] = big
    return m


# ── parameters ───────────────────────────────────────────

@pytest.mark.parametrize("sigma", [float("nan"), float("inf"), -float("inf"), 0, -1, 0.0])
def test_smooth_boundaries_rejects_bad_sigma(sigma):
    with pytest.raises(ValueError):
        smooth_boundaries(sparse(np.int32, 2), sigma)


def test_smooth_radius_is_clamped_not_allocated():
    m = sparse(np.int32, 2)
    tracemalloc.start()
    out = smooth_boundaries(m, 1e9)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.array_equal(out, smooth_boundaries(m, mask_utils.MAX_SMOOTH_RADIUS))
    assert peak < 20 << 20


@pytest.mark.parametrize("op,kw", [
    ("smooth", dict(sigma=float("nan"))), ("smooth", dict(sigma=float("inf"))), ("smooth", dict(sigma=-1)),
    ("smooth", dict(sigma=1e9)), ("dilate", dict(iterations=-1)), ("dilate", dict(iterations=10**9)),
    ("erode", dict(iterations=101)), ("fill_holes", dict(max_hole_size=-1)),
    ("fill_holes", dict(max_hole_size=10**12)), ("clean_small", dict(min_size=-5)), ("clean_small", dict(min_size=10**12)),
])
def test_apply_op_rejects_bad_parameters(op, kw):
    with pytest.raises(ValueError):
        apply_op(sparse(np.int32, 2), op, [], **kw)


RAW = {"sigma": ["1e9", "NaN", "Infinity", "-Infinity", "-3", "0"], "iterations": ["0", "1000000000"],
       "min_size": ["-1", "1000000000000"], "max_hole_size": ["-1", "1000000000000"]}


@pytest.mark.parametrize("field,value", [(f, v) for f, vs in RAW.items() for v in vs])
def test_op_endpoint_rejects_bad_numbers_with_422(tiny_project, field, value):
    client, sid, out = tiny_project
    fp = fingerprint(mask_path(out))
    body = ('{"condition": "c1", "base_name": "A1", "kind": "cell", "op": "dilate", "cell_ids": [], '
            f'"fingerprint": {{"size": {fp["size"]}, "mtime_ns": {fp["mtime_ns"]}}}, "{field}": {value}}}')
    r = client.post(f"{API}/editor/{sid}/op", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422, (field, value, r.text)


def test_legacy_endpoints_bound_the_same_numbers(tiny_project):
    client, sid, _ = tiny_project
    url = f"{API}/masks/{sid}/c1/A1"
    assert client.put(f"{url}/smooth", json={"sigma": 1e9}).status_code == 422
    assert client.put(f"{url}/smooth", content='{"sigma": NaN}', headers={"content-type": "application/json"}).status_code == 422
    assert client.put(f"{url}/dilate", json={"cell_ids": [], "iterations": 10**9}).status_code == 422
    assert client.put(f"{url}/clean-small", json={"min_size": -1}).status_code == 422
    assert client.put(f"{url}/fill-holes", json={"max_hole_size": -1}).status_code == 422
    assert client.put(f"{url}/smooth", json={"sigma": 2.0}).status_code == 200


# ── labels ───────────────────────────────────────────────

@pytest.mark.parametrize("dtype,big", [
    (np.int64, 2_000_000_000), (np.uint32, 2_000_000_000), (np.uint32, 4_000_000_000),
    (np.int32, DENSE_LABELS_ABOVE), (np.int64, DENSE_LABELS_ABOVE + 1), (np.uint64, 2**40)])
@pytest.mark.parametrize("op,kw", OPS)
@pytest.mark.parametrize("selection", [False, True])
def test_sparse_labels_run_every_op_within_a_small_bound_and_keep_their_ids(dtype, big, op, kw, selection):
    m = sparse(dtype, big)
    ids = [1, big] if selection else []
    tracemalloc.start()
    started = time.perf_counter()
    out = apply_op(m, op, ids, **kw)
    took = time.perf_counter() - started
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 16 << 20, f"{peak >> 20} MB"
    assert took < 5
    assert out.shape == m.shape and out.dtype == m.dtype
    present = set(int(v) for v in np.unique(out))
    if op == "clean_small" and not selection:
        assert present == {0, 1, 2}, "the legacy sequential relabel"
    else:
        assert present <= {0, 1, big} and {1, big} <= present, (op, present)


def test_the_compact_path_gives_the_dense_paths_boxes(monkeypatch):
    rng = np.random.default_rng(4)
    m = np.zeros((60, 80), np.int32)
    for cid in (3, 9, 10, 41):
        y, x = rng.integers(0, 40), rng.integers(0, 60)
        m[y:y + 15, x:x + 15] = cid
    dense = cell_bounding_boxes(m)
    monkeypatch.setattr(mask_utils, "DENSE_LABELS_ABOVE", 0)
    assert cell_bounding_boxes(m) == dense
    for op, kw in OPS:
        a = apply_op(m, op, [], **kw)
        monkeypatch.setattr(mask_utils, "DENSE_LABELS_ABOVE", 20_000_000)
        assert np.array_equal(apply_op(m, op, [], **kw), a), op
        monkeypatch.setattr(mask_utils, "DENSE_LABELS_ABOVE", 0)


def test_a_small_image_with_one_big_label_takes_the_compact_path():
    m = np.zeros((8, 8), np.int64)
    m[1:3, 1:3] = 1
    m[5:7, 5:7] = 1_000_000  # below DENSE_LABELS_ABOVE, but far above 4 x the pixels
    tracemalloc.start()
    boxes = cell_bounding_boxes(m)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert [b[0] for b in boxes] == [1, 1_000_000]
    assert peak < 1 << 20
