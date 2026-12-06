"""The open-path speedups give the same numbers as the plain numpy they replace."""
from __future__ import annotations

import threading
import time

import numpy as np

from cellquant.editor import pyramid
from cellquant.editor.sources import _npy_shape
from cellquant.tiles import thumbnail


def _plane(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << 16, size=(h, w), dtype=np.uint16)


def test_banded_histogram_counts_every_pixel_exactly():
    img = _plane(2500, 2000)  # 5 M pixels: above the banding threshold, bands of unequal size
    expected = np.bincount(img.reshape(-1), minlength=1 << 16)
    got = thumbnail.u16_histogram(img)
    assert got.dtype == np.int64
    assert np.array_equal(got, expected)
    # A strided view (a column slice) is counted the same.
    view = img[:, 3:1999]
    assert np.array_equal(thumbnail.u16_histogram(view), np.bincount(view.reshape(-1), minlength=1 << 16))


def test_auto_limits_and_contrast_match_the_unbanded_result():
    img = _plane(2300, 2000, seed=1)
    hist = np.bincount(img.reshape(-1), minlength=1 << 16)
    assert thumbnail.u16_auto_limits(img) == thumbnail.u16_auto_limits(img, hist)
    lo, hi = thumbnail.u16_auto_limits(img)
    table = (np.clip((np.arange(1 << 16, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0) * 255).astype(np.uint8)
    assert np.array_equal(thumbnail.imagej_auto_contrast(img), table[img])


def test_banded_lookup_matches_fancy_indexing_for_grey_and_colour_tables():
    idx = _plane(2100, 2048, seed=2)
    grey = np.random.default_rng(3).integers(0, 256, size=1 << 16, dtype=np.uint8)
    assert np.array_equal(thumbnail._lookup(grey, idx), grey[idx])
    g8 = (idx >> 8).astype(np.uint8)
    out = thumbnail._apply_lut(g8, "#ff8000")
    assert out.shape == g8.shape + (3,)
    f = np.arange(256, dtype=np.uint8).astype(np.float32) / 255.0
    rgb = np.stack([(f * 255).astype(np.uint8), (f * 128).astype(np.uint8), (f * 0).astype(np.uint8)], axis=-1)
    assert np.array_equal(out, rgb[g8])


def test_mask_shape_is_read_from_the_npy_header(tmp_path):
    for i, arr in enumerate([
        np.zeros((7, 11), dtype=np.uint32),
        np.asfortranarray(np.zeros((5, 3), dtype=np.int32)),
        np.zeros((0, 4), dtype=np.uint16),
    ]):
        p = tmp_path / f"m{i}.npy"
        np.save(p, arr)
        assert _npy_shape(p) == np.load(p, mmap_mode="r").shape
    # A version 2.0 header (written for headers over 64 KiB) reads the same.
    p = tmp_path / "v2.npy"
    with open(p, "wb") as f:
        np.lib.format.write_array(f, np.zeros((9, 2), dtype=np.uint8), version=(2, 0))
    assert _npy_shape(p) == (9, 2)


def test_background_render_waits_while_an_opening_image_builds():
    class _B:
        foreground = True

    key = "test-foreground-build"
    with pyramid._builds_changed:
        pyramid._builds[key] = _B()
    released = threading.Event()

    def wait():
        pyramid.wait_foreground_idle(10)
        released.set()

    t = threading.Thread(target=wait, daemon=True)
    t.start()
    try:
        assert not released.wait(0.3), "background work ran while the open's build was going"
    finally:
        with pyramid._builds_changed:
            del pyramid._builds[key]
            pyramid._builds_changed.notify_all()
    assert released.wait(5)
    t.join(5)
    t0 = time.monotonic()
    assert pyramid.wait_foreground_idle(5) is True
    assert time.monotonic() - t0 < 1
