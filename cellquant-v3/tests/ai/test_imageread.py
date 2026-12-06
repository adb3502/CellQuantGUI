"""Bounded image reads for previews and intensity statistics (review batch C,
Important 1 and 4).

* The engine bundle has no ``zarr``: every test here runs with ``zarr``
  made unimportable, the code path the shipped engine takes.
* Peak allocation is measured with ``tracemalloc`` around the read.
* The plane read is the one ``load_image`` (what segmentation and
  quantification measure) returns for the same file: middle slice of a deep
  z-stack, first slice or channel of a short stack, first sample of RGB;
  a time-lapse and anything with more than three dimensions are refused.

Every file is synthetic, in a temp folder whose path has a space.
"""
from __future__ import annotations

import sys
import tracemalloc

import numpy as np
import pytest
import tifffile
from PIL import Image

from cellquant.ai.tools import imageread
from cellquant.ai.tools.imageread import ImageTooLarge, NotOnePlane, read_analysed_plane
from cellquant.core.io.image_loader import TimelapseInputError, load_image

PEAK_BOUND = 64 * 1024 * 1024


@pytest.fixture(autouse=True)
def no_zarr(monkeypatch):
    """The engine bundle does not ship zarr."""
    monkeypatch.setitem(sys.modules, "zarr", None)


@pytest.fixture
def root(tmp_path):
    d = tmp_path / "image data"
    d.mkdir()
    return d


def read(path, max_edge=1024):
    with open(path, "rb") as fh:
        return read_analysed_plane(fh, max_edge=max_edge)


def peak_of(fn):
    tracemalloc.start()
    try:
        out = fn()
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def ramp(h, w, dtype=np.uint16):
    y, x = np.mgrid[0:h, 0:w]
    return ((y * 7 + x * 3) % 4000).astype(dtype)


# ── Memory: compressed TIFFs without zarr ──────────────────────────


def test_zarr_is_never_imported():
    source = open(imageread.__file__, encoding="utf-8").read()
    assert "import zarr" not in source and "aszarr" not in source


def test_strips_are_decoded_one_at_a_time(root):
    side = 6000
    tifffile.imwrite(root / "strips.tif", ramp(side, side), compression="zlib", rowsperstrip=64)
    (img, shape, plane), peak = peak_of(lambda: read(root / "strips.tif"))
    s = imageread.step_for(side, side, 1024)
    assert shape == (side, side) and plane["kind"] == "single"
    assert np.array_equal(img, ramp(side, side)[::s, ::s])
    assert peak < PEAK_BOUND, f"{peak / 1e6:.0f} MB"


def test_tiles_are_decoded_one_at_a_time(root):
    side = 7000
    tifffile.imwrite(root / "tiles.tif", ramp(side, side), compression="zlib", tile=(256, 256))
    (img, shape, _), peak = peak_of(lambda: read(root / "tiles.tif"))
    s = imageread.step_for(side, side, 1024)
    assert np.array_equal(img, ramp(side, side)[::s, ::s])
    assert peak < PEAK_BOUND, f"{peak / 1e6:.0f} MB"


def test_one_huge_compressed_strip_is_refused_before_decoding(root):
    side = 6000  # one 72 MB strip
    tifffile.imwrite(root / "one strip.tif", ramp(side, side), compression="zlib", rowsperstrip=side)
    def attempt():
        with pytest.raises(ImageTooLarge, match="too large"):
            read(root / "one strip.tif")

    _, peak = peak_of(attempt)
    assert peak < 8 * 1024 * 1024, f"{peak / 1e6:.1f} MB: the strip was decoded"


def test_a_small_one_strip_compressed_image_is_read(root):
    img0 = ramp(1500, 1300)
    tifffile.imwrite(root / "small.tif", img0, compression="zlib", rowsperstrip=1500)
    (img, _, _), peak = peak_of(lambda: read(root / "small.tif"))
    s = imageread.step_for(1500, 1300, 1024)
    assert np.array_equal(img, img0[::s, ::s]) and peak < PEAK_BOUND


def test_uncompressed_tiles_go_through_the_bounded_path(root):
    tifffile.imwrite(root / "raw tiles.tif", ramp(3000, 2000), tile=(512, 512))
    img, _, _ = read(root / "raw tiles.tif")
    s = imageread.step_for(3000, 2000, 1024)
    assert np.array_equal(img, ramp(3000, 2000)[::s, ::s])


def test_png_above_the_decode_limit_is_refused(root, monkeypatch):
    Image.fromarray(np.zeros((200, 300), np.uint8)).save(root / "x.png")
    monkeypatch.setattr(imageread, "MAX_DECODE_BYTES", 1000)
    with pytest.raises(ImageTooLarge):
        read(root / "x.png")


# ── The plane: the one load_image returns ──────────────────────────


def same_as_load_image(path, max_edge=1024):
    img, shape, plane = read(path, max_edge)
    ref = load_image(path)
    s = imageread.step_for(*shape, max_edge)
    assert ref.shape == tuple(shape)
    assert np.array_equal(np.asarray(img, np.float64), np.asarray(ref, np.float64)[::s, ::s]), plane
    return plane


def stack(n, h=120, w=90):
    return np.stack([np.full((h, w), 100 * (i + 1), np.uint16) + ramp(h, w) for i in range(n)])


def test_deep_z_stack_reads_the_middle_slice(root):
    tifffile.imwrite(root / "z7.tif", stack(7), imagej=True, metadata={"axes": "ZYX"}, compression="zlib")
    plane = same_as_load_image(root / "z7.tif")
    assert plane == {"kind": "z_slice", "index": 3, "of": 7}


def test_short_z_stack_reads_what_load_image_reads(root):
    # load_image treats a leading axis of at most 5 as channels and takes the first.
    tifffile.imwrite(root / "z3.tif", stack(3), imagej=True, metadata={"axes": "ZYX"})
    plane = same_as_load_image(root / "z3.tif")
    assert plane["index"] == 0 and plane["of"] == 3


@pytest.mark.parametrize("n", [2, 4])
def test_several_channels_in_one_file(root, n):
    tifffile.imwrite(root / "chans.tif", stack(n), imagej=True, metadata={"axes": "CYX"}, compression="zlib")
    plane = same_as_load_image(root / "chans.tif")
    assert plane == {"kind": "channel", "index": 0, "of": n}


def test_rgb_reads_the_first_sample_like_load_image(root):
    rgb = np.dstack([ramp(80, 60, np.uint8), np.full((80, 60), 9, np.uint8), np.full((80, 60), 200, np.uint8)])
    tifffile.imwrite(root / "rgb.tif", rgb, photometric="rgb", compression="zlib")
    assert same_as_load_image(root / "rgb.tif") == {"kind": "channel", "index": 0, "of": 3}
    Image.fromarray(rgb).save(root / "rgb.png")
    assert same_as_load_image(root / "rgb.png")["kind"] == "channel"


def test_planar_channels_in_one_page(root):
    tifffile.imwrite(root / "planar.tif", stack(3), photometric="minisblack", planarconfig="separate",
                     compression="zlib")
    same_as_load_image(root / "planar.tif")


def test_a_big_z_stack_is_read_within_the_bound(root):
    tifffile.imwrite(root / "big z.tif", np.stack([ramp(3000, 3000) + i for i in range(9)]), imagej=True,
                     metadata={"axes": "ZYX"}, compression="zlib", rowsperstrip=32)
    (img, shape, plane), peak = peak_of(lambda: read(root / "big z.tif"))
    s = imageread.step_for(3000, 3000, 1024)
    assert plane == {"kind": "z_slice", "index": 4, "of": 9}
    assert np.array_equal(img, (ramp(3000, 3000) + 4)[::s, ::s]) and peak < PEAK_BOUND


def test_time_lapse_is_refused_like_load_image(root):
    tifffile.imwrite(root / "movie.tif", stack(10), imagej=True, metadata={"axes": "TYX"})
    with pytest.raises(TimelapseInputError):
        load_image(root / "movie.tif")
    with pytest.raises(NotOnePlane, match="time-lapse"):
        read(root / "movie.tif")


def test_more_than_three_dimensions_is_refused(root):
    tifffile.imwrite(root / "zc.tif", np.zeros((4, 2, 40, 30), np.uint16), imagej=True,
                     metadata={"axes": "ZCYX"})
    with pytest.raises(NotOnePlane):
        read(root / "zc.tif")
