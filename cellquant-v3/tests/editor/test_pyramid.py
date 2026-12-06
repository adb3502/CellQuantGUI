import json
import os
from pathlib import Path

import numpy as np
import pytest
import tifffile

from cellquant import paths
from cellquant.editor.pyramid import ensure_pyramid, prune_pyramid_cache, pyramid_key
from cellquant.tiles.thumbnail import imagej_auto_contrast

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_CACHE_DIR", str(tmp_path / "local cache"))


def ramp(w=1300, h=700):
    y, x = np.mgrid[0:h, 0:w]
    return ((x + 3 * y) % 65536).astype(np.uint16)


def write_src(tmp_path, img, name="src.tif"):
    p = tmp_path / "some folder" / name
    p.parent.mkdir(exist_ok=True)
    tifffile.imwrite(p, img)
    return p


def read_meta(info):
    return json.loads((info.dir / "meta.json").read_text())


def read_slot(directory, level, col, row, dtype="<u2"):
    meta = json.loads((directory / "meta.json").read_text())
    cols = meta["levels"][level]["cols"]
    itemsize = np.dtype(dtype).itemsize
    size = 512 * 512 * itemsize
    with open(directory / f"L{level}.bin", "rb") as f:
        f.seek((row * cols + col) * size)
        return np.frombuffer(f.read(size), dtype=dtype).reshape(512, 512)


def test_levels_and_tile_layout(tmp_path):
    img = ramp()
    src = write_src(tmp_path, img)
    info = ensure_pyramid(src, "plane", lambda: img)
    meta = read_meta(info)
    assert info.levels == 3 and meta["levels"][0] == {"width": 1300, "height": 700, "cols": 3, "rows": 2}
    assert meta["version"] == 1 and meta["tile"] == 512 and meta["dtype"] == "u16"
    assert (info.width, info.height, info.dtype) == (1300, 700, "u16")
    # x = col, y = row, row 0 on top
    assert read_slot(info.dir, 0, col=2, row=1)[5, 10] == img[512 + 5, 1024 + 10]
    # zero padded past the image edge (x >= 1300 lives in col 2 at offset 276)
    assert read_slot(info.dir, 0, col=2, row=0)[0, 300] == 0
    assert read_slot(info.dir, 0, col=2, row=1)[200:, :].sum() == 0
    assert meta["levels"][-1]["width"] == 325 and max(meta["levels"][-1]["width"], meta["levels"][-1]["height"]) <= 512
    assert meta["source"] == str(src)


def test_mean_downsample_level1(tmp_path):
    img = ramp()
    info = ensure_pyramid(write_src(tmp_path, img), "plane", lambda: img)
    lvl1 = read_slot(info.dir, 1, 0, 0)
    a = img.astype(np.uint32)
    assert lvl1[3, 4] == (a[6, 8] + a[6, 9] + a[7, 8] + a[7, 9] + 2) // 4


def test_odd_edges_are_replicated(tmp_path):
    img = ramp(1301, 701)
    info = ensure_pyramid(write_src(tmp_path, img), "plane", lambda: img)
    meta = read_meta(info)
    assert (meta["levels"][1]["width"], meta["levels"][1]["height"]) == (651, 351)
    slot = read_slot(info.dir, 1, col=1, row=0)  # level-1 x >= 512 lives in col 1
    a = img.astype(np.uint32)
    assert slot[350, 650 - 512] == a[700, 1300]  # corner: one source pixel, four times
    assert slot[10, 650 - 512] == (2 * a[20, 1300] + 2 * a[21, 1300] + 2) // 4  # last column
    assert slot[350, 5] == (2 * a[700, 1034] + 2 * a[700, 1035] + 2) // 4  # last row


def test_float_image_stored_f32_exact(tmp_path):
    rng = np.random.default_rng(1)
    img = rng.random((600, 700)).astype(np.float32)
    info = ensure_pyramid(write_src(tmp_path, img), "plane", lambda: img)
    meta = read_meta(info)
    assert meta["dtype"] == "f32"
    slot = read_slot(info.dir, 0, 0, 0, "<f4")
    assert np.array_equal(slot[:512, :512], img[:512, :512])
    assert np.array_equal(read_slot(info.dir, 0, 1, 1, "<f4")[:88, :188], img[512:, 512:])


def test_non_finite_pixels_give_valid_json_and_finite_limits(tmp_path):
    rng = np.random.default_rng(2)
    img = rng.random((600, 700)).astype(np.float32)
    img[0, 0], img[1, 1], img[2, 2] = np.nan, np.inf, -np.inf
    info = ensure_pyramid(write_src(tmp_path, img), "plane", lambda: img)
    text = (info.dir / "meta.json").read_text()
    meta = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-finite {c} in meta.json"))
    assert np.isfinite([meta["display_min"], meta["display_max"]]).all()
    assert 0.0 <= meta["display_min"] < meta["display_max"] <= 1.0

    allbad = np.full((40, 40), np.nan, np.float32)
    info = ensure_pyramid(write_src(tmp_path, allbad, "bad.tif"), "plane", lambda: allbad)
    assert (info.display_min, info.display_max) == (0.0, 1.0)


def test_plane_range_is_the_finite_min_and_max_of_level_0(tmp_path):
    img = ramp()
    img[3, 4] = 65000  # above every coarser level's 2x2 mean
    info = ensure_pyramid(write_src(tmp_path, img), "plane", lambda: img)
    assert (info.plane_min, info.plane_max) == (0.0, 65000.0)
    assert (read_meta(info)["plane_min"], read_meta(info)["plane_max"]) == (0.0, 65000.0)

    f = np.linspace(-2.5, 7.25, 600 * 700, dtype=np.float32).reshape(600, 700)
    f[0, 0], f[1, 1], f[2, 2] = np.nan, np.inf, -np.inf
    info = ensure_pyramid(write_src(tmp_path, f, "f.tif"), "plane", lambda: f)
    assert info.plane_min == float(f[0, 1]) and info.plane_max == 7.25

    allbad = np.full((40, 40), np.nan, np.float32)
    info = ensure_pyramid(write_src(tmp_path, allbad, "bad.tif"), "plane", lambda: allbad)
    assert (info.plane_min, info.plane_max) == (0.0, 1.0)


def test_v1_meta_without_plane_range_is_rebuilt(tmp_path):
    img = ramp(600, 600)
    src = write_src(tmp_path, img)
    info = ensure_pyramid(src, "plane", lambda: img)
    meta = read_meta(info)
    del meta["plane_min"], meta["plane_max"]  # as written before the plane range existed
    (info.dir / "meta.json").write_text(json.dumps(meta))
    healed = ensure_pyramid(src, "plane", lambda: img)
    assert healed.dir == info.dir and (healed.plane_min, healed.plane_max) == (0.0, float(img.max()))
    assert "plane_max" in read_meta(healed)
    assert not [p for p in paths.pyramid_cache_dir().iterdir() if ".tmp-" in p.name]


def test_other_dtypes_become_f32(tmp_path):
    img = np.arange(100 * 120, dtype=np.uint8).reshape(100, 120)
    info = ensure_pyramid(write_src(tmp_path, img), "plane", lambda: img)
    assert info.dtype == "f32"
    assert np.array_equal(read_slot(info.dir, 0, 0, 0, "<f4")[:100, :120], img.astype(np.float32))


def test_display_limits_are_imagej_auto(tmp_path):
    from cellquant.tiles.thumbnail import imagej_auto_limits
    img = ramp()
    info = ensure_pyramid(write_src(tmp_path, img), "plane", lambda: img)
    assert (info.display_min, info.display_max) == imagej_auto_limits(img)


def test_second_call_reuses_and_touches(tmp_path):
    img = ramp(600, 600)
    src = write_src(tmp_path, img)
    info = ensure_pyramid(src, "plane", lambda: img)
    meta = info.dir / "meta.json"
    os.utime(meta, (1000, 1000))

    def boom():
        raise AssertionError("must not rebuild")

    again = ensure_pyramid(src, "plane", boom)
    assert again == info
    assert meta.stat().st_mtime > 1000


def test_key_changes_when_source_changes(tmp_path):
    src = write_src(tmp_path, ramp(64, 64))
    k0 = pyramid_key(src, "plane")
    st = src.stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert pyramid_key(src, "plane") != k0
    assert pyramid_key(src, "plane") != pyramid_key(src, "projection")
    assert len(k0) == 16


def test_partial_build_is_never_used(tmp_path):
    img = ramp(600, 600)
    src = write_src(tmp_path, img)
    partial = paths.pyramid_cache_dir() / pyramid_key(src, "plane")
    partial.mkdir()
    (partial / "L0.bin").write_bytes(b"junk")
    info = ensure_pyramid(src, "plane", lambda: img)
    assert info.dir == partial and (partial / "meta.json").exists()
    assert read_slot(info.dir, 0, 0, 0)[5, 5] == img[5, 5]
    assert not [p for p in paths.pyramid_cache_dir().iterdir() if ".tmp-" in p.name]


def test_prune_removes_lru_until_under_cap():
    root = paths.pyramid_cache_dir()
    dirs = []
    for i, name in enumerate(["k0", "k1", "k2"]):
        d = root / name
        d.mkdir()
        (d / "L0.bin").write_bytes(b"x" * 999_000)
        (d / "meta.json").write_text("{}")
        os.utime(d / "meta.json", (1000 + i * 10, 1000 + i * 10))
        dirs.append(d)
    freed = prune_pyramid_cache(2_500_000)
    assert [d.name for d in dirs if d.exists()] == ["k1", "k2"]
    assert freed == 999_002


def test_prune_without_cache_is_a_noop():
    assert prune_pyramid_cache(1) == 0
    assert not (paths.cache_dir() / "pyramids").exists()


def test_imagej_auto_contrast_output_unchanged():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 4000, (97, 131)).astype(np.uint16)
    img[::7, ::11] = 60000
    assert np.array_equal(imagej_auto_contrast(img), np.load(FIXTURES / "autocontrast_ref.npy"))
    flat = np.full((4, 4), 9, np.uint16)
    assert not imagej_auto_contrast(flat).any()


def test_u16_display_limits_from_the_histogram_equal_imagej_auto_limits():
    """The fast uint16 path gives exactly `imagej_auto_limits` (numpy's linear percentile), flat planes too."""
    from cellquant.editor.pyramid import _display_limits
    from cellquant.tiles.thumbnail import imagej_auto_limits

    rng = np.random.default_rng(7)
    planes = [
        rng.integers(0, 65536, (37, 53), dtype=np.uint16),
        rng.integers(100, 104, (64, 64), dtype=np.uint16),
        np.full((9, 9), 4321, dtype=np.uint16),
        np.zeros((1, 1), dtype=np.uint16),
    ]
    skewed = rng.poisson(30, (128, 128)).astype(np.uint16)
    skewed[:2] = 60000
    planes.append(skewed)
    for _ in range(50):
        planes.append(rng.integers(0, int(rng.integers(1, 65536)), (int(rng.integers(1, 40)), 31), dtype=np.uint16))
    for p in planes:
        assert _display_limits(p) == imagej_auto_limits(p), p.shape


def test_u16_auto_contrast_by_lookup_equals_the_float_path():
    """The uint16 lookup gives exactly the float64 arithmetic it replaces, saturated ends included."""
    from cellquant.tiles.thumbnail import imagej_auto_limits

    rng = np.random.default_rng(3)
    for img in (rng.integers(0, 65535, (300, 257), dtype=np.uint16),
                rng.normal(1200, 300, (128, 128)).clip(0, 65535).astype(np.uint16),
                np.full((16, 16), 7, np.uint16) + np.eye(16, dtype=np.uint16)):
        lo, hi = imagej_auto_limits(img)
        expected = (np.clip((img.astype(np.float64) - lo) / (hi - lo), 0.0, 1.0) * 255).astype(np.uint8)
        assert np.array_equal(imagej_auto_contrast(img), expected)


def test_colour_lut_by_lookup_equals_the_float_path():
    from cellquant.tiles.thumbnail import _apply_lut

    g = np.arange(256, dtype=np.uint8).reshape(16, 16)
    f = g.astype(np.float32) / 255.0
    expected = np.stack([(f * 0x44).astype(np.uint8), (f * 0x88).astype(np.uint8), (f * 0xFF).astype(np.uint8)], axis=-1)
    assert np.array_equal(_apply_lut(g, "#4488FF"), expected)
