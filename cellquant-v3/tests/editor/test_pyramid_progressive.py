"""Coarse-first pyramid builds: the editor opens on the coarse levels while the fine ones are
written in the background, and a build that is cancelled (the image closed) or killed (the app
died) never leaves a pyramid that opens as complete, and is resumed by the next open."""
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import tifffile

from cellquant import paths
from cellquant.editor import pyramid
from cellquant.editor.pyramid import (BuildCancelled, build_progress, cancel_builds, ensure_pyramid,
                                      ensure_pyramids, prune_pyramid_cache, pyramid_key)
from tests.editor.conftest import API, get_prepare

SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_CACHE_DIR", str(tmp_path / "local cache"))
    # 1300 x 700 has levels 1300, 650, 325: with 512 the editor waits for level 2 only.
    monkeypatch.setattr(pyramid, "COARSE_SIDE", 512)
    yield
    monkeypatch.setattr(pyramid, "_row_written", None)
    assert pyramid.wait_idle(30)


def ramp(w=1300, h=700):
    y, x = np.mgrid[0:h, 0:w]
    return ((x * 7 + 3 * y) % 65536).astype(np.uint16)


def write_src(tmp_path, img, name="src.tif"):
    p = tmp_path / "some folder" / name
    p.parent.mkdir(exist_ok=True)
    tifffile.imwrite(p, img)
    return p


class Gate:
    """Holds a build at the first row of tiles of ``level`` until opened."""

    def __init__(self, level=0):
        self.level = level
        self.reached = threading.Event()
        self.open = threading.Event()

    def __call__(self, level, row):
        if level == self.level and row == 0:
            self.reached.set()
            assert self.open.wait(30)


def files(directory: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


def fresh_build(tmp_path, img) -> dict:
    other = tmp_path / "fresh"
    other.mkdir()
    pyramid.write_pyramid(img, other, "x")
    return {k: v for k, v in files(other).items() if k != "meta.json"}


def test_coarse_wait_returns_before_level_0_and_the_rest_follows(tmp_path, monkeypatch):
    img = ramp()
    src = write_src(tmp_path, img)
    gate = Gate(level=1)
    monkeypatch.setattr(pyramid, "_row_written", gate)
    info = ensure_pyramid(src, "plane", lambda: img, wait="coarse")
    assert info.ready_from == 2 and info.levels == 3 and (info.width, info.height) == (1300, 700)
    d = info.dir
    assert (d / "L2.bin").exists() and not (d / "L1.bin").exists() and not (d / "meta.json").exists()
    partial = json.loads((d / "meta.partial.json").read_text())
    assert partial["levels"][2]["width"] == 325 and partial["display_max"] == info.display_max
    [p] = build_progress([str(d)])
    assert p["ready_from"] == 2 and not p["complete"] and 0 < p["done_bytes"] < p["total_bytes"]

    gate.open.set()
    assert pyramid.wait_idle(30)
    [p] = build_progress([str(d)])
    assert p["complete"] and p["ready_from"] == 0
    assert not (d / "meta.partial.json").exists() and not list(d.glob("*.part-*"))
    assert ensure_pyramid(src, "plane", lambda: pytest.fail("rebuilt")) == pyramid._read_ready(d)
    assert {k: v for k, v in files(d).items() if k != "meta.json"} == fresh_build(tmp_path, img)


def test_a_small_image_is_built_whole_before_the_editor_opens(tmp_path):
    img = ramp(500, 300)
    info = ensure_pyramid(write_src(tmp_path, img), "plane", lambda: img, wait="coarse")
    assert info.ready_from == 0 and (info.dir / "meta.json").exists()


def test_cancel_stops_the_build_and_the_next_open_resumes_it(tmp_path, monkeypatch):
    img = ramp()
    src = write_src(tmp_path, img)
    gate = Gate(level=0)
    monkeypatch.setattr(pyramid, "_row_written", gate)
    info = ensure_pyramid(src, "plane", lambda: img, wait="coarse")
    assert gate.reached.wait(30)
    build = pyramid._builds[str(info.dir)]

    stopper = threading.Thread(target=lambda: cancel_builds([str(info.dir)]))
    stopper.start()
    while not build.cancel.is_set():
        time.sleep(0.01)
    gate.open.set()
    stopper.join(30)
    assert not build.thread.is_alive(), "the build thread outlived its cancel"
    assert isinstance(build.error, BuildCancelled)
    d = info.dir
    assert not (d / "meta.json").exists() and not (d / "L0.bin").exists()
    assert not list(d.glob("*.part-*"))
    assert pyramid._read_ready(d) is None
    [p] = build_progress([str(d)])
    assert not p["complete"] and p["cancelled"]
    kept = {n: (d / f"L{n}.bin").stat().st_mtime_ns for n in (1, 2)}

    monkeypatch.setattr(pyramid, "_row_written", None)
    resumed = ensure_pyramid(src, "plane", lambda: img)
    assert resumed.ready_from == 0 and (d / "meta.json").exists()
    assert {n: (d / f"L{n}.bin").stat().st_mtime_ns for n in (1, 2)} == kept, "whole levels were rewritten"
    assert {k: v for k, v in files(d).items() if k != "meta.json"} == fresh_build(tmp_path, img)


def test_closing_before_the_coarse_levels_are_written_ends_the_waiter_too(tmp_path):
    img = ramp()
    src = write_src(tmp_path, img)
    loading, release = threading.Event(), threading.Event()

    def slow_load():
        loading.set()
        assert release.wait(30)
        return img

    errors = []

    def open_it():
        try:
            ensure_pyramid(src, "plane", slow_load, wait="coarse")
        except BuildCancelled as exc:
            errors.append(exc)

    t = threading.Thread(target=open_it)
    t.start()
    assert loading.wait(30)
    d = paths.pyramid_cache_dir() / pyramid_key(src, "plane")
    build = pyramid._builds[str(d)]
    stopper = threading.Thread(target=lambda: cancel_builds([str(d)]))
    stopper.start()
    while not build.cancel.is_set():
        time.sleep(0.01)
    release.set()
    stopper.join(30)
    t.join(30)
    assert len(errors) == 1 and not build.thread.is_alive()
    assert not (d / "meta.json").exists() and not list(d.glob("L*.bin"))


def test_a_level_file_without_its_partial_meta_is_not_trusted(tmp_path):
    img = ramp()
    src = write_src(tmp_path, img)
    d = paths.pyramid_cache_dir() / pyramid_key(src, "plane")
    d.mkdir(parents=True)
    (d / "L2.bin").write_bytes(b"\xff" * (512 * 512 * 2))  # the right size, the wrong pixels
    info = ensure_pyramid(src, "plane", lambda: img)
    assert {k: v for k, v in files(info.dir).items() if k != "meta.json"} == fresh_build(tmp_path, img)


KILLED_CHILD = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    import numpy as np
    from cellquant.editor import pyramid
    pyramid.COARSE_SIDE = 512
    y, x = np.mgrid[0:700, 0:1300]
    img = ((x * 7 + 3 * y) % 65536).astype(np.uint16)

    def hold(level, row):
        if level == 0 and row == 0:
            print("writing level 0", flush=True)
            time.sleep(600)

    pyramid._row_written = hold
    pyramid.ensure_pyramid(Path(sys.argv[1]), "plane", lambda: img)
""")


def test_a_build_killed_mid_level_0_never_opens_as_complete(tmp_path):
    img = ramp()
    src = write_src(tmp_path, img)
    env = dict(os.environ, PYTHONPATH=str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.Popen([sys.executable, "-c", KILLED_CHILD, str(src)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        lines = []
        while not lines or lines[-1].strip() != "writing level 0":
            line = proc.stdout.readline()
            assert line, f"the child ended early: {lines}"
            lines.append(line)
    finally:
        proc.kill()
        proc.wait(30)
        proc.stdout.close()
        proc.stderr.close()

    d = paths.pyramid_cache_dir() / pyramid_key(src, "plane")
    assert (d / "L2.bin").exists() and list(d.glob("L0.bin.part-*"))
    assert not (d / "meta.json").exists() and not (d / "L0.bin").exists()
    assert pyramid._read_ready(d) is None
    [p] = build_progress([str(d)])
    assert not p["complete"]

    info = ensure_pyramid(src, "plane", lambda: img)
    assert info.ready_from == 0
    got = {k: v for k, v in files(d).items() if k != "meta.json" and ".part-" not in k}
    assert got == fresh_build(tmp_path, img)


def test_prune_leaves_a_pyramid_that_is_being_built(tmp_path, monkeypatch):
    img = ramp()
    src = write_src(tmp_path, img)
    gate = Gate(level=0)
    monkeypatch.setattr(pyramid, "_row_written", gate)
    info = ensure_pyramid(src, "plane", lambda: img, wait="coarse")
    assert gate.reached.wait(30)
    try:
        assert prune_pyramid_cache(0) == 0 and info.dir.exists()
    finally:
        gate.open.set()


def test_channels_are_built_in_parallel_and_each_waits_only_for_its_coarse_levels(tmp_path, monkeypatch):
    a, b = ramp(), ramp()[::-1].copy()
    sa, sb = write_src(tmp_path, a, "a.tif"), write_src(tmp_path, b, "b.tif")
    gate = Gate(level=0)
    monkeypatch.setattr(pyramid, "_row_written", gate)
    got = ensure_pyramids([(sa, "plane", lambda: a), (sb, "plane", lambda: b)], wait="coarse")
    assert [i.ready_from for i in got] == [2, 2]
    gate.open.set()


def test_engine_reports_progress_and_cancels(engine_client, tmp_path, monkeypatch):
    img = ramp()
    src = write_src(tmp_path, img)
    gate = Gate(level=0)
    monkeypatch.setattr(pyramid, "_row_written", gate)
    info = ensure_pyramid(src, "plane", lambda: img, wait="coarse")
    assert gate.reached.wait(30)
    r = engine_client.get(f"{API}/editor/pyramids/progress", params={"dirs": [str(info.dir)]})
    assert r.status_code == 200, r.text
    [p] = r.json()
    assert p["ready_from"] == 1 and not p["complete"]

    def release_when_cancelled():
        build = pyramid._builds.get(str(info.dir))
        while build is not None and not build.cancel.is_set():
            time.sleep(0.01)
        gate.open.set()

    threading.Thread(target=release_when_cancelled, daemon=True).start()
    r = engine_client.post(f"{API}/editor/pyramids/cancel", json={"dirs": [str(info.dir)]})
    assert r.status_code == 200 and r.json() == {"cancelled": 1}
    [p] = engine_client.get(f"{API}/editor/pyramids/progress", params={"dirs": [str(info.dir)]}).json()
    assert not p["complete"] and p["cancelled"]


def test_prepare_reports_ready_from_per_channel(tiny_project):
    client, sid, _out = tiny_project
    r = get_prepare(client, sid, "c2", "A1", "cell")  # 300 x 200: one level, built whole
    assert [c["ready_from"] for c in r["channels"]] == [0, 0]
    assert all(Path(c["pyramid_dir"], "meta.json").exists() for c in r["channels"])


def test_banded_histogram_and_downsample_equal_the_plain_ones():
    rng = np.random.default_rng(5)
    img = rng.integers(0, 65536, (1501, 1203), dtype=np.uint16)
    img[:40] = 7  # a heavy bin
    assert np.array_equal(pyramid._u16_hist(img), np.bincount(img.reshape(-1), minlength=1 << 16))
    assert np.array_equal(pyramid._downsample_par(img, "u16"), pyramid._downsample(img, "u16"))
    f = rng.random((1501, 1203)).astype(np.float32)
    assert np.array_equal(pyramid._downsample_par(f, "f32"), pyramid._downsample(f, "f32"))


def test_a_plain_tiff_is_mapped_and_reads_as_load_image(tmp_path):
    from cellquant.core.io.image_loader import load_image
    from cellquant.editor.sources import _mapped_plane, _plane_loader

    img = ramp(600, 400)
    src = write_src(tmp_path, img)
    assert isinstance(_mapped_plane(src), np.memmap)
    assert np.array_equal(_plane_loader(src)(), load_image(src))
    packed = tmp_path / "some folder" / "packed.tif"
    tifffile.imwrite(packed, img, compression="zlib")
    assert _mapped_plane(packed) is None and np.array_equal(_plane_loader(packed)(), load_image(packed))
    small = tmp_path / "some folder" / "u8.tif"
    tifffile.imwrite(small, (img % 256).astype(np.uint8))
    assert _mapped_plane(small) is None and _plane_loader(small)().dtype == np.float32
