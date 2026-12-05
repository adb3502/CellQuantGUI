"""Write the synthetic projects the editor performance tests open (never committed; gigabytes at 16k).

    python scripts/make_perf_dataset.py <out> [--sizes 2048,16384] [--extra 4096,8192]

Each project is a folder the experiment scan detects (one condition folder of u16 TIFF planes named
``<base>_w<N>.tif``) and, beside it, ``<project>_output/masks/<condition>/<base>_masks.npy``: the
Cellpose-style label image the editor opens (``<i4``, 0 = background, C-order).

- ``perf-2048``: three image sets (``field1``..``field3``, so the open image has preloaded neighbours),
  2048 x 2048 x 4 channels, 529 cells each in the image, of which 470 are in the mask: every ninth
  grid slot (id % 9 == 4) is a cell the segmentation "missed", for the wand to add.
- ``perf-16384``: one image set, 16384 x 16384 x 2 channels, 100 489 cells (1 GiB of labels).
- ``--extra`` sizes (for the whole-image menu operation's scaling): one image set, 2 channels, the
  same cell density as ``perf-16384``.

Cells are ellipses on a jittered grid: one per grid slot (id = row * grid + column + 1), none touching,
so the cell count is exact and the image is not symmetric. Deterministic: the same arguments give the same bytes.
Written band by band through memory-mapped files, so a 16k project needs well under 1 GB of RAM.
A project already written with the same parameters (its ``.perf-dataset.json``) is kept as it is.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

CONDITION = "plate A"
BAND = 1024  # rows per band
VERSION = 1


def layout(size: int) -> dict:
    """Image sets, channels and cell grid of the project of side `size`."""
    if size <= 2048:
        return {"size": size, "images": 3, "channels": 4, "grid": max(1, round(23 * size / 2048)), "missed_every": 9}
    # the 16k density (100k cells in 16384^2): about 51.7 px per cell
    return {"size": size, "images": 1, "channels": 2, "grid": round(317 * size / 16384), "missed_every": 0}


def missed(spec: dict, ids: np.ndarray) -> np.ndarray:
    """Which cell ids are in the image but not in the mask."""
    every = spec["missed_every"]
    return (ids % every == 4) & (ids > 0) if every else np.zeros(ids.shape, bool)


def labelled_cells(size: int) -> int:
    spec = layout(size)
    ids = np.arange(1, spec["grid"] ** 2 + 1)
    return int((~missed(spec, ids)).sum())


def _cells(spec: dict, image: int):
    """Per grid slot: centre (y, x), semi-axes (a, b), angle, and per-channel brightness."""
    g, size = spec["grid"], spec["size"]
    pitch = size / g
    rng = np.random.default_rng(1000 * size + image)
    radius = pitch * rng.uniform(0.24, 0.40, (g, g))
    b = radius * rng.uniform(0.7, 1.0, (g, g))
    room = np.maximum(pitch / 2 - radius - 2, 0)
    cy = (np.arange(g)[:, None] + 0.5) * pitch + rng.uniform(-1, 1, (g, g)) * room
    cx = (np.arange(g)[None, :] + 0.5) * pitch + rng.uniform(-1, 1, (g, g)) * room
    theta = rng.uniform(0, np.pi, (g, g))
    bright = rng.uniform(800, 5000, (spec["channels"], g * g + 1)).astype(np.float32)
    bright[:, 0] = 0
    return pitch, cy, cx, radius, b, theta, bright


def _band_labels(spec: dict, cells, y0: int, y1: int) -> np.ndarray:
    g, size = spec["grid"], spec["size"]
    pitch, cy, cx, a, b, theta, _ = cells
    yy = np.arange(y0, y1, dtype=np.float32)[:, None]
    xx = np.arange(size, dtype=np.float32)[None, :]
    gy = np.minimum((yy / pitch).astype(np.int32), g - 1)
    gx = np.minimum((xx / pitch).astype(np.int32), g - 1)
    gy, gx = np.broadcast_arrays(gy, gx)
    dy = yy + 0.5 - cy[gy, gx]
    dx = xx + 0.5 - cx[gy, gx]
    c, s = np.cos(theta[gy, gx]), np.sin(theta[gy, gx])
    u = (dx * c + dy * s) / a[gy, gx]
    v = (-dx * s + dy * c) / b[gy, gx]
    inside = (u * u + v * v) <= 1.0
    return np.where(inside, gy * g + gx + 1, 0).astype(np.int32)


def write_project(out: Path, size: int) -> Path:
    spec = layout(size)
    name = f"perf-{size}"
    folder, output = out / name, out / f"{name}_output"
    marker = out / f"{name}.perf-dataset.json"
    params = {**spec, "version": VERSION, "condition": CONDITION}
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) == params:
        return folder
    (folder / CONDITION).mkdir(parents=True, exist_ok=True)
    (output / "masks" / CONDITION).mkdir(parents=True, exist_ok=True)
    for image in range(1, spec["images"] + 1):
        base = f"field{image}"
        cells = _cells(spec, image)
        bright = cells[-1]
        labels = np.lib.format.open_memmap(output / "masks" / CONDITION / f"{base}_masks.npy", mode="w+",
                                           dtype="<i4", shape=(size, size))
        planes = [tifffile.memmap(folder / CONDITION / f"{base}_w{k + 1}.tif", shape=(size, size), dtype=np.uint16)
                  for k in range(spec["channels"])]
        for y0 in range(0, size, BAND):
            y1 = min(size, y0 + BAND)
            band = _band_labels(spec, cells, y0, y1)
            labels[y0:y1] = np.where(missed(spec, band), 0, band)
            noise = np.random.default_rng([size, image, y0])
            for k, plane in enumerate(planes):
                signal = bright[k][band] + noise.normal(200 + 50 * k, 30, band.shape).astype(np.float32)
                plane[y0:y1] = np.clip(signal, 0, 65535).astype(np.uint16)
        labels.flush()
        del labels
        for plane in planes:
            plane.flush()
        del planes
    marker.write_text(json.dumps(params), encoding="utf-8")
    return folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="where to write the projects (a temp dir whose path has a space)")
    parser.add_argument("--sizes", default="2048,16384", help="comma-separated sides (default 2048,16384)")
    parser.add_argument("--extra", default="", help="more sides, for the menu operation's scaling (e.g. 4096,8192)")
    args = parser.parse_args(argv)
    sizes = [int(s) for s in (args.sizes + "," + args.extra).split(",") if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        spec = layout(size)
        folder = write_project(args.out, size)
        print(f"{folder}: {spec['images']} image set(s), {size}x{size} x {spec['channels']} ch, "
              f"{spec['grid'] ** 2} cells each, {labelled_cells(size)} in the mask", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
