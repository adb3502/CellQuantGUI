"""A small synthetic dataset for the desktop smoke tests, written only into a temp directory.

Two condition folders (``cond A``, ``cond B``), each with one image set ``img1`` of three 1300x700 u16
channels: ``_w1`` (cytoplasm), ``_w2`` (nuclei), ``_w3`` (a marker, so the analysis has something to
quantify). Each image has 45 non-overlapping elliptical cells at random places, so the picture is
not symmetric and a flipped or shuffled display does not correlate with it. 1300x700 is not a
multiple of the 512-pixel tile, so it also gives cropped edge tiles and three pyramid levels.

Deterministic (fixed seeds). Run directly to write one: ``python synthetic_dataset.py <temp dir>``.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

HEIGHT, WIDTH = 700, 1300
CONDITIONS = ("cond A", "cond B")
CELLS = 45


def _inside_temp(path: Path) -> bool:
    temp = Path(tempfile.gettempdir()).resolve()
    resolved = path.resolve()
    return resolved == temp or temp in resolved.parents


def write_synthetic_dataset(dest: Path) -> Path:
    """Write the dataset into ``dest`` (created; must be inside the system temp directory)."""
    dest = Path(dest)
    if not _inside_temp(dest):
        raise ValueError(f"the synthetic dataset is written only under {tempfile.gettempdir()}, not {dest}")
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    for c, condition in enumerate(CONDITIONS):
        rng = np.random.default_rng(100 + c)
        cyto, nuclei, marker = (np.zeros((HEIGHT, WIDTH)) for _ in range(3))
        placed: list[tuple[float, float, float]] = []
        while len(placed) < CELLS:
            y, x = rng.uniform(40, HEIGHT - 40), rng.uniform(40, WIDTH - 40)
            r = rng.uniform(18, 32)
            if any(np.hypot(y - py, x - px) < r + pr + 6 for py, px, pr in placed):
                continue
            placed.append((y, x, r))
            a, b, theta = r, r * rng.uniform(0.7, 1.0), rng.uniform(0, np.pi)
            dy, dx = yy - y, xx - x
            u = (dx * np.cos(theta) + dy * np.sin(theta)) / a
            v = (-dx * np.sin(theta) + dy * np.cos(theta)) / b
            d = u * u + v * v
            cyto += (d <= 1) * rng.uniform(1500, 4000)
            nuclei += (d <= 0.3) * rng.uniform(3000, 6000)
            marker += (d <= 1) * rng.uniform(500, 5000)
        planes = {
            "w1": ndi.gaussian_filter(cyto, 1.5) + rng.normal(200, 30, cyto.shape),
            "w2": ndi.gaussian_filter(nuclei, 1.5) + rng.normal(150, 25, cyto.shape),
            "w3": ndi.gaussian_filter(marker, 1.5) + rng.normal(300, 40, cyto.shape),
        }
        folder = dest / condition
        folder.mkdir(parents=True, exist_ok=True)
        for suffix, plane in planes.items():
            tifffile.imwrite(folder / f"img1_{suffix}.tif", np.clip(plane, 0, 65535).astype(np.uint16))
    return dest


if __name__ == "__main__":
    print(write_synthetic_dataset(Path(sys.argv[1])))
