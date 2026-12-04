"""Segment the art images once with CellQuant's own Cellpose engine (cpsam, CPU).

Usage (from cellquant-v3, with the project venv):

    python -I scripts/art/segment_art.py <downloads> <cache> [<id> ...]

<downloads> holds one folder per image id (see images.py) containing `original.<ext>`,
fetched from the image's Commons page. Writes <cache>/<id>.npz with the working RGB
image (longest side `work` px), the cell masks (Cellpose cpsam on the merged image, CPU)
and the nucleus masks. Already-segmented ids are kept; with ids, only those are done.

Nuclei: the nuclear channel thresholded (Otsu) inside each Cellpose cell, holes filled, the
largest piece kept. The nuclear stains here are high-contrast, and a second cpsam pass would
double a CPU run that already takes about eight minutes per image on the build machine.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
# Run with -I (the inputs are downloaded files): -I ignores PYTHONPATH, so add the paths here.
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.normpath(os.path.join(HERE, '..', '..', 'src')))
from images import IMAGES, ArtImage  # noqa: E402

Image.MAX_IMAGE_PIXELS = 60_000_000


def working_copy(img: ArtImage, src_dir: str) -> np.ndarray:
    folder = os.path.join(src_dir, img.id)
    name = next(n for n in os.listdir(folder) if n.startswith('original'))
    im = Image.open(os.path.join(folder, name)).convert('RGB')
    if img.crop:
        im = im.crop(img.crop)
    scale = min(1.0, img.work / max(im.size))
    if scale < 1.0:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    return np.asarray(im)


def nuclei_in_cells(channel: np.ndarray, cells: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi
    from skimage.filters import gaussian, threshold_otsu

    smooth = gaussian(channel.astype(float), 1.0)
    fg = smooth > threshold_otsu(smooth)
    out = np.zeros_like(cells)
    for lab in range(1, int(cells.max()) + 1):
        inside = fg & (cells == lab)
        if not inside.any():
            continue
        pieces, n = ndi.label(inside)
        sizes = ndi.sum(inside, pieces, range(1, n + 1))
        keep = ndi.binary_fill_holes(pieces == (int(np.argmax(sizes)) + 1))
        out[keep] = lab
    return out


def main(src_dir: str, cache_dir: str, only: list[str]) -> int:
    from cellquant.core.segmentation.cellpose_engine import CellposeEngine

    os.makedirs(cache_dir, exist_ok=True)
    engine = CellposeEngine(model_type='cpsam', use_gpu=False)
    for img in IMAGES:
        if only and img.id not in only:
            continue
        out = os.path.join(cache_dir, f'{img.id}.npz')
        if os.path.exists(out):
            print(img.id, 'cached')
            continue
        rgb = working_copy(img, src_dir)
        t = time.time()
        cells = engine.segment_single(rgb, diameter=0).masks.astype(np.uint16)
        nuclei = nuclei_in_cells(rgb[..., img.nucleus_channel], cells)
        np.savez_compressed(out, rgb=rgb, cells=cells, nuclei=nuclei)
        print(img.id, rgb.shape, 'cells', cells.max(), 'nuclei', nuclei.max(), f'{time.time() - t:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
