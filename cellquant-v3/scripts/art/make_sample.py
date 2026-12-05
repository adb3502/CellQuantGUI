"""The bundled sample experiment ("Try it with sample images"), from the Cell Painting Gallery (CC0).

Usage (from cellquant-v3; each well's downloads in their own folder, Python run with -I):

    python -I scripts/art/make_sample.py <dir holding dl-cpg-r07c09 and dl-cpg-r07c23>

Source: cpg0000-jump-pilot, plate BR00117011 (JUMP-Target-1 compound plate, U2OS cells,
48 h, no anomaly listed in the dataset's experiment metadata; 20x, 0.598 um/px,
1080 x 1080 px, 16-bit), files named as on the Phenix,
<well>f<site>-ch<n>.tiff. Channels used: ch5 DNA (Hoechst), ch2 AGP (phalloidin + WGA:
actin, Golgi, plasma membrane; outlines the whole cell), ch1 Mito (MitoTracker).

Chosen because a default run must quantify many whole cells in every image: U2OS at 20x are
about 60-80 px across, so a 1024 px field holds dozens of cells clear of the edge (the earlier
BPAE crops quantified 0 cells with the default border filter, and BBBC007 has no marker
channel, so the default run quantified nothing). Three channels so that the default roles are
nuclear (DNA), whole cell (Actin) and one marker (Mito) to quantify.

Writes src/cellquant/samples/u2os/<DMSO|BAY-87-2243>/u2os<n>_<DNA|Actin|Mito>.tif + README.txt.
Each field is the centre 1024 x 1024 px of the source. To keep the bundle small the 16-bit
intensities are divided by a power of two per channel (CHANNELS), the same for every image, so
the two conditions stay comparable; the files are still 16-bit.
"""
from __future__ import annotations

import os
import shutil
import sys

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
SAMPLES = os.path.join(ROOT, 'src', 'cellquant', 'samples', 'u2os')

# (condition, well, sites): G09 is a DMSO well, G23 BAY-87-2243 (mitochondrial complex I
# inhibitor). The densest three of the nine sites of each well.
CHOICE = (
    ('DMSO', 'r07c09', ('02', '03', '09')),
    ('BAY-87-2243', 'r07c23', ('03', '04', '07')),
)
# (Phenix channel, file token, right shift)
CHANNELS = ((5, 'DNA', 7), (2, 'Actin', 7), (1, 'Mito', 5))
SIZE = 1024

README = """CellQuant sample images

Human U2OS osteosarcoma cells, Cell Painting stains. Three channels per image
set, one 16-bit grayscale TIFF each:
  DNA   - Hoechst, nuclei
  Actin - phalloidin + wheat germ agglutinin (actin, Golgi, plasma membrane);
          outlines the whole cell
  Mito  - MitoTracker, mitochondria (the marker to quantify)

DMSO         - three fields of well G09, solvent control
BAY-87-2243  - three fields of well G23, BAY-87-2243 (a mitochondrial
               complex I inhibitor)
Plate BR00117011 (JUMP-Target-1 compound plate), 48 h; dose as in the source
metadata.

Source: Cell Painting Gallery, dataset cpg0000-jump-pilot (Chandrasekaran et
al., "Three million images and morphological profiles of cells treated with
matched chemical and genetic perturbations", Nature Methods, 2024),
https://registry.opendata.aws/cellpainting-gallery/
Licence: CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/).

Changes: the centre 1024 x 1024 px of each 1080 x 1080 px field (20x,
0.598 um per pixel); intensities divided by 128 (DNA, Actin) or 32 (Mito),
the same for every image, to keep the files small; files renamed.
"""


def main(src: str) -> int:
    if os.path.isdir(SAMPLES):
        shutil.rmtree(SAMPLES)
    off = (1080 - SIZE) // 2
    for condition, well, sites in CHOICE:
        out = os.path.join(SAMPLES, condition)
        os.makedirs(out)
        for n, site in enumerate(sites, start=1):
            for ch, token, shift in CHANNELS:
                a = tifffile.imread(os.path.join(src, f'dl-cpg-{well}', f'{well}f{site}-ch{ch}.tiff'))
                if a.shape != (1080, 1080) or a.dtype != np.uint16:
                    raise SystemExit(f'{well} f{site} ch{ch} is {a.dtype} {a.shape}, expected 1080 x 1080 uint16')
                b = (a[off:off + SIZE, off:off + SIZE] >> shift).astype(np.uint16)
                name = f'u2os{n}_{token}.tif'
                tifffile.imwrite(os.path.join(out, name), b, compression='zlib', predictor=True,
                                 compressionargs={'level': 9})
                print(condition, name, b.shape, b.dtype, 'max', int(b.max()),
                      os.path.getsize(os.path.join(out, name)) // 1000, 'KB')
    with open(os.path.join(SAMPLES, 'README.txt'), 'w', encoding='utf-8', newline='\r\n') as f:
        f.write(README)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
