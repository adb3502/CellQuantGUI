CellQuant sample images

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
