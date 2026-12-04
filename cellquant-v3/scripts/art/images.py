"""The bundled art images: where each came from, its licence and how it is cut.

Dropped after segmenting (Cellpose outlines not good enough to show): the ImageJ BPAE sample
(one cell outline cuts across a cell) and the Düsseldorf MEF mitochondria image (cpsam found
the nuclei, not the cells). Not used for licence reasons: the NIGMS fibroblast (credited to
university authors, so the PD-USGov tag is doubtful).

Each entry is checked by hand on the file's own Wikimedia Commons page (the licence
template in the page source). Only public domain, CC0 and CC BY are accepted.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ArtImage:
    id: str
    commons_title: str
    title: str
    author: str
    licence: str
    licence_url: str
    # Channels as they appear in the RGB file: (rgb index, stain, structure, display colour)
    channels: tuple
    nucleus_channel: int
    # Crop in original pixels (left, top, right, bottom) before resizing; None = whole image.
    crop: tuple | None = None
    # Longest side of the working copy that is segmented (<= 1024; Cellpose runs on the CPU).
    work: int = 640
    # Longest side of the displayed WebP (hero images are larger).
    display: int = 1024
    # Write per-channel layers for the split/merge motif.
    layers: bool = False
    # Micrometres per original pixel when the original carries a scale bar.
    um_per_px: float | None = None
    notes: str = ''
    tags: tuple = field(default_factory=tuple)

    @property
    def source_url(self) -> str:
        return 'https://commons.wikimedia.org/wiki/' + self.commons_title.replace(' ', '_')


BLUE, GREEN, RED = 2, 1, 0

IMAGES = [
    ArtImage(
        id='osteosarcoma',
        commons_title='File:Osteosarcoma cells stained for actin, microtubules, and nuclei (dark).png',
        title='Osteosarcoma cells',
        author='Howard Vindin',
        licence='CC BY 4.0',
        licence_url='https://creativecommons.org/licenses/by/4.0/',
        channels=((RED, 'DAPI', 'Nuclei', '#FF6B6B'), (GREEN, 'Anti-tubulin', 'Microtubules', '#7EE081'),
                  (BLUE, 'Phalloidin', 'F-actin', '#6C8CFF')),
        nucleus_channel=RED,
        display=1600,
        tags=('hero',),
    ),
    ArtImage(
        id='bpae-rod-1',
        commons_title='File:Bovine Pulmonary Artery Endothelial Cells Fluorescent Image.jpg',
        title='Bovine pulmonary artery endothelial cells',
        author='Erin Rod',
        licence='CC BY 4.0',
        licence_url='https://creativecommons.org/licenses/by/4.0/',
        channels=((BLUE, 'Nuclear stain', 'Nuclei', '#5A8CFF'), (GREEN, 'Phalloidin', 'F-actin', '#6FD46A'),
                  (RED, 'Mitochondrial stain', 'Mitochondria', '#FF7A3D')),
        nucleus_channel=BLUE,
        display=1600,
        tags=('hero', 'sample'),
    ),
    ArtImage(
        id='bpae-rod-2',
        commons_title='File:Bovine Pulmonary Artery Endothelial Cells Fluorescent Image 2.jpg',
        title='Bovine pulmonary artery endothelial cells',
        author='Erin Rod',
        licence='CC BY 4.0',
        licence_url='https://creativecommons.org/licenses/by/4.0/',
        channels=((BLUE, 'Nuclear stain', 'Nuclei', '#5A8CFF'), (GREEN, 'Phalloidin', 'F-actin', '#6FD46A'),
                  (RED, 'Mitochondrial stain', 'Mitochondria', '#FF7A3D')),
        nucleus_channel=BLUE,
        layers=True,
        tags=('sample',),
    ),
    ArtImage(
        id='bpae-rod-3',
        commons_title='File:Bovine Pulmonary Artery Endothelial Cells Fluorescent Image 3.jpg',
        title='Bovine pulmonary artery endothelial cells',
        author='Erin Rod',
        licence='CC BY 4.0',
        licence_url='https://creativecommons.org/licenses/by/4.0/',
        channels=((BLUE, 'Nuclear stain', 'Nuclei', '#5A8CFF'), (GREEN, 'Phalloidin', 'F-actin', '#6FD46A'),
                  (RED, 'Mitochondrial stain', 'Mitochondria', '#FF7A3D')),
        nucleus_channel=BLUE,
        tags=('sample',),
    ),
    ArtImage(
        id='muntjac',
        commons_title='File:Indian Muntjac fibroblast cells (24271618921).jpg',
        title='Indian muntjac fibroblasts',
        author='ZEISS Microscopy (sample courtesy of Michael W. Davidson, Florida State University)',
        licence='CC BY 2.0',
        licence_url='https://creativecommons.org/licenses/by/2.0/',
        channels=((BLUE, 'DAPI', 'Nuclei', '#5A8CFF'), (GREEN, 'Alexa Fluor 488 phalloidin', 'F-actin', '#6FD46A'),
                  (RED, 'MitoTracker Red CMXRos', 'Mitochondria', '#FF5C5C')),
        nucleus_channel=BLUE,
        # The bottom rows carry a burned-in scale bar; cut it off (our own bar is drawn instead).
        crop=(0, 0, 1923, 1110),
        um_per_px=20 / 215,  # burned-in 20 µm bar is 215 px long
        notes='Cropped to remove the burned-in scale bar.',
    ),
]
