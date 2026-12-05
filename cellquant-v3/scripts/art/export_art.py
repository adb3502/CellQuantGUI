"""Turn the segmented art images into the app's bundled assets.

Usage (from cellquant-v3, with the project venv, after segment_art.py):

    python -I scripts/art/export_art.py <downloads> <cache> [<preview dir>]

Writes, for every image in images.py:
  frontend/static/art/<id>.webp                 the merged image (display size)
  frontend/static/art/<id>-<structure>.webp     one coloured layer per channel (layers=True only)
  frontend/src/lib/art/data/<id>.json           cell and nucleus outlines as SVG path data
plus frontend/src/lib/art/catalog.json (titles, credits, channels, scale) and
frontend/static/art/CREDITS.md. With a preview dir, also writes an overlay PNG per image for
checking the masks by eye. The sample experiment is scripts/art/make_sample.py.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from images import IMAGES, ArtImage  # noqa: E402

Image.MAX_IMAGE_PIXELS = 60_000_000
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
STATIC = os.path.join(ROOT, 'frontend', 'static', 'art')
DATA = os.path.join(ROOT, 'frontend', 'src', 'lib', 'art', 'data')

# Cells smaller than this fraction of the image area are dropped (debris, fragments).
MIN_CELL_FRACTION = 0.0008
MIN_NUCLEUS_FRACTION = 0.00015


def original(img: ArtImage, src: str) -> Image.Image:
    folder = os.path.join(src, img.id)
    name = next(n for n in os.listdir(folder) if n.startswith('original'))
    im = Image.open(os.path.join(folder, name)).convert('RGB')
    return im.crop(img.crop) if img.crop else im


def resized(im: Image.Image, longest: int) -> Image.Image:
    s = min(1.0, longest / max(im.size))
    return im if s == 1.0 else im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)


# ── contours ──

def chaikin(pts: np.ndarray, rounds: int = 2) -> np.ndarray:
    for _ in range(rounds):
        nxt = np.roll(pts, -1, axis=0)
        q = 0.75 * pts + 0.25 * nxt
        r = 0.25 * pts + 0.75 * nxt
        pts = np.empty((len(pts) * 2, 2))
        pts[0::2], pts[1::2] = q, r
    return pts


def outline(mask: np.ndarray, tolerance: float) -> np.ndarray | None:
    from skimage.measure import approximate_polygon, find_contours

    padded = np.pad(mask.astype(np.uint8), 1)
    contours = find_contours(padded, 0.5)
    if not contours:
        return None
    c = max(contours, key=len) - 1  # undo the pad; (row, col)
    c = approximate_polygon(c, tolerance)
    if len(c) < 4:
        return None
    c = c[:-1] if np.allclose(c[0], c[-1]) else c
    return chaikin(c[:, ::-1])  # (x, y)


def path_d(pts: np.ndarray) -> str:
    q = np.round(pts, 1)
    def fmt(v):
        return '%g' % v

    body = ' '.join(f'{fmt(x)},{fmt(y)}' for x, y in q)
    return f'M{body}Z'


def outlines_for(cells: np.ndarray, nuclei: np.ndarray) -> list[dict]:
    from skimage.measure import regionprops

    h, w = cells.shape
    area_px = h * w
    out = []
    nuc_props = {p.label: p for p in regionprops(nuclei)}
    for p in regionprops(cells):
        if p.area < MIN_CELL_FRACTION * area_px:
            continue
        mask = cells == p.label
        pts = outline(mask, tolerance=1.0)
        if pts is None:
            continue
        # The nucleus most of whose pixels fall inside this cell.
        inside = nuclei[mask]
        labels, counts = np.unique(inside[inside > 0], return_counts=True)
        nuc_d = None
        for lab, cnt in sorted(zip(labels, counts), key=lambda t: -t[1]):
            np_ = nuc_props[lab]
            if cnt >= 0.6 * np_.area and np_.area >= MIN_NUCLEUS_FRACTION * area_px:
                npts = outline(nuclei == lab, tolerance=0.8)
                if npts is not None:
                    nuc_d = path_d(npts)
                break
        minr, minc, maxr, maxc = p.bbox
        out.append({
            'd': path_d(pts),
            'n': nuc_d,
            'c': [round(p.centroid[1], 1), round(p.centroid[0], 1)],
            'a': int(p.area),
            'edge': bool(minr == 0 or minc == 0 or maxr == h or maxc == w),
        })
    # Reading order for "one by one" motifs: left to right in loose rows.
    out.sort(key=lambda c: (round(c['c'][1] / (h / 4)), c['c'][0]))
    return out


# ── assets ──

def write_webp(im: Image.Image, path: str, quality: int = 80) -> int:
    im.save(path, 'WEBP', quality=quality, method=6)
    return os.path.getsize(path)


def channel_layer(im: Image.Image, idx: int) -> Image.Image:
    a = np.asarray(im).copy()
    for k in range(3):
        if k != idx:
            a[..., k] = 0
    return Image.fromarray(a)


def preview(rgb: np.ndarray, cells: list[dict], path: str):
    im = Image.fromarray(rgb).convert('RGB')
    d = ImageDraw.Draw(im)
    for c in cells:
        for key, col in (('d', (255, 255, 255)), ('n', (255, 230, 0))):
            if not c[key]:
                continue
            pts = [tuple(map(float, xy.split(','))) for xy in c[key][1:-1].split(' ')]
            d.line(pts + [pts[0]], fill=col, width=1)
    im.save(path)


SAMPLE_CREDIT = [
    '## Sample experiment (`src/cellquant/samples/u2os`)',
    '',
    '- Human U2OS cells, Cell Painting stains (DNA, actin/Golgi/plasma membrane, mitochondria):',
    '  Cell Painting Gallery dataset cpg0000-jump-pilot, plate BR00117011, wells G09 (DMSO) and',
    '  G23 (BAY-87-2243) (Chandrasekaran et al., Nature Methods, 2024),',
    '  https://registry.opendata.aws/cellpainting-gallery/',
    '- Licence: CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/',
    '- Six fields (three per well): the centre 1024 x 1024 px of each 1080 x 1080 px field;',
    '  intensities divided by 128 (DNA, Actin) or 32 (Mito), the same for every image; still',
    '  16-bit. Built by scripts/art/make_sample.py. See README.txt there.',
    '',
]


def write_credits():
    lines = [
        '# Credits for the bundled images and typefaces',
        '',
        'Every image here is a public micrograph used under its licence. The app shows the same',
        'list under Help > About CellQuant > Image credits. Nothing is fetched at runtime.',
        '',
        'Modifications common to all images: resized (longest side as shipped), re-encoded as WebP;',
        'cell and nucleus outlines computed with Cellpose (cpsam) on a reduced copy and drawn over',
        'the image in the app. Per-channel layers (where present) keep one RGB channel each.',
        '',
    ]
    for img in IMAGES:
        stains = ', '.join(f'{st} ({s})' for _, s, st, _ in img.channels)
        lines += [
            f'## {img.title} (`{img.id}`)',
            '',
            f'- Author: {img.author}',
            f'- Source: {img.source_url}',
            f'- Licence: {img.licence} ({img.licence_url})',
            f'- Channels: {stains}',
        ]
        if img.notes:
            lines.append(f'- Further changes: {img.notes}')
        lines.append('')
    lines += [
        *SAMPLE_CREDIT,
        '',
        '## Typefaces',
        '',
        '- Source Sans 3 and Source Code Pro, Copyright 2010-2020 Adobe, SIL Open Font License 1.1',
        '  (text in OFL-Source.txt). Bundled from the @fontsource packages.',
        '',
    ]
    with open(os.path.join(STATIC, 'CREDITS.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))


def main(src: str, cache: str, preview_dir: str | None) -> int:
    os.makedirs(STATIC, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)
    catalog = []
    total = 0
    for img in IMAGES:
        z = np.load(os.path.join(cache, f'{img.id}.npz'))
        rgb, cells_m, nuclei_m = z['rgb'], z['cells'], z['nuclei']
        h, w = cells_m.shape
        cells = outlines_for(cells_m, nuclei_m)
        with open(os.path.join(DATA, f'{img.id}.json'), 'w', encoding='utf-8') as f:
            json.dump({'id': img.id, 'w': w, 'h': h, 'cells': cells}, f, separators=(',', ':'))
        full = original(img, src)
        disp = resized(full, img.display)
        total += write_webp(disp, os.path.join(STATIC, f'{img.id}.webp'))
        layers = []
        if img.layers:
            for idx, stain, structure, colour in img.channels:
                name = f'{img.id}-{structure.lower().replace(" ", "-")}.webp'
                total += write_webp(channel_layer(disp, idx), os.path.join(STATIC, name), quality=78)
                layers.append(name)
        if preview_dir:
            preview(rgb, cells, os.path.join(preview_dir, f'{img.id}.png'))
        # Micrometres per working-copy pixel.
        um = img.um_per_px * (full.width / w) if img.um_per_px else None
        catalog.append({
            'id': img.id,
            'title': img.title,
            'author': img.author,
            'licence': img.licence,
            'licenceUrl': img.licence_url,
            'source': img.source_url,
            'notes': img.notes,
            'w': w,
            'h': h,
            'umPerPx': round(um, 5) if um else None,
            'channels': [{'stain': s, 'structure': st, 'colour': col, 'layer': (layers[i] if layers else None)}
                         for i, (_, s, st, col) in enumerate(img.channels)],
            'cells': len(cells),
            'nuclei': sum(1 for c in cells if c['n']),
        })
        print(f'{img.id:18} {w}x{h} cells {len(cells):3} with nucleus {catalog[-1]["nuclei"]:3}')
    with open(os.path.join(ROOT, 'frontend', 'src', 'lib', 'art', 'catalog.json'), 'w', encoding='utf-8') as f:
        json.dump(catalog, f, indent=1, ensure_ascii=False)
    write_credits()
    print('static art bytes', total)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
