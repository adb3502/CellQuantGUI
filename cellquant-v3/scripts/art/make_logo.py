"""CellQuant's mark from a real cell: pick cells Cellpose outlined in the art images, simplify
each outline and its nucleus until they read at 16 px, and write the candidates and the icons.

Usage (from cellquant-v3, after segment_art.py):

    python -I scripts/art/make_logo.py <cache> <out dir> [<image id>:<cell label>]

Without a choice: writes <out dir>/candidates.png (each candidate at 256, 32 and 16 px, colour
and mono, on dark and light) and candidates.json, and prints them. With a choice: writes
frontend/src/lib/art/logo.ts, frontend/static/favicon.svg, the Tauri icon set in
desktop/src-tauri/icons (PNG sizes, icon.ico, icon.icns) and <out dir>/logo-*.png previews.
"""

from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from images import IMAGES  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
ICONS = os.path.join(ROOT, 'desktop', 'src-tauri', 'icons')

# Colours from the stains: F-actin (phalloidin) green outline, DAPI blue nucleus, on the black
# of a micrograph. Light-ground variants are darker so they keep contrast on white.
DARK = {'ground': (0, 0, 0), 'cell': (111, 212, 106), 'nucleus': (90, 140, 255)}
LIGHT = {'ground': (255, 255, 255), 'cell': (31, 122, 58), 'nucleus': (47, 95, 208)}
VIEW = 24.0
MARGIN = 2.2


def chaikin(pts: np.ndarray, rounds: int) -> np.ndarray:
    for _ in range(rounds):
        nxt = np.roll(pts, -1, axis=0)
        q = 0.75 * pts + 0.25 * nxt
        r = 0.25 * pts + 0.75 * nxt
        out = np.empty((len(pts) * 2, 2))
        out[0::2], out[1::2] = q, r
        pts = out
    return pts


def contour(mask: np.ndarray, tol: float) -> np.ndarray:
    from skimage.measure import approximate_polygon, find_contours

    c = max(find_contours(np.pad(mask.astype(np.uint8), 1), 0.5), key=len) - 1
    c = approximate_polygon(c, tol)
    if np.allclose(c[0], c[-1]):
        c = c[:-1]
    return c[:, ::-1]  # (x, y)


def candidates(cache: str) -> list[dict]:
    from skimage.measure import regionprops

    out = []
    for img in IMAGES:
        path = os.path.join(cache, f'{img.id}.npz')
        if not os.path.exists(path):
            continue
        z = np.load(path)
        cells, nuclei = z['cells'], z['nuclei']
        h, w = cells.shape
        for p in regionprops(cells):
            minr, minc, maxr, maxc = p.bbox
            if minr == 0 or minc == 0 or maxr == h or maxc == w or p.area < 0.004 * h * w:
                continue
            mask = cells == p.label
            inside = nuclei[mask]
            labs, counts = np.unique(inside[inside > 0], return_counts=True)
            if len(labs) != 1:
                continue  # exactly one nucleus
            nmask = (nuclei == labs[0]) & mask
            ratio = nmask.sum() / p.area
            if not 0.08 <= ratio <= 0.35:
                continue
            # Character: not a convex blob, not a tangle. Solidity in a middle band.
            if not 0.72 <= p.solidity <= 0.93:
                continue
            ny, nx = np.argwhere(nmask).mean(axis=0)
            offset = np.hypot(nx - p.centroid[1], ny - p.centroid[0]) / np.sqrt(p.area)
            score = (1 - p.solidity) * 2 + min(offset, 0.4) + 0.3 * p.eccentricity
            out.append({'image': img.id, 'label': int(p.label), 'solidity': round(float(p.solidity), 3),
                        'nucleus_ratio': round(float(ratio), 3), 'score': round(float(score), 3)})
    out.sort(key=lambda c: -c['score'])
    return out


def mark(cache: str, image: str, label: int) -> dict:
    z = np.load(os.path.join(cache, f'{image}.npz'))
    cells, nuclei = z['cells'], z['nuclei']
    mask = cells == label
    inside = nuclei[mask]
    labs, counts = np.unique(inside[inside > 0], return_counts=True)
    nmask = (nuclei == labs[np.argmax(counts)]) & mask
    ys, xs = np.nonzero(mask)
    size = max(np.ptp(ys), np.ptp(xs)) + 1
    cell = chaikin(contour(mask, size * 0.018), 3)
    nuc = chaikin(contour(nmask, size * 0.02), 3)
    # Fit the cell into the 24 x 24 box, centred, with a margin for the stroke.
    lo = cell.min(axis=0)
    hi = cell.max(axis=0)
    s = (VIEW - 2 * MARGIN) / (hi - lo).max()
    off = (VIEW - (hi - lo) * s) / 2
    fit = lambda pts: (pts - lo) * s + off  # noqa: E731
    return {'image': image, 'label': label, 'cell': fit(cell), 'nucleus': fit(nuc)}


def path_d(pts: np.ndarray) -> str:
    return 'M' + ' '.join(f'{x:.2f},{y:.2f}' for x, y in pts) + 'Z'


def render(m: dict, px: int, palette: dict, mono: bool = False, tile: bool = True) -> Image.Image:
    """The mark at `px`, drawn 8x larger and reduced (anti-aliased). Small sizes get a heavier line."""
    k = 8
    big = px * k
    sc = big / VIEW
    ground = palette['ground'] + (255,) if tile else (0, 0, 0, 0)
    im = Image.new('RGBA', (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if tile:
        r = round(big * 0.16)
        d.rounded_rectangle((0, 0, big - 1, big - 1), r, fill=ground)
    ink = (232, 232, 234) if mono and palette is DARK else (24, 25, 27) if mono else None
    stroke_units = 2.6 if px <= 16 else 2.2 if px <= 32 else 1.6
    width = max(1, round(stroke_units * sc))
    cell = [tuple(p) for p in (m['cell'] * sc)]
    nuc = [tuple(p) for p in (m['nucleus'] * sc)]
    d.polygon(nuc, fill=(ink or palette['nucleus']) + (255,))
    # The outline as a ring centred on the path (round joins, no segment seams): everything
    # within width/2 of the polygon's edge.
    from scipy import ndimage as ndi

    fill = Image.new('L', (big, big), 0)
    ImageDraw.Draw(fill).polygon(cell, fill=255)
    inside = np.asarray(fill) > 0
    half = width / 2
    ring = (ndi.distance_transform_edt(inside) <= half) & inside
    ring |= (ndi.distance_transform_edt(~inside) <= half) & ~inside
    layer = np.zeros((big, big, 4), np.uint8)
    layer[ring] = (ink or palette['cell']) + (255,)
    im.alpha_composite(Image.fromarray(layer, 'RGBA'))
    return im.resize((px, px), Image.LANCZOS)


def sheet(cands: list[dict], out: str):
    rows = []
    for m in cands:
        row = Image.new('RGBA', (256 + 32 + 16 + 256 + 32 + 16 + 70, 260), (40, 40, 44, 255))
        x = 4
        for pal in (DARK, LIGHT):
            for px in (256, 32, 16):
                row.alpha_composite(render(m, px, pal), (x, 2))
                x += px + 4
            x += 20
        rows.append(row)
    W = rows[0].width
    s = Image.new('RGBA', (W, 260 * len(rows)), (40, 40, 44, 255))
    for i, r in enumerate(rows):
        s.alpha_composite(r, (0, 260 * i))
    s.save(os.path.join(out, 'candidates.png'))


def write_logo(m: dict, out: str):
    cell, nuc = path_d(m['cell']), path_d(m['nucleus'])
    ts = f"""/**
 * CellQuant's mark: one real cell and its nucleus, as Cellpose (cpsam) outlined them in
 * the bundled micrograph "{m['image']}" (cell label {m['label']}), simplified to read at 16 px.
 * Generated by scripts/art/make_logo.py; do not edit by hand.
 */
export const LOGO = {{
	viewBox: '0 0 {VIEW:g} {VIEW:g}',
	cell: '{cell}',
	nucleus: '{nuc}',
	/** Outline width in viewBox units at 24 px and up, and at 20 px and below. */
	stroke: 1.6,
	strokeSmall: 2.4,
	source: {{ image: '{m['image']}', label: {m['label']} }}
}} as const;
"""
    with open(os.path.join(ROOT, 'frontend', 'src', 'lib', 'art', 'logo.ts'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(ts)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<rect width="24" height="24" rx="3.8" fill="#000"/>'
           f'<path d="{nuc}" fill="#5A8CFF"/>'
           f'<path d="{cell}" fill="none" stroke="#6FD46A" stroke-width="2.2" stroke-linejoin="round"/></svg>\n')
    with open(os.path.join(ROOT, 'frontend', 'static', 'favicon.svg'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(svg)
    with open(os.path.join(out, 'logo.svg'), 'w', encoding='utf-8') as f:
        f.write(svg)

    # Tauri icons: every PNG already in the folder is regenerated at its own size.
    sizes = {}
    for name in os.listdir(ICONS):
        if name.lower().endswith('.png'):
            with Image.open(os.path.join(ICONS, name)) as old:
                sizes[name] = old.size[0]
    for name, px in sizes.items():
        render(m, px, DARK).save(os.path.join(ICONS, name))
    ico_sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    frames = [render(m, px, DARK) for px in ico_sizes]
    frames[-1].save(os.path.join(ICONS, 'icon.ico'), format='ICO', sizes=[(p, p) for p in ico_sizes],
                    append_images=frames[:-1])
    render(m, 1024, DARK).save(os.path.join(ICONS, 'icon.icns'), format='ICNS')
    for px in (16, 32, 256):
        for tag, pal in (('dark', DARK), ('light', LIGHT)):
            render(m, px, pal).save(os.path.join(out, f'logo-{px}-{tag}.png'))
            render(m, px, pal, mono=True, tile=False).save(os.path.join(out, f'logo-{px}-{tag}-mono.png'))
    print('icons', sorted(sizes.items()), 'ico', ico_sizes)


def main(cache: str, out: str, choice: str | None) -> int:
    os.makedirs(out, exist_ok=True)
    if choice:
        image, label = choice.split(':')
        write_logo(mark(cache, image, int(label)), out)
        return 0
    found = candidates(cache)
    # The best few, at most two per image, so the choice is between different cells.
    picked, per = [], {}
    for c in found:
        if per.get(c['image'], 0) >= 2:
            continue
        per[c['image']] = per.get(c['image'], 0) + 1
        picked.append(c)
        if len(picked) == 8:
            break
    with open(os.path.join(out, 'candidates.json'), 'w', encoding='utf-8') as f:
        json.dump(picked, f, indent=1)
    for i, c in enumerate(picked):
        print(i, c)
    sheet([mark(cache, c['image'], c['label']) for c in picked], out)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
