import type { TileReq } from './protocol';

/**
 * The editor's view, as pure functions. `cx, cy` are the image pixels at the
 * canvas centre, `zoom` is device pixels per image (level-0) pixel, and
 * `width, height` are the canvas size in device pixels. Image `y` grows
 * downward, like screen `y`: row 0 is at the top.
 */

export interface Viewport {
	cx: number;
	cy: number;
	zoom: number;
	width: number;
	height: number;
}

/** The image's size and tiling, as `OpenInfo` gives it. */
export interface ImageGrid {
	width: number;
	height: number;
	tile: number;
	levels: number;
}

export interface TileKey {
	level: number;
	tx: number;
	ty: number;
}

export const MIN_ZOOM = 1 / 512;
export const MAX_ZOOM = 64;

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function screenToImage(v: Viewport, sx: number, sy: number): [number, number] {
	return [v.cx + (sx - v.width / 2) / v.zoom, v.cy + (sy - v.height / 2) / v.zoom];
}

export function imageToScreen(v: Viewport, x: number, y: number): [number, number] {
	return [(x - v.cx) * v.zoom + v.width / 2, (y - v.cy) * v.zoom + v.height / 2];
}

/** Zoom by `factor`, keeping the image point under screen point `(sx, sy)` where it is. */
export function zoomAt(v: Viewport, sx: number, sy: number, factor: number): Viewport {
	const [x, y] = screenToImage(v, sx, sy);
	const zoom = clamp(v.zoom * factor, MIN_ZOOM, MAX_ZOOM);
	return { ...v, zoom, cx: x - (sx - v.width / 2) / zoom, cy: y - (sy - v.height / 2) / zoom };
}

/** Move the image by `(dx, dy)` device pixels, as a drag does. */
export function panBy(v: Viewport, dx: number, dy: number): Viewport {
	return { ...v, cx: v.cx - dx / v.zoom, cy: v.cy - dy / v.zoom };
}

/** The whole image, centred, as large as fits. */
export function fit(v: Viewport, imgW: number, imgH: number): Viewport {
	const zoom = clamp(Math.min(v.width / imgW, v.height / imgH), MIN_ZOOM, MAX_ZOOM);
	return { ...v, zoom, cx: imgW / 2, cy: imgH / 2 };
}

/** One image pixel per device pixel, same centre. */
export function oneToOne(v: Viewport): Viewport {
	return { ...v, zoom: 1 };
}

/** Centre on `bbox` `[x0, y0, x1, y1)` so it fills `fill` of the view, zooming no further than `maxZoom`. */
export function centreOnBox(
	v: Viewport,
	bbox: [number, number, number, number],
	fill = 0.4,
	maxZoom = 8
): Viewport {
	const [x0, y0, x1, y1] = bbox;
	const bw = Math.max(1, x1 - x0);
	const bh = Math.max(1, y1 - y0);
	const zoom = clamp(Math.min((fill * v.width) / bw, (fill * v.height) / bh, maxZoom), MIN_ZOOM, MAX_ZOOM);
	return { ...v, zoom, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
}

/** The pyramid level drawn at `zoom`: the finest level that is not finer than the screen. */
export function levelFor(zoom: number, levels: number): number {
	return clamp(Math.floor(Math.log2(1 / zoom)), 0, levels - 1);
}

/** A level's size: each level halves the previous one, rounding up. */
export function levelSize(imgW: number, imgH: number, level: number): [number, number] {
	let [w, h] = [imgW, imgH];
	for (let i = 0; i < level; i++) [w, h] = [Math.ceil(w / 2), Math.ceil(h / 2)];
	return [w, h];
}

/** The tiles of `level` that the view shows, plus `margin` tiles around them, within the image. */
export function visibleTiles(
	v: Viewport,
	imgW: number,
	imgH: number,
	tile: number,
	level: number,
	margin = 1
): TileKey[] {
	const [lw, lh] = levelSize(imgW, imgH, level);
	const cols = Math.ceil(lw / tile);
	const rows = Math.ceil(lh / tile);
	const span = tile * 2 ** level; // level-0 pixels per tile
	const [x0, y0] = screenToImage(v, 0, 0);
	const [x1, y1] = screenToImage(v, v.width, v.height);
	const tx0 = Math.max(0, Math.floor(x0 / span) - margin);
	const ty0 = Math.max(0, Math.floor(y0 / span) - margin);
	const tx1 = Math.min(cols - 1, Math.ceil(x1 / span) - 1 + margin);
	const ty1 = Math.min(rows - 1, Math.ceil(y1 / span) - 1 + margin);
	const out: TileKey[] = [];
	for (let ty = ty0; ty <= ty1; ty++) for (let tx = tx0; tx <= tx1; tx++) out.push({ level, tx, ty });
	return out;
}

/**
 * Every tile the view needs, most needed first: the coarsest tile of each
 * layer (every other level falls back to it), then the tiles of the drawn
 * level within `margin` of the view, nearest the centre first.
 */
export function tilesForView(v: Viewport, grid: ImageGrid, layers: number[], margin = 1): TileReq[] {
	const out: TileReq[] = [];
	const coarsest = grid.levels - 1;
	for (const layer of layers) out.push({ layer, level: coarsest, tx: 0, ty: 0 });
	const level = levelFor(v.zoom, grid.levels);
	const span = grid.tile * 2 ** level;
	const near = (t: TileKey) => Math.hypot((t.tx + 0.5) * span - v.cx, (t.ty + 0.5) * span - v.cy);
	const tiles = visibleTiles(v, grid.width, grid.height, grid.tile, level, margin).sort((a, b) => near(a) - near(b));
	for (const t of tiles) {
		if (t.level === coarsest) continue; // listed above
		for (const layer of layers) out.push({ layer, level: t.level, tx: t.tx, ty: t.ty });
	}
	return out;
}

/**
 * `needed` with each channel tile of a level not built yet (finer than its
 * channel's `readyFrom`) replaced by the tile covering it at the finest level
 * that is, once each: the renderer draws that until the finer one lands.
 * Label tiles (layer 0) are read from the mask and always ready.
 */
export function limitToReady(needed: readonly TileReq[], readyFrom: readonly number[]): TileReq[] {
	const out: TileReq[] = [];
	const seen = new Set<string>();
	for (const r of needed) {
		const from = r.layer === 0 ? 0 : (readyFrom[r.layer - 1] ?? 0);
		const shift = Math.max(0, from - r.level);
		const t = shift ? { layer: r.layer, level: from, tx: r.tx >> shift, ty: r.ty >> shift } : r;
		const key = `${t.layer}/${t.level}/${t.tx}/${t.ty}`;
		if (seen.has(key)) continue;
		seen.add(key);
		out.push(t);
	}
	return out;
}

/**
 * The tiles of `needed` to fetch now: those not held (`held`), and while the
 * zoom is still changing (`settling`) only the coarsest level's, so a zoom
 * does not stream every level it passes through.
 */
export function tilesToFetch(needed: readonly TileReq[], held: (r: TileReq, i: number) => boolean, settling: boolean, coarsest: number): TileReq[] {
	return needed.filter((r, i) => !held(r, i) && (!settling || r.level === coarsest));
}

/**
 * `reqs` in batches of at most `maxBytes` (by `bytesOf`; a request larger than
 * that is a batch of its own), at most `slots` batches (the rest wait for a
 * batch in flight to land).
 */
export function takeBatches<T>(reqs: readonly T[], bytesOf: (r: T) => number, maxBytes: number, slots: number): T[][] {
	const out: T[][] = [];
	let batch: T[] = [];
	let bytes = 0;
	for (const r of reqs) {
		if (out.length >= slots) break;
		const b = bytesOf(r);
		if (batch.length && bytes + b > maxBytes) {
			out.push(batch);
			batch = [];
			bytes = 0;
			if (out.length >= slots) break;
		}
		batch.push(r);
		bytes += b;
	}
	if (batch.length && out.length < slots) out.push(batch);
	return out;
}

/**
 * A pointer position in canvas device pixels. The scale is the canvas's own
 * backing size over its on-screen size, not `devicePixelRatio`, which can
 * change (another monitor) before the backing store is resized.
 */
export function clientToDevice(
	clientX: number,
	clientY: number,
	rect: { left: number; top: number; width: number; height: number },
	deviceW: number,
	deviceH: number
): [number, number] {
	const sx = rect.width > 0 ? deviceW / rect.width : 1;
	const sy = rect.height > 0 ? deviceH / rect.height : 1;
	return [(clientX - rect.left) * sx, (clientY - rect.top) * sy];
}
