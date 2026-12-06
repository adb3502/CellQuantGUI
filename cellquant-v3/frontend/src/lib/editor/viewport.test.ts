import { describe, expect, it } from 'vitest';
import {
	centreOnBox,
	clientToDevice,
	tilesForView,
	takeBatches,
	tilesToFetch,
	fit,
	imageToScreen,
	levelFor,
	levelSize,
	oneToOne,
	panBy,
	screenToImage,
	visibleTiles,
	zoomAt,
	limitToReady,
	type Viewport
} from './viewport';
import type { TileReq } from './protocol';

const view = (over: Partial<Viewport> = {}): Viewport => ({ cx: 0, cy: 0, zoom: 1, width: 800, height: 600, ...over });

describe('viewport', () => {
	it('zoomAt keeps the image point under the cursor', () => {
		const v = view({ cx: 431.7, cy: 222.2, zoom: 0.73 });
		for (const [sx, sy, factor] of [
			[13, 577, 1.25],
			[790, 4, 1 / 1.25],
			[400, 300, 3]
		]) {
			const before = screenToImage(v, sx, sy);
			const after = screenToImage(zoomAt(v, sx, sy, factor), sx, sy);
			expect(Math.abs(after[0] - before[0])).toBeLessThan(1e-9);
			expect(Math.abs(after[1] - before[1])).toBeLessThan(1e-9);
		}
	});

	it('fit centres a non-square image', () => {
		const v = fit(view({ cx: 5, cy: 5, zoom: 7 }), 1300, 700);
		expect(v.zoom).toBeCloseTo(800 / 1300, 12);
		expect(v.cx).toBe(650);
		expect(v.cy).toBe(350);
		expect(v.width).toBe(800);
		expect(v.height).toBe(600);
	});

	it('screenToImage inverts imageToScreen', () => {
		const v = view({ cx: 1234.5, cy: 87.25, zoom: 2.5 });
		for (const [x, y] of [
			[0, 0],
			[1300, 700],
			[17.3, 999.9]
		]) {
			const [sx, sy] = imageToScreen(v, x, y);
			const [bx, by] = screenToImage(v, sx, sy);
			expect(bx).toBeCloseTo(x, 9);
			expect(by).toBeCloseTo(y, 9);
		}
		// Row 0 is at the top: a larger y is lower on the screen.
		expect(imageToScreen(v, 0, 10)[1]).toBeGreaterThan(imageToScreen(v, 0, 0)[1]);
	});

	it('panBy moves the image with the pointer', () => {
		const v = view({ cx: 100, cy: 100, zoom: 2 });
		const moved = panBy(v, 20, -10);
		expect(moved.cx).toBe(90);
		expect(moved.cy).toBe(105);
	});

	it('oneToOne keeps the centre', () => {
		expect(oneToOne(view({ cx: 3, cy: 4, zoom: 0.2 }))).toMatchObject({ cx: 3, cy: 4, zoom: 1 });
	});

	it('centreOnBox centres the box and caps the zoom', () => {
		const v = centreOnBox(view(), [100, 200, 140, 220]);
		expect(v.cx).toBe(120);
		expect(v.cy).toBe(210);
		expect(v.zoom).toBeCloseTo(Math.min((0.4 * 800) / 40, (0.4 * 600) / 20, 8), 12);
		expect(centreOnBox(view(), [0, 0, 1, 1]).zoom).toBe(8);
	});

	it('levelFor picks the coarser level when zoomed out', () => expect(levelFor(0.3, 5)).toBe(1));

	it('levelFor stays within the pyramid', () => {
		expect(levelFor(4, 5)).toBe(0);
		expect(levelFor(1, 5)).toBe(0);
		expect(levelFor(0.001, 3)).toBe(2);
	});

	it('levelSize halves with rounding up', () => {
		expect(levelSize(1300, 700, 0)).toEqual([1300, 700]);
		expect(levelSize(1300, 700, 1)).toEqual([650, 350]);
		expect(levelSize(1301, 701, 2)).toEqual([326, 176]);
	});

	it('visibleTiles at fit lists 3x2 level-0 tiles and never negative indices', () => {
		const v = fit(view(), 1300, 700);
		const level = levelFor(v.zoom, 3);
		expect(level).toBe(0);
		const tiles = visibleTiles(v, 1300, 700, 512, level);
		const keys = tiles.map((t) => `${t.level}:${t.tx}:${t.ty}`).sort();
		expect(keys).toEqual(['0:0:0', '0:0:1', '0:1:0', '0:1:1', '0:2:0', '0:2:1']);
		expect(tiles.every((t) => t.tx >= 0 && t.ty >= 0)).toBe(true);
	});

	it('visibleTiles lists only the tiles near the view when zoomed in', () => {
		// 1:1 centred on (600, 300): x 200..1000, y 0..600 -> columns 0..1, rows 0..1, plus a margin of 1.
		const v = view({ cx: 600, cy: 300, zoom: 1 });
		const tight = visibleTiles(v, 4096, 4096, 512, 0, 0);
		expect(tight.map((t) => `${t.tx}:${t.ty}`).sort()).toEqual(['0:0', '0:1', '1:0', '1:1']);
		const loose = visibleTiles(v, 4096, 4096, 512, 0);
		expect(loose).toHaveLength(9); // columns 0..2, rows 0..2
	});
});

describe('tilesForView', () => {
	it('lists the coarsest tile of each layer first, then the view near the centre first', () => {
		const grid = { width: 4096, height: 4096, tile: 512, levels: 4 };
		const reqs = tilesForView(view({ cx: 600, cy: 300, zoom: 1 }), grid, [0, 2], 0);
		expect(reqs.slice(0, 2)).toEqual([
			{ layer: 0, level: 3, tx: 0, ty: 0 },
			{ layer: 2, level: 3, tx: 0, ty: 0 }
		]);
		expect(reqs.slice(2, 4)).toEqual([
			{ layer: 0, level: 0, tx: 1, ty: 0 }, // centre (600, 300) lies in tile (1, 0)
			{ layer: 2, level: 0, tx: 1, ty: 0 }
		]);
		expect(reqs).toHaveLength(2 + 4 * 2);
	});

	it('does not list the coarsest tile twice when the view is drawn at that level', () => {
		const grid = { width: 1300, height: 700, tile: 512, levels: 3 };
		const reqs = tilesForView(view({ cx: 650, cy: 350, zoom: 0.2 }), grid, [0]);
		expect(reqs).toEqual([{ layer: 0, level: 2, tx: 0, ty: 0 }]);
	});
});

describe('clientToDevice', () => {
	it('scales by the canvas backing size, not devicePixelRatio', () => {
		// The window moved to a 150 % monitor: the 400x300 CSS canvas still has its 400x300 backing store.
		const rect = { left: 10, top: 20, width: 400, height: 300 };
		Object.defineProperty(window, 'devicePixelRatio', { value: 1.5, configurable: true });
		expect(clientToDevice(210, 170, rect, 400, 300)).toEqual([200, 150]);
		// A backing store twice the CSS size.
		expect(clientToDevice(210, 170, rect, 800, 600)).toEqual([400, 300]);
		// A non-uniform one, and a zero-size rect.
		expect(clientToDevice(210, 170, rect, 600, 300)).toEqual([300, 150]);
		expect(clientToDevice(5, 6, { left: 0, top: 0, width: 0, height: 0 }, 10, 10)).toEqual([5, 6]);
		Object.defineProperty(window, 'devicePixelRatio', { value: 1, configurable: true });
	});
});

describe('tilesToFetch', () => {
	const req = (level: number, tx = 0): TileReq => ({ layer: 1, level, tx, ty: 0 });
	const needed = [req(4), req(2, 0), req(2, 1), req(2, 2)];

	it('fetches what is not held', () => {
		expect(tilesToFetch(needed, (_, i) => i === 1, false, 4)).toEqual([req(4), req(2, 1), req(2, 2)]);
	});

	it('only the coarsest level while the zoom is still changing', () => {
		expect(tilesToFetch(needed, () => false, true, 4)).toEqual([req(4)]);
		expect(tilesToFetch(needed, (r) => r.level === 4, true, 4)).toEqual([]);
	});
});

describe('takeBatches', () => {
	const size = (n: number) => n;
	it('batches up to the bytes, no more than the free slots', () => {
		const r = [1, 1, 1, 2, 2, 3];
		expect(takeBatches(r, size, 3, 1)).toEqual([[1, 1, 1]]);
		expect(takeBatches(r, size, 3, 9)).toEqual([[1, 1, 1], [2], [2], [3]]);
		expect(takeBatches(r, size, 3, 0)).toEqual([]);
		expect(takeBatches([], size, 3, 2)).toEqual([]);
	});

	it('a request larger than the limit goes alone', () => {
		expect(takeBatches([5, 1, 1], size, 3, 9)).toEqual([[5], [1, 1]]);
	});
});

describe('limitToReady', () => {
	it('asks for a channel at the finest level built so far, once per covering tile; labels as asked', () => {
		const needed = [
			{ layer: 1, level: 3, tx: 0, ty: 0 },
			{ layer: 0, level: 0, tx: 5, ty: 2 },
			{ layer: 1, level: 0, tx: 5, ty: 2 },
			{ layer: 1, level: 0, tx: 4, ty: 3 },
			{ layer: 2, level: 0, tx: 5, ty: 2 },
			{ layer: 1, level: 0, tx: 9, ty: 2 }
		];
		expect(limitToReady(needed, [2, 0])).toEqual([
			{ layer: 1, level: 3, tx: 0, ty: 0 },
			{ layer: 0, level: 0, tx: 5, ty: 2 },
			{ layer: 1, level: 2, tx: 1, ty: 0 },
			{ layer: 2, level: 0, tx: 5, ty: 2 },
			{ layer: 1, level: 2, tx: 2, ty: 0 }
		]);
	});

	it('changes nothing once every level is built (or for a channel it knows nothing of)', () => {
		const needed = [
			{ layer: 1, level: 0, tx: 1, ty: 1 },
			{ layer: 3, level: 0, tx: 1, ty: 1 }
		];
		expect(limitToReady(needed, [0])).toEqual(needed);
	});
});
