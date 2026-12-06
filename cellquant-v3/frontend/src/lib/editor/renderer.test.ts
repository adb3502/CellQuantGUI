import { describe, expect, it, vi } from 'vitest';
import { defaultDisplay } from './display';
import type { OpenInfo, Tile } from './protocol';
import { EditorRenderer, UPLOAD_BUDGET_BYTES } from './renderer';
import { tileKey } from './tilecache';

/**
 * A WebGL2 stand-in (jsdom has none): every constant is a number, every call
 * is recorded, `create*` returns a fresh object and status queries succeed.
 */
function fakeGl() {
	const calls: string[] = [];
	/** Each call with its arguments. */
	const log: [string, unknown[]][] = [];
	const fns = new Map<string, (...a: unknown[]) => unknown>();
	const gl = new Proxy({} as Record<string, unknown>, {
		get(_, prop) {
			if (typeof prop !== 'string') return undefined;
			if (/^[A-Z0-9_]+$/.test(prop)) return 1;
			if (prop === 'getExtension') return () => null;
			if (prop === 'getUniformLocation') return () => ({});
			if (!fns.has(prop)) {
				fns.set(prop, (...args: unknown[]) => {
					calls.push(prop);
					log.push([prop, args]);
					return prop.startsWith('create') ? { kind: prop } : true;
				});
			}
			return fns.get(prop);
		}
	});
	return { gl, calls, log };
}

function canvasWith(gl: unknown): HTMLCanvasElement {
	const canvas = document.createElement('canvas');
	canvas.width = 100;
	canvas.height = 100;
	canvas.getContext = vi.fn(() => gl) as unknown as HTMLCanvasElement['getContext'];
	return canvas;
}

const info: OpenInfo = {
	handle: 1,
	width: 100,
	height: 100,
	tile: 512,
	levels: 1,
	channels: [{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20, ready_from: 0 }],
	editable: true,
	view_only_reason: null,
	available_kinds: ['cell'],
	kind: 'cell',
	preview: false,
	cells_ready: true,
	recovered_edits: 0,
	journal_notice: null
};

const channelTile: Tile = { layer: 1, level: 0, tx: 0, ty: 0, w: 100, h: 100, apron: 0, data: new Uint16Array(100 * 100) };
const view = { cx: 50, cy: 50, zoom: 1, width: 100, height: 100 };

describe('EditorRenderer context loss', () => {
	it('stops drawing when the context is lost and rebuilds from the tile source when it is restored', () => {
		const { gl, calls } = fakeGl();
		const canvas = canvasWith(gl);
		const r = new EditorRenderer(canvas);
		const source = new Map([[tileKey(1, 0, 0, 0), channelTile]]);
		r.setTileSource((k) => source.get(k));
		const restored = vi.fn();
		r.onContextRestored(restored);
		r.setImage(info);
		r.setDisplay(defaultDisplay(info));
		r.upload(channelTile);
		r.draw(view);
		expect(calls).toContain('drawArrays');

		const lost = new Event('webglcontextlost', { cancelable: true });
		canvas.dispatchEvent(lost);
		expect(lost.defaultPrevented).toBe(true); // or the browser never restores it
		expect(r.contextLost).toBe(true);
		calls.length = 0;
		r.draw(view);
		r.upload(channelTile);
		expect(r.capture().width).toBe(0);
		expect(calls).toEqual([]);

		canvas.dispatchEvent(new Event('webglcontextrestored'));
		expect(r.contextLost).toBe(false);
		expect(restored).toHaveBeenCalledTimes(1);
		expect(calls).toContain('createVertexArray'); // the fixed objects again
		expect(r.has(tileKey(1, 0, 0, 0))).toBe(false); // the old textures are gone
		calls.length = 0;
		r.draw(view);
		expect(r.has(tileKey(1, 0, 0, 0))).toBe(true); // re-uploaded from the source
		expect(calls).toContain('createProgram'); // programs rebuilt
		expect(calls).toContain('drawArrays');
		expect(r.lastDrawComplete).toBe(false); // no labels tile in this test
	});

	it('patch writes the CPU tile and the uploaded texture, and a restore draws the edited tile', () => {
		const { gl, calls, log } = fakeGl();
		const canvas = canvasWith(gl);
		const r = new EditorRenderer(canvas);
		const labels: Tile = { layer: 0, level: 0, tx: 0, ty: 0, w: 100, h: 100, apron: 1, data: new Uint32Array(102 * 102).fill(1) };
		const source = new Map([[tileKey(0, 0, 0, 0), labels]]);
		r.setTileSource((k) => source.get(k));
		r.setImage(info);
		r.setDisplay(defaultDisplay(info));
		r.upload(labels);
		log.length = 0;

		// Own pixels (0, 0) and (1, 0) are apron (1, 1) and (2, 1).
		r.patch({ tx: 0, ty: 0, x: 1, y: 1, w: 2, h: 1, data: Uint32Array.from([0, 3]) });
		expect([labels.data[103], labels.data[104], labels.data[105]]).toEqual([0, 3, 1]);
		const sub = log.find(([name]) => name === 'texSubImage2D');
		expect(sub?.[1].slice(2, 6)).toEqual([1, 1, 2, 1]);
		expect(Array.from(sub?.[1][8] as Uint32Array)).toEqual([0, 3]);

		// A tile that is in neither place is fetched later with the edit in it.
		r.patch({ tx: 1, ty: 0, x: 0, y: 1, w: 1, h: 1, data: Uint32Array.from([0]) });

		// While the context is lost only the CPU copy changes; the restore redraws from it.
		canvas.dispatchEvent(new Event('webglcontextlost', { cancelable: true }));
		calls.length = 0;
		r.patch({ tx: 0, ty: 0, x: 1, y: 2, w: 1, h: 1, data: Uint32Array.from([5]) });
		expect(labels.data[102 * 2 + 1]).toBe(5);
		expect(calls).toEqual([]);
		canvas.dispatchEvent(new Event('webglcontextrestored'));
		log.length = 0;
		r.draw(view);
		const upload = log.find(([name, args]) => name === 'texImage2D' && args[8] === labels.data);
		expect(upload, 'the label tile is uploaded again from its patched CPU copy').toBeDefined();
	});

	it('destroy stops listening', () => {
		const { gl } = fakeGl();
		const canvas = canvasWith(gl);
		const r = new EditorRenderer(canvas);
		r.destroy();
		const lost = new Event('webglcontextlost', { cancelable: true });
		canvas.dispatchEvent(lost);
		expect(lost.defaultPrevented).toBe(false);
	});
});

describe('EditorRenderer upload budget', () => {
	it('uploads at most the budget per frame (the coarsest level always) and asks for more frames until done', () => {
		const { gl, log } = fakeGl();
		const r = new EditorRenderer(canvasWith(gl));
		const big: OpenInfo = { ...info, width: 2048, height: 2048, levels: 3 };
		const source = new Map<string, Tile>();
		const tile = (level: number, tx: number, ty: number, w = 512): Tile => ({
			layer: 1, level, tx, ty, w, h: w, apron: 0, data: new Uint16Array(w * w)
		});
		for (let ty = 0; ty < 4; ty++) for (let tx = 0; tx < 4; tx++) source.set(tileKey(1, 0, tx, ty), tile(0, tx, ty));
		source.set(tileKey(1, 2, 0, 0), tile(2, 0, 0));
		r.setTileSource((k) => source.get(k));
		r.setImage(big);
		r.setDisplay(defaultDisplay(big));
		const v = { cx: 1024, cy: 1024, zoom: 1, width: 2048, height: 2048 }; // all 16 level-0 tiles in view
		const tiles = new Set([...source.values()].map((t) => t.data));
		const uploads = () => log.filter(([name, args]) => name === 'texImage2D' && tiles.has(args[8] as Uint16Array)).length;
		const perTile = 512 * 512 * 2;
		const counts: number[] = [];
		let frames = 0;
		do {
			const before = uploads();
			r.draw(v);
			counts.push(uploads() - before);
		} while (r.uploadsDeferred && ++frames < 50);
		expect(r.uploadsDeferred).toBe(false);
		for (const n of counts) expect(n * perTile).toBeLessThanOrEqual(UPLOAD_BUDGET_BYTES + perTile); // + the coarsest
		for (let ty = 0; ty < 4; ty++) for (let tx = 0; tx < 4; tx++) expect(r.has(tileKey(1, 0, tx, ty))).toBe(true);
		expect(counts.length).toBeGreaterThan(1);
		expect(r.has(tileKey(1, 2, 0, 0))).toBe(true); // drawn in the waiting tiles' place from the first frame
	});
});

describe('EditorRenderer upload budget, large tiles', () => {
	it('a tile larger than the budget still goes up, one a frame, and the draw completes', () => {
		const { gl } = fakeGl();
		const r = new EditorRenderer(canvasWith(gl));
		const big: OpenInfo = { ...info, width: 1024, height: 1024, levels: 2 };
		const side = Math.ceil(Math.sqrt(UPLOAD_BUDGET_BYTES / 2)) + 64; // u16: more bytes than the budget
		const tile = (level: number, tx: number, ty: number): Tile => ({
			layer: 1, level, tx, ty, w: side, h: side, apron: 0, data: new Uint16Array(side * side)
		});
		const source = new Map<string, Tile>();
		for (let ty = 0; ty < 2; ty++) for (let tx = 0; tx < 2; tx++) source.set(tileKey(1, 0, tx, ty), tile(0, tx, ty));
		source.set(tileKey(1, 1, 0, 0), tile(1, 0, 0));
		r.setTileSource((k) => source.get(k));
		r.setImage(big);
		r.setDisplay(defaultDisplay(big));
		const v = { cx: 512, cy: 512, zoom: 1, width: 1024, height: 1024 };
		let frames = 0;
		do r.draw(v);
		while (r.uploadsDeferred && ++frames < 20);
		expect(frames).toBeLessThan(20);
		for (let ty = 0; ty < 2; ty++) for (let tx = 0; tx < 2; tx++) expect(r.has(tileKey(1, 0, tx, ty))).toBe(true);
	});
});
