import { describe, expect, it, vi } from 'vitest';
import { defaultDisplay } from './display';
import type { OpenInfo, Tile } from './protocol';
import { EditorRenderer } from './renderer';
import { tileKey } from './tilecache';

/**
 * A WebGL2 stand-in (jsdom has none): every constant is a number, every call
 * is recorded, `create*` returns a fresh object and status queries succeed.
 */
function fakeGl() {
	const calls: string[] = [];
	const fns = new Map<string, (...a: unknown[]) => unknown>();
	const gl = new Proxy({} as Record<string, unknown>, {
		get(_, prop) {
			if (typeof prop !== 'string') return undefined;
			if (/^[A-Z0-9_]+$/.test(prop)) return 1;
			if (prop === 'getExtension') return () => null;
			if (prop === 'getUniformLocation') return () => ({});
			if (!fns.has(prop)) {
				fns.set(prop, (..._args: unknown[]) => {
					calls.push(prop);
					return prop.startsWith('create') ? { kind: prop } : true;
				});
			}
			return fns.get(prop);
		}
	});
	return { gl, calls };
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
	channels: [{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20 }],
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
