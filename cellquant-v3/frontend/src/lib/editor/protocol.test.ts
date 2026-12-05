import { describe, expect, it } from 'vitest';
import {
	coarsePatches,
	decodeEditResult,
	decodeTiles,
	EditorError,
	patchTile,
	toEditorError,
	type LabelPatch,
	type Tile
} from './protocol';

// Written by the Rust tests `tile_batch_matches_golden` and `edit_result_matches_golden`
// from bytes spelled out by hand there. Inlined by Vite as base64 data URLs.
import GOLDEN from '../../../../desktop/src-tauri/tests/fixtures/editor/tile_batch.bin?inline';
import GOLDEN_EDIT from '../../../../desktop/src-tauri/tests/fixtures/editor/edit_result.bin?inline';

function bytesOf(dataUrl: string): ArrayBuffer {
	const b64 = dataUrl.slice(dataUrl.indexOf(',') + 1);
	return Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer;
}

const golden = () => bytesOf(GOLDEN);

describe('decodeEditResult', () => {
	it('decodes the golden edit result', () => {
		const r = decodeEditResult(bytesOf(GOLDEN_EDIT));
		expect(r.meta).toEqual({
			edit_id: 7,
			label: 'Merge 2 cells into cell 3',
			changed: [{ id: 3, index: 1, area: 5, bbox: [1, 2, 4, 4] }],
			removed: [9],
			new_indices: [[2, 70_000]],
			max_id: 70_000,
			dirty: true,
			coarse_invalid: [[1, 0, 0]],
			message: null
		});
		expect(r.patches).toHaveLength(2);
		expect(r.patches[0]).toMatchObject({ tx: 1, ty: 2, x: 3, y: 4, w: 2, h: 1 });
		expect(r.patches[0].data).toBeInstanceOf(Uint32Array);
		expect(Array.from(r.patches[0].data)).toEqual([1, 2]);
		expect(r.patches[1]).toMatchObject({ tx: 0, ty: 0, x: 513, y: 0, w: 1, h: 1 });
		expect(Array.from(r.patches[1].data)).toEqual([0]);
	});

	it('decodes at an unaligned offset and rejects a truncated result', () => {
		const bytes = new Uint8Array(bytesOf(GOLDEN_EDIT));
		const shifted = new Uint8Array(bytes.length + 1);
		shifted.set(bytes, 1);
		const r = decodeEditResult(shifted.buffer.slice(1));
		expect(Array.from(r.patches[0].data)).toEqual([1, 2]);
		expect(() => decodeEditResult(bytes.slice(0, bytes.length - 2).buffer)).toThrow(EditorError);
		expect(() => decodeEditResult(bytes.slice(0, 10).buffer)).toThrow(EditorError);
	});
});

describe('decodeTiles', () => {
	it('decodes the golden tile batch with its index pairs', () => {
		const batch = decodeTiles(golden());
		expect(batch.tiles).toHaveLength(3);

		const [labels, u16, f32] = batch.tiles;
		expect(labels).toMatchObject({ layer: 0, level: 0, tx: 1, ty: 2, w: 2, h: 1, apron: 1 });
		expect(labels.data).toBeInstanceOf(Uint32Array);
		// 4x3 with the apron; the two real pixels are indices 1 and 2 on the middle row.
		expect(Array.from(labels.data)).toEqual([0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0]);

		expect(u16).toMatchObject({ layer: 1, level: 1, tx: 0, ty: 0, w: 2, h: 1, apron: 0 });
		expect(u16.data).toBeInstanceOf(Uint16Array);
		expect(Array.from(u16.data)).toEqual([0x0102, 0xffff]);

		expect(f32).toMatchObject({ layer: 2, level: 0, tx: 3, ty: 0, w: 1, h: 1, apron: 0 });
		expect(f32.data).toBeInstanceOf(Float32Array);
		expect(Array.from(f32.data)).toEqual([1.5]);

		expect(batch.newIndices).toEqual([
			[1, 70_000],
			[2, 4_000_000_000]
		]);
	});

	it('accepts payloads at any byte offset', () => {
		// A 1x1 u16 tile leaves the next record at an odd-of-four offset.
		const one = new Uint8Array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 2, 0, 0, 0, 7, 0]);
		const pairs = new Uint8Array([255, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 1, 0, 0, 0, 9, 0, 0, 0]);
		const buf = new Uint8Array(one.length + pairs.length);
		buf.set(one);
		buf.set(pairs, one.length);
		const batch = decodeTiles(buf.buffer);
		expect(Array.from(batch.tiles[0].data)).toEqual([7]);
		expect(batch.newIndices).toEqual([[1, 9]]);
	});

	it('rejects a truncated batch', () => {
		expect(() => decodeTiles(golden().slice(0, 30))).toThrow(EditorError);
	});
});

describe('toEditorError', () => {
	it('keeps the Rust error kind and message', () => {
		const e = toEditorError({ kind: 'Conflict', message: 'the mask file changed on disk' });
		expect(e).toBeInstanceOf(EditorError);
		expect(e.kind).toBe('Conflict');
		expect(e.message).toBe('the mask file changed on disk');
	});

	it('wraps anything else as Io', () => {
		expect(toEditorError('boom')).toMatchObject({ kind: 'Io', message: 'boom' });
	});
});

describe('coarsePatches', () => {
	const TILE = 8;
	const [W, H] = [37, 21]; // not a multiple of the tile: cropped edge tiles at every level

	/** Level-n tile (tx, ty) with its apron, sampled from level-0 `img` as `labels.rs` reads it. */
	function coarseTile(img: Uint32Array, level: number, tx: number, ty: number): Tile {
		const s = 2 ** level;
		const [lw, lh] = [Math.ceil(W / s), Math.ceil(H / s)];
		const [w, h] = [Math.min(TILE, lw - tx * TILE), Math.min(TILE, lh - ty * TILE)];
		const data = new Uint32Array((w + 2) * (h + 2));
		for (let ay = 0; ay < h + 2; ay++) {
			for (let ax = 0; ax < w + 2; ax++) {
				const [x, y] = [tx * TILE + ax - 1, ty * TILE + ay - 1];
				if (x >= 0 && y >= 0 && x < lw && y < lh) data[ay * (w + 2) + ax] = img[y * s * W + x * s];
			}
		}
		return { layer: 0, level, tx, ty, w, h, apron: 1, data };
	}

	/** The level-0 patches Rust sends for a change of `[x0, x1) × [y0, y1)`: one per tile it touches (own
	 * pixels), and one per neighbour whose apron it reaches (`ops.rs`). */
	function level0Patches(img: Uint32Array, x0: number, y0: number, x1: number, y1: number): LabelPatch[] {
		const out: LabelPatch[] = [];
		const [cols, rows] = [Math.ceil(W / TILE), Math.ceil(H / TILE)];
		for (let ty = 0; ty < rows; ty++) {
			for (let tx = 0; tx < cols; tx++) {
				const [ox, oy] = [tx * TILE, ty * TILE];
				const [w, h] = [Math.min(TILE, W - ox), Math.min(TILE, H - oy)];
				const ix0 = Math.max(x0, ox - 1);
				const iy0 = Math.max(y0, oy - 1);
				const ix1 = Math.min(x1, ox + w + 1);
				const iy1 = Math.min(y1, oy + h + 1);
				if (ix0 >= ix1 || iy0 >= iy1) continue;
				const data = new Uint32Array((ix1 - ix0) * (iy1 - iy0));
				let k = 0;
				for (let y = iy0; y < iy1; y++) for (let x = ix0; x < ix1; x++) data[k++] = img[y * W + x];
				out.push({ tx, ty, x: ix0 + 1 - ox, y: iy0 + 1 - oy, w: ix1 - ix0, h: iy1 - iy0, data });
			}
		}
		return out;
	}

	it('patches every coarser tile to what a fresh read of the edited labels gives', () => {
		let seed = 7;
		const rand = (n: number) => (seed = (seed * 1103515245 + 12345) % 2 ** 31) % n;
		for (let trial = 0; trial < 60; trial++) {
			const before = Uint32Array.from({ length: W * H }, () => rand(5));
			const [x0, y0] = [rand(W), rand(H)];
			const [x1, y1] = [x0 + 1 + rand(W - x0), y0 + 1 + rand(H - y0)];
			const after = before.slice();
			for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) after[y * W + x] = 10 + rand(5);
			const patches = level0Patches(after, x0, y0, x1, y1);
			for (let level = 1; level <= 3; level++) {
				const s = 2 ** level;
				for (let ty = 0; ty < Math.ceil(Math.ceil(H / s) / TILE); ty++) {
					for (let tx = 0; tx < Math.ceil(Math.ceil(W / s) / TILE); tx++) {
						const tile = coarseTile(before, level, tx, ty);
						for (const p of coarsePatches(patches, level, tx, ty, W, H, TILE)) patchTile(tile, p);
						expect([...tile.data], `trial ${trial} level ${level} tile ${tx},${ty}`).toEqual([
							...coarseTile(after, level, tx, ty).data
						]);
					}
				}
			}
		}
	});

	it('gives nothing for a tile no sample of the change falls in', () => {
		const img = new Uint32Array(W * H).fill(3);
		// Level-0 pixel (1, 1) only: level 1 samples even coordinates, so none of its pixels changed.
		expect(coarsePatches(level0Patches(img, 1, 1, 2, 2), 1, 0, 0, W, H, TILE)).toEqual([]);
	});
});
