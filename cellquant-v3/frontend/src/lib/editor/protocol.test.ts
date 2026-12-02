import { describe, expect, it } from 'vitest';
import { decodeEditResult, decodeTiles, EditorError, toEditorError } from './protocol';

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
