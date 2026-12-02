import { describe, expect, it } from 'vitest';
import { decodeTiles, EditorError, toEditorError } from './protocol';

// Written by the Rust test `tile_batch_matches_golden` from bytes spelled out by hand there.
// Inlined by Vite as a base64 data URL.
import GOLDEN from '../../../../desktop/src-tauri/tests/fixtures/editor/tile_batch.bin?inline';

function golden(): ArrayBuffer {
	const b64 = GOLDEN.slice(GOLDEN.indexOf(',') + 1);
	return Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer;
}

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
