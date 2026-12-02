import { describe, expect, it } from 'vitest';
import type { Tile } from './protocol';
import { TileCache, tileKey } from './tilecache';
import { tilesForView } from './viewport';

const tile = (bytes: number): Tile => ({
	layer: 1,
	level: 0,
	tx: 0,
	ty: 0,
	w: bytes / 2,
	h: 1,
	apron: 0,
	data: new Uint16Array(bytes / 2)
});

describe('TileCache', () => {
	it('keys tiles as layer:level:tx:ty', () => expect(tileKey(1, 2, 3, 4)).toBe('1:2:3:4'));

	it('tile cache evicts least recently used by bytes', () => {
		const cache = new TileCache(300);
		cache.put('a', tile(100));
		cache.put('b', tile(100));
		cache.put('c', tile(100));
		expect(cache.bytes).toBe(300);
		cache.get('a'); // a is now the most recently used
		cache.put('d', tile(100)); // over the cap: b goes
		expect(cache.keys().sort()).toEqual(['a', 'c', 'd']);
		cache.put('e', tile(200)); // needs two slots: the oldest, c, then a
		expect(cache.keys().sort()).toEqual(['d', 'e']);
		expect(cache.bytes).toBe(300);
		expect(cache.get('b')).toBeUndefined();
	});

	it('replacing a key counts its bytes once', () => {
		const cache = new TileCache(1000);
		cache.put('a', tile(100));
		cache.put('a', tile(200));
		expect(cache.bytes).toBe(200);
		expect(cache.keys()).toEqual(['a']);
	});

	it('keeps a tile larger than the cap until the next put', () => {
		const cache = new TileCache(100);
		cache.put('big', tile(400));
		expect(cache.keys()).toEqual(['big']);
		cache.put('small', tile(50));
		expect(cache.keys()).toEqual(['small']);
	});

	it('clear empties it', () => {
		const cache = new TileCache(1000);
		cache.put('a', tile(100));
		cache.clear();
		expect(cache.keys()).toEqual([]);
		expect(cache.bytes).toBe(0);
	});
});

describe('TileCache with the view touching what it uses', () => {
	it('evicts off-screen tiles before the view and the coarsest level', () => {
		const grid = { width: 4096, height: 4096, tile: 512, levels: 4 };
		const v = { cx: 256, cy: 256, zoom: 1, width: 512, height: 512 }; // exactly tile (0, 0) at level 0
		const needed = tilesForView(v, grid, [0], 0).map((r) => tileKey(r.layer, r.level, r.tx, r.ty));
		expect(needed).toEqual(['0:3:0:0', '0:0:0:0']);

		const cache = new TileCache(500); // five 100-byte tiles
		cache.put('0:3:0:0', tile(100)); // the coarsest, and the view's tile, arrive first
		cache.put('0:0:0:0', tile(100));
		for (const k of ['0:0:5:5', '0:0:6:6', '0:0:7:7']) cache.put(k, tile(100)); // panned away and back
		cache.touch(needed); // a frame of the current view
		cache.put('0:0:1:0', tile(100));
		cache.put('0:0:1:1', tile(100));
		expect(cache.keys().sort()).toEqual(['0:0:0:0', '0:0:1:0', '0:0:1:1', '0:0:7:7', '0:3:0:0']);
		cache.touch(needed);
		cache.put('0:0:2:0', tile(100));
		expect(cache.has('0:0:7:7')).toBe(false);
		expect(cache.has('0:3:0:0') && cache.has('0:0:0:0')).toBe(true);
	});
});
