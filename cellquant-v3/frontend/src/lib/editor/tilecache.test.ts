import { describe, expect, it } from 'vitest';
import type { Tile } from './protocol';
import { TileCache, tileKey } from './tilecache';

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
