import type { Tile } from './protocol';

/** The webview's CPU copy of the tiles it has received. */
export const CPU_CACHE_BYTES = 512 * 1024 * 1024;

export function tileKey(layer: number, level: number, tx: number, ty: number): string {
	return `${layer}:${level}:${tx}:${ty}`;
}

/** Tiles by `${layer}:${level}:${tx}:${ty}`, least recently used evicted first once over `capBytes`. */
export class TileCache {
	// A Map iterates in insertion order: re-inserting on use keeps the oldest first.
	private tiles = new Map<string, Tile>();
	private total = 0;

	constructor(private readonly capBytes: number) {}

	get bytes(): number {
		return this.total;
	}

	get(key: string): Tile | undefined {
		const t = this.tiles.get(key);
		if (t) {
			this.tiles.delete(key);
			this.tiles.set(key, t);
		}
		return t;
	}

	/** Mark these tiles as just used (those present), in order: the last is the most recent. */
	touch(keys: Iterable<string>): void {
		for (const key of keys) this.get(key);
	}

	/** Without counting as a use. */
	peek(key: string): Tile | undefined {
		return this.tiles.get(key);
	}

	has(key: string): boolean {
		return this.tiles.has(key);
	}

	put(key: string, t: Tile): void {
		this.delete(key);
		this.tiles.set(key, t);
		this.total += t.data.byteLength;
		for (const [old, tile] of this.tiles) {
			if (this.total <= this.capBytes || old === key) break;
			this.tiles.delete(old);
			this.total -= tile.data.byteLength;
		}
	}

	delete(key: string): void {
		const t = this.tiles.get(key);
		if (!t) return;
		this.tiles.delete(key);
		this.total -= t.data.byteLength;
	}

	keys(): string[] {
		return [...this.tiles.keys()];
	}

	clear(): void {
		this.tiles.clear();
		this.total = 0;
	}
}
