import { readable, writable, type Readable } from 'svelte/store';

export type Row = Record<string, unknown>;

/** Rows for a VirtualTable: random access by index, loaded on demand. */
export interface RowSource {
	count: Readable<number>;
	/** Changes when the underlying rows are replaced (new results). */
	version: Readable<string>;
	/** Bumps every time rows land, so a table re-renders the rows it shows. */
	loaded: Readable<number>;
	/** The row, or undefined while it is not loaded. */
	get(i: number): Row | undefined;
	/** Ask for rows [start, end) to be loaded. Cheap to call on every scroll frame. */
	ensure(start: number, end: number): void;
	/** Forget every loaded row (the query changed); the next ensure refetches. */
	invalidate(): void;
}

export function arraySource(rows: Row[]): RowSource {
	return {
		count: readable(rows.length),
		version: readable('array'),
		loaded: readable(0),
		get: (i) => rows[i],
		ensure: () => {},
		invalidate: () => {}
	};
}

export interface PageResult {
	rows: Row[];
	total: number;
	version: string;
}

/**
 * Rows fetched a page at a time. Pages are kept in an LRU of `maxPages`; one request per page is
 * in flight at a time. A page whose version differs from the current one means the results were
 * replaced: every cached page is dropped, the new version and total are adopted and the last
 * requested range is fetched again, so rows from two versions are never shown together
 * (Review Focus 3). Answers to requests made before a version change or `invalidate` are ignored.
 */
export function pagedSource(
	fetchPage: (page: number, perPage: number) => Promise<PageResult>,
	opts: { perPage?: number; maxPages?: number } = {}
): RowSource {
	const perPage = opts.perPage ?? 500;
	const maxPages = Math.max(1, opts.maxPages ?? 40);

	const count = writable(0);
	const version = writable('');
	const loaded = writable(0);

	let currentVersion: string | null = null; // null until the first page lands
	let generation = 0;
	const pages = new Map<number, Row[]>(); // insertion order = least recently used first
	let inflight = new Set<number>();
	let lastRange: [number, number] = [0, 0];

	function touch(page: number): Row[] | undefined {
		const rows = pages.get(page);
		if (rows) {
			pages.delete(page);
			pages.set(page, rows);
		}
		return rows;
	}

	function reset() {
		generation++;
		pages.clear();
		inflight = new Set();
	}

	function request(page: number) {
		if (pages.has(page) || inflight.has(page)) return;
		const gen = generation;
		const mine = inflight;
		mine.add(page);
		fetchPage(page, perPage).then(
			(res) => {
				mine.delete(page);
				if (gen !== generation) return; // asked before a change: stale
				if (currentVersion !== null && res.version !== currentVersion) {
					// The results were replaced under us.
					reset();
					adopt(page, res);
					ensure(...lastRange);
					return;
				}
				const first = currentVersion === null;
				adopt(page, res);
				// Now the total is known, load the rest of the range that was asked for.
				if (first) ensure(...lastRange);
			},
			() => {
				// Leave the rows unloaded; the next ensure for them asks again.
				mine.delete(page);
			}
		);
	}

	function adopt(page: number, res: PageResult) {
		currentVersion = res.version;
		version.set(res.version);
		count.set(res.total);
		pages.set(page, res.rows);
		while (pages.size > maxPages) pages.delete(pages.keys().next().value as number);
		loaded.update((n) => n + 1);
	}

	function ensure(start: number, end: number) {
		lastRange = [start, end];
		if (currentVersion === null) {
			// The total is unknown until a page lands: fetch the page the range starts on.
			request(Math.max(0, Math.floor(start / perPage)));
			return;
		}
		if (end <= start) return;
		const first = Math.max(0, Math.floor(start / perPage));
		const last = Math.floor((end - 1) / perPage);
		for (let p = first; p <= last; p++) {
			if (touch(p) === undefined) request(p);
		}
	}

	return {
		count,
		version,
		loaded,
		get(i) {
			const rows = pages.get(Math.floor(i / perPage));
			return rows?.[i % perPage];
		},
		ensure,
		invalidate() {
			reset();
			loaded.update((n) => n + 1);
			ensure(...lastRange);
		}
	};
}
