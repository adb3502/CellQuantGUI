/**
 * The window of rows a fixed-row-height list renders: rows [start, end) plus spacer padding above
 * and below standing in for the rest. Rows are placed by that padding, never by `transform`, so
 * text stays on device pixels at 125 % and 150 % (spec §12).
 */
export function visibleRange(
	scrollTop: number,
	viewport: number,
	rowHeight: number,
	count: number,
	overscan = 10
): { start: number; end: number; padTop: number; padBottom: number } {
	if (count <= 0) return { start: 0, end: 0, padTop: 0, padBottom: 0 };
	const top = Math.max(0, scrollTop);
	const first = Math.min(count - 1, Math.floor(top / rowHeight));
	const last = Math.min(count, Math.ceil((top + Math.max(0, viewport)) / rowHeight));
	const start = Math.max(0, first - overscan);
	const end = Math.min(count, Math.max(last, first) + overscan);
	return { start, end, padTop: start * rowHeight, padBottom: (count - end) * rowHeight };
}
