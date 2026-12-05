/**
 * The height of a scrolling element, kept current with a ResizeObserver. jsdom has no layout
 * (height 0) and no ResizeObserver, so until a real height is measured `fallback` is used: tests
 * and the first frame both see a bounded, sensible window.
 */
export function measureHeight(el: HTMLElement, set: (h: number) => void): () => void {
	const read = () => {
		if (el.clientHeight > 0) set(el.clientHeight);
	};
	read();
	if (typeof ResizeObserver === 'undefined') return () => {};
	const ro = new ResizeObserver(read);
	ro.observe(el);
	return () => ro.disconnect();
}

/** Scroll `el` just enough that rows [index, index + 1) are inside its body (below `headerHeight`). */
export function scrollRowIntoView(el: HTMLElement, index: number, rowHeight: number, viewport: number, headerHeight = 0): number {
	const top = index * rowHeight;
	const bottom = top + rowHeight;
	const visible = Math.max(rowHeight, viewport - headerHeight);
	let next = el.scrollTop;
	if (top < next) next = top;
	else if (bottom > next + visible) next = bottom - visible;
	if (next !== el.scrollTop) el.scrollTop = next;
	return next;
}
