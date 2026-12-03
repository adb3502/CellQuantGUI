/**
 * F6 / Shift+F6 region cycling (spec §13): the title bar, the context bar, each panel in
 * reading order, then the bottom bar. Focus goes to the first focusable inside a region, or
 * the region itself (made focusable with tabindex="-1").
 */
const FOCUSABLE =
	'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

function visible(el: HTMLElement): boolean {
	return !el.closest('[hidden]') && getComputedStyle(el).display !== 'none';
}

export function regions(root: ParentNode = document): HTMLElement[] {
	return [...root.querySelectorAll<HTMLElement>('[data-region]')].filter(
		(el) => el.dataset.region !== 'main' && visible(el)
	);
}

export function focusRegion(region: HTMLElement): HTMLElement {
	const inner = [...region.querySelectorAll<HTMLElement>(FOCUSABLE)].find((el) => !el.closest('[hidden]'));
	const target = inner ?? region;
	if (!inner && !region.hasAttribute('tabindex')) region.setAttribute('tabindex', '-1');
	target.focus({ preventScroll: false });
	return target;
}

/** Moves focus to the next (1) or previous (-1) region and returns what got focus. */
export function nextRegion(dir: 1 | -1, root: Document = document): HTMLElement | null {
	const list = regions(root);
	if (!list.length) return null;
	const active = root.activeElement as HTMLElement | null;
	// Regions do not nest (the main area, which holds the panels, is not one).
	const current = active ? list.findIndex((r) => r.contains(active)) : -1;
	const next = list[(current + dir + list.length) % list.length] ?? list[0];
	return focusRegion(next);
}
