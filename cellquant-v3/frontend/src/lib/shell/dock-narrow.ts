/**
 * Narrow windows (spec §8.1): below 1100 CSS px the side docks collapse to their headers.
 * A person can still open one; it stays open until the window width crosses the line again.
 */
import { readable, type Readable } from 'svelte/store';

export const NARROW_BELOW = 1100;

/** Whether the window is narrower than {@link NARROW_BELOW}. */
export const narrowWindow: Readable<boolean> = readable(false, (set) => {
	if (typeof window === 'undefined') return;
	const read = () => set(window.innerWidth < NARROW_BELOW);
	read();
	window.addEventListener('resize', read);
	return () => window.removeEventListener('resize', read);
});

/**
 * The columns to force collapsed: every side column while narrow, minus those the person
 * opened since the window became narrow.
 */
export function forcedSides(narrow: boolean, sides: readonly string[], opened: ReadonlySet<string>): string[] {
	return narrow ? sides.filter((id) => !opened.has(id)) : [];
}
