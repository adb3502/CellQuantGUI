/**
 * Motion rules for the art (and nothing else):
 * - motion answers something real (the engine booting, a job running, a tour step, arriving on
 *   an empty workspace and seeing what the step will do); it never loops on a working screen;
 * - only transform, opacity and stroke-dashoffset change;
 * - under prefers-reduced-motion every motif shows its final frame;
 * - while the window is hidden nothing is scheduled.
 */
import { readable, type Readable } from 'svelte/store';

function media(query: string): Readable<boolean> {
	return readable(false, (set) => {
		if (typeof window === 'undefined' || !window.matchMedia) return;
		const m = window.matchMedia(query);
		set(m.matches);
		const on = (e: MediaQueryListEvent) => set(e.matches);
		m.addEventListener?.('change', on);
		return () => m.removeEventListener?.('change', on);
	});
}

export const reducedMotion: Readable<boolean> = media('(prefers-reduced-motion: reduce)');

export const pageVisible: Readable<boolean> = readable(true, (set) => {
	if (typeof document === 'undefined') return;
	const on = () => set(document.visibilityState !== 'hidden');
	on();
	document.addEventListener('visibilitychange', on);
	return () => document.removeEventListener('visibilitychange', on);
});

/**
 * How far each of `n` outlines is drawn (0 = not at all, 1 = closed) when the whole set is
 * `progress` of the way through. Outlines start one after another and `overlap` of them draw
 * at the same time, so the drawing reads as a sweep rather than one stroke at a time.
 */
export function traceAmounts(n: number, progress: number, overlap = 4): number[] {
	if (n <= 0) return [];
	const p = Math.min(1, Math.max(0, progress));
	// Outline i draws over [i, i + overlap] on a scale of n - 1 + overlap.
	const t = p * (n - 1 + overlap);
	return Array.from({ length: n }, (_, i) => Math.min(1, Math.max(0, (t - i) / overlap)));
}

/**
 * Boot progress without a progress signal: the engine only reports Starting, Ready or Failed.
 * The drawing approaches 90 % on a curve set by how long a start usually takes, and only
 * Ready completes it, so the picture never claims more than is known.
 */
export function bootProgress(elapsedMs: number, typicalMs = 6000): number {
	return 0.9 * (1 - Math.exp(-elapsedMs / (typicalMs / 2.3)));
}

/** Delay before outline i in a one-shot sweep, keeping the whole sweep under `totalMs`. */
export function stagger(i: number, n: number, totalMs = 1400, maxStepMs = 70): number {
	if (n <= 1) return 0;
	return Math.round(i * Math.min(maxStepMs, totalMs / (n - 1)));
}
