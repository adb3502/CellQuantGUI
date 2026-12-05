/**
 * Control anchors for the assistant (spec §16).
 *
 * Every parameter control carries its knowledge-base control id twice:
 * - in the DOM, as `data-cq-control="<kb id>"` on the element that holds the control;
 * - in the registry of `$lib/ai/controls`, with the page's own getter and setter, so the
 *   assistant reads and changes settings through the page's validation and persistence,
 *   never through the DOM.
 *
 * Pages import only from here.
 */
import { onMount } from 'svelte';
import { registerControl, type ControlHandle } from '$lib/ai/controls';

export * from '$lib/ai/controls';

// ── page helpers (kept at integration) ─────────────────────────────

/** The focusable element inside the `data-cq-control` anchor for `id`, or the anchor itself. */
export function anchorElement(id: string, root: ParentNode = document): HTMLElement | null {
	const anchor = root.querySelector<HTMLElement>(`[data-cq-control="${id.replace(/["\\]/g, '\\$&')}"]`);
	if (!anchor) return null;
	return anchor.querySelector<HTMLElement>('input, select, textarea, button') ?? anchor;
}

/**
 * Registers a page's controls while it is mounted. A handle without `element` finds its
 * control through the `data-cq-control` anchor.
 */
export function useControls(handles: Record<string, ControlHandle>): void {
	onMount(() => {
		const offs = Object.entries(handles).map(([id, h]) =>
			registerControl(id, { element: () => anchorElement(id), ...h })
		);
		return () => offs.forEach((off) => off());
	});
}
