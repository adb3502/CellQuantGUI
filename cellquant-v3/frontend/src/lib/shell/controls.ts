/**
 * Control anchors for the Phase 5 assistant (spec §16).
 *
 * Every migrated parameter control carries its knowledge-base control id twice:
 * - in the DOM, as `data-cq-control="<kb id>"` on the element that holds the control;
 * - in this registry, with the page's own getter and setter, so the assistant reads and
 *   changes settings through the page's validation and persistence, never through the DOM.
 *
 * INTEGRATION: the AI branch (`origin/desktop/ai-assistant`) defines the same
 * `registerControl(id, { get, set, activate, focus, element })` in `$lib/ai/controls`.
 * When it merges, replace everything above `useControls` in this file with
 * `export * from '$lib/ai/controls';` (pages import only from here, so nothing else moves).
 */
import { onMount } from 'svelte';

export interface ControlHandle {
	/** The current value (`condition` for per-condition settings). */
	get?: (condition?: string | null) => unknown;
	/** Set a value through the page's own setter. */
	set?: (value: unknown, condition?: string | null) => void | Promise<void>;
	/** Press the control (a page's Run or Export button). */
	activate?: () => void | Promise<void>;
	/** Bring the control into view and focus it. */
	focus?: () => void;
	/** The control's element, for focus and highlight when `focus` is not given. */
	element?: () => HTMLElement | null;
}

const registry = new Map<string, ControlHandle>();

/** Registering an id again replaces the earlier handle; an old unregister does not remove the newer one. */
export function registerControl(id: string, handle: ControlHandle): () => void {
	registry.set(id, handle);
	return () => {
		if (registry.get(id) === handle) registry.delete(id);
	};
}

export function getControl(id: string): ControlHandle | undefined {
	return registry.get(id);
}

export function registeredControls(): string[] {
	return [...registry.keys()].sort();
}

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
