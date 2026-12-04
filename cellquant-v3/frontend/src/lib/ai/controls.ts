/**
 * The control-anchor registry: how the assistant reads and changes settings.
 *
 * A page registers each control the assistant may point at under its
 * knowledge-base control id (`segmentation.flow_threshold`,
 * `experiment.channel_table`, `segmentation.run`, ...), with the page's own
 * getter and setter. Proposals and "Take me there" go only through these
 * handles, never through the DOM: a setter runs the page's own validation
 * and persistence, exactly as if the person had changed the value.
 *
 *     onMount(() => registerControl('segmentation.flow_threshold', {
 *         get: () => params.flow_threshold,
 *         set: (v) => { params.flow_threshold = v as number; },
 *         element: () => flowInput,
 *     }));
 *
 * `registerControl` returns the function that unregisters it (return it from
 * `onMount`). Registering the same id again replaces the earlier handle; an
 * old unregister does not remove the newer one.
 */

import { get, writable, type Readable } from 'svelte/store';
import type { KbParam, UiSnapshot } from './types';

export interface ControlHandle {
	/** The current value (`condition` for per-condition settings). */
	get?: (condition?: string | null) => unknown;
	/** Set a value through the page's own setter (a returned value is ignored; a throw is a refusal). */
	set?: (value: unknown, condition?: string | null) => unknown;
	/** Press the control (a page's Run or Export button). */
	activate?: () => void | Promise<void>;
	/** Bring the control into view and focus it. */
	focus?: () => void;
	/** The control's element, for focus and highlight when `focus` is not given. */
	element?: () => HTMLElement | null;
}

const registry = new Map<string, ControlHandle>();
const version = writable(0);

/** Bumped whenever a control registers or unregisters. */
export const controlsVersion: Readable<number> = { subscribe: version.subscribe };

export function registerControl(id: string, handle: ControlHandle): () => void {
	registry.set(id, handle);
	version.update((n) => n + 1);
	return () => {
		if (registry.get(id) === handle) {
			registry.delete(id);
			version.update((n) => n + 1);
		}
	};
}

export function getControl(id: string): ControlHandle | undefined {
	return registry.get(id);
}

export function registeredControls(): string[] {
	return [...registry.keys()].sort();
}

/** Tests only. */
export function clearControlsForTest(): void {
	registry.clear();
	version.update((n) => n + 1);
}

/** Resolves true once every id is registered, false after `timeoutMs`. */
export function waitForControls(ids: string[], timeoutMs = 3000): Promise<boolean> {
	const ready = () => ids.every((id) => registry.has(id));
	if (ready()) return Promise.resolve(true);
	return new Promise((resolve) => {
		let unsub: () => void = () => {};
		const timer = setTimeout(() => {
			unsub();
			resolve(ready());
		}, timeoutMs);
		unsub = version.subscribe(() => {
			if (ready()) {
				clearTimeout(timer);
				queueMicrotask(() => unsub());
				resolve(true);
			}
		});
	});
}

export const HIGHLIGHT_CLASS = 'cq-ai-highlight';
export const HIGHLIGHT_MS = 2000;

/** Scroll a control into view, focus it, and highlight it for two seconds. */
export function focusControl(id: string): boolean {
	const h = registry.get(id);
	if (!h) return false;
	if (h.focus) {
		h.focus();
	}
	const el = h.element?.() ?? null;
	if (el) {
		if (!h.focus) {
			el.scrollIntoView?.({ block: 'center', behavior: 'smooth' });
			el.focus?.();
		}
		el.classList.add(HIGHLIGHT_CLASS);
		setTimeout(() => el.classList.remove(HIGHLIGHT_CLASS), HIGHLIGHT_MS);
	}
	return true;
}

const SECTIONS = ['segmentation', 'quantification', 'video', 'tracking', 'training', 'nellie', 'sabetagal'] as const;

/**
 * The settings on screen, from the registered getters, in the shape the
 * engine's `UiSnapshot` expects. Only parameters whose control is registered
 * are included; the engine re-checks every value anyway.
 */
export function uiSnapshot(params: KbParam[]): UiSnapshot {
	const ui: UiSnapshot = {};
	const put = (section: Record<string, unknown>, key: string, value: unknown) => {
		if (value !== undefined) section[key] = value;
	};
	for (const p of params) {
		if (!p.control || p.id.startsWith('segmentation.override.') || p.id.startsWith('experiment.channel.')) continue;
		const h = registry.get(p.control);
		if (!h?.get) continue;
		let value: unknown;
		try {
			value = h.get(null);
		} catch {
			continue;
		}
		if (p.id.startsWith('quantification.qc.')) {
			const q = (ui.quantification ??= {});
			put(((q.qc_filters as Record<string, unknown>) ??= {}), p.id.slice('quantification.qc.'.length), value);
			continue;
		}
		const [head, ...rest] = p.id.split('.');
		const key = rest.join('.');
		if ((SECTIONS as readonly string[]).includes(head)) {
			put(((ui as Record<string, Record<string, unknown>>)[head] ??= {}), key, value);
		}
	}
	const table = registry.get('experiment.channel_table');
	if (table?.get) {
		try {
			const rows = table.get(null);
			if (Array.isArray(rows)) ui.channel_roles = rows as Record<string, unknown>[];
		} catch {
			// a page that cannot report its table simply sends none
		}
	}
	return ui;
}

/** For tests and debugging: is `id` registered right now? */
export function isRegistered(id: string): boolean {
	void get(version);
	return registry.has(id);
}
