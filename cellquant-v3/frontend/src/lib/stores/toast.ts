import { writable } from 'svelte/store';

export interface Toast {
	id: number;
	message: string;
	kind: 'error' | 'info' | 'success';
	/** One action, such as "Show in folder" or "Retry"; it runs once and dismisses the toast. */
	action?: { label: string; run: () => void };
}

/** Short-lived, non-blocking notices shown by the layout. */
export const toasts = writable<Toast[]>([]);

/** Older toasts are dropped beyond this many. */
export const MAX_VISIBLE_TOASTS = 3;

const TIMEOUT_MS = { error: 8000, info: 5000, success: 5000 } as const;
const ACTION_TIMEOUT_MS = 10_000;

let nextId = 1;

export function dismissToast(id: number): void {
	toasts.update((list) => list.filter((t) => t.id !== id));
}

/**
 * Show a notice; returns its id, or 0 when an identical one is already on screen (it is not
 * repeated). Errors stay 8 s, info and success 5 s, and a toast with an action 10 s.
 */
export function showToast(
	message: string,
	kind: Toast['kind'] = 'error',
	opts: { action?: Toast['action']; timeoutMs?: number } = {}
): number {
	let added = 0;
	toasts.update((list) => {
		if (list.some((t) => t.message === message && t.kind === kind)) return list;
		added = nextId++;
		const toast: Toast = { id: added, message, kind };
		if (opts.action) toast.action = opts.action;
		return [...list, toast].slice(-MAX_VISIBLE_TOASTS);
	});
	if (added) {
		const ms = opts.timeoutMs ?? (opts.action ? ACTION_TIMEOUT_MS : TIMEOUT_MS[kind]);
		const id = added;
		setTimeout(() => dismissToast(id), ms);
	}
	return added;
}
