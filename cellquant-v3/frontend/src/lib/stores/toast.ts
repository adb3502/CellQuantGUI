import { writable } from 'svelte/store';

export interface Toast {
	id: number;
	message: string;
	kind: 'error' | 'info';
}

/** Short-lived, non-blocking notices shown by the layout. */
export const toasts = writable<Toast[]>([]);

let nextId = 1;
const SHOW_MS = 8000;

export function dismissToast(id: number): void {
	toasts.update((list) => list.filter((t) => t.id !== id));
}

/** Show a notice; an identical one already on screen is not repeated. */
export function showToast(message: string, kind: Toast['kind'] = 'error'): void {
	let added = 0;
	toasts.update((list) => {
		if (list.some((t) => t.message === message && t.kind === kind)) return list;
		added = nextId++;
		return [...list, { id: added, message, kind }];
	});
	if (added) setTimeout(() => dismissToast(added), SHOW_MS);
}
