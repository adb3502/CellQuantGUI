import { readable, writable } from 'svelte/store';

// ── Theme ────────────────────────────────────────────────
// Studio Panels is dark only (spec §19 #1): the theme is always 'dark', set by app.html.
// `toggle` and `set` are no-ops until Tasks 4, 10 and 29 remove their callers.

const dark = readable<'light' | 'dark'>('dark');

export const theme = {
	subscribe: dark.subscribe,
	toggle: (): void => {},
	set: (_value: 'light' | 'dark'): void => {}
};

// ── Sidebar ──────────────────────────────────────────────

export const sidebarCollapsed = writable(false);
