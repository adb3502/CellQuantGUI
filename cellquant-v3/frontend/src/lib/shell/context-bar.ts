/**
 * What a page shows in the shell's context bar and status area. A page calls these during
 * component init; the snippet is cleared when that page is destroyed (if it is still current).
 * No page imports the shell components.
 */
import { onDestroy, type Snippet } from 'svelte';
import { writable, type Readable } from 'svelte/store';

const contextStore = writable<Snippet | null>(null);
const statusStore = writable<Snippet | null>(null);

export const contextBar: Readable<Snippet | null> = { subscribe: contextStore.subscribe };
export const statusExtra: Readable<Snippet | null> = { subscribe: statusStore.subscribe };

function own(store: typeof contextStore, content: Snippet): void {
	store.set(content);
	onDestroy(() => {
		store.update((cur) => (cur === content ? null : cur));
	});
}

export function useContextBar(content: Snippet): void {
	own(contextStore, content);
}

export function useStatusExtra(content: Snippet): void {
	own(statusStore, content);
}
