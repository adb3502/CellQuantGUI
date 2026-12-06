/** The command palette's model (spec §8.3): providers, ranking, open state, recent commands. */
import type { Component } from 'svelte';
import { get, writable, type Readable, type Writable } from 'svelte/store';
import { assistantAvailable, type ExplainTarget } from './explain';
import { persisted } from './persist';

export interface PaletteItem {
	id: string;
	title: string;
	subtitle?: string;
	icon?: Component;
	keys?: string;
	group: string;
	run: () => void | Promise<void>;
	explain?: ExplainTarget;
}

export interface PaletteProvider {
	id: string;
	group: string;
	order: number;
	minQueryLength?: number;
	items(query: string): PaletteItem[] | Promise<PaletteItem[]>;
}

export const MAX_ITEMS = 50;
export const RECENT_COMMANDS = 8;

const list = writable<PaletteProvider[]>([]);
export const paletteProviders: Readable<PaletteProvider[]> = { subscribe: list.subscribe };

/** Adds a provider (kept in `order`); returns the remover. The id 'assistant' is reserved for Phase 5. */
export function registerPaletteProvider(p: PaletteProvider): () => void {
	if (p.id === 'assistant' && !get(assistantAvailable)) throw new Error('The assistant provider is reserved until the assistant is available');
	list.update((l) => [...l.filter((x) => x.id !== p.id), p].sort((a, b) => a.order - b.order));
	return () => list.update((l) => l.filter((x) => x !== p));
}

export const paletteOpen: Writable<boolean> = writable(false);
/** The keyboard shortcut sheet (?, Help > Keyboard shortcuts). */
export const shortcutsOpen: Writable<boolean> = writable(false);

const isIds = (v: unknown): v is string[] => Array.isArray(v) && v.every((x) => typeof x === 'string');
export const recentCommands: Writable<string[]> = persisted<string[]>('palette.recentCommands', [], { scope: 'login', validate: isIds });

export function noteCommandRun(id: string): void {
	recentCommands.update((r) => [id, ...r.filter((x) => x !== id)].slice(0, RECENT_COMMANDS));
}

/**
 * A subsequence score: every query character must appear in order. Matches at a word start
 * and a prefix match score higher; consecutive runs add a little. null when no match.
 */
export function score(query: string, title: string): number | null {
	const q = query.toLowerCase().trim();
	if (!q) return 0;
	const t = title.toLowerCase();
	if (t.startsWith(q)) return 1000 - t.length;
	let s = 0;
	let ti = 0;
	let prev = -2;
	for (const ch of q) {
		if (ch === ' ') continue;
		let found = -1;
		// Prefer the next word start that has this character, then any occurrence.
		for (let i = ti; i < t.length; i++) {
			if (t[i] === ch && (i === 0 || /[\s\-_./:]/.test(t[i - 1]))) {
				found = i;
				s += 30;
				break;
			}
		}
		if (found < 0) {
			found = t.indexOf(ch, ti);
			if (found < 0) return null;
			s += found === prev + 1 ? 8 : 1;
		}
		prev = found;
		ti = found + 1;
	}
	// A query that starts a word anywhere (not only the first) beats a scattered match.
	const word = new RegExp(`(^|[\\s\\-_./:])${q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`).test(t);
	return s + (word ? 200 : 0) - t.length * 0.1;
}

/** Items that match, best first; ties go to the shorter title; at most 50. */
export function rankItems(query: string, items: PaletteItem[]): PaletteItem[] {
	if (!query.trim()) return items.slice(0, MAX_ITEMS);
	const scored: { item: PaletteItem; s: number }[] = [];
	for (const item of items) {
		const s = score(query, item.title);
		if (s !== null) scored.push({ item, s });
	}
	scored.sort((a, b) => b.s - a.s || a.item.title.length - b.item.title.length);
	return scored.slice(0, MAX_ITEMS).map((x) => x.item);
}
