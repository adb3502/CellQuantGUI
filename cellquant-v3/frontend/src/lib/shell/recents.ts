/** Recently opened experiment folders, per login (spec §10): newest first, at most ten. */
import { derived, type Readable } from 'svelte/store';
import { persisted } from './persist';
import { projectName } from './project';

export interface Recent {
	path: string;
	name: string;
	openedAt: string;
}

export const MAX_RECENTS = 10;

const isRecents = (v: unknown): v is Recent[] =>
	Array.isArray(v) &&
	v.every((r) => r && typeof r === 'object' && typeof r.path === 'string' && typeof r.name === 'string');

const store = persisted<Recent[]>('recents', [], { scope: 'login', validate: isRecents });

export const recents: Readable<Recent[]> = derived(store, (r) => r);

/** Windows paths: one folder whatever the case or the slash direction. */
function same(a: string, b: string): boolean {
	const norm = (p: string) => p.replace(/\//g, '\\').replace(/\\+$/, '').toLowerCase();
	return norm(a) === norm(b);
}

export function addRecent(path: string, now: Date = new Date()): void {
	const trimmed = path.trim();
	if (!trimmed) return;
	const entry: Recent = { path: trimmed, name: projectName(trimmed) ?? trimmed, openedAt: now.toISOString() };
	store.update((list) => [entry, ...list.filter((r) => !same(r.path, trimmed))].slice(0, MAX_RECENTS));
}

export function removeRecent(path: string): void {
	store.update((list) => list.filter((r) => !same(r.path, path)));
}
