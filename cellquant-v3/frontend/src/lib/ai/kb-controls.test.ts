/**
 * The knowledge base and the screens agree on control ids (spec §9.4):
 * - every id a page registers for the assistant is a knowledge-base control;
 * - every knowledge-base control that has a screen is registered by some page (or is listed
 *   below with the reason it cannot be yet).
 * Registrations are read from the source: the keys of every `useControls({...})` block and every
 * `registerControl('<id>'` call. The route tests check the same ids at run time.
 */
import { describe, expect, it } from 'vitest';
import { kbControls } from './roundtrip-test';

// Node's fs without @types/node (as contrast.test.ts does); vitest runs from cellquant-v3/frontend.
const fsModule = 'node:fs';
const fs = (await import(/* @vite-ignore */ fsModule)) as {
	readdirSync(p: string): string[];
	readFileSync(p: string, e: 'utf-8'): string;
	statSync(p: string): { isDirectory(): boolean };
};
const { readdirSync, readFileSync, statSync } = fs;
const join = (...parts: string[]) => parts.join('/').replace(/\/+/g, '/');
const cwd = (globalThis as unknown as { process: { cwd(): string } }).process.cwd().replace(/\\/g, '/');
const SRC = `${cwd}/src/`;

/** KB controls no page registers yet, and why. */
const NOT_REGISTERED: Record<string, string> = {
	'editor.canvas': 'the ROI editor is integrated on another branch and mounts into Edit in a later pass'
};

function sources(dir: string, out: string[] = []): string[] {
	for (const name of readdirSync(dir)) {
		const p = join(dir, name);
		if (statSync(p).isDirectory()) {
			if (name !== 'node_modules' && name !== '__fixtures__') sources(p, out);
		} else if (/\.(svelte|ts)$/.test(name) && !/\.test\.ts$|test-|roundtrip-test\.ts$/.test(name)) {
			out.push(p);
		}
	}
	return out;
}

/** The text of each `useControls({ ... })` object, by matching braces (strings skipped). */
function useControlsBlocks(text: string): string[] {
	const blocks: string[] = [];
	let at = text.indexOf('useControls({');
	while (at >= 0) {
		let i = text.indexOf('{', at);
		const start = i;
		let depth = 0;
		let quote: string | null = null;
		for (; i < text.length; i++) {
			const ch = text[i];
			if (quote) {
				if (ch === '\\') i++;
				else if (ch === quote) quote = null;
				continue;
			}
			if (ch === "'" || ch === '"' || ch === '`') quote = ch;
			else if (ch === '{') depth++;
			else if (ch === '}' && --depth === 0) break;
		}
		blocks.push(text.slice(start, i + 1));
		at = text.indexOf('useControls({', i);
	}
	return blocks;
}

/** Keys at the top level of an object literal's text. */
function topLevelKeys(block: string): string[] {
	const keys: string[] = [];
	let depth = 0;
	let quote: string | null = null;
	for (let i = 0; i < block.length; i++) {
		const ch = block[i];
		if (quote) {
			if (ch === '\\') i++;
			else if (ch === quote) quote = null;
			continue;
		}
		if (ch === '{' || ch === '(' || ch === '[') depth++;
		else if (ch === '}' || ch === ')' || ch === ']') depth--;
		else if (ch === "'" && depth === 1) {
			const end = block.indexOf("'", i + 1);
			const key = block.slice(i + 1, end);
			if (/^\s*:/.test(block.slice(end + 1))) keys.push(key);
			i = end;
		} else if (ch === '"' || ch === '`' || ch === "'") quote = ch;
	}
	return keys;
}

function registeredInSource(): Map<string, string[]> {
	const where = new Map<string, string[]>();
	const note = (id: string, file: string) => where.set(id, [...(where.get(id) ?? []), file]);
	for (const file of sources(SRC)) {
		const text = readFileSync(file, 'utf-8');
		const rel = file.slice(SRC.length).replace(/\\/g, '/');
		if (rel.startsWith('lib/ai/') || rel === 'lib/shell/controls.ts') continue; // the registry itself
		for (const block of useControlsBlocks(text)) for (const id of topLevelKeys(block)) note(id, rel);
		for (const m of text.matchAll(/registerControl\(\s*'([^']+)'/g)) note(m[1], rel);
	}
	return where;
}

describe('knowledge-base control ids and the screens', () => {
	const kb = kbControls();
	const kbIds = new Set(kb.map((c) => c.id));
	const registered = registeredInSource();

	it('finds the registrations it checks (the scan itself works)', () => {
		expect(registered.get('segmentation.flow_threshold')).toEqual(['routes/segmentation/+page.svelte']);
		expect(registered.get('quantification.qc.use_solidity')).toEqual(['routes/quantification/+page.svelte']);
		expect(registered.size).toBeGreaterThan(60);
	});

	it('every id a page registers is a knowledge-base control', () => {
		const unknown = [...registered.keys()].filter((id) => !kbIds.has(id));
		expect(unknown, `registered but not in the knowledge base: ${unknown.map((id) => `${id} (${registered.get(id)})`).join(', ')}`).toEqual([]);
	});

	it('every knowledge-base control with a screen is registered by a page (or excused)', () => {
		const missing = kb
			.filter((c) => c.screen && !registered.has(c.id) && !(c.id in NOT_REGISTERED))
			.map((c) => `${c.id} (${c.screen})`);
		expect(missing, `knowledge-base controls no page registers: ${missing.join(', ')}`).toEqual([]);
	});

	it('an excused control is still in the knowledge base and still unregistered', () => {
		for (const id of Object.keys(NOT_REGISTERED)) {
			expect(kbIds.has(id), id).toBe(true);
			expect(registered.has(id), `${id} is registered now: remove it from NOT_REGISTERED`).toBe(false);
		}
	});
});
