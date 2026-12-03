import { describe, expect, it } from 'vitest';
import {
	editorHref,
	KIND_LABELS,
	kindButtons,
	parseEditorQuery,
	resolveDeepLink,
	stepKind,
	switchNotice
} from './kinds';
import { KEYMAP } from './keys';

const url = (q: string) => new URL(`http://localhost/editor${q}`);
const CONDS = [
	{ name: 'c1', image_sets: [{ base_name: 'A1' }, { base_name: 'V 1' }] },
	{ name: 'c 2', image_sets: [{ base_name: 'A1' }] }
];

describe('parseEditorQuery', () => {
	it('deep link opens the requested kind', () => {
		expect(parseEditorQuery(url('?condition=c1&base=V%201&kind=video'))).toEqual({ condition: 'c1', base: 'V 1', kind: 'video' });
		expect(parseEditorQuery(url('?condition=c1&base=A1&kind=tracked'))?.kind).toBe('tracked');
		// No kind: the cell mask.
		expect(parseEditorQuery(url('?condition=c1&base=A1'))).toEqual({ condition: 'c1', base: 'A1', kind: 'cell' });
		// What editorHref writes, parseEditorQuery reads back.
		expect(parseEditorQuery(url(editorHref('c 2', 'A&1=?', 'nuclear').slice('/editor'.length)))).toEqual({
			condition: 'c 2',
			base: 'A&1=?',
			kind: 'nuclear'
		});
	});

	it('refuses a missing, unknown or path-like parameter', () => {
		for (const q of [
			'',
			'?base=A1',
			'?condition=c1',
			'?condition=&base=A1',
			'?condition=c1&base=A1&kind=bogus',
			'?condition=c1&base=..%5Cmasks',
			'?condition=c1&base=a%2Fb',
			'?condition=C%3A&base=A1',
			'?condition=c1&base=A%001',
			`?condition=c1&base=${'x'.repeat(300)}`
		]) {
			expect(parseEditorQuery(url(q)), q).toBeNull();
		}
	});
});

describe('resolveDeepLink', () => {
	it('opens exactly the requested image of this project, or says why not', () => {
		expect(resolveDeepLink(parseEditorQuery(url('?condition=c1&base=V%201&kind=video')), CONDS)).toEqual({
			ok: true,
			condition: 'c1',
			base: 'V 1',
			kind: 'video'
		});
		const wrongCondition = resolveDeepLink({ condition: 'c 9', base: 'A1', kind: 'cell' }, CONDS);
		expect(wrongCondition).toEqual({ ok: false, message: 'This project has no condition "c 9".' });
		// A1 exists in c1 but not under c 2's name V 1: never another image.
		const wrongImage = resolveDeepLink({ condition: 'c 2', base: 'V 1', kind: 'video' }, CONDS);
		expect(wrongImage).toEqual({ ok: false, message: 'Condition "c 2" has no image "V 1".' });
		expect(resolveDeepLink(null, CONDS)).toEqual({ ok: false, message: 'This editor link is not valid.' });
		expect(resolveDeepLink({ condition: 'c1', base: 'A1', kind: 'cell' }, [])).toEqual({
			ok: false,
			message: 'Open a project first: this editor link is for an image of a project.'
		});
	});
});

describe('kindButtons', () => {
	it('unavailable kinds are disabled', () => {
		const b = kindButtons(['cell', 'video'], 'video');
		expect(b.map((x) => x.label)).toEqual(['Cells', 'Nuclei', 'Video ROIs', 'Tracked']);
		expect(b.map((x) => x.enabled)).toEqual([true, false, true, false]);
		expect(b.map((x) => x.active)).toEqual([false, false, true, false]);
		expect(b.map((x) => x.kind)).toEqual(['cell', 'nuclear', 'video', 'tracked']);
		// Unknown names from the engine are ignored.
		expect(kindButtons(['cell', 'zzz'], 'cell').filter((x) => x.enabled).map((x) => x.kind)).toEqual(['cell']);
		expect(KIND_LABELS).toEqual({ cell: 'Cells', nuclear: 'Nuclei', video: 'Video ROIs', tracked: 'Tracked' });
	});

	it('steps to the next available kind, around the end, and never to an unavailable one', () => {
		expect(stepKind(['cell', 'nuclear', 'tracked'], 'nuclear', 1)).toBe('tracked');
		expect(stepKind(['cell', 'nuclear', 'tracked'], 'tracked', 1)).toBe('cell');
		expect(stepKind(['cell', 'nuclear', 'tracked'], 'cell', -1)).toBe('tracked');
		expect(stepKind(['cell'], 'cell', 1)).toBeNull();
		expect(stepKind(['cell', 'video'], 'tracked', 1)).toBe('cell');
	});

	it('the kind switcher is in the single KEYMAP table', () => {
		expect(KEYMAP.find((b) => b.action === 'next-kind')?.keys).toBe('K');
		expect(KEYMAP.find((b) => b.action === 'prev-kind')?.keys).toBe('Shift+K');
	});
});

describe('switchNotice', () => {
	it('says what happens to the edits of the kind left behind, never that they are lost', () => {
		expect(switchNotice('Cells', 'saved')).toBeNull();
		expect(switchNotice('Cells', 'clean')).toBeNull();
		expect(switchNotice('Cells', undefined)).toBeNull();
		expect(switchNotice('Cells', 'dirty')).toBe('Cells: saving your edits…');
		expect(switchNotice('Cells', 'saving')).toBe('Cells: saving your edits…');
		expect(switchNotice('Nuclei', 'error')).toBe(
			'Nuclei: not saved yet. Your edits are kept in the edit journal and saving is retried; they are offered again when you open Nuclei.'
		);
		expect(switchNotice('Cells', 'conflict')).toBe(
			'Cells: the mask changed on disk. Your edits are kept; open Cells again to choose what to keep.'
		);
	});
});
