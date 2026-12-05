import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, tick, unmount } from 'svelte';
import { get } from 'svelte/store';
import { commands, registerCommands } from './commands';
import { MENUS, menuItemsFor } from './menus';
import { paletteOpen, rankItems, recentCommands, registerPaletteProvider, type PaletteItem } from './palette';
import { assistantAvailable } from './explain';
import { nextRegion } from './regions';
import { altTracker } from './MenuBar.svelte';
import { sheetGroups } from './ShortcutSheet.svelte';
import CommandPalette from './CommandPalette.svelte';
import { ALL_BINDINGS } from '$lib/keys/keymap';

const item = (title: string): PaletteItem => ({ id: title, title, group: 'Commands', run: () => {} });
const menu = (id: string) => MENUS.find((m) => m.id === id)!;

describe('menus', () => {
	it('menus hide items whose command is not registered, disable disabled ones and show their keys', () => {
		const off = registerCommands([
			{ id: 'file.open-folder', title: 'Open experiment folder…', group: 'File', run: () => {} },
			{ id: 'file.export-csv', title: 'Export results as CSV…', group: 'File', run: () => {}, enabled: () => false },
			{ id: 'file.exit', title: 'Exit', group: 'File', run: () => {}, visible: () => false }
		]);
		const items = menuItemsFor(menu('file'), get(commands));
		off();
		const flat = items.filter((i) => i.kind === 'item') as Extract<(typeof items)[number], { kind: 'item' }>[];
		expect(flat.map((i) => i.label)).toEqual(['Open experiment folder…', 'Export results as CSV…']);
		expect(flat[0].keys).toBe('Ctrl+O');
		expect(flat[1].disabled).toBe(true);
		expect(flat[1].keys).toBe('Ctrl+Shift+E');
		expect(items.at(-1)!.kind).not.toBe('separator'); // no dangling separator from hidden items
	});

	it('every menu exists with its mnemonic, in spec order', () => {
		expect(MENUS.map((m) => `${m.label}:${m.mnemonic}`)).toEqual([
			'File:F', 'Edit:E', 'View:V', 'Image:I', 'Cells:C', 'Analyze:A', 'Window:W', 'Help:H'
		]);
	});
});

describe('Alt and the menu bar', () => {
	const key = (type: string, k: string, extra: KeyboardEventInit = {}) =>
		new KeyboardEvent(type, { key: k, cancelable: true, ...extra });

	it('Alt alone focuses the menu bar', () => {
		const hit = vi.fn();
		const t = altTracker(hit);
		t.keydown(key('keydown', 'Alt', { altKey: true }));
		t.keyup(key('keyup', 'Alt'));
		expect(hit).toHaveBeenCalledTimes(1);
	});

	it('Alt used as a modifier does not focus the menu bar on release', () => {
		const hit = vi.fn();
		const t = altTracker(hit);
		t.keydown(key('keydown', 'Alt', { altKey: true }));
		t.keydown(key('keydown', '1', { altKey: true }));
		t.keyup(key('keyup', '1', { altKey: true }));
		t.keyup(key('keyup', 'Alt'));
		t.keydown(key('keydown', 'Alt', { altKey: true }));
		t.cancel(); // pointerdown / move / up while Alt is held (an Alt+drag)
		t.keyup(key('keyup', 'Alt'));
		t.keydown(key('keydown', 'Alt', { altKey: true }));
		t.cancel(); // the window lost focus (Alt+Tab away)
		t.keyup(key('keyup', 'Alt'));
		expect(hit).not.toHaveBeenCalled();
	});
});

describe('palette', () => {
	afterEach(() => paletteOpen.set(false));

	it('rankItems ranks "Run segmentation" and "Go to Segment" above "Settings" for "seg"; word start beats substring', () => {
		const ranked = rankItems('seg', [item('Settings'), item('Go to Segment'), item('Run segmentation'), item('Unrelated')]).map((i) => i.title);
		expect(ranked.slice(0, 2).sort()).toEqual(['Go to Segment', 'Run segmentation']);
		expect(ranked).not.toContain('Unrelated');
		expect(rankItems('mask', [item('Unmasked view'), item('Mask style')])[0].title).toBe('Mask style');
		expect(rankItems('x', Array.from({ length: 80 }, (_, i) => item(`x ${i}`)))).toHaveLength(50);
	});

	it('registering the assistant provider id is refused while the assistant is unavailable', () => {
		expect(() => registerPaletteProvider({ id: 'assistant', group: 'Ask', order: 9, items: () => [] })).toThrow();
		assistantAvailable.set(true);
		const off = registerPaletteProvider({ id: 'assistant', group: 'Ask', order: 9, items: () => [] });
		off();
		assistantAvailable.set(false);
	});

	it('the empty query shows recent commands then workspaces; ↓ Enter runs; Esc restores focus', async () => {
		const ran = vi.fn();
		const offCmd = registerCommands([{ id: 'test.thing', title: 'Do the thing', group: 'File', run: ran }]);
		const { commandsProvider, workspacesProvider } = await import('./providers');
		const offP = [registerPaletteProvider(commandsProvider()), registerPaletteProvider(workspacesProvider(() => {}))];
		recentCommands.set(['test.thing']);
		const before = document.createElement('button');
		document.body.append(before);
		before.focus();
		const target = document.createElement('div');
		document.body.append(target);
		const app = mount(CommandPalette, { target });
		paletteOpen.set(true);
		flushSync();
		await tick();
		const groups = [...target.querySelectorAll('.grp')].map((g) => g.textContent);
		expect(groups).toEqual(['Recent', 'Workspaces']);
		const input = target.querySelector('input[role=combobox]') as HTMLInputElement;
		expect(document.activeElement).toBe(input);
		input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
		await tick();
		expect(ran).toHaveBeenCalledTimes(1);
		expect(get(paletteOpen)).toBe(false);
		expect(document.activeElement).toBe(before);
		paletteOpen.set(true);
		flushSync();
		await tick();
		(target.querySelector('input[role=combobox]') as HTMLInputElement).dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
		flushSync();
		expect(get(paletteOpen)).toBe(false);
		expect(document.activeElement).toBe(before);
		unmount(app);
		offP.forEach((o) => o());
		offCmd();
		target.remove();
		before.remove();
	});

	it('an async provider appends its group only if the query is unchanged', async () => {
		let resolve!: (v: PaletteItem[]) => void;
		const off = registerPaletteProvider({ id: 'slow', group: 'Slow', order: 5, items: () => new Promise((r) => (resolve = r)) });
		const target = document.createElement('div');
		document.body.append(target);
		const app = mount(CommandPalette, { target });
		paletteOpen.set(true);
		flushSync();
		await tick();
		const input = target.querySelector('input[role=combobox]') as HTMLInputElement;
		input.value = 'ab';
		input.dispatchEvent(new Event('input', { bubbles: true }));
		const first = resolve;
		input.value = 'abc';
		input.dispatchEvent(new Event('input', { bubbles: true }));
		first([item('ab stale')]); // answer to the old query: dropped
		await tick();
		expect(target.textContent).not.toContain('ab stale');
		resolve([item('abc fresh')]);
		await tick();
		flushSync();
		expect([...target.querySelectorAll('.grp')].map((g) => g.textContent)).toContain('Slow');
		expect(target.textContent).toContain('abc fresh');
		unmount(app);
		off();
		target.remove();
	});
});

describe('shortcut sheet and regions', () => {
	it('the shortcut sheet lists every ALL_BINDINGS entry once, grouped, and filters', () => {
		const all = sheetGroups('').flatMap((g) => g.rows);
		expect(all).toHaveLength(ALL_BINDINGS.length);
		expect(new Set(all).size).toBe(ALL_BINDINGS.length);
		const filtered = sheetGroups('palette').flatMap((g) => g.rows);
		expect(filtered.map((b) => b.action)).toEqual(['palette.open']);
	});

	it('F6 cycles title bar, context bar, each panel and the bottom bar; Shift+F6 reverses', () => {
		document.body.innerHTML = `
			<header data-region="title"><button id="menu">File</button></header>
			<div data-region="context"><input id="folder"></div>
			<main data-region="main">
				<section data-region="panel"><button id="p1">A</button></section>
				<section data-region="panel"><p>no controls</p></section>
			</main>
			<footer data-region="bottom"><a href="/x" id="tab">Setup</a></footer>`;
		const order: string[] = [];
		document.getElementById('menu')!.focus();
		for (let i = 0; i < 5; i++) order.push(nextRegion(1)!.id || nextRegion.name);
		expect(order.slice(0, 2)).toEqual(['folder', 'p1']);
		expect(order[3]).toBe('tab');
		expect(order[4]).toBe('menu');
		expect(nextRegion(-1)!.id).toBe('tab');
		document.body.innerHTML = '';
	});
});
