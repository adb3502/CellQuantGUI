/**
 * Docks, columns, stacks and panels, mounted as the Edit workspace would mount them.
 * jsdom has no layout: the dock falls back to the window size (1024 × 768 unless a test sets it),
 * and these tests read the sizes the dock writes as CSS variables. A real browser is needed to see
 * the boxes actually take those sizes.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, tick } from 'svelte';
import { cleanup, click, html, key, render } from './test-utils';
import { arraySource, type Row, type RowSource } from './sources';
import type { Column } from './VirtualTable.svelte';
import DockFixture from './__fixtures__/DockFixture.svelte';
import Panel from './Panel.svelte';
import { _resetPersistedForTests, clearPersisted, flushPersisted } from '$lib/shell/persist';
import { authUser } from '$stores/auth';
import { reactive } from './test-state.svelte';

const ROWS: Row[] = Array.from({ length: 50_000 }, (_, i) => ({ CellID: i + 1, Area: 100 + i }));
const COLUMNS: Column[] = [
	{ id: 'CellID', label: 'ID', width: 60, align: 'right', mono: true },
	{ id: 'Area', label: 'Area', width: 80, align: 'right', mono: true }
];

let frames: FrameRequestCallback[] = [];
const runFrame = () => {
	const due = frames;
	frames = [];
	due.forEach((f) => f(0));
	flushSync();
};

function setWindow(width: number, height: number) {
	Object.defineProperty(window, 'innerWidth', { configurable: true, value: width });
	Object.defineProperty(window, 'innerHeight', { configurable: true, value: height });
}

beforeEach(() => {
	localStorage.clear();
	_resetPersistedForTests();
	authUser.set(null);
	frames = [];
	vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => frames.push(cb));
	vi.stubGlobal('cancelAnimationFrame', () => {});
	setWindow(1024, 768);
});
afterEach(() => {
	cleanup();
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
	setWindow(1024, 768);
});

function dock(workspace = 'edit', extra: Record<string, unknown> = {}) {
	const props = reactive<{ workspace: string; source: RowSource; columns: Column[]; forceCollapsed?: string[]; onexpandrequest?: (id: string) => void }>({
		workspace,
		source: arraySource(ROWS),
		columns: COLUMNS,
		...extra
	});
	const { target } = render(DockFixture, props);
	const root = target.querySelector('[data-testid=dock]') as HTMLElement;
	const sizeOf = (id: string) => root.style.getPropertyValue(`--cq-size-${id}`);
	const splitter = (name: string) => target.querySelector(`[role=separator][aria-label="Resize ${name}"]`) as HTMLElement;
	const column = (id: string) => target.querySelector(`.cq-dock-column[data-dock-item=${id}]`) as HTMLElement;
	// Writes are debounced 200 ms; flush them before reading storage.
	const saved = (k = `cq.v1.layout.${workspace}`) => (flushPersisted(), JSON.parse(localStorage.getItem(k) ?? 'null'));
	return { target, root, sizeOf, splitter, column, saved, props };
}

const pointer = (el: Element, type: string, x: number, y = 0) =>
	el.dispatchEvent(new PointerEvent(type, { bubbles: true, clientX: x, clientY: y, pointerId: 3, button: 0 }));

function capture(el: HTMLElement) {
	el.setPointerCapture = vi.fn();
	el.releasePointerCapture = vi.fn();
	el.hasPointerCapture = vi.fn(() => true);
}

describe('Dock layout', () => {
	it('lays out columns at their default sizes with a splitter on each side column, facing the canvas', () => {
		const d = dock();
		expect(d.sizeOf('left')).toBe('220px');
		expect(d.sizeOf('right')).toBe('300px');
		expect(d.sizeOf('centre')).toBe(''); // the fill column takes the rest
		expect(d.column('left').style.flex).toContain('var(--cq-size-left');
		const left = d.splitter('Navigator column');
		const right = d.splitter('Inspector column');
		expect(left.classList.contains('cq-split-before')).toBe(true);
		expect(right.classList.contains('cq-split-after')).toBe(true);
		expect(d.column('centre').querySelector('[role=separator][aria-orientation=vertical]')).toBeNull();
		// the stacked Navigator panel has a horizontal splitter; the fill Channels panel none
		expect(d.splitter('Navigator').getAttribute('aria-orientation')).toBe('horizontal');
		expect(d.target.querySelector('[role=separator][aria-label="Resize Channels"]')).toBeNull();
		// the right splitter may not squeeze the canvas under 200 px: 1024 - 2 gutters - 220 - 200
		expect(right.getAttribute('aria-valuemax')).toBe('420');
		expect(left.getAttribute('aria-valuemax')).toBe('360');
	});

	it('resizes from the keyboard and remembers the size per workspace', () => {
		const d = dock();
		key(d.splitter('Navigator column'), 'ArrowRight');
		key(d.splitter('Navigator column'), 'ArrowRight', { shiftKey: true });
		flushSync();
		expect(d.sizeOf('left')).toBe('280px');
		expect(d.saved()).toEqual({ left: { size: 280 } });
		key(d.splitter('Navigator'), 'ArrowDown');
		expect(d.saved('cq.v1.layout.edit.left')).toEqual({ navigator: { size: 178 } });
		cleanup();

		expect(dock().sizeOf('left')).toBe('280px'); // restored
		cleanup();
		expect(dock('results').sizeOf('left')).toBe('220px'); // another workspace keeps its own
	});

	it('a drag writes one CSS variable per frame, re-renders nothing, and saves once on release', () => {
		const d = dock();
		const right = d.splitter('Inspector column');
		capture(right);
		const canvasChild = d.target.querySelector('.probe-canvas');
		const setVar = vi.spyOn(d.root.style, 'setProperty');
		pointer(right, 'pointerdown', 700);
		for (let x = 699; x >= 600; x--) pointer(right, 'pointermove', x);
		expect(setVar).not.toHaveBeenCalled();
		runFrame();
		expect(setVar).toHaveBeenCalledTimes(1);
		expect(d.sizeOf('right')).toBe('400px');
		expect(right.setPointerCapture).toHaveBeenCalledWith(3);
		expect(d.saved()).toBeNull(); // nothing persisted mid-drag
		pointer(right, 'pointermove', 100); // far past what the canvas allows
		runFrame();
		expect(d.sizeOf('right')).toBe('420px');
		pointer(right, 'pointerup', 100);
		flushSync();
		expect(d.saved()).toEqual({ right: { size: 420 } });
		expect(d.target.querySelector('.probe-canvas')).toBe(canvasChild); // the canvas was never re-created
	});

	it('collapses to its header strip and comes back at the size it had', async () => {
		const d = dock();
		key(d.splitter('Inspector column'), 'ArrowLeft', { shiftKey: true }); // 350
		key(d.splitter('Inspector column'), 'Enter');
		flushSync();
		expect(d.sizeOf('right')).toBe('24px');
		expect(d.saved()).toEqual({ right: { size: 350, collapsed: true } });
		const content = d.column('right').querySelector('.cq-dock-content') as HTMLElement;
		expect(content.hidden).toBe(true);
		expect(d.splitter('Inspector column').getAttribute('aria-disabled')).toBe('true');
		const expand = d.target.querySelector('button[aria-label="Expand Inspector column"]') as HTMLButtonElement;
		expect(expand.getAttribute('aria-expanded')).toBe('false');
		click(expand);
		expect(d.sizeOf('right')).toBe('350px');
		expect(content.hidden).toBe(false);
		await tick(); // let the focus move finish before the dock is unmounted
	});

	it('a column unmounted right after a toggle does not throw (re-review N-1)', async () => {
		// Before the fix this left an unhandled rejection, which fails the whole vitest run.
		const d = dock();
		key(d.splitter('Inspector column'), 'Enter');
		cleanup();
		await tick();
		await new Promise((r) => setTimeout(r, 0));
		expect(document.querySelector('[data-testid=dock]')).toBeNull();
	});

	it('double-clicking a splitter puts the default size back', () => {
		const d = dock();
		key(d.splitter('Navigator column'), 'End');
		flushSync();
		expect(d.sizeOf('left')).toBe('360px');
		d.splitter('Navigator column').dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
		flushSync();
		expect(d.sizeOf('left')).toBe('220px');
		expect(d.saved()).toEqual({ left: {} });
	});

	it('ignores corrupted or out-of-range saved layouts', () => {
		// Review Focus 4.
		localStorage.setItem('cq.v1.layout.edit', '{not json');
		expect(dock().sizeOf('left')).toBe('220px');
		cleanup();

		localStorage.setItem('cq.v1.layout.edit', JSON.stringify({ left: { size: 'wide' }, right: { size: 5000, collapsed: 'no' }, junk: 4 }));
		const d = dock();
		expect(d.sizeOf('left')).toBe('220px');
		expect(d.sizeOf('right')).toBe('420px');
		cleanup();

		localStorage.setItem('cq.v1.layout.edit', JSON.stringify([1, 2, 3]));
		expect(dock().sizeOf('right')).toBe('300px');
	});

	it('a throwing or full localStorage leaves the layout working in memory', () => {
		vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
			throw new Error('SecurityError');
		});
		vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
			throw new Error('QuotaExceededError');
		});
		const d = dock();
		expect(d.sizeOf('left')).toBe('220px');
		key(d.splitter('Navigator column'), 'ArrowRight');
		flushSync();
		expect(d.sizeOf('left')).toBe('230px');
	});

	it('sizes saved on a big monitor still leave a usable canvas at 1024 × 600 and at 150 % (1280 × 720 → 853 CSS px)', () => {
		localStorage.setItem('cq.v1.layout.edit', JSON.stringify({ left: { size: 360 }, right: { size: 420 } }));
		for (const [w, h] of [
			[1024, 600],
			[853, 480]
		]) {
			setWindow(w, h);
			const d = dock();
			const left = parseInt(d.sizeOf('left'));
			const right = parseInt(d.sizeOf('right'));
			expect(w - 2 - left - right).toBeGreaterThanOrEqual(200);
			expect(left).toBeGreaterThanOrEqual(180);
			expect(right).toBeGreaterThanOrEqual(240);
			cleanup();
		}
	});
});

describe('Panel', () => {
	it('is a region named by its title, with meta and a collapse chevron', () => {
		const d = dock();
		const nav = d.target.querySelector('[data-dock-item=navigator]') as HTMLElement;
		expect(nav.tagName).toBe('SECTION');
		expect(nav.dataset.region).toBe('panel');
		expect(document.getElementById(nav.getAttribute('aria-labelledby')!)!.textContent).toBe('Navigator');
		expect(nav.querySelector('.meta')!.textContent).toBe('168%');
		const chevron = nav.querySelector('button.chevron') as HTMLButtonElement;
		expect(chevron.getAttribute('aria-expanded')).toBe('true');
		expect(chevron.getAttribute('aria-label')).toBe('Collapse Navigator');
	});

	it('double-click on a panel header collapses it and the state persists', () => {
		const d = dock();
		const head = d.target.querySelector('[data-dock-item=navigator] .cq-panel-head') as HTMLElement;
		head.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
		flushSync();
		const stack = d.target.querySelector('[data-dock="layout.edit.left"]') as HTMLElement;
		expect(stack.style.getPropertyValue('--cq-size-navigator')).toBe('24px');
		expect((d.target.querySelector('[data-dock-item=navigator] .cq-panel-body') as HTMLElement).hidden).toBe(true);
		expect(d.saved('cq.v1.layout.edit.left')).toEqual({ navigator: { collapsed: true } });
		cleanup();
		const again = dock();
		expect((again.target.querySelector('[data-dock-item=navigator] .cq-panel-body') as HTMLElement).hidden).toBe(true);
	});

	it('a panel directly in a column remembers its collapsed state under its workspace, cleared by a reset', () => {
		// Review I-3: not a key shared by every workspace.
		const d = dock();
		const cells = d.target.querySelector('[data-dock-item=cells]') as HTMLElement;
		click(cells.querySelector('button.chevron')!);
		expect((cells.querySelector('.cq-panel-body') as HTMLElement).hidden).toBe(true);
		expect(d.saved('cq.v1.layout.edit.panel.cells')).toBe(true);
		expect(localStorage.getItem('cq.v1.layout.panel.cells')).toBeNull();
		clearPersisted('layout.edit');
		flushSync();
		expect((cells.querySelector('.cq-panel-body') as HTMLElement).hidden).toBe(false);
		expect(d.saved('cq.v1.layout.edit.panel.cells')).toBeNull();
		cleanup();
		const other = dock('results');
		expect((other.target.querySelector('[data-dock-item=cells] .cq-panel-body') as HTMLElement).hidden).toBe(false);
	});

	it('a panel with no workspace collapses but stores nothing; a double-click on a header button does not toggle', () => {
		const props = { id: 'about', title: 'About', collapsible: true, children: html('<p>Enhanced CTCF pipeline</p>'), actions: html('<button class="act">Help</button>') };
		const { target } = render(Panel, props);
		(target.querySelector('.act') as HTMLElement).dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
		flushSync();
		expect((target.querySelector('.cq-panel-body') as HTMLElement).hidden).toBe(false);
		click(target.querySelector('button.chevron')!);
		expect((target.querySelector('.cq-panel-body') as HTMLElement).hidden).toBe(true);
		flushPersisted();
		expect(localStorage.length).toBe(0);
	});
});

describe('Dock layout follows the store (review I-2)', () => {
	const user = (username: string) => ({ id: 1, username, email: '', role: 'user', is_active: true });

	it('a login switch shows the new person\'s layout and never writes the old one under their key', () => {
		localStorage.setItem('cq.v1.u:bob.layout.edit', JSON.stringify({ right: { size: 380 } }));
		authUser.set(user('alice'));
		const d = dock();
		key(d.splitter('Navigator column'), 'ArrowRight');
		flushSync();
		expect(d.sizeOf('left')).toBe('230px');
		authUser.set(user('bob'));
		flushSync();
		expect(d.sizeOf('left')).toBe('220px');
		expect(d.sizeOf('right')).toBe('380px');
		expect(d.saved('cq.v1.u:alice.layout.edit')).toEqual({ left: { size: 230 } });
		expect(d.saved('cq.v1.u:bob.layout.edit')).toEqual({ right: { size: 380 } });
		key(d.splitter('Inspector column'), 'ArrowLeft');
		expect(d.saved('cq.v1.u:bob.layout.edit')).toEqual({ right: { size: 390 } });
		authUser.set(null);
	});

	it('Reset layout on a mounted dock puts the defaults back at once', () => {
		const d = dock();
		key(d.splitter('Navigator column'), 'End');
		key(d.splitter('Navigator'), 'ArrowDown');
		key(d.splitter('Inspector column'), 'Enter');
		flushSync();
		clearPersisted('layout.edit');
		flushSync();
		expect(d.sizeOf('left')).toBe('220px');
		expect(d.sizeOf('right')).toBe('300px');
		const stack = d.target.querySelector('[data-dock="layout.edit.left"]') as HTMLElement;
		expect(stack.style.getPropertyValue('--cq-size-navigator')).toBe('168px');
		expect(d.saved()).toBeNull();
	});
});

describe('Focus when a column collapses or expands (review I-5)', () => {
	it('collapsing moves focus to the expand button; expanding moves it to the column\'s splitter', async () => {
		const d = dock();
		const splitter = d.splitter('Inspector column');
		splitter.focus();
		key(splitter, 'Enter');
		await new Promise((r) => setTimeout(r, 0));
		flushSync();
		const expand = d.target.querySelector('button[aria-label="Expand Inspector column"]') as HTMLButtonElement;
		expect(document.activeElement).toBe(expand);
		expand.click();
		await new Promise((r) => setTimeout(r, 0));
		flushSync();
		expect(document.activeElement).toBe(d.splitter('Inspector column'));
		expect(document.activeElement).not.toBe(document.body);
	});
});

describe('The shell can collapse side columns without touching the person\'s layout', () => {
	it('forceCollapsed collapses a column, keeps its saved size and state, and asks before expanding', async () => {
		const onexpandrequest = vi.fn();
		const d = dock('edit', { forceCollapsed: ['right'], onexpandrequest });
		expect(d.sizeOf('right')).toBe('24px');
		expect(d.sizeOf('left')).toBe('220px');
		const expand = d.target.querySelector('button[aria-label="Expand Inspector column"]') as HTMLButtonElement;
		expand.click();
		flushSync();
		expect(onexpandrequest).toHaveBeenCalledWith('right');
		expect(d.sizeOf('right')).toBe('24px'); // still collapsed: the shell decides
		key(d.splitter('Inspector column'), 'Enter');
		await tick();
		expect(onexpandrequest).toHaveBeenCalledTimes(2);
		expect(d.saved()).toBeNull(); // nothing written

		// The window grows again: the shell lifts it, and the person's own size comes back.
		localStorage.setItem('cq.v1.layout.edit', JSON.stringify({ right: { size: 360 } }));
		cleanup();
		const again = dock('edit', { forceCollapsed: ['right'], onexpandrequest });
		expect(again.sizeOf('right')).toBe('24px');
		again.props.forceCollapsed = [];
		flushSync();
		expect(again.sizeOf('right')).toBe('360px');
		expect(again.saved()).toEqual({ right: { size: 360 } });
	});
});

describe('VirtualTable inside a dock', () => {
	it('mounts in a panel body, renders a bounded window of rows and takes the keyboard', () => {
		const d = dock();
		const grid = d.column('right').querySelector('[role=grid]') as HTMLElement;
		expect(grid).not.toBeNull();
		expect(grid.closest('.cq-panel-body')).not.toBeNull();
		const rows = grid.querySelectorAll('[role=row][data-row]');
		expect(rows.length).toBeGreaterThan(10);
		expect(rows.length).toBeLessThanOrEqual(80);
		key(grid, 'End');
		expect(grid.querySelector('[role=row][data-row]:last-child')!.getAttribute('aria-rowindex')).toBe(String(ROWS.length + 1));
	});

	it('every box between the dock and the table has a definite size (flex + min-size 0), so the table can measure it', async () => {
		// jsdom cannot lay out; this pins the CSS that gives the table a definite box in a browser.
		const src = import.meta.glob<string>(['./Dock.svelte', './DockColumn.svelte', './Panel.svelte', './VirtualTable.svelte'], {
			query: '?raw',
			import: 'default',
			eager: true
		});
		const rule = (file: string, sel: string) => {
			const text = src[file];
			const at = text.indexOf(`${sel} {`);
			expect(at, `${file} ${sel}`).toBeGreaterThan(-1);
			return text.slice(at, text.indexOf('}', at));
		};
		expect(rule('./Dock.svelte', '.cq-dock')).toMatch(/height: 100%[\s\S]*min-height: 0/);
		expect(rule('./DockColumn.svelte', '.cq-dock-column')).toMatch(/min-height: 0[\s\S]*contain: size layout/);
		expect(rule('./DockColumn.svelte', '.cq-dock-content')).toMatch(/flex: 1;[\s\S]*min-height: 0/);
		expect(rule('./Panel.svelte', '.cq-panel-body')).toMatch(/flex: 1;[\s\S]*min-height: 0/);
		expect(rule('./VirtualTable.svelte', '.cq-vt-wrap')).toMatch(/height: 100%;[\s\S]*min-height: 0/);
	});
});
