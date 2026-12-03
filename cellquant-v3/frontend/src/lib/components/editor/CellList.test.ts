import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CellStat } from '$lib/editor/protocol';
import CellList, { ROW_HEIGHT, flagLabel } from './CellList.svelte';

const cells = (n: number): CellStat[] =>
	Array.from({ length: n }, (_, i) => ({ id: i + 1, index: i + 1, area: 100 + i, bbox: [0, 0, 1, 1] }));

let target: HTMLElement;

beforeEach(() => {
	vi.stubGlobal(
		'ResizeObserver',
		class {
			observe() {}
			unobserve() {}
			disconnect() {}
		}
	);
	// The list shows 10 rows' worth of height.
	vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(ROW_HEIGHT * 10);
	target = document.createElement('div');
	document.body.append(target);
});

afterEach(() => {
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
	target.remove();
});

function render(props: Record<string, unknown>) {
	const onselect = vi.fn();
	const onactivate = vi.fn();
	const c = mount(CellList, {
		target,
		props: {
			rows: cells(5),
			total: 5,
			flaggedCount: 0,
			flags: new Map(),
			selected: new Set<number>(),
			onselect,
			onactivate,
			...props
		}
	});
	flushSync();
	return { c, onselect, onactivate };
}

describe('CellList', () => {
	it('100 000 cells: only the visible rows are in the DOM', () => {
		const { c } = render({ rows: cells(100_000), total: 100_000, flaggedCount: 3 });
		const rows = target.querySelectorAll('[role="option"]');
		expect(rows.length).toBeGreaterThan(0);
		expect(rows.length).toBeLessThan(40);
		expect(target.querySelector('[data-testid="cell-list-count"]')!.textContent!.trim()).toBe('100000 cells · 3 flagged');
		const spacer = target.querySelector('.spacer') as HTMLElement;
		expect(spacer.style.height).toBe(`${100_000 * ROW_HEIGHT}px`);
		// Scrolling far down draws the rows there, and still only a handful.
		const scroller = target.querySelector('[role="listbox"]') as HTMLElement;
		scroller.scrollTop = 50_000 * ROW_HEIGHT;
		scroller.dispatchEvent(new Event('scroll'));
		flushSync();
		const ids = [...target.querySelectorAll('[role="option"]')].map((r) => Number((r as HTMLElement).dataset.id));
		expect(ids).toContain(50_001);
		expect(ids.length).toBeLessThan(40);
		unmount(c);
	});

	it('shows "Indexing cells…" while the scan runs', () => {
		const { c } = render({ status: 'Indexing cells…', rows: [], total: 0 });
		expect(target.querySelector('[data-testid="cell-list-count"]')!.textContent!.trim()).toBe('Indexing cells…');
		expect(target.textContent).not.toContain('No cells');
		unmount(c);
	});

	it('a click selects the cell and centres on it; Shift+click adds without centring', () => {
		const { c, onselect, onactivate } = render({});
		const row = target.querySelector('[data-id="3"]') as HTMLElement;
		row.click();
		expect(onselect).toHaveBeenCalledWith(3, false);
		expect(onactivate).toHaveBeenCalledWith(3);
		row.dispatchEvent(new MouseEvent('click', { bubbles: true, shiftKey: true }));
		expect(onselect).toHaveBeenLastCalledWith(3, true);
		expect(onactivate).toHaveBeenCalledTimes(1);
		unmount(c);
	});

	it('flags are text: markup in a flag name is shown, not run; long names do not break the row', () => {
		const odd = 'outlier:<img src=x onerror="window.__pwned=1">' + 'x'.repeat(300);
		const { c } = render({ flags: new Map([[2, [odd, 'qc_rejected']]]), flaggedCount: 1 });
		const row = target.querySelector('[data-id="2"]') as HTMLElement;
		expect(row.querySelector('img')).toBeNull();
		const flags = row.querySelector('.flags') as HTMLElement;
		expect(flags.textContent).toContain('<img src=x');
		expect(flags.textContent).toContain('QC rejected');
		expect(flags.title).toBe(flags.textContent);
		expect((window as unknown as { __pwned?: number }).__pwned).toBeUndefined();
		expect(row.classList.contains('flagged')).toBe(true);
		unmount(c);
	});

	it('the sort and Only flagged controls are bound', () => {
		const { c } = render({});
		const box = target.querySelector('input[type="checkbox"]') as HTMLInputElement;
		box.click();
		flushSync();
		expect(box.checked).toBe(true);
		const select = target.querySelector('select') as HTMLSelectElement;
		expect([...select.options].map((o) => o.value)).toEqual(['id', 'area', 'flag']);
		unmount(c);
	});

	it('a listbox: Up and Down move between rows (select and centre); Tab leaves as usual', () => {
		const { c, onselect, onactivate } = render({ selected: new Set([2]) });
		const box = target.querySelector('[role="listbox"]') as HTMLElement;
		expect(box.hasAttribute('data-editor-area')).toBe(false);
		expect(box.getAttribute('aria-activedescendant')).toBe('cell-row-2');
		const press = (key: string, extra: KeyboardEventInit = {}) => {
			const e = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...extra });
			box.dispatchEvent(e);
			return e.defaultPrevented;
		};
		expect(press('ArrowDown')).toBe(true);
		expect(onselect).toHaveBeenLastCalledWith(3, false);
		expect(onactivate).toHaveBeenLastCalledWith(3);
		expect(press('ArrowUp')).toBe(true);
		expect(onselect).toHaveBeenLastCalledWith(1, false);
		expect(press('Tab')).toBe(false);
		expect(press('Tab', { shiftKey: true })).toBe(false);
		expect(press('F6')).toBe(false);
		unmount(c);
	});

	it('Down with nothing selected goes to the first row; the ends do not wrap', () => {
		const { c, onselect } = render({ selected: new Set([5]) });
		const box = target.querySelector('[role="listbox"]') as HTMLElement;
		box.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true }));
		expect(onselect).not.toHaveBeenCalled();
		unmount(c);
		const r = render({});
		const box2 = target.querySelector('[role="listbox"]') as HTMLElement;
		box2.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true }));
		expect(r.onselect).toHaveBeenLastCalledWith(1, false);
		unmount(r.c);
	});

	it('the count is announced politely', () => {
		const { c } = render({});
		expect(target.querySelector('[data-testid="cell-list-count"]')!.getAttribute('aria-live')).toBe('polite');
		unmount(c);
	});

	it('the controls are outside the list', () => {
		const { c } = render({});
		expect(target.querySelector('select')!.closest('[role="listbox"]')).toBeNull();
		unmount(c);
	});

	it('flag labels', () => {
		expect(flagLabel('qc_rejected')).toBe('QC rejected');
		expect(flagLabel('outlier:area')).toBe('outlier (area)');
	});
});
