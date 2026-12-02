import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo } from '$lib/editor/protocol';

vi.mock('$lib/editor/core', () => ({ pickExact: vi.fn(), onSaveEvent: vi.fn(async () => () => {}) }));

import MaskMenu from './MaskMenu.svelte';
import { closeEditor, editor, select, setOpened } from '$lib/editor/state';

const info = (width = 600, height = 400): OpenInfo => ({
	handle: 3,
	width,
	height,
	tile: 512,
	levels: 1,
	channels: [],
	editable: true,
	view_only_reason: null,
	available_kinds: ['cell'],
	kind: 'cell',
	preview: false,
	cells_ready: true,
	recovered_edits: 0,
	journal_notice: null
});

describe('MaskMenu', () => {
	let target: HTMLElement;
	let component: Record<string, unknown> | null = null;
	const onRun = vi.fn();

	const mountMenu = (props: { disabled?: boolean } = {}) => {
		component = mount(MaskMenu, { target, props: { onRun, ...props } });
		flushSync();
	};
	const trigger = () => target.querySelector<HTMLButtonElement>('button[aria-haspopup]')!;
	const panel = () => target.querySelector('#mask-menu-panel');
	const button = (label: string) =>
		[...target.querySelectorAll<HTMLButtonElement>('.row .run')].find((b) => b.textContent?.trim() === label)!;
	const input = (row: string) => button(row).closest('.row')!.querySelector<HTMLInputElement>('input')!;
	const type = (el: HTMLInputElement, value: string) => {
		el.value = value;
		el.dispatchEvent(new Event('input', { bubbles: true }));
		flushSync();
	};

	beforeEach(() => {
		target = document.createElement('div');
		document.body.append(target);
		onRun.mockReset();
		setOpened(info());
	});
	afterEach(() => {
		if (component) unmount(component);
		component = null;
		target.remove();
		closeEditor();
	});

	it('is closed until its button is pressed, and says so to assistive technology', () => {
		mountMenu();
		expect(panel()).toBeNull();
		expect(trigger().getAttribute('aria-expanded')).toBe('false');
		trigger().click();
		flushSync();
		expect(panel()).not.toBeNull();
		expect(trigger().getAttribute('aria-expanded')).toBe('true');
		expect(trigger().getAttribute('aria-controls')).toBe(panel()!.id);
	});

	it('says which cells it acts on: all, or the selection', () => {
		mountMenu();
		trigger().click();
		flushSync();
		expect(panel()!.textContent).toContain('Acts on: all cells');
		select(4, false);
		select(7, true);
		flushSync();
		expect(panel()!.textContent).toContain('Acts on: 2 selected');
	});

	it('runs an operation on the selection with its parameter', () => {
		mountMenu();
		trigger().click();
		select(7, false);
		select(4, true);
		flushSync();
		type(input('Dilate'), '3');
		button('Dilate').click();
		expect(onRun).toHaveBeenCalledWith({ op: 'dilate', cell_ids: [4, 7], iterations: 3 });
		button('Remove small cells').click();
		expect(onRun).toHaveBeenLastCalledWith({ op: 'clean_small', cell_ids: [4, 7], min_size: 50 });
	});

	it('with nothing selected it sends no ids (every cell); fill holes may have no size limit', () => {
		mountMenu();
		trigger().click();
		flushSync();
		button('Fill holes').click();
		expect(onRun).toHaveBeenCalledWith({ op: 'fill_holes', cell_ids: [], max_hole_size: null });
		type(input('Fill holes'), '12');
		button('Fill holes').click();
		expect(onRun).toHaveBeenLastCalledWith({ op: 'fill_holes', cell_ids: [], max_hole_size: 12 });
	});

	it('a bad parameter shows why and cannot be run', () => {
		mountMenu();
		trigger().click();
		flushSync();
		type(input('Smooth'), '0');
		expect(button('Smooth').disabled).toBe(true);
		expect(input('Smooth').getAttribute('aria-invalid')).toBe('true');
		expect(target.querySelector('[role="alert"]')?.textContent).toContain('Strength');
		button('Smooth').click();
		expect(onRun).not.toHaveBeenCalled();
	});

	it('Enter in a parameter runs its operation (keyboard only)', () => {
		mountMenu();
		trigger().click();
		flushSync();
		type(input('Erode'), '2');
		input('Erode').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
		expect(onRun).toHaveBeenCalledWith({ op: 'erode', cell_ids: [], iterations: 2 });
	});

	it('Esc closes it, returns to the Mask button, and is not "clear the selection"', () => {
		mountMenu();
		trigger().click();
		flushSync();
		input('Dilate').focus();
		const esc = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
		const reachedWindow = vi.fn();
		window.addEventListener('keydown', reachedWindow, { once: true });
		input('Dilate').dispatchEvent(esc);
		flushSync();
		window.removeEventListener('keydown', reachedWindow);
		expect(panel()).toBeNull();
		expect(document.activeElement).toBe(trigger());
		expect(esc.defaultPrevented).toBe(true);
		expect(reachedWindow).not.toHaveBeenCalled();
	});

	it('every control is a real button or input, reachable by Tab', () => {
		mountMenu();
		trigger().click();
		flushSync();
		const controls = [...target.querySelectorAll('button, input')];
		expect(controls.length).toBe(1 + 5 + 5); // the Mask button, five Run buttons, five parameters
		for (const c of controls) expect((c as HTMLElement).tabIndex).toBeGreaterThanOrEqual(0);
		expect(trigger().tagName).toBe('BUTTON');
	});

	it('while an operation runs it shows "Working…" with an indeterminate bar and runs no other', () => {
		mountMenu();
		trigger().click();
		flushSync();
		editor.update((s) => ({ ...s, opRunning: 'dilate' }));
		flushSync();
		const status = target.querySelector('[role="status"]')!;
		expect(status.textContent).toContain('Working…');
		const bar = status.querySelector('progress')!;
		expect(bar.hasAttribute('value')).toBe(false); // indeterminate
		expect(button('Dilate').disabled).toBe(true);
		button('Dilate').click();
		expect(onRun).not.toHaveBeenCalled();
		editor.update((s) => ({ ...s, opRunning: null }));
		flushSync();
		expect(target.querySelector('[role="status"]')).toBeNull();
		expect(button('Dilate').disabled).toBe(false);
	});

	it('warns that a large image takes a while, and that panning still works', () => {
		setOpened(info(8000, 6000));
		mountMenu();
		trigger().click();
		flushSync();
		expect(panel()!.textContent).toContain('keep panning');
	});

	it('is off for a view-only mask or before the image is ready', () => {
		mountMenu({ disabled: true });
		expect(trigger().disabled).toBe(true);
	});
});
