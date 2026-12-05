import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';

const win = vi.hoisted(() => ({
	minimize: vi.fn(async () => {}),
	toggleMaximize: vi.fn(async () => {}),
	close: vi.fn(async () => {}),
	isMaximized: vi.fn(async () => false),
	onResized: vi.fn(async (_cb: () => void) => () => {}),
	startResizeDragging: vi.fn(async () => {}),
	setTitle: vi.fn(async () => {})
}));
const invoke = vi.hoisted(() => vi.fn(async () => {}));

vi.mock('@tauri-apps/api/window', () => ({ getCurrentWindow: () => win }));
vi.mock('@tauri-apps/api/core', () => ({ invoke }));
vi.mock('$api/base', () => ({ isDesktop: () => true }));

import { cleanup, click, render } from '$lib/ui/test-utils';
import WindowControls from './WindowControls.svelte';
import TitleBar from './TitleBar.svelte';
import { html } from '$lib/ui/test-utils';
import { resetReadyForTest, signalReady } from './window';

beforeEach(() => {
	vi.clearAllMocks();
	win.isMaximized.mockResolvedValue(false);
});
afterEach(() => {
	cleanup();
	vi.useRealTimers();
});

const settle = async () => {
	for (let i = 0; i < 5; i++) await Promise.resolve();
	flushSync();
};

function buttons(target: HTMLElement) {
	const box = target.querySelector('[data-testid=window-controls]')!;
	return [...box.querySelectorAll('button')];
}

describe('WindowControls', () => {
	it('shows Minimize, Maximize and Close, and Restore when maximized', async () => {
		const { target } = render(WindowControls, {});
		await settle();
		expect(buttons(target).map((b) => b.getAttribute('aria-label'))).toEqual(['Minimize', 'Maximize', 'Close']);
		cleanup();
		win.isMaximized.mockResolvedValue(true);
		const again = render(WindowControls, {});
		await settle();
		expect(buttons(again.target).map((b) => b.getAttribute('aria-label'))).toEqual(['Minimize', 'Restore', 'Close']);
	});

	it('each button calls its window API', async () => {
		const { target } = render(WindowControls, {});
		await settle();
		const [min, max, close] = buttons(target);
		click(min);
		click(max);
		click(close);
		await settle();
		expect(win.minimize).toHaveBeenCalledTimes(1);
		expect(win.toggleMaximize).toHaveBeenCalledTimes(1);
		expect(win.close).toHaveBeenCalledTimes(1);
	});

	it('hovering Maximize for 400 ms asks for snap layouts; leaving earlier does not', async () => {
		vi.useFakeTimers();
		const { target } = render(WindowControls, {});
		const max = buttons(target)[1];
		max.dispatchEvent(new PointerEvent('pointerenter'));
		vi.advanceTimersByTime(399);
		max.dispatchEvent(new PointerEvent('pointerleave'));
		vi.advanceTimersByTime(1000);
		expect(invoke).not.toHaveBeenCalledWith('show_snap_layouts');
		max.dispatchEvent(new PointerEvent('pointerenter'));
		vi.advanceTimersByTime(400);
		expect(invoke).toHaveBeenCalledWith('show_snap_layouts');
	});
});

describe('TitleBar', () => {
	it('drag regions never sit on a button, input or menu', () => {
		const { target } = render(TitleBar, {
			project: 'HeLa_TMRM',
			workspace: 'Edit',
			menus: html('<div role="menubar"><button role="menuitem">File</button></div>'),
			right: html('<span><button type="button">Queue</button><input aria-label="x" /></span>')
		});
		const header = target.querySelector('header.cq-titlebar')!;
		expect(header.getAttribute('data-region')).toBe('title');
		expect(header.hasAttribute('data-tauri-drag-region')).toBe(true);
		for (const el of header.querySelectorAll('button, input, select, textarea, a, [role=menubar], [role=menuitem]'))
			expect(el.closest('[data-tauri-drag-region]:not(header)'), el.outerHTML).toBeNull();
		expect(el(header, '[data-tauri-drag-region]').length).toBeGreaterThan(2);
		expect(header.textContent).toContain('HeLa_TMRM');
		expect(header.textContent).toContain('Edit');
	});

	it('shows CellQuant when there is no project or workspace', () => {
		const { target } = render(TitleBar, {});
		expect(target.querySelector('.title')!.textContent!.trim()).toBe('CellQuant');
	});
});

describe('signalReady', () => {
	it('signalReady invokes window_ready exactly once', () => {
		resetReadyForTest();
		signalReady();
		signalReady();
		expect(invoke.mock.calls.filter((c) => (c as unknown[])[0] === 'window_ready')).toHaveLength(1);
	});
});

function el(root: Element, sel: string) {
	return [...root.querySelectorAll(sel)];
}
