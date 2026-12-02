import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, tick } from 'svelte';
import { cleanup, html, key, render } from './test-utils';
import { reactive } from './test-state.svelte';
import { tidySeparators, type MenuItem } from './menu';
import ContextMenu from './ContextMenu.svelte';
import Menu from './Menu.svelte';
import Popover from './Popover.svelte';

afterEach(cleanup);

async function settle() {
	flushSync();
	await tick();
	await new Promise((r) => setTimeout(r, 0));
	flushSync();
}

function items(run: () => void): MenuItem[] {
	return [
		{ kind: 'item', id: 'copy', label: 'Copy', keys: 'Ctrl+C', run },
		{ kind: 'item', id: 'open', label: 'Open in Edit', run: vi.fn() },
		{ kind: 'separator' },
		{ kind: 'item', id: 'flagged', label: 'Only flagged', checked: true, run: vi.fn() },
		{ kind: 'item', id: 'rois', label: 'Export ROIs for this image…', disabled: true, run: vi.fn() },
		{ kind: 'submenu', label: 'Channels', items: [{ kind: 'item', id: 'c1', label: 'TMRM', run: vi.fn() }] }
	];
}

const menu = () => document.querySelector('[role=menu]') as HTMLElement | null;
const rightClick = (el: Element) =>
	el.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 40, clientY: 30, button: 2 }));

describe('menu data', () => {
	it('tidySeparators drops leading, trailing and doubled separators', () => {
		const sep: MenuItem = { kind: 'separator' };
		const a: MenuItem = { kind: 'item', id: 'a', label: 'A', run: () => {} };
		expect(tidySeparators([sep, a, sep, sep, a, sep])).toEqual([a, sep, a]);
	});
});

describe('ContextMenu', () => {
	it('a context menu opens on right-click over its target and Esc closes it', async () => {
		const run = vi.fn();
		const { target } = render(ContextMenu, { items: items(run), children: html('<div class="row-target">Cell #212</div>') });
		const area = target.querySelector('[data-native-menu]') as HTMLElement;
		expect(area).not.toBeNull();
		expect(area.querySelector('.row-target')).not.toBeNull();
		expect(menu()).toBeNull();

		rightClick(target.querySelector('.row-target')!);
		await settle();
		const m = menu()!;
		expect(m).not.toBeNull();
		const entries = [...m.querySelectorAll('[role^=menuitem]')] as HTMLElement[];
		expect(entries.map((e) => e.querySelector('.label')?.textContent)).toEqual(['Copy', 'Open in Edit', 'Only flagged', 'Export ROIs for this image…', 'Channels']);
		expect(entries[0].querySelector('kbd')?.textContent).toBe('Ctrl');
		expect(entries[2].getAttribute('role')).toBe('menuitemcheckbox');
		expect(entries[2].getAttribute('aria-checked')).toBe('true');
		expect(entries[3].getAttribute('aria-disabled')).toBe('true');
		expect(m.querySelector('[role=separator]')).not.toBeNull();

		key(m, 'Escape');
		await settle();
		expect(menu()).toBeNull();
		expect(run).not.toHaveBeenCalled();
	});

	it('choosing an item runs it once and closes the menu; a disabled item does nothing', async () => {
		const run = vi.fn();
		const list = items(run);
		const { target } = render(ContextMenu, { items: () => list, children: html('<div class="row-target">row</div>') });
		rightClick(target.querySelector('.row-target')!);
		await settle();
		const disabled = [...menu()!.querySelectorAll('[role^=menuitem]')][3] as HTMLElement;
		disabled.click();
		await settle();
		expect((list[4] as { run: () => void }).run).not.toHaveBeenCalled();

		const copy = menu()!.querySelector('[role=menuitem]') as HTMLElement;
		copy.click();
		await settle();
		expect(run).toHaveBeenCalledTimes(1);
		expect(menu()).toBeNull();
	});

	it('items given as a function are read when the menu opens', async () => {
		let n = 0;
		const factory = vi.fn((): MenuItem[] => [{ kind: 'item', id: 'x', label: `Item ${++n}`, run: () => {} }]);
		const { target } = render(ContextMenu, { items: factory, children: html('<div class="t">t</div>') });
		expect(factory).not.toHaveBeenCalled();
		rightClick(target.querySelector('.t')!);
		await settle();
		expect(menu()!.textContent).toContain('Item 1');
	});
});

describe('Menu and Popover', () => {
	it('a dropdown menu opens from its button with the keyboard and lists its items', async () => {
		const { target } = render(Menu, { items: items(vi.fn()), label: 'More', trigger: html('<span>More</span>') });
		const button = target.querySelector('button') as HTMLButtonElement;
		expect(button.getAttribute('aria-haspopup')).toBe('menu');
		button.focus();
		key(button, 'Enter');
		await settle();
		expect(menu()).not.toBeNull();
		expect(button.getAttribute('aria-expanded')).toBe('true');
	});

	it('a popover opens from its trigger and Esc closes it', async () => {
		const props = reactive({ open: false, trigger: html('<span>Queue: 1 job</span>'), children: html('<div class="jobs">Segmentation 34/47</div>'), onclose: vi.fn() });
		const { target } = render(Popover, props);
		const button = target.querySelector('button') as HTMLButtonElement;
		button.click();
		await settle();
		expect(document.querySelector('.jobs')).not.toBeNull();
		key(document.querySelector('.jobs')!, 'Escape');
		await settle();
		expect(document.querySelector('.jobs')).toBeNull();
		expect(props.onclose).toHaveBeenCalled();
	});
});
