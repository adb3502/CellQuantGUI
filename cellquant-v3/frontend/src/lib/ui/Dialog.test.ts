import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, tick } from 'svelte';
import { cleanup, html, key, render } from './test-utils';
import { reactive } from './test-state.svelte';
import Dialog from './Dialog.svelte';
import ConfirmDialog from '$components/ui/ConfirmDialog.svelte';

afterEach(cleanup);

async function settle() {
	flushSync();
	await tick();
	await new Promise((r) => setTimeout(r, 0));
	flushSync();
}

function opener() {
	const b = document.createElement('button');
	b.textContent = 'Open';
	document.body.append(b);
	b.focus();
	return b;
}

describe('ConfirmDialog', () => {
	it('ConfirmDialog keeps its props: title, message, actions in order, body snippet', async () => {
		const run = vi.fn();
		const props = reactive({
			open: true,
			title: 'Run analysis?',
			message: 'This segments 47 image sets.',
			actions: [
				{ label: 'Cancel', variant: 'secondary' as const, onclick: vi.fn() },
				{ label: 'Run analysis', variant: 'primary' as const, onclick: run }
			]
		});
		render(ConfirmDialog, props);
		await settle();
		// A confirmation is an alertdialog.
		const dialog = document.querySelector('[role=alertdialog]') as HTMLElement;
		expect(dialog).not.toBeNull();
		expect(dialog.getAttribute('aria-modal')).toBe('true');
		expect(dialog.textContent).toContain('Run analysis?');
		expect(dialog.textContent).toContain('This segments 47 image sets.');
		const labels = [...dialog.querySelectorAll('.cq-dialog-foot button')].map((b) => b.textContent?.trim());
		expect(labels).toEqual(['Cancel', 'Run analysis']);
		// The safe choice has focus.
		expect(document.activeElement?.textContent?.trim()).toBe('Cancel');
		(dialog.querySelectorAll('.cq-dialog-foot button')[1] as HTMLButtonElement).click();
		expect(run).toHaveBeenCalledTimes(1);

		props.open = false;
		await settle();
		expect(document.querySelector('[role=alertdialog]')).toBeNull();
	});

	it('renders a body snippet instead of the message', async () => {
		render(ConfirmDialog, {
			open: true,
			title: 'The mask changed on disk',
			message: 'unused',
			actions: [{ label: 'Decide later', variant: 'secondary', onclick: () => {} }],
			body: html('<p class="probe">Nothing is saved until you choose.</p>')
		});
		await settle();
		expect(document.querySelector('.probe')!.textContent).toBe('Nothing is saved until you choose.');
		expect(document.body.textContent).not.toContain('unused');
	});

	it('focuses the safe action and Esc runs it (Cancel, else the secondary action)', async () => {
		const keep = vi.fn();
		render(ConfirmDialog, {
			open: true,
			title: 'Open a different experiment?',
			message: 'An analysis is still running.',
			actions: [
				{ label: 'Open folder', variant: 'danger', onclick: vi.fn() },
				{ label: 'Keep working', variant: 'secondary', onclick: keep }
			]
		});
		await settle();
		const dialog = document.querySelector('[role=alertdialog]') as HTMLElement;
		expect(dialog).not.toBeNull();
		expect(document.activeElement?.textContent?.trim()).toBe('Keep working');
		key(document.activeElement!, 'Escape');
		await settle();
		expect(keep).toHaveBeenCalledTimes(1);
	});
});

describe('Dialog', () => {
	it('renders in a top-level layer, outside any container that could clip or stack it', async () => {
		// A dock panel with contain/transform/z-index would otherwise trap a fixed overlay (review I-5).
		const { target } = render(Dialog, { open: true, title: 'Inside a panel', onclose: () => {}, children: html('<p>x</p>'), 'data-testid': 'portalled' });
		target.style.contain = 'strict';
		await settle();
		const dialog = document.querySelector('[data-testid=portalled]') as HTMLElement;
		expect(dialog).not.toBeNull();
		expect(target.contains(dialog)).toBe(false);
		expect(dialog.closest('[data-cq-layer]')).not.toBeNull();
		expect(dialog.closest('[data-cq-layer]')!.parentElement).toBe(document.body);
	});

	it('inline renders in place when asked', async () => {
		const { target } = render(Dialog, { open: true, inline: true, title: 'In place', onclose: () => {}, children: html('<p>x</p>'), 'data-testid': 'inline' });
		await settle();
		expect(target.querySelector('[data-testid=inline]')).not.toBeNull();
	});

	it('Dialog traps focus, Esc closes, focus returns to the opener', async () => {
		const back = opener();
		const onclose = vi.fn(() => (props.open = false));
		const props = reactive({
			open: true,
			title: 'Rename condition',
			onclose,
			children: html('<div><input id="name-field" /><button>Apply</button></div>'),
			'data-testid': 'rename'
		});
		render(Dialog, props);
		await settle();
		const dialog = document.querySelector('[data-testid=rename]') as HTMLElement;
		expect(dialog.getAttribute('role')).toBe('dialog');
		expect(dialog.getAttribute('aria-labelledby')).toBe(dialog.querySelector('[role=heading][aria-level="2"]')!.id);
		expect(dialog.contains(document.activeElement)).toBe(true);

		// Tab from the last focusable wraps to the first; Shift+Tab from the first wraps to the last.
		const focusables = [...dialog.querySelectorAll<HTMLElement>('input, button')];
		focusables.at(-1)!.focus();
		key(focusables.at(-1)!, 'Tab');
		expect(document.activeElement).toBe(focusables[0]);
		key(focusables[0], 'Tab', { shiftKey: true });
		expect(document.activeElement).toBe(focusables.at(-1));

		key(document.activeElement!, 'Escape');
		await settle();
		expect(onclose).toHaveBeenCalledTimes(1);
		expect(document.querySelector('[data-testid=rename]')).toBeNull();
		expect(document.activeElement).toBe(back);
	});

	it('an alertdialog focuses the non-destructive action first', async () => {
		opener();
		render(Dialog, {
			open: true,
			title: 'Delete user alice?',
			role: 'alertdialog',
			initialFocus: '[data-safe]',
			onclose: () => {},
			children: html('<p>This cannot be undone.</p>'),
			footer: html('<div><button class="danger">Delete user</button><button data-safe>Cancel</button></div>')
		});
		await settle();
		expect(document.querySelector('[role=alertdialog]')).not.toBeNull();
		expect(document.activeElement?.textContent).toBe('Cancel');
	});

	it('the close button closes it', async () => {
		const onclose = vi.fn();
		render(Dialog, { open: true, title: 'About CellQuant', onclose, children: html('<p>3.0</p>') });
		await settle();
		(document.querySelector('button[aria-label="Close"]') as HTMLButtonElement).click();
		expect(onclose).toHaveBeenCalledTimes(1);
	});
});
