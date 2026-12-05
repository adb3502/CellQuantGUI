import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import EditedMasksDialog from './EditedMasksDialog.svelte';

const EDITED = [
	{ condition: 'c1', base_name: 'A1' },
	{ condition: 'c2', base_name: 'A1' },
	{ condition: 'c2', base_name: 'A2' }
];

describe('EditedMasksDialog when which masks were edited is unknown', () => {
	let target: HTMLElement;
	let app: Record<string, unknown> | null = null;
	beforeEach(() => {
		target = document.createElement('div');
		document.body.append(target);
	});
	afterEach(() => {
		if (app) unmount(app);
		app = null;
		target.remove();
	});

	function render(onchoose: (c: 'skip' | 'overwrite' | null) => void, unknown: unknown) {
		app = mount(EditedMasksDialog, {
			target,
			props: { open: true, count: 3, edited: EDITED, unknown, onchoose } as never
		});
		flushSync();
	}
	// The dialog renders in the top-level dialog layer, not inside `target`.
	const dialog = () => document.querySelector('[data-testid="edited-masks"]') as HTMLElement;
	const actions = () => [...dialog().querySelectorAll<HTMLButtonElement>('.cq-btn')];
	const buttons = () => actions().map((b) => b.textContent?.trim());
	const settle = () => new Promise((r) => setTimeout(r, 10));

	it('says so plainly and offers only skipping all existing masks or a counted overwrite', async () => {
		const onchoose = vi.fn();
		render(onchoose, { since: null, set_aside: ['state.json.corrupt-x'] });
		await settle();
		const said = dialog().querySelector('[data-testid="edits-unknown"]')?.textContent?.replace(/\s+/g, ' ');
		expect(said).toContain('every image that already has a mask counts as edited: 3 images');
		expect(buttons()).toEqual(['Skip all existing masks', 'Overwrite…', 'Cancel']);
		expect(document.activeElement?.textContent?.trim()).toBe('Skip all existing masks');
		actions()[1].click();
		flushSync();
		expect(dialog().textContent).toContain('Overwrite 3 existing masks?');
		expect(onchoose).not.toHaveBeenCalled();
		const confirm = actions().find((b) => b.textContent?.includes('Overwrite 3'));
		confirm!.click();
		expect(onchoose).toHaveBeenCalledWith('overwrite');
	});

	it('skip is one click and the known-edits wording is not used', () => {
		const onchoose = vi.fn();
		render(onchoose, { since: '2026-12-03T10:00:00+00:00', set_aside: [] });
		expect(dialog().textContent).not.toContain('have masks edited by hand');
		actions()[0].click();
		expect(onchoose).toHaveBeenCalledWith('skip');
	});
});
