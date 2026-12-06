import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, html, render } from '$lib/ui/test-utils';
import EditFrame from './EditFrame.svelte';
import { forcedSides } from './dock-narrow';

afterEach(() => cleanup());

const columns = (t: HTMLElement) => [...t.querySelectorAll<HTMLElement>('.cq-dock-column[data-dock-item]')];

describe('narrow windows', () => {
	it('below 1100 px every side column is forced collapsed until the person opens it', () => {
		expect(forcedSides(false, ['left', 'right'], new Set())).toEqual([]);
		expect(forcedSides(true, ['left', 'right'], new Set())).toEqual(['left', 'right']);
		expect(forcedSides(true, ['left', 'right'], new Set(['right']))).toEqual(['left']);
	});
});

describe('EditFrame', () => {
	it('mounts the canvas in the centre of the Edit dock, with placeholder side panels and no navigator', () => {
		const { target } = render(EditFrame, { canvas: html('<canvas class="probe-canvas"></canvas>') });
		const ws = target.querySelector('.cq-workspace') as HTMLElement;
		expect(ws.dataset.workspace).toBe('edit');
		expect(target.querySelector('[data-testid=edit-canvas-slot] canvas.probe-canvas')).not.toBeNull();
		const titles = [...target.querySelectorAll('section[data-region=panel][aria-labelledby]')];
		// Images, Tools, Channels | Inspector, Cells (no navigator unless one is given).
		expect(titles.length).toBe(5);
		expect(target.textContent).toContain('appears when an image is open');
	});

	it('collapses its side columns in a narrow window', () => {
		const { target } = render(EditFrame, { canvas: html('<canvas></canvas>'), narrow: true });
		const collapsed = columns(target).filter((c) => c.classList.contains('collapsed')).map((c) => c.dataset.dockItem!);
		expect(collapsed.sort()).toEqual(['left', 'right']);
	});
});
