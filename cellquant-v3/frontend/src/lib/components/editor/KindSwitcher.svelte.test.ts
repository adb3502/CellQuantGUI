import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { MaskKind, OpenInfo, SaveEvent } from '$lib/editor/protocol';

const core = vi.hoisted(() => ({
	onSaveEvent: vi.fn(async () => () => {}),
	pickExact: vi.fn()
}));
vi.mock('$lib/editor/core', () => core);

import KindSwitcher from './KindSwitcher.svelte';
import { VIDEO_ROI_NOTICE } from '$lib/editor/kinds';
import { closeEditor, recordSaveEvent, saveStates, setOpened } from '$lib/editor/state';

function info(handle: number, kind: MaskKind, available: string[], editable = true): OpenInfo {
	return {
		handle,
		width: 600,
		height: 400,
		tile: 512,
		levels: 1,
		channels: [],
		editable,
		view_only_reason: editable ? null : 'tracked time-lapse masks cannot be edited',
		available_kinds: available,
		kind,
		preview: false,
		cells_ready: true,
		recovered_edits: 0,
		journal_notice: null
	};
}

const ev = (handle: number, state: SaveEvent['state']): SaveEvent => ({ handle, state, message: null, saved_at: null });

describe('KindSwitcher', () => {
	let target: HTMLElement;
	let component: Record<string, unknown> | null = null;
	let switched: MaskKind[];

	beforeEach(() => {
		target = document.createElement('div');
		document.body.append(target);
		saveStates.set(new Map());
		switched = [];
		closeEditor();
	});
	afterEach(() => {
		if (component) unmount(component);
		component = null;
		target.remove();
		closeEditor();
	});

	function render(kind: MaskKind) {
		const props = $state({
			kind,
			onSwitch: (k: MaskKind) => {
				switched.push(k);
				props.kind = k;
			}
		});
		component = mount(KindSwitcher, { target, props });
		flushSync();
	}

	const buttons = () => [...target.querySelectorAll<HTMLButtonElement>('button[data-kind]')];

	it('reads Cells | Nuclei | Video ROIs | Tracked with only the available kinds enabled', () => {
		setOpened(info(7, 'cell', ['cell', 'nuclear', 'tracked']));
		render('cell');
		expect(buttons().map((b) => b.textContent?.trim())).toEqual(['Cells', 'Nuclei', 'Video ROIs', 'Tracked']);
		expect(buttons().map((b) => b.disabled)).toEqual([false, false, true, false]);
		expect(buttons().map((b) => b.getAttribute('aria-pressed'))).toEqual(['true', 'false', 'false', 'false']);
		expect(buttons()[2].title).toBe('This image has no Video ROIs');
		buttons()[2].click();
		buttons()[0].click(); // the open kind: nothing to do
		expect(switched).toEqual([]);
		buttons()[3].click();
		flushSync();
		expect(switched).toEqual(['tracked']);
		expect(buttons()[3].getAttribute('aria-pressed')).toBe('true');
	});

	it('switching with unsaved edits does not wait for the save and says where the edits are', () => {
		setOpened(info(7, 'cell', ['cell', 'nuclear']));
		recordSaveEvent(ev(7, 'dirty'));
		render('cell');
		buttons()[1].click();
		flushSync();
		expect(switched).toEqual(['nuclear']); // at once
		setOpened(info(8, 'nuclear', ['cell', 'nuclear']));
		flushSync();
		const status = () => target.querySelector('[data-testid="kind-left"]')?.textContent?.trim() ?? null;
		expect(status()).toBe('Cells: saving your edits…');
		recordSaveEvent(ev(7, 'error'));
		flushSync();
		expect(status()).toBe(
			'Cells: not saved yet. Your edits are kept in the edit journal and saving is retried; they are offered again when you open Cells.'
		);
		recordSaveEvent(ev(7, 'saved'));
		flushSync();
		expect(status()).toBeNull();
	});

	it('the keyboard steps through the available kinds', () => {
		setOpened(info(7, 'cell', ['cell', 'video']));
		render('cell');
		(component as unknown as { step: (d: 1 | -1) => void }).step(1);
		flushSync();
		expect(switched).toEqual(['video']);
		(component as unknown as { step: (d: 1 | -1) => void }).step(1);
		flushSync();
		expect(switched).toEqual(['video', 'cell']);
		expect(buttons().every((b) => b.tabIndex >= 0)).toBe(true);
	});

	it('Video ROIs say before the first edit that an edit applies to the whole video', () => {
		setOpened(info(9, 'video', ['cell', 'video']));
		render('video');
		expect(target.querySelector('[data-testid="video-roi-notice"]')?.textContent?.trim()).toBe(VIDEO_ROI_NOTICE);
	});

	it('no video notice on a view-only mask', () => {
		setOpened(info(9, 'tracked', ['cell', 'tracked'], false));
		render('tracked');
		expect(target.querySelector('[data-testid="video-roi-notice"]')).toBeNull();
	});
});
