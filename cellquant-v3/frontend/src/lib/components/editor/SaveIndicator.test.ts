import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo, SaveEvent } from '$lib/editor/protocol';

const core = vi.hoisted(() => ({
	save: vi.fn(),
	resolveConflict: vi.fn(),
	onSaveEvent: vi.fn(async () => () => {}),
	pickExact: vi.fn()
}));
vi.mock('$lib/editor/core', () => core);

import SaveIndicator, { CONFLICT_TEXT } from './SaveIndicator.svelte';
import { closeEditor, recordSaveEvent, saveStates, setOpened, unsavedEdits } from '$lib/editor/state';
import { get } from 'svelte/store';

function info(handle: number, editable = true): OpenInfo {
	return {
		handle,
		width: 600,
		height: 400,
		tile: 512,
		levels: 1,
		channels: [],
		editable,
		view_only_reason: editable ? null : 'the output folder cannot be written',
		available_kinds: ['cell'],
		kind: 'cell',
		preview: false,
		cells_ready: true,
		recovered_edits: 0,
		journal_notice: null
	};
}

const ev = (handle: number, state: SaveEvent['state'], message: string | null = null): SaveEvent => ({
	handle,
	state,
	message,
	saved_at: state === 'saved' ? '2026-12-02T10:00:00+00:00' : null
});

const flush = () => new Promise((r) => setTimeout(r, 0));

describe('SaveIndicator', () => {
	let target: HTMLElement;
	let component: Record<string, unknown> | null = null;

	beforeEach(() => {
		target = document.createElement('div');
		document.body.append(target);
		saveStates.set(new Map());
		core.save.mockReset().mockResolvedValue(null);
		core.resolveConflict.mockReset().mockResolvedValue(null);
		setOpened(info(7));
	});
	afterEach(() => {
		if (component) unmount(component);
		component = null;
		target.remove();
		closeEditor();
		saveStates.set(new Map());
	});

	const text = () => target.querySelector('.save-indicator')?.textContent?.replace(/\s+/g, ' ').trim();
	const buttons = () => [...document.querySelectorAll('button')].map((b) => b.textContent?.trim());
	const click = (label: string) => {
		const b = [...document.querySelectorAll('button')].find((x) => x.textContent?.trim() === label);
		if (!b) throw new Error(`no button ${label}: ${buttons().join(', ')}`);
		b.click();
	};

	it('SaveIndicator shows each state', () => {
		component = mount(SaveIndicator, { target, props: {} });
		flushSync();
		expect(text()).toBe('Saved');
		const cases: [SaveEvent, string][] = [
			[ev(7, 'dirty'), 'Unsaved changes'],
			[ev(7, 'saving'), 'Saving…'],
			[ev(7, 'saved'), 'Saved'],
			[ev(7, 'clean'), 'Saved'],
			[ev(7, 'error', 'the engine is not running'), 'Not saved — the engine is not running Retry'],
			[ev(7, 'conflict', 'The mask was changed outside the editor since it was opened'), 'Not saved — The mask was changed outside the editor since it was opened']
		];
		for (const [e, want] of cases) {
			recordSaveEvent(e);
			flushSync();
			expect(text(), e.state).toBe(want);
			expect(target.querySelector('.save-indicator')?.getAttribute('data-state')).toBe(e.state);
		}
		// Another image's events do not show here.
		recordSaveEvent(ev(8, 'dirty'));
		flushSync();
		expect(text()).toMatch(/^Not saved/);
	});

	it('a long save shows how much is written, then that it is finishing', () => {
		component = mount(SaveIndicator, { target, props: {} });
		const cases: [SaveEvent, string][] = [
			[ev(7, 'saving'), 'Saving…'],
			[{ ...ev(7, 'saving'), progress: 35 }, 'Saving… 35%'],
			[{ ...ev(7, 'saving'), progress: 100 }, 'Saving… finishing'],
			[ev(7, 'saved'), 'Saved']
		];
		for (const [e, want] of cases) {
			recordSaveEvent(e);
			flushSync();
			expect(text()).toBe(want);
		}
	});

	it('Retry saves the open image again', () => {
		component = mount(SaveIndicator, { target, props: {} });
		recordSaveEvent(ev(7, 'error', 'the engine did not answer'));
		flushSync();
		click('Retry');
		expect(core.save).toHaveBeenCalledWith(7);
	});

	it('a conflict asks to keep or discard the edits', async () => {
		const onDiscarded = vi.fn();
		component = mount(SaveIndicator, { target, props: { onDiscarded } });
		recordSaveEvent(ev(7, 'conflict', 'The mask was changed outside the editor since it was opened'));
		flushSync();
		expect(document.body.textContent).toContain(CONFLICT_TEXT);
		expect(CONFLICT_TEXT).toBe('This mask was changed outside the editor (for example re-segmented) since you opened it.');
		expect(buttons()).toEqual(expect.arrayContaining(['Keep my edits (overwrite)', 'Discard my edits']));

		click('Keep my edits (overwrite)');
		await flush();
		expect(core.resolveConflict).toHaveBeenCalledWith(7, 'overwrite');
		expect(onDiscarded).not.toHaveBeenCalled();

		click('Discard my edits');
		await flush();
		expect(core.resolveConflict).toHaveBeenLastCalledWith(7, 'discard');
		expect(onDiscarded).toHaveBeenCalledTimes(1);
	});

	it('a refused overwrite says why, and the choice stays open', async () => {
		component = mount(SaveIndicator, { target, props: {} });
		recordSaveEvent(ev(7, 'conflict', 'Your edits cannot be kept: the mask they were made on has been replaced.'));
		flushSync();
		expect(document.body.textContent).toContain('Your edits cannot be kept');
		click('Decide later');
		flushSync();
		expect(document.body.textContent).not.toContain(CONFLICT_TEXT);
		click('Resolve…');
		flushSync();
		expect(document.body.textContent).toContain(CONFLICT_TEXT);
	});

	it('a failed overwrite asks again, even after Decide later', async () => {
		component = mount(SaveIndicator, { target, props: {} });
		recordSaveEvent(ev(7, 'conflict', 'The mask was changed outside the editor since it was opened'));
		flushSync();
		click('Decide later');
		flushSync();
		expect(document.body.textContent).not.toContain(CONFLICT_TEXT);
		// Rust's answer to a failed "Keep my edits", or to Ctrl+S while in conflict: a new conflict event.
		recordSaveEvent(ev(7, 'conflict', 'Keep my edits did not work: the engine is not running'));
		flushSync();
		expect(document.body.textContent).toContain(CONFLICT_TEXT);
		expect(document.body.textContent).toContain('Keep my edits did not work: the engine is not running');
		expect(buttons()).toEqual(expect.arrayContaining(['Keep my edits (overwrite)', 'Discard my edits']));
	});

	it('says nothing for a view-only mask', () => {
		setOpened(info(9, false));
		component = mount(SaveIndicator, { target, props: {} });
		flushSync();
		expect(target.querySelector('.save-indicator')).toBeNull();
	});

	it('unsavedEdits is true while any store is dirty, saving, failing or in conflict', () => {
		expect(get(unsavedEdits)).toBe(false);
		for (const state of ['dirty', 'saving', 'error', 'conflict'] as const) {
			saveStates.set(new Map());
			recordSaveEvent(ev(1, 'saved'));
			recordSaveEvent(ev(2, state));
			expect(get(unsavedEdits), state).toBe(true);
			recordSaveEvent(ev(2, 'saved'));
			expect(get(unsavedEdits), state).toBe(false);
		}
		recordSaveEvent(ev(3, 'clean'));
		expect(get(unsavedEdits)).toBe(false);
	});
});
