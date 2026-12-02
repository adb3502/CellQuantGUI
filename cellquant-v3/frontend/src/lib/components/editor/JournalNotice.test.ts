import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo } from '$lib/editor/protocol';

const core = vi.hoisted(() => ({ undoRecovery: vi.fn(), onJournalEvent: vi.fn(async () => () => {}) }));
vi.mock('$lib/editor/core', () => core);

import JournalNotice from './JournalNotice.svelte';
import { journalNotices, noteEdited, noteJournalWarning, noteOpened, noteSaved } from '$lib/editor/recovery';
import { toasts } from '$stores/toast';
import { get } from 'svelte/store';

const info = (handle: number, over: Partial<OpenInfo> = {}): OpenInfo => ({
	handle,
	width: 400,
	height: 300,
	tile: 512,
	levels: 1,
	channels: [],
	editable: true,
	view_only_reason: null,
	available_kinds: ['cell'],
	kind: 'cell',
	preview: false,
	cells_ready: false,
	recovered_edits: 0,
	journal_notice: null,
	...over
});

const settle = async () => {
	for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
	flushSync();
};

let target: HTMLElement;
beforeEach(() => {
	journalNotices.set(new Map());
	toasts.set([]);
	core.undoRecovery.mockReset();
	target = document.createElement('div');
	document.body.append(target);
});
afterEach(() => target.remove());

const notice = () => target.querySelector('[data-testid="journal-notice"]');
const button = (text: string) =>
	[...target.querySelectorAll('button')].find((b) => b.textContent?.trim() === text) as HTMLButtonElement | undefined;

describe('JournalNotice', () => {
	it('says what was recovered, with one action that takes all of it back in one step', async () => {
		const onUndone = vi.fn();
		noteOpened(info(4, { recovered_edits: 3 }));
		const app = mount(JournalNotice, { target, props: { handle: 4, onUndone } });
		flushSync();
		expect(notice()?.textContent).toContain('Recovered 3 unsaved edit(s)');
		core.undoRecovery.mockResolvedValue(3);
		button('Undo recovered edits')!.click();
		await settle();
		expect(core.undoRecovery).toHaveBeenCalledOnce();
		expect(core.undoRecovery).toHaveBeenCalledWith(4);
		expect(onUndone).toHaveBeenCalledOnce();
		expect(button('Undo recovered edits')).toBeUndefined();
		expect(get(toasts).map((t) => t.message)).toContain('Undid 3 recovered edit(s); Undo brings them back');
		unmount(app);
	});

	it('the next edit ends the action; a failure says why and keeps it', async () => {
		noteOpened(info(5, { recovered_edits: 2 }));
		const app = mount(JournalNotice, { target, props: { handle: 5 } });
		flushSync();
		core.undoRecovery.mockRejectedValue({ kind: 'Invalid', message: 'busy' });
		button('Undo recovered edits')!.click();
		await settle();
		expect(get(toasts).some((t) => t.message.includes('busy') && t.kind === 'error')).toBe(true);
		expect(button('Undo recovered edits')).toBeDefined();
		noteEdited(5);
		flushSync();
		expect(button('Undo recovered edits')).toBeUndefined();
		expect(notice()?.textContent).toContain('Recovered 2'); // still says what happened
		unmount(app);
	});

	it('shows the journal’s notice (another login’s edits) as selectable text, and can be dismissed', () => {
		const text = 'Unsaved edits made by alice on 2026-12-01 10:00 are kept for them in D:/p q/.edits/x.cqj; only alice can recover them.';
		noteOpened(info(6, { journal_notice: text }));
		const app = mount(JournalNotice, { target, props: { handle: 6 } });
		flushSync();
		const body = notice()!.querySelector('.text') as HTMLElement;
		expect(body.textContent).toBe(text);
		expect(getComputedStyle(body).userSelect).not.toBe('none');
		expect(button('Undo recovered edits')).toBeUndefined();
		(target.querySelector('button[aria-label="Dismiss"]') as HTMLButtonElement).click();
		flushSync();
		expect(notice()).toBeNull();
		unmount(app);
	});

	it('a "not protected until saved" warning shows until the next save; a lasting one stays', () => {
		noteOpened(info(7));
		const app = mount(JournalNotice, { target, props: { handle: 7 } });
		flushSync();
		expect(notice()).toBeNull();
		const message =
			'Edits to this image are not protected against a crash: there are too many unsaved edits for the edit journal; they are protected again once they are saved';
		noteJournalWarning({ handle: 99, message: 'another image', until_saved: false });
		noteJournalWarning({ handle: 7, message, until_saved: true });
		flushSync();
		expect(notice()?.textContent).toContain(message);
		noteSaved({ handle: 7, state: 'saving', message: null, saved_at: null });
		flushSync();
		expect(notice()).not.toBeNull();
		noteSaved({ handle: 7, state: 'saved', message: null, saved_at: 'now' });
		flushSync();
		expect(notice()).toBeNull();
		noteJournalWarning({ handle: 7, message: 'Edits to this image are not protected against a crash: disk full', until_saved: false });
		noteSaved({ handle: 7, state: 'saved', message: null, saved_at: 'later' });
		flushSync();
		expect(notice()?.textContent).toContain('disk full');
		unmount(app);
	});

	it('previews and other images show nothing', () => {
		noteOpened(info(8, { preview: true, editable: false, recovered_edits: 2, journal_notice: 'x' }));
		const app = mount(JournalNotice, { target, props: { handle: 8 } });
		flushSync();
		expect(notice()).toBeNull();
		unmount(app);
		const none = mount(JournalNotice, { target, props: { handle: null } });
		flushSync();
		expect(notice()).toBeNull();
		unmount(none);
	});
});
