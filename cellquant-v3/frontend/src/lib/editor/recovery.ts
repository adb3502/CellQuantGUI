/**
 * What the person is told about each image's edit journal: edits recovered
 * when it was opened (with "Undo recovered edits" until the next edit), the
 * journal's notice (another login's edits, a journal set aside), and a
 * warning when the journal stopped protecting the edits. One entry per store
 * handle; the editor page shows the open one ({@link JournalNotice}).
 */
import { writable } from 'svelte/store';
import { onJournalEvent } from './core';
import type { JournalEvent, OpenInfo, SaveEvent } from './protocol';

export interface JournalNoticeState {
	/** Edits replayed from the journal when the image was opened. */
	recovered: number;
	/** "Undo recovered edits" is still possible (no edit since). */
	canUndo: boolean;
	/** `OpenInfo.journal_notice`. */
	notice: string | null;
	/** The journal stopped working (`editor://journal`). */
	warning: string | null;
	/** That warning lasts only until the next save. */
	untilSaved: boolean;
	/** The person closed the notice. */
	dismissed: boolean;
}

export const journalNotices = writable<ReadonlyMap<number, JournalNoticeState>>(new Map());

function update(handle: number, f: (s: JournalNoticeState | undefined) => JournalNoticeState | undefined): void {
	journalNotices.update((m) => {
		const next = new Map(m);
		const s = f(m.get(handle));
		if (s) next.set(handle, s);
		else next.delete(handle);
		return next;
	});
}

/** An image opened: what its journal recovered or has to say. Previews say nothing. */
export function noteOpened(info: OpenInfo): void {
	if (info.preview) return;
	update(info.handle, (old) => {
		// A reopen of a store still open: what it said stays.
		if (old && !info.recovered_edits && !info.journal_notice) return old;
		return {
			recovered: info.recovered_edits,
			canUndo: info.recovered_edits > 0,
			notice: info.journal_notice,
			warning: old?.warning ?? null,
			untilSaved: old?.untilSaved ?? false,
			dismissed: false
		};
	});
}

/** The person edited the image: "Undo recovered edits" is over. */
export function noteEdited(handle: number): void {
	update(handle, (s) => (s && s.canUndo ? { ...s, canUndo: false } : s));
}

/** The store's journal stopped protecting its edits. */
export function noteJournalWarning(e: JournalEvent): void {
	update(e.handle, (s) => ({
		...(s ?? { recovered: 0, canUndo: false, notice: null }),
		warning: e.message,
		untilSaved: e.until_saved === true,
		dismissed: false
	}));
}

/** A save: a "too many unsaved edits" warning is over. */
export function noteSaved(e: SaveEvent): void {
	if (e.state !== 'saved') return;
	update(e.handle, (s) => (s?.warning && s.untilSaved ? { ...s, warning: null, untilSaved: false } : s));
}

export function dismissNotice(handle: number): void {
	update(handle, (s) => (s ? { ...s, dismissed: true } : s));
}

/** Follow every store's journal warnings for the life of the page. */
export function watchJournalEvents(): () => void {
	let stopped = false;
	let unlisten: (() => void) | null = null;
	onJournalEvent(noteJournalWarning)
		.then((fn) => {
			if (stopped) fn();
			else unlisten = fn;
		})
		.catch(() => {});
	return () => {
		stopped = true;
		unlisten?.();
		unlisten = null;
	};
}
