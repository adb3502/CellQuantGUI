/**
 * The webview side of the editor IPC (`desktop/src-tauri/src/editor/mod.rs`).
 * Every failure rejects as an {@link EditorError} with Rust's `kind`.
 */
import { invoke } from '@tauri-apps/api/core';
import { listen, type UnlistenFn } from '@tauri-apps/api/event';
import { isDesktop } from '$api/base';
import {
	decodeEditResult,
	decodeTiles,
	toEditorError,
	type CellsEvent,
	type CellsInfo,
	type ConflictChoice,
	type EditOp,
	type EditResult,
	type FlushReport,
	type MenuOp,
	type JournalEvent,
	type MemStats,
	type OpenInfo,
	type OpenRequest,
	type PyramidEvent,
	type SaveEvent,
	type SaveStatus,
	type TileBatch,
	type TileReq
} from './protocol';

export const CELLS_EVENT = 'editor://cells';
export const SAVE_EVENT = 'editor://save';
export const JOURNAL_EVENT = 'editor://journal';
export const PYRAMID_EVENT = 'editor://pyramid';

async function call<T>(cmd: string, args: Record<string, unknown>): Promise<T> {
	try {
		return await invoke<T>(cmd, args);
	} catch (e) {
		throw toEditorError(e);
	}
}

/** The session each store this window opened belongs to, by handle. */
const sessionOf = new Map<number, string>();

/** Open (or re-open) one mask with its image. Returns before the cell scan finishes. */
export async function openImage(req: OpenRequest): Promise<OpenInfo> {
	const info = await call<OpenInfo>('editor_open', { req });
	sessionOf.set(info.handle, req.session_id);
	return info;
}

export async function fetchTiles(handle: number, reqs: TileReq[]): Promise<TileBatch> {
	const raw = await call<ArrayBuffer | Uint8Array | number[]>('editor_tiles', { handle, reqs });
	if (raw instanceof ArrayBuffer) return decodeTiles(raw);
	const bytes = raw instanceof Uint8Array ? raw : Uint8Array.from(raw);
	return decodeTiles(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer);
}

export function getCells(handle: number): Promise<CellsInfo> {
	return call('editor_cells', { handle });
}

/** The id at level-0 pixel `(x, y)`, read from the full-resolution labels. */
export function pickExact(handle: number, x: number, y: number): Promise<number> {
	return call('editor_pick', { handle, x, y });
}

/** Every id with a level-0 pixel in `[x0, x1) × [y0, y1)`, ascending. */
export function idsInRect(handle: number, x0: number, y0: number, x1: number, y1: number): Promise<number[]> {
	return call('editor_ids_in_rect', { handle, x0, y0, x1, y1 });
}

export function closeImage(handle: number): Promise<void> {
	sessionOf.delete(handle);
	return call('editor_close', { handle });
}

export function memStats(): Promise<MemStats> {
	return call('editor_mem_stats', {});
}

/** Hear how far each store's image pyramids are built; callers ignore other handles. */
export function onPyramidProgress(cb: (e: PyramidEvent) => void): Promise<UnlistenFn> {
	return listen<PyramidEvent>(PYRAMID_EVENT, (e) => cb(e.payload));
}

/** Hear every store's cell-scan result; callers ignore other handles. */
export function onCellsReady(cb: (e: CellsEvent) => void): Promise<UnlistenFn> {
	return listen<CellsEvent>(CELLS_EVENT, (e) => cb(e.payload));
}

async function editCall(cmd: string, args: Record<string, unknown>): Promise<EditResult> {
	const raw = await call<ArrayBuffer | Uint8Array | number[]>(cmd, args);
	if (raw instanceof ArrayBuffer) return decodeEditResult(raw);
	const bytes = raw instanceof Uint8Array ? raw : Uint8Array.from(raw);
	return decodeEditResult(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer);
}

/** Apply an edit (`EditOp`). A view-only store rejects with `ViewOnly`; edits wait for the cell index. */
export function edit(handle: number, op: EditOp): Promise<EditResult> {
	return editCall('editor_edit', { handle, op });
}

/**
 * Run a Mask-menu operation on the whole image and apply its result as one
 * undoable edit. The engine does the work, which takes as long as the image is
 * large: the promise settles when it is done, and panning goes on meanwhile.
 * Unsaved edits are saved first, so the operation sees what the person sees.
 */
export function runOp(handle: number, req: MenuOp): Promise<EditResult> {
	return editCall('editor_run_op', { handle, req });
}

/** What an ROI import would do, before anything is applied (`editor_preview_import`). */
export interface ImportPreview {
	/** Names this preview for {@link importRois}. */
	token: number;
	mode: 'replace' | 'add';
	/** The ROI file's name. */
	file: string;
	/** The summary in plain sentences. */
	lines: string[];
	summary: {
		n_rois: number;
		n_unchanged: number;
		n_changed: number;
		n_new: number;
		n_removed: number;
		n_losing: number;
		n_skipped: number;
		off_plane: number;
		overlapped: number;
		/** Of the redrawn cells, how many end up different from the current mask. */
		changed_differ?: number;
		/** Where the file came from, as far as the image's RoiSet sidecar tells. */
		sidecar?: 'current' | 'earlier' | 'unknown' | '';
	};
}

/**
 * Step 1 of an ImageJ import (`.roi` or RoiSet `.zip`): what importing it as
 * `replace` or `add` would do (cells that stay as they are, are redrawn, new,
 * removed or lose pixels; ROIs left out and why). Nothing is applied. The
 * path is checked by the desktop app before the engine reads the file.
 */
export function previewImport(handle: number, path: string, mode: 'replace' | 'add'): Promise<ImportPreview> {
	return call('editor_preview_import', { handle, path, mode });
}

/**
 * Step 2: apply the import previewed as `token`, as ONE undoable edit.
 * Refused when the image or the file changed since the preview.
 */
export function importRois(handle: number, token: number): Promise<EditResult> {
	return editCall('editor_import_rois', { handle, token });
}

/**
 * Save, bring the RoiSet up to date and open the image with it in Fiji. The
 * program is never named here: it is the one chosen with {@link chooseFiji}
 * (kept by the desktop app per Windows user) or found in a usual install
 * folder. Rejects `NotFound` when there is none, `Invalid` when the kept one
 * may not be started.
 */
export function openInFiji(handle: number): Promise<void> {
	return call('editor_open_in_fiji', { handle });
}

/** The program CellQuant starts as Fiji, as the desktop app keeps it. */
export interface FijiStatus {
	path: string | null;
	/** `chosen` (in the dialog) or `found` (in a usual install folder). */
	how: string | null;
}

/**
 * Let the person choose Fiji's program in the native file dialog, which the
 * desktop app opens itself, checks and keeps. `null` when cancelled.
 */
export function chooseFiji(): Promise<FijiStatus | null> {
	return call('editor_choose_fiji', {});
}

/** The kept choice of Fiji (nothing is checked or started). */
export function fijiStatus(): Promise<FijiStatus> {
	return call('editor_fiji_status', {});
}

/**
 * Close brush stroke `strokeId` (the pointer was released): its segments are
 * one undo entry. Resolves once the stroke is on disk in the edit journal.
 */
export function endStroke(handle: number, strokeId: number): Promise<void> {
	return call('editor_end_stroke', { handle, strokeId });
}

/** Undo the image's last edit (`edit_id` 0 when there is none). */
export function undo(handle: number): Promise<EditResult> {
	return editCall('editor_undo', { handle });
}

/** Redo the image's last undone edit (`edit_id` 0 when there is none). */
export function redo(handle: number): Promise<EditResult> {
	return editCall('editor_redo', { handle });
}

// ── saving ─────────────────────────────────────────────────
// Everything below is a no-op in browser mode, where there is no Rust core.

/** Save the store now (`Ctrl+S`). Resolves `null` in browser mode. A failure rejects and is also sent as a save event. */
export async function save(handle: number): Promise<SaveStatus | null> {
	if (!isDesktop()) return null;
	return call('editor_save', { handle });
}

/** Save every store with unsaved edits, closing ones included (the window is closing). */
export async function flushAll(): Promise<FlushReport> {
	if (!isDesktop()) return { saved: 0, failed: [] };
	return call('editor_flush_all', {});
}

/** The person's answer to a conflict: keep their edits (`overwrite`) or reload the mask (`discard`). */
export async function resolveConflict(handle: number, choice: ConflictChoice): Promise<SaveStatus | null> {
	if (!isDesktop()) return null;
	return call('editor_resolve_conflict', { handle, choice });
}

/** Whether any store holds edits not yet in its mask file. */
export async function hasUnsaved(): Promise<boolean> {
	if (!isDesktop()) return false;
	return call('editor_has_unsaved', {});
}

/**
 * The session `sessionId` was left (another opened, or none): save every
 * store that can be saved, then give up exactly that session's stores
 * (`editor_close_session`), saved or not. A store the canvas opened meanwhile
 * under the new session is not touched. What does not save stays in its
 * journal for the next open.
 */
export async function closeAll(sessionId: string): Promise<FlushReport> {
	if (!isDesktop()) return { saved: 0, failed: [] };
	let report: FlushReport = { saved: 0, failed: [] };
	try {
		report = await flushAll();
	} finally {
		for (const [h, s] of sessionOf) if (s === sessionId) sessionOf.delete(h);
		await call<void>('editor_close_session', { sessionId }).catch(() => {});
	}
	return report;
}

/**
 * "Undo recovered edits": take back, in one step, every edit the journal
 * replayed when the image was opened (until the next edit). Resolves how many.
 */
export async function undoRecovery(handle: number): Promise<number> {
	if (!isDesktop()) return 0;
	return call('editor_undo_recovery', { handle });
}

/** Hear when a store's journal stops working: its edits are no longer protected against a crash. */
export async function onJournalEvent(cb: (e: JournalEvent) => void): Promise<UnlistenFn> {
	if (!isDesktop()) return () => {};
	return listen<JournalEvent>(JOURNAL_EVENT, (e) => cb(e.payload));
}

/** Hear every store's save state changes. */
export async function onSaveEvent(cb: (e: SaveEvent) => void): Promise<UnlistenFn> {
	if (!isDesktop()) return () => {};
	return listen<SaveEvent>(SAVE_EVENT, (e) => cb(e.payload));
}
