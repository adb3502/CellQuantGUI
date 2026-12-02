/**
 * The webview side of the editor IPC (`desktop/src-tauri/src/editor/mod.rs`).
 * Every failure rejects as an {@link EditorError} with Rust's `kind`.
 */
import { invoke } from '@tauri-apps/api/core';
import { listen, type UnlistenFn } from '@tauri-apps/api/event';
import {
	decodeEditResult,
	decodeTiles,
	toEditorError,
	type CellsEvent,
	type CellsInfo,
	type EditOp,
	type EditResult,
	type MemStats,
	type OpenInfo,
	type OpenRequest,
	type TileBatch,
	type TileReq
} from './protocol';

export const CELLS_EVENT = 'editor://cells';

async function call<T>(cmd: string, args: Record<string, unknown>): Promise<T> {
	try {
		return await invoke<T>(cmd, args);
	} catch (e) {
		throw toEditorError(e);
	}
}

/** Open (or re-open) one mask with its image. Returns before the cell scan finishes. */
export function openImage(req: OpenRequest): Promise<OpenInfo> {
	return call('editor_open', { req });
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
	return call('editor_close', { handle });
}

export function memStats(): Promise<MemStats> {
	return call('editor_mem_stats', {});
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

/** Delete or merge cells. A view-only store rejects with `ViewOnly`; edits wait for the cell index. */
export function edit(handle: number, op: EditOp): Promise<EditResult> {
	return editCall('editor_edit', { handle, op });
}

/** Undo the image's last edit (`edit_id` 0 when there is none). */
export function undo(handle: number): Promise<EditResult> {
	return editCall('editor_undo', { handle });
}

/** Redo the image's last undone edit (`edit_id` 0 when there is none). */
export function redo(handle: number): Promise<EditResult> {
	return editCall('editor_redo', { handle });
}
