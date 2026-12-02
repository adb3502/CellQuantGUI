/**
 * The webview side of the editor IPC (`desktop/src-tauri/src/editor/mod.rs`).
 * Every failure rejects as an {@link EditorError} with Rust's `kind`.
 */
import { invoke } from '@tauri-apps/api/core';
import { listen, type UnlistenFn } from '@tauri-apps/api/event';
import {
	decodeTiles,
	toEditorError,
	type CellsEvent,
	type CellsInfo,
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
