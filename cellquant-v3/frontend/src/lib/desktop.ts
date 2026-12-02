/**
 * Native desktop affordances: file and folder dialogs, and dropping a folder
 * onto the window. Everything here is a no-op in plain browser dev, where the
 * typed-path text fields are the way to enter a path (a `window.prompt` would
 * block the page, so none is used).
 */

import { invoke } from '@tauri-apps/api/core';
import { getCurrentWebview } from '@tauri-apps/api/webview';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { ask, open } from '@tauri-apps/plugin-dialog';
import { isDesktop } from '$api/base';

export type FileFilter = { name: string; extensions: string[] };

/** Ask for a folder. `null` when cancelled, and in browser dev. */
export async function pickFolder(
	opts: { title?: string; defaultPath?: string } = {}
): Promise<string | null> {
	if (!isDesktop()) return null;
	const chosen = await open({
		directory: true,
		multiple: false,
		title: opts.title,
		defaultPath: opts.defaultPath
	});
	return typeof chosen === 'string' ? chosen : null;
}

/** Ask for a single file. `null` when cancelled, and in browser dev. */
export async function pickFile(
	opts: { title?: string; defaultPath?: string; filters?: FileFilter[] } = {}
): Promise<string | null> {
	if (!isDesktop()) return null;
	const chosen = await open({
		directory: false,
		multiple: false,
		title: opts.title,
		defaultPath: opts.defaultPath,
		filters: opts.filters
	});
	return typeof chosen === 'string' ? chosen : null;
}

/** The folder containing `path` (Windows or POSIX separators). */
export function parentFolder(path: string): string {
	const cut = Math.max(path.lastIndexOf('\\'), path.lastIndexOf('/'));
	if (cut < 0) return path;
	const parent = path.slice(0, cut);
	// A file in a drive root keeps the separator: "C:" alone means the cwd on drive C.
	return /^[A-Za-z]:$/.test(parent) ? `${parent}${path[cut]}` : parent || path.slice(0, 1);
}

/** How long to wait for the shell to say what a dropped path is (a dead network drive can hang). */
export const PATH_LOOKUP_TIMEOUT_MS = 3000;

type DragPayload =
	| { type: 'enter'; paths: string[] }
	| { type: 'over' }
	| { type: 'leave' }
	| { type: 'drop'; paths: string[] };

/**
 * Call `handler` with the folder of the first path dropped on the window: the
 * path itself if it is a folder, its parent if it is a file. Paths that do not
 * exist are ignored. `onHover(true|false)` reports a drag entering and leaving
 * (and ending in a drop) so the caller can show an overlay. `onUnreachable`
 * fires when the path cannot be looked up in time (e.g. a dead network drive).
 *
 * Returns a function that stops listening; safe to call before the listener is
 * ready, and a no-op in browser dev.
 */
export function onFolderDropped(
	handler: (path: string) => void,
	opts: { onHover?: (active: boolean) => void; onUnreachable?: () => void } = {}
): () => void {
	if (!isDesktop()) return () => {};
	let stopped = false;
	let unlisten: (() => void) | null = null;

	const resolveFolder = async (path: string): Promise<string | null> => {
		let timer: ReturnType<typeof setTimeout> | undefined;
		const timeout = new Promise<'timeout'>((resolve) => {
			timer = setTimeout(() => resolve('timeout'), PATH_LOOKUP_TIMEOUT_MS);
		});
		try {
			const kind = await Promise.race([
				invoke<'dir' | 'file' | 'missing'>('path_kind', { path }),
				timeout
			]);
			if (kind === 'timeout') {
				opts.onUnreachable?.();
				return null;
			}
			if (kind === 'dir') return path;
			if (kind === 'file') return parentFolder(path);
			return null;
		} finally {
			clearTimeout(timer);
		}
	};

	getCurrentWebview()
		.onDragDropEvent((event) => {
			const p = event.payload as DragPayload;
			if (p.type === 'enter') {
				opts.onHover?.(true);
			} else if (p.type === 'leave') {
				opts.onHover?.(false);
			} else if (p.type === 'drop') {
				opts.onHover?.(false);
				const first = p.paths[0];
				if (!first) return;
				void resolveFolder(first)
					.then((folder) => {
						if (folder && !stopped) handler(folder);
					})
					.catch(() => {});
			}
		})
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

/** The longest the window waits for exit cleanup before closing anyway. */
export const EXIT_CLEANUP_TIMEOUT_MS = 1000;

/** The longest the window waits for the editor to save unsaved edits before closing anyway. */
export const EDITOR_FLUSH_TIMEOUT_MS = 3000;

/** Run `work`, but stop waiting for it after `ms`. Its failure goes to `onError`, never further. */
async function capped(work: () => Promise<unknown>, ms: number, onError?: (e: unknown) => void): Promise<void> {
	let timer: ReturnType<typeof setTimeout> | undefined;
	try {
		await Promise.race([
			Promise.resolve()
				.then(work)
				.catch((e) => onError?.(e)),
			new Promise((resolve) => {
				timer = setTimeout(resolve, ms);
			})
		]);
	} finally {
		clearTimeout(timer);
	}
}

/**
 * Run the exit work when the person closes the window, then close it. Only
 * when `pending()` says there is something to do is the close held back:
 *
 * 1. `flush` (the editor saving unsaved edits), for at most
 *    {@link EDITOR_FLUSH_TIMEOUT_MS}. It runs first, while the experiment is
 *    still open: saving needs it. Edits not saved in time stay in the journal.
 * 2. `cleanup` (releasing the experiment), for at most {@link EXIT_CLEANUP_TIMEOUT_MS}.
 * 3. If cleanup says a job is still running (409), the person decides, with
 *    no time limit, whether to close anyway.
 *
 * An engine that is down or slow must not stop the app from closing: neither
 * cap can keep the window open. Uses the window's own close-requested event,
 * not `beforeunload` (which hangs WebView2).
 *
 * Returns a function that stops listening; a no-op in browser dev.
 */
export function onExitRequested(opts: {
	pending: () => boolean;
	flush?: () => Promise<unknown>;
	cleanup: () => Promise<unknown>;
}): () => void {
	if (!isDesktop()) return () => {};
	let stopped = false;
	let unlisten: (() => void) | null = null;
	const win = getCurrentWindow();

	win
		.onCloseRequested(async (event) => {
			if (!opts.pending()) return;
			event.preventDefault();
			if (opts.flush) await capped(opts.flush, EDITOR_FLUSH_TIMEOUT_MS);
			let busy = false;
			await capped(opts.cleanup, EXIT_CLEANUP_TIMEOUT_MS, (e) => {
				// 409: the engine still has tasks queued, running or waiting for the GPU.
				if ((e as { status?: number } | null)?.status === 409) busy = true;
			});
			// Closing stops the engine and with it the job. The person decides, with no time limit.
			if (busy) {
				let close = false;
				try {
					close = await ask('A job is still running. Close anyway?', {
						title: 'CellQuant',
						kind: 'warning',
						okLabel: 'Close anyway',
						cancelLabel: 'Keep working'
					});
				} catch {
					close = true; // a dialog that cannot be shown must not trap the window
				}
				if (!close) return;
			}
			await win.destroy();
		})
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
