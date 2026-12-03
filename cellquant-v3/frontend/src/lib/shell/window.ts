/**
 * The native window behind the custom title bar. Every call is a no-op in browser dev.
 */
import { invoke } from '@tauri-apps/api/core';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { readable, type Readable } from 'svelte/store';
import { isDesktop } from '$api/base';

export type ResizeDirection =
	| 'North'
	| 'South'
	| 'East'
	| 'West'
	| 'NorthEast'
	| 'NorthWest'
	| 'SouthEast'
	| 'SouthWest';

/** Whether the window is maximised (follows resizes; always false in browser dev). */
export const maximized: Readable<boolean> = readable(false, (set) => {
	if (!isDesktop()) return;
	const w = getCurrentWindow();
	let stopped = false;
	let unlisten: (() => void) | null = null;
	const read = () => w.isMaximized().then((m) => !stopped && set(m), () => {});
	read();
	w.onResized(read).then(
		(u) => (stopped ? u() : (unlisten = u)),
		() => {}
	);
	return () => {
		stopped = true;
		unlisten?.();
	};
});

export async function minimize(): Promise<void> {
	if (isDesktop()) await getCurrentWindow().minimize();
}

export async function toggleMaximize(): Promise<void> {
	if (isDesktop()) await getCurrentWindow().toggleMaximize();
}

/** Close through the normal close request, so the exit flow (save edits, release the lock) runs. */
export async function closeWindow(): Promise<void> {
	if (isDesktop()) await getCurrentWindow().close();
}

export async function startResize(dir: ResizeDirection): Promise<void> {
	if (isDesktop()) await getCurrentWindow().startResizeDragging(dir as never);
}

/** The native title (taskbar, Alt+Tab). */
export async function setNativeTitle(title: string): Promise<void> {
	if (isDesktop()) await getCurrentWindow().setTitle(title);
}

let readySent = false;

/** The shell painted: show the window. Sent once; a no-op in browser dev. */
export function signalReady(): void {
	if (readySent || !isDesktop()) return;
	readySent = true;
	invoke('window_ready').catch((e) => console.warn('window_ready failed', e));
}

export function requestSnapLayouts(): void {
	if (!isDesktop()) return;
	invoke('show_snap_layouts').catch(() => {});
}

/** Test hook: forget that window_ready was sent. */
export function resetReadyForTest(): void {
	readySent = false;
}
