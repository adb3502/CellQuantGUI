/**
 * ImageJ / Fiji from the editor: the RoiSet beside each mask, ROI import and
 * Open in Fiji.
 *
 * The RoiSet (`<image>_RoiSet.zip`) is never written by a save. It is written:
 * - when the person leaves an image, once its save has settled, if it has
 *   {@link ROISET_AUTO_MAX_CELLS} cells or fewer;
 * - when the window closes, inside the editor's flush (best effort);
 * - on demand (Write RoiSet, Open in Fiji), at any cell count.
 * A failure never fails a save: it shows in {@link roisetStatus}.
 *
 * Fiji's program is never chosen, kept or named here: the desktop app opens
 * the native dialog itself (`chooseFiji` in `./core`) and keeps the choice per
 * Windows user. {@link forgetLegacyFijiPath} removes what older versions kept
 * in this webview's storage.
 */
import { get, writable } from 'svelte/store';
import { apiErrorMessage, writeRoiset, type RoisetReport } from '$api/client';
import { pickFile } from '$lib/desktop';
import { save } from './core';
import { perfEnabled } from './perf';
import type { MaskKind } from './protocol';

type PickOptions = Parameters<typeof pickFile>[0];
type PickWindow = Window & { __cqPickFile?: (opts: PickOptions) => string | null };

/**
 * `pickFile`, except that with the test hooks on (`localStorage['cq.perf']`,
 * as for `window.__cqEditor`) a `window.__cqPickFile` answers instead of the
 * native dialog, which nothing can drive over CDP.
 */
export function pickRoiFile(opts: PickOptions): Promise<string | null> {
	const hook = typeof window !== 'undefined' ? (window as PickWindow).__cqPickFile : undefined;
	if (perfEnabled() && typeof hook === 'function') return Promise.resolve(hook(opts));
	return pickFile(opts);
}

/** Above this many cells a RoiSet is written only when asked for. */
export const ROISET_AUTO_MAX_CELLS = 20000;
/** Where older versions kept the Fiji program's path in the webview (no longer used). */
export const LEGACY_FIJI_PATH_KEY = 'cq.fijiPath';
export const ROI_FILTERS = [{ name: 'ImageJ ROIs (.roi, RoiSet .zip)', extensions: ['roi', 'zip'] }];

/** Remove the Fiji path older versions kept in the webview's storage. */
export function forgetLegacyFijiPath(): void {
	try {
		localStorage.removeItem(LEGACY_FIJI_PATH_KEY);
	} catch {
		// storage unavailable: nothing to remove
	}
}

/** One image's mask, as the engine names it. */
export interface ImageRef {
	session_id: string;
	condition: string;
	base_name: string;
	kind: MaskKind;
}

/** The last RoiSet problem (or note) for the person; `null` when there is none. */
export const roisetStatus = writable<string | null>(null);

/** The open image, for the window-close flush: its mask, how to count its cells, and whether it saves. */
interface Current {
	ref: ImageRef;
	cells: () => number | null;
	editable: boolean;
}
let current: Current | null = null;

export function setCurrentImage(ref: ImageRef | null, cells: () => number | null = () => null, editable = true): void {
	current = ref ? { ref, cells, editable } : null;
}

export function currentImage(): Current | null {
	return current;
}

function where(ref: ImageRef): string {
	return `${ref.condition}/${ref.base_name}`;
}

/** What a RoiSet write did, in a sentence. */
export function describeRoiset(ref: ImageRef, r: RoisetReport): string {
	if (!r.written) {
		return `RoiSet of ${where(ref)} not written automatically: ${r.n_cells} cells is more than ${ROISET_AUTO_MAX_CELLS}. Use Write RoiSet.`;
	}
	let s = `RoiSet of ${where(ref)} written: ${r.n_cells} cells`;
	if (r.lossy_ids.length) {
		const ids = r.lossy_ids.slice(0, 8).join(', ') + (r.lossy_ids.length > 8 ? ', …' : '');
		s += `; ${r.lossy_ids.length} with holes or several pieces written as their outer outline (cells ${ids})`;
	}
	return s;
}

/**
 * Write the RoiSet of `ref`. `auto` skips images with more than
 * {@link ROISET_AUTO_MAX_CELLS} cells (`cells` known) without asking the engine.
 * Never throws: a failure is put in {@link roisetStatus} and returns `null`.
 */
export async function writeRoisetFor(ref: ImageRef, auto: boolean, cells: number | null = null): Promise<RoisetReport | null> {
	if (auto && (cells === null || cells > ROISET_AUTO_MAX_CELLS)) return null;
	try {
		const r = await writeRoiset(ref.session_id, {
			condition: ref.condition,
			base_name: ref.base_name,
			kind: ref.kind,
			auto
		});
		if (!r.written || r.lossy_ids.length) roisetStatus.set(describeRoiset(ref, r));
		else if (get(roisetStatus)?.includes(where(ref))) roisetStatus.set(null);
		return r;
	} catch (e) {
		roisetStatus.set(`RoiSet of ${where(ref)} not written: ${apiErrorMessage(e, 'the engine did not answer')}`);
		return null;
	}
}

/**
 * The person left image `handle` (already being closed): once its save has
 * settled, write its RoiSet if it is small enough. A store that was already
 * removed had nothing unsaved (`NotFound`); one whose save failed or is in
 * conflict gets no RoiSet (its edits are not in the mask file). An image with
 * no mask file (not segmented yet: the save reports no fingerprint; or, once
 * its store is gone, no cells) gets none either: the engine has nothing to
 * write it from (it would answer 404, which the webview logs as an error).
 */
export async function afterLeaving(handle: number, ref: ImageRef, cells: number | null, editable: boolean): Promise<void> {
	if (!editable || cells === null || cells > ROISET_AUTO_MAX_CELLS) return;
	try {
		const status = await save(handle);
		if (status && status.state !== 'saved' && status.state !== 'clean') return;
		if (status && status.fingerprint === null) return;
	} catch (e) {
		if ((e as { kind?: string })?.kind !== 'NotFound') return;
		if (cells === 0) return;
	}
	await writeRoisetFor(ref, true, cells);
}

/** Window close, after the editor's flush: the open image's RoiSet, best effort. */
export async function writeCurrentRoiset(): Promise<void> {
	const c = current;
	if (!c || !c.editable) return;
	const cells = c.cells();
	// No cells: possibly no mask file (not segmented yet), and nothing to write.
	if (cells === 0) return;
	await writeRoisetFor(c.ref, true, cells);
}
