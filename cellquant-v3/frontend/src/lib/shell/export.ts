/**
 * Save as for exports (spec §15). In the desktop app Rust owns the path: export_choose shows
 * the native dialog and returns an opaque token, the bytes go to export_write with that token
 * and are written atomically. Success offers "Show in folder"; a failure says why and offers
 * Retry, which writes again to the same file without a second dialog. In the browser (dev)
 * it falls back to a download.
 */
import { invoke } from '@tauri-apps/api/core';
import { isDesktop } from '$api/base';
import { showToast } from '$stores/toast';
import type { FileFilter } from '$lib/desktop';

export interface SaveRequest {
	suggestedName: string;
	filters: FileFilter[];
	/** Fetched only after a destination is chosen. */
	bytes: () => Promise<ArrayBuffer>;
	/** A folder to start in when there is no remembered export folder (the output folder). */
	defaultDir?: string | null;
}

interface Chosen {
	token: number;
	file_name: string;
	display_path: string;
}

export type SaveOutcome = 'saved' | 'cancelled' | 'failed';

function reason(e: unknown): string {
	if (typeof e === 'string') return e;
	if (e instanceof Error) return e.message;
	return 'the file could not be written';
}

async function writeWithToasts(chosen: Chosen, bytes: ArrayBuffer): Promise<SaveOutcome> {
	try {
		await invoke('export_write', new Uint8Array(bytes), { headers: { 'x-cq-token': String(chosen.token) } });
	} catch (e) {
		showToast(`Could not save ${chosen.file_name}: ${reason(e)}`, 'error', {
			action: { label: 'Retry', run: () => void writeWithToasts(chosen, bytes) }
		});
		return 'failed';
	}
	showToast(`Saved ${chosen.file_name}`, 'success', {
		action: { label: 'Show in folder', run: () => void invoke('export_reveal', { token: chosen.token }).catch(() => {}) }
	});
	return 'saved';
}

function download(name: string, bytes: ArrayBuffer) {
	const url = URL.createObjectURL(new Blob([bytes]));
	const a = document.createElement('a');
	a.href = url;
	a.download = name;
	a.click();
	setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function saveExport(req: SaveRequest): Promise<SaveOutcome> {
	if (!isDesktop()) {
		try {
			download(req.suggestedName, await req.bytes());
			return 'saved';
		} catch (e) {
			showToast(`Could not export ${req.suggestedName}: ${reason(e)}`);
			return 'failed';
		}
	}
	let chosen: Chosen | null;
	try {
		chosen = await invoke<Chosen | null>('export_choose', {
			req: { suggested_name: req.suggestedName, filters: req.filters, default_dir_hint: req.defaultDir ?? null }
		});
	} catch (e) {
		showToast(`Could not open the Save as dialog: ${reason(e)}`);
		return 'failed';
	}
	if (!chosen) return 'cancelled';
	let bytes: ArrayBuffer;
	try {
		bytes = await req.bytes();
	} catch (e) {
		showToast(`Could not export ${chosen.file_name}: ${reason(e)}`);
		return 'failed';
	}
	return writeWithToasts(chosen, bytes);
}

export type ExportKind = 'csv' | 'xlsx' | 'rois' | 'video' | 'video-all' | 'svg' | 'png';

/** The file name the Save as dialog suggests. */
export function suggestedName(
	kind: ExportKind,
	ctx: { project: string | null; base?: string; videoKind?: string; title?: string }
): string {
	const project = ctx.project || 'cellquant';
	switch (kind) {
		case 'csv':
			return `${project}_results.csv`;
		case 'xlsx':
			return `${project}_results.xlsx`;
		case 'rois':
			return `${ctx.base ?? project}_rois.zip`;
		case 'video':
			return `${project}_video_${ctx.videoKind ?? 'results'}.csv`;
		case 'video-all':
			return `${project}_video_all.zip`;
		case 'svg':
			return `${(ctx.title || project).replace(/\s+/g, '_')}.svg`;
		case 'png':
			return `${(ctx.title || project).replace(/\s+/g, '_')}.png`;
	}
}

export const FILTERS: Record<'csv' | 'xlsx' | 'zip' | 'svg' | 'png', FileFilter[]> = {
	csv: [{ name: 'CSV', extensions: ['csv'] }],
	xlsx: [{ name: 'Excel workbook', extensions: ['xlsx'] }],
	zip: [{ name: 'ImageJ ROI set', extensions: ['zip'] }],
	svg: [{ name: 'SVG image', extensions: ['svg'] }],
	png: [{ name: 'PNG image', extensions: ['png'] }]
};
