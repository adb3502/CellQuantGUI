/**
 * Figure export: the same figure the panel shows, rebuilt at a journal column width with print
 * metrics, on a white page by default, as SVG (vector, physical size in mm) or PNG (300 dpi,
 * with the resolution written into the file so Word and Illustrator place it at its real size).
 * No title is baked in; the panel header carries it.
 */
import { get } from 'svelte/store';
import { saveExport, suggestedName, FILTERS, type SaveOutcome } from '$lib/shell/export';
import { projectName } from '$lib/shell/project';
import { experimentPath, outputPath } from '$stores/experiment';
import { showToast } from '$stores/toast';
import { printMetrics, sizePt, type ExportSize, type FigureMetrics, type FigureMode } from './theme';

export const PNG_DPI = 300;

/** Something that can draw itself for a given ink and metrics: the same builder the screen uses. */
export type FigureBuilder = (o: {
	mode: FigureMode;
	metrics: FigureMetrics;
	transparent: boolean;
	gl: boolean;
	width: number;
}) => { data: unknown[]; layout: Record<string, unknown>; caption?: string };

export interface ExportChoice {
	size: ExportSize;
	mode: FigureMode;
}

/** The pixel size of a PNG at PNG_DPI, and the Plotly scale that produces it from points. */
export function pngPixels(size: ExportSize): { width: number; height: number; scale: number } {
	const pt = sizePt(size);
	const scale = PNG_DPI / 72;
	return { width: Math.round(pt.width * scale), height: Math.round(pt.height * scale), scale };
}

/** The figure object for an export: print metrics, painted background, SVG marks only. */
export function exportFigure(build: FigureBuilder, choice: ExportChoice) {
	const pt = sizePt(choice.size);
	const fig = build({ mode: choice.mode, metrics: printMetrics(choice.size), transparent: false, gl: false, width: pt.width });
	return { data: fig.data, layout: { ...fig.layout, width: pt.width, height: pt.height, autosize: false } };
}

/** Give Plotly's SVG its physical size (mm) and a viewBox, so 1 unit = 1 pt at print size. */
export function physicalSvg(svg: string, size: ExportSize): string {
	const pt = sizePt(size);
	return svg.replace(/<svg\b[^>]*>/, (tag) => {
		let t = tag.replace(/\swidth="[^"]*"/, '').replace(/\sheight="[^"]*"/, '').replace(/\sviewBox="[^"]*"/, '');
		t = t.replace(/<svg/, `<svg width="${size.widthMm}mm" height="${size.heightMm}mm" viewBox="0 0 ${pt.width} ${pt.height}"`);
		return t;
	});
}

// ── PNG resolution (pHYs chunk) ────────────────────────

const CRC_TABLE = (() => {
	const t = new Uint32Array(256);
	for (let n = 0; n < 256; n++) {
		let c = n;
		for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
		t[n] = c >>> 0;
	}
	return t;
})();

export function crc32(bytes: Uint8Array): number {
	let c = 0xffffffff;
	for (const b of bytes) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
	return (c ^ 0xffffffff) >>> 0;
}

/** Insert (or replace) a pHYs chunk declaring `dpi`, right after IHDR. */
export function withPngDpi(png: Uint8Array, dpi: number): Uint8Array {
	const sig = 8;
	const ihdrLen = new DataView(png.buffer, png.byteOffset + sig, 4).getUint32(0);
	const afterIhdr = sig + 12 + ihdrLen;
	const ppm = Math.round(dpi / 0.0254);
	const chunk = new Uint8Array(21);
	const dv = new DataView(chunk.buffer);
	dv.setUint32(0, 9);
	chunk.set([0x70, 0x48, 0x59, 0x73], 4); // "pHYs"
	dv.setUint32(8, ppm);
	dv.setUint32(12, ppm);
	chunk[16] = 1; // unit: metre
	dv.setUint32(17, crc32(chunk.subarray(4, 17)));
	// Drop an existing pHYs chunk.
	const parts: Uint8Array[] = [png.subarray(0, afterIhdr), chunk];
	let p = afterIhdr;
	while (p < png.length) {
		const len = new DataView(png.buffer, png.byteOffset + p, 4).getUint32(0);
		const type = String.fromCharCode(...png.subarray(p + 4, p + 8));
		const end = p + 12 + len;
		if (type !== 'pHYs') parts.push(png.subarray(p, end));
		p = end;
	}
	const out = new Uint8Array(parts.reduce((a, b) => a + b.length, 0));
	let o = 0;
	for (const part of parts) {
		out.set(part, o);
		o += part.length;
	}
	return out;
}

function dataUrlBytes(url: string): Uint8Array {
	const [head, body] = url.split(',', 2);
	if (head.includes(';base64')) {
		const bin = atob(body);
		const out = new Uint8Array(bin.length);
		for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
		return out;
	}
	return new TextEncoder().encode(decodeURIComponent(body));
}

async function plotly(): Promise<any> {
	return await import('plotly.js-dist-min');
}

export async function figureSvg(build: FigureBuilder, choice: ExportChoice): Promise<string> {
	const P = await plotly();
	const fig = exportFigure(build, choice);
	const pt = sizePt(choice.size);
	const url: string = await P.toImage(fig, { format: 'svg', width: pt.width, height: pt.height });
	const svg = new TextDecoder().decode(dataUrlBytes(url));
	return physicalSvg(svg, choice.size);
}

export async function figurePng(build: FigureBuilder, choice: ExportChoice): Promise<Uint8Array> {
	const P = await plotly();
	const fig = exportFigure(build, choice);
	const pt = sizePt(choice.size);
	const { scale } = pngPixels(choice.size);
	const url: string = await P.toImage(fig, { format: 'png', width: pt.width, height: pt.height, scale });
	return withPngDpi(dataUrlBytes(url), PNG_DPI);
}

function baseName(title: string, choice: ExportChoice): string {
	return `${title} ${choice.size.widthMm}mm${choice.mode === 'dark' ? ' dark' : ''}`;
}

const toBuffer = (u: Uint8Array): ArrayBuffer => u.buffer.slice(u.byteOffset, u.byteOffset + u.byteLength) as ArrayBuffer;

export async function saveFigure(build: FigureBuilder, choice: ExportChoice, title: string, format: 'svg' | 'png'): Promise<SaveOutcome> {
	return saveExport({
		suggestedName: suggestedName(format, { project: projectName(get(experimentPath)), title: baseName(title, choice) }),
		filters: FILTERS[format],
		defaultDir: get(outputPath),
		bytes: async () =>
			format === 'svg' ? toBuffer(new TextEncoder().encode(await figureSvg(build, choice))) : toBuffer(await figurePng(build, choice))
	});
}

/** Copy the PNG to the clipboard (pastes into Word, PowerPoint, Slack at its real size). */
export async function copyFigure(build: FigureBuilder, choice: ExportChoice): Promise<boolean> {
	try {
		const png = await figurePng(build, choice);
		await navigator.clipboard.write([new ClipboardItem({ 'image/png': new Blob([toBuffer(png)], { type: 'image/png' }) })]);
		showToast('Figure copied', 'success');
		return true;
	} catch (e) {
		showToast(`Could not copy the figure: ${e instanceof Error ? e.message : String(e)}`, 'error');
		return false;
	}
}

export async function copyText(text: string, what: string): Promise<void> {
	try {
		await navigator.clipboard.writeText(text);
		showToast(`${what} copied`, 'success');
	} catch {
		showToast(`Could not copy the ${what.toLowerCase()}`, 'error');
	}
}
