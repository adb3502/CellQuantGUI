/**
 * Figure export: the same figure the panel shows, as SVG (vector, physical size in mm, text kept
 * as Arial text) or PNG (300 dpi, with the resolution written into the file so Word and
 * Illustrator place it at its real size). No title is baked in; the panel header carries it.
 *
 * Column graphs and frequency plots are Scenes (scene.ts): the export is the very SVG the panel
 * shows, and the PNG is that SVG rasterised. The interactive Plotly charts (scatter, spatial)
 * are rebuilt at the column width with print metrics.
 */
import { get } from 'svelte/store';
import { saveExport, suggestedName, FILTERS, type SaveOutcome } from '$lib/shell/export';
import { projectName } from '$lib/shell/project';
import { experimentPath, outputPath } from '$stores/experiment';
import { showToast } from '$stores/toast';
import { EXPORT_SIZES, printMetrics, sizePt, type ExportSize, type FigureMetrics, type FigureMode } from './theme';
import { sceneToSvg, type Scene } from './scene';
import { ptToMm, type FigureSize } from './style';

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

// ── Scenes ─────────────────────────────────────────────

/** A figure the export can draw: a Plotly builder, or a Scene builder for a page and size. */
export type FigureSource =
	| { kind: 'plotly'; build: FigureBuilder }
	| { kind: 'scene'; build: (page: FigureMode, size: FigureSize) => Scene };

export interface SceneChoice {
	size: FigureSize;
	mode: FigureMode;
}

/** The scene as an SVG file: its physical size in mm, 1 viewBox unit = 1 pt. */
export function sceneSvgFile(scene: Scene): string {
	return '<?xml version="1.0" encoding="UTF-8"?>\n' + sceneToSvg(scene, { widthMm: ptToMm(scene.width), heightMm: ptToMm(scene.height) });
}

/** Pixel size of a scene's PNG at PNG_DPI. */
export function scenePngPixels(scene: Scene): { width: number; height: number; scale: number } {
	const scale = PNG_DPI / 72;
	return { width: Math.round(scene.width * scale), height: Math.round(scene.height * scale), scale };
}

/** Rasterise the scene's SVG at 300 dpi (the browser draws the same SVG the panel shows). */
export async function scenePng(scene: Scene): Promise<Uint8Array> {
	const { width, height } = scenePngPixels(scene);
	// The same SVG, sized in pixels so the browser rasterises it at 300 dpi (the viewBox keeps points).
	const svg = sceneToSvg(scene).replace(/^<svg([^>]*?) width="[^"]*" height="[^"]*"/, `<svg$1 width="${width}" height="${height}"`);
	const url = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
	try {
		const img = new Image();
		img.decoding = 'sync';
		await new Promise<void>((resolve, reject) => {
			img.onload = () => resolve();
			img.onerror = () => reject(new Error('The figure could not be drawn'));
			img.src = url;
		});
		const canvas = document.createElement('canvas');
		canvas.width = width;
		canvas.height = height;
		const ctx = canvas.getContext('2d');
		if (!ctx) throw new Error('No canvas');
		ctx.drawImage(img, 0, 0, width, height);
		const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
		if (!blob) throw new Error('The PNG could not be encoded');
		return withPngDpi(new Uint8Array(await blob.arrayBuffer()), PNG_DPI);
	} finally {
		URL.revokeObjectURL(url);
	}
}

/** The Plotly export size matching a figure size (same journal column). */
function plotlyChoice(choice: SceneChoice): ExportChoice {
	return { size: EXPORT_SIZES.find((s) => s.id === choice.size.id) ?? EXPORT_SIZES[0], mode: choice.mode };
}

async function sourceSvg(src: FigureSource, choice: SceneChoice): Promise<string> {
	return src.kind === 'scene' ? sceneSvgFile(src.build(choice.mode, choice.size)) : figureSvg(src.build, plotlyChoice(choice));
}

async function sourcePng(src: FigureSource, choice: SceneChoice): Promise<Uint8Array> {
	return src.kind === 'scene' ? scenePng(src.build(choice.mode, choice.size)) : figurePng(src.build, plotlyChoice(choice));
}

function baseName(title: string, choice: SceneChoice): string {
	return `${title} ${choice.size.maxWidthMm}mm${choice.mode === 'dark' ? ' dark' : ''}`;
}

const toBuffer = (u: Uint8Array): ArrayBuffer => u.buffer.slice(u.byteOffset, u.byteOffset + u.byteLength) as ArrayBuffer;

export async function saveFigure(src: FigureSource, choice: SceneChoice, title: string, format: 'svg' | 'png'): Promise<SaveOutcome> {
	return saveExport({
		suggestedName: suggestedName(format, { project: projectName(get(experimentPath)), title: baseName(title, choice) }),
		filters: FILTERS[format],
		defaultDir: get(outputPath),
		bytes: async () => (format === 'svg' ? toBuffer(new TextEncoder().encode(await sourceSvg(src, choice))) : toBuffer(await sourcePng(src, choice)))
	});
}

/** Copy the PNG to the clipboard (pastes into Word, PowerPoint, Slack at its real size). */
export async function copyFigure(src: FigureSource, choice: SceneChoice): Promise<boolean> {
	try {
		const png = await sourcePng(src, choice);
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
