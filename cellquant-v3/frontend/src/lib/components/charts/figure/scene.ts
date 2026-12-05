/**
 * A figure as a list of plain SVG primitives in points (1/72 in), and the one serialiser that
 * turns it into SVG text. The screen shows that SVG scaled to fit; the export writes the same
 * SVG with its physical size in mm, and the PNG rasterises it. One renderer, so the figure on
 * screen is the exported figure.
 *
 * Text stays text (editable in Illustrator and Inkscape): Arial named first, alphabetic
 * baselines only (Illustrator ignores dominant-baseline), superscripts as tspans with dy.
 */
import { textWidth } from './textmetrics';

export type SymbolShape = 'circle' | 'square' | 'triangle' | 'diamond' | 'triangle-down' | 'hexagon';

export interface TextRun {
	text: string;
	sup?: boolean;
	/** A different ink for this run (the n under a group label). */
	fill?: string;
}

export type Element =
	| { t: 'line'; x1: number; y1: number; x2: number; y2: number; stroke: string; w: number; dash?: string; cap?: 'butt' | 'square' | 'round' }
	| { t: 'path'; d: string; fill?: string; fillOpacity?: number; stroke?: string; w?: number; dash?: string; join?: 'miter' | 'round'; cap?: 'butt' | 'square' | 'round' }
	| { t: 'rect'; x: number; y: number; w: number; h: number; fill?: string; stroke?: string; sw?: number }
	| { t: 'sym'; shape: SymbolShape; x: number; y: number; d: number; fill: string; fillOpacity?: number; stroke?: string; sw?: number }
	| {
			t: 'text';
			x: number;
			/** Alphabetic baseline. */
			y: number;
			runs: TextRun[];
			size: number;
			bold?: boolean;
			fill: string;
			anchor?: 'start' | 'middle' | 'end';
			/** Degrees, about (x, y); negative is counter-clockwise. */
			rotate?: number;
	  }
	| { t: 'group'; id?: string; transform?: string; children: Element[] };

/** Something under the pointer: a cell, a summary, a field median. */
export interface Hit {
	x: number;
	y: number;
	/** Reach in points (at least the mark's radius). */
	r: number;
	lines: string[];
	/** Index of the source row (chart data), when the mark is one cell. */
	row?: number;
}

export interface Scene {
	width: number;
	height: number;
	background: string | null;
	font: string;
	elements: Element[];
	hits: Hit[];
}

/** Journals' faces first: present on every reader's machine; the app's own face only as a fallback. */
export const FIGURE_FONT = "Arial, Helvetica, 'Source Sans 3 Variable', sans-serif";

/** Plain text as one run. */
export const run = (text: string): TextRun[] => [{ text }];

/** Width of a text element's runs (superscripts at 70 %). */
export function runsWidth(runs: TextRun[], size: number, bold = false): number {
	return runs.reduce((w, r) => w + textWidth(r.text, r.sup ? size * 0.7 : size, bold), 0);
}

const num = (v: number) => {
	const r = Math.round(v * 100) / 100;
	return Object.is(r, -0) ? '0' : String(r);
};

export function escapeXml(s: string): string {
	return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

/** The path of a symbol of diameter `d` centred at (x, y), with about the area of a circle of that size. */
export function symbolPath(shape: SymbolShape, x: number, y: number, d: number): string {
	const r = d / 2;
	switch (shape) {
		case 'square': {
			const s = r * 0.89;
			return `M${num(x - s)} ${num(y - s)}H${num(x + s)}V${num(y + s)}H${num(x - s)}Z`;
		}
		case 'triangle':
		case 'triangle-down': {
			const k = shape === 'triangle' ? 1 : -1;
			const s = r * 1.2;
			return `M${num(x)} ${num(y - k * s)}L${num(x + s * 0.866)} ${num(y + k * s * 0.5)}L${num(x - s * 0.866)} ${num(y + k * s * 0.5)}Z`;
		}
		case 'diamond': {
			const s = r * 1.22;
			return `M${num(x)} ${num(y - s)}L${num(x + s)} ${num(y)}L${num(x)} ${num(y + s)}L${num(x - s)} ${num(y)}Z`;
		}
		case 'hexagon': {
			const s = r * 1.05;
			let p = '';
			for (let i = 0; i < 6; i++) {
				const a = (Math.PI / 3) * i + Math.PI / 6;
				p += `${i ? 'L' : 'M'}${num(x + s * Math.cos(a))} ${num(y + s * Math.sin(a))}`;
			}
			return p + 'Z';
		}
		default:
			return '';
	}
}

function attrs(a: Record<string, string | number | undefined>): string {
	return Object.entries(a)
		.filter(([, v]) => v !== undefined && v !== '')
		.map(([k, v]) => ` ${k}="${typeof v === 'number' ? num(v) : escapeXml(v!)}"`)
		.join('');
}

function serialise(e: Element, out: string[]): void {
	switch (e.t) {
		case 'line':
			out.push(`<line${attrs({ x1: e.x1, y1: e.y1, x2: e.x2, y2: e.y2, stroke: e.stroke, 'stroke-width': e.w, 'stroke-dasharray': e.dash, 'stroke-linecap': e.cap ?? 'butt' })}/>`);
			break;
		case 'path':
			out.push(
				`<path${attrs({
					d: e.d,
					fill: e.fill ?? 'none',
					'fill-opacity': e.fillOpacity !== undefined && e.fillOpacity < 1 ? e.fillOpacity : undefined,
					stroke: e.stroke,
					'stroke-width': e.stroke ? e.w ?? 1 : undefined,
					'stroke-dasharray': e.dash,
					'stroke-linejoin': e.stroke ? e.join ?? 'miter' : undefined,
					'stroke-linecap': e.stroke && e.cap ? e.cap : undefined
				})}/>`
			);
			break;
		case 'rect':
			out.push(`<rect${attrs({ x: e.x, y: e.y, width: Math.max(0, e.w), height: Math.max(0, e.h), fill: e.fill ?? 'none', stroke: e.stroke, 'stroke-width': e.stroke ? e.sw ?? 1 : undefined })}/>`);
			break;
		case 'sym': {
			const common = {
				fill: e.fill,
				'fill-opacity': e.fillOpacity !== undefined && e.fillOpacity < 1 ? e.fillOpacity : undefined,
				stroke: e.stroke,
				'stroke-width': e.stroke ? e.sw ?? 0.5 : undefined
			};
			if (e.shape === 'circle') out.push(`<circle${attrs({ cx: e.x, cy: e.y, r: e.d / 2, ...common })}/>`);
			else out.push(`<path${attrs({ d: symbolPath(e.shape, e.x, e.y, e.d), ...common, 'stroke-linejoin': e.stroke ? 'round' : undefined })}/>`);
			break;
		}
		case 'text': {
			const a = attrs({
				x: e.x,
				y: e.y,
				'font-size': e.size,
				'font-weight': e.bold ? 'bold' : undefined,
				fill: e.fill,
				'text-anchor': e.anchor && e.anchor !== 'start' ? e.anchor : undefined,
				transform: e.rotate ? `rotate(${num(e.rotate)} ${num(e.x)} ${num(e.y)})` : undefined
			});
			let body = '';
			let raised = false;
			for (const r of e.runs) {
				const t = escapeXml(r.text);
				const dy = r.sup && !raised ? -e.size * 0.38 : !r.sup && raised ? e.size * 0.38 : 0;
				raised = !!r.sup;
				const ta = attrs({ dy: dy || undefined, 'font-size': r.sup ? e.size * 0.7 : undefined, fill: r.fill });
				body += ta || e.runs.length > 1 ? `<tspan${ta}>${t}</tspan>` : t;
			}
			out.push(`<text${a}>${body}</text>`);
			break;
		}
		case 'group':
			out.push(`<g${attrs({ id: e.id, transform: e.transform })}>`);
			for (const c of e.children) serialise(c, out);
			out.push('</g>');
			break;
	}
}

export interface SvgOptions {
	/** Physical size for an export ("85mm"); without it the SVG is sized in points. */
	widthMm?: number;
	heightMm?: number;
	/** Extra attributes on the root (screen: a class, role, aria-label). */
	rootAttrs?: Record<string, string>;
}

export const MM_PER_PT = 25.4 / 72;

/** The scene as a standalone SVG document. */
export function sceneToSvg(scene: Scene, o: SvgOptions = {}): string {
	const w = scene.width;
	const h = scene.height;
	const size =
		o.widthMm !== undefined
			? { width: `${num(o.widthMm)}mm`, height: `${num(o.heightMm ?? h * MM_PER_PT)}mm` }
			: { width: num(w), height: num(h) };
	const out: string[] = [
		`<svg xmlns="http://www.w3.org/2000/svg" version="1.1"${attrs({ width: size.width, height: size.height, viewBox: `0 0 ${num(w)} ${num(h)}`, 'font-family': scene.font, ...(o.rootAttrs ?? {}) })}>`
	];
	if (scene.background) out.push(`<rect width="${num(w)}" height="${num(h)}" fill="${scene.background}"/>`);
	for (const e of scene.elements) serialise(e, out);
	out.push('</svg>');
	return out.join('');
}
