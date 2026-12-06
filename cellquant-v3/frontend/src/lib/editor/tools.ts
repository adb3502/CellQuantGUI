/**
 * The drawing tools: each turns pointer and key input into `EditOp`s for
 * the Rust core, and into a preview the canvas draws at once (no round
 * trip). Points are image coordinates with a pixel's centre at whole
 * numbers, as Rust takes them.
 *
 * - Brush / eraser: one drag is one stroke (one `stroke_id`). Its points go
 *   to Rust as segments, at most one request in flight: points that arrive
 *   meanwhile wait and go together in the next segment, which starts where
 *   the previous one ended. The stroke is ended (`endStroke`) once its last
 *   segment is done. Alt held paints over other cells.
 * - Draw: click to add vertices, drag to draw freehand; a double-click,
 *   Enter or the end of a freehand drag closes the cell; Esc cancels.
 * - Split: drag the line; it is sent on release. Esc cancels.
 * - Wand: click the background.
 */
import { isKey } from './keys';
import type { EditOp } from './protocol';

export type Tool = 'select' | 'brush' | 'erase' | 'draw' | 'split' | 'wand';

/** The brush and eraser radius, in image pixels. */
export const BRUSH_MIN = 1;
export const BRUSH_MAX = 200;
export const BRUSH_DEFAULT = 8;
/** The wand's default tolerance: a fraction of the clicked pixel's value. */
export const WAND_THRESHOLD = 0.3;
/** Two clicks this close in time (ms) and space (screen px) are a double-click. */
const DOUBLE_MS = 500;
const DOUBLE_PX = 6;
/** A press that moves less than this (screen px) is a click. */
const CLICK_SLOP = 4;
/** Freehand points closer than this (image px) to the last one are dropped. */
const MIN_STEP = 1;
/** Rust's limit for one brush segment ([`MAX_SEGMENT_POINTS`] in ops.rs), with room. */
const SEGMENT_POINTS = 900;

export type Point = [number, number];

export interface ToolPointer {
	/** Image coordinates, a pixel's centre at whole numbers. */
	point: Point;
	/** Screen coordinates (for click slop and double-clicks). */
	screen: Point;
	/** Paint over other cells (brush). */
	altKey: boolean;
	/** The event's time (ms), for the latency mark and double-clicks. */
	time: number;
}

/** What the canvas draws over the image for the active tool (image coordinates). */
export type ToolPreview =
	| { kind: 'brush'; centre: Point | null; radius: number; erase: boolean; trail: Point[] }
	| { kind: 'polygon'; points: Point[]; cursor: Point | null }
	| { kind: 'line'; points: Point[] }
	| null;

export interface ToolDeps {
	/**
	 * Run an op in Rust and apply its result; resolves when that is done
	 * (also when it failed: the canvas reports it). `t0` is the time of the
	 * earliest input the op carries.
	 */
	run(op: EditOp, t0: number): Promise<unknown>;
	/** Close a brush stroke; resolves once Rust has it on disk. */
	endStroke(strokeId: number): Promise<unknown>;
	/** Closing a stroke failed (it stays applied, but may not be safe from a crash yet). */
	failed?(err: unknown): void;
	/** The selected cell ids. */
	selection(): number[];
	radius(): number;
	setRadius(r: number): void;
	/** The channel (0-based) the wand floods on. */
	wandChannel(): number;
	preview(p: ToolPreview): void;
}

export interface ToolController {
	down(e: ToolPointer): void;
	move(e: ToolPointer): void;
	up(e: ToolPointer): void;
	/** A key for the tool (Enter, Esc); returns whether it was used. */
	key(e: KeyboardEvent): boolean;
	/** Stop what is in progress (the pointer was taken away, the tool changed). */
	cancel(): void;
	/** Resolves once nothing the tool sent is still running. */
	idle(): Promise<void>;
}

/** The radius one `[` (-1) or `]` (+1) step away, in whole pixels within the limits. */
export function resizeBrush(radius: number, step: number): number {
	return Math.min(BRUSH_MAX, Math.max(BRUSH_MIN, Math.round(radius) + step));
}

let nextStroke = 1;

const far = (a: Point, b: Point, d: number) => Math.hypot(a[0] - b[0], a[1] - b[1]) >= d;

export function createToolController(tool: Tool, deps: ToolDeps): ToolController {
	switch (tool) {
		case 'brush':
		case 'erase':
			return brush(deps, tool === 'erase');
		case 'draw':
			return draw(deps);
		case 'split':
			return split(deps);
		case 'wand':
			return wand(deps);
		default:
			return idleTool();
	}
}

function idleTool(): ToolController {
	return { down() {}, move() {}, up() {}, key: () => false, cancel() {}, idle: async () => {} };
}

function brush(deps: ToolDeps, erase: boolean): ToolController {
	interface Stroke {
		id: number;
		/** Points not sent yet, and the time of the earliest. */
		waiting: Point[];
		since: number;
		/** The last point sent: where the next segment starts. */
		last: Point | null;
		alt: boolean;
		label: number | null;
		trail: Point[];
		ended: boolean;
	}
	let stroke: Stroke | null = null;
	let inflight: Promise<unknown> | null = null;
	let settled: Promise<unknown> = Promise.resolve();

	const show = (centre: Point | null) =>
		deps.preview({ kind: 'brush', centre, radius: deps.radius(), erase, trail: stroke ? [...stroke.trail] : [] });

	function send(s: Stroke) {
		if (inflight || s.waiting.length === 0) return;
		const take = s.waiting.splice(0, SEGMENT_POINTS);
		const points = s.last ? [s.last, ...take] : take;
		s.last = points[points.length - 1];
		const t0 = s.since;
		s.since = Infinity;
		const op: EditOp = { op: 'brush', stroke_id: s.id, points, radius: deps.radius(), label: s.label, erase, overwrite: !erase && s.alt };
		inflight = deps
			.run(op, t0)
			.catch(() => {})
			.then(() => {
				inflight = null;
				if (s.waiting.length) send(s);
				else if (s.ended) finish(s);
			});
		settled = inflight;
	}

	/** Exactly once per stroke: `end` marks it ended, and only the last segment's answer (or `end` itself) gets here. */
	function finish(s: Stroke) {
		settled = deps.endStroke(s.id).catch((err) => deps.failed?.(err));
		if (stroke === s) stroke = null;
		show(s.trail.length ? s.trail[s.trail.length - 1] : null);
	}

	function add(s: Stroke, e: ToolPointer, force: boolean) {
		const last = s.trail[s.trail.length - 1];
		s.alt = e.altKey;
		if (!force && last && !far(last, e.point, MIN_STEP)) return;
		s.waiting.push(e.point);
		s.trail.push(e.point);
		s.since = Math.min(s.since, e.time);
	}

	function end() {
		const s = stroke;
		if (!s || s.ended) return;
		s.ended = true;
		send(s);
		if (!inflight && s.waiting.length === 0) finish(s);
	}

	return {
		down(e) {
			end();
			const selected = deps.selection();
			stroke = {
				id: nextStroke++,
				waiting: [],
				since: Infinity,
				last: null,
				alt: e.altKey,
				label: selected.length === 1 ? selected[0] : null,
				trail: [],
				ended: false
			};
			add(stroke, e, true);
			show(e.point);
			send(stroke);
		},
		move(e) {
			if (stroke && !stroke.ended) {
				add(stroke, e, false);
				send(stroke);
			}
			show(e.point);
		},
		up(e) {
			if (!stroke || stroke.ended) return;
			const last = stroke.trail[stroke.trail.length - 1];
			if (!last || last[0] !== e.point[0] || last[1] !== e.point[1]) add(stroke, e, true);
			end();
		},
		key: () => false,
		cancel() {
			end(); // what was painted stays: the stroke is closed as it is
			deps.preview(null);
		},
		async idle() {
			// An open stroke with nothing in flight waits for its end, not in a busy loop.
			while (inflight || stroke?.ended) await (inflight ?? settled);
			await settled;
		}
	};
}

/** Press, drag and double-click tracking shared by the draw and split tools. */
function presses() {
	let down: { screen: Point; time: number } | null = null;
	let lastClick: { screen: Point; time: number } | null = null;
	let dragged = false;
	return {
		/** A press started; returns whether it is the second click of a double-click. */
		start(e: ToolPointer): boolean {
			const double = lastClick !== null && e.time - lastClick.time <= DOUBLE_MS && !far(lastClick.screen, e.screen, DOUBLE_PX);
			down = { screen: e.screen, time: e.time };
			dragged = false;
			return double;
		},
		/** The pointer moved; returns whether the press is now a drag. */
		moved(e: ToolPointer): boolean {
			if (down && !dragged && far(down.screen, e.screen, CLICK_SLOP)) dragged = true;
			return dragged;
		},
		/** The press ended; returns whether it was a drag. */
		end(e: ToolPointer): boolean {
			const was = dragged;
			lastClick = was ? null : { screen: e.screen, time: e.time };
			down = null;
			dragged = false;
			return was;
		},
		get pressed() {
			return down !== null;
		},
		reset() {
			down = null;
			dragged = false;
			lastClick = null;
		}
	};
}

function draw(deps: ToolDeps): ToolController {
	let points: Point[] = [];
	let cursor: Point | null = null;
	let ignoreUp = false;
	const press = presses();
	let settled: Promise<unknown> = Promise.resolve();

	const show = () => deps.preview(points.length ? { kind: 'polygon', points: [...points], cursor } : null);
	const addPoint = (p: Point) => {
		const last = points[points.length - 1];
		if (!last || far(last, p, MIN_STEP)) points.push(p);
	};
	function close() {
		const shape = points;
		points = [];
		cursor = null;
		press.reset();
		deps.preview(null);
		if (shape.length) settled = deps.run({ op: 'add_polygon', points: shape }, performance.now()).catch(() => {});
	}
	function cancel() {
		points = [];
		cursor = null;
		press.reset();
		deps.preview(null);
	}

	return {
		down(e) {
			if (press.start(e) && points.length) {
				ignoreUp = true;
				close();
				return;
			}
			addPoint(e.point);
			show();
		},
		move(e) {
			cursor = e.point;
			if (press.pressed && press.moved(e)) addPoint(e.point);
			if (points.length) show();
		},
		up(e) {
			if (ignoreUp) {
				ignoreUp = false;
				return;
			}
			if (!press.pressed) return;
			if (press.end(e)) {
				addPoint(e.point);
				close();
			}
		},
		key(e) {
			if (!points.length) return false;
			if (isKey(e, 'close-shape')) {
				close();
				return true;
			}
			if (isKey(e, 'cancel-shape')) {
				cancel();
				return true;
			}
			return false;
		},
		cancel,
		idle: () => settled.then(() => {})
	};
}

function split(deps: ToolDeps): ToolController {
	let points: Point[] = [];
	const press = presses();
	let settled: Promise<unknown> = Promise.resolve();
	const cancel = () => {
		points = [];
		press.reset();
		deps.preview(null);
	};
	return {
		down(e) {
			press.start(e);
			points = [e.point];
		},
		move(e) {
			if (!press.pressed || !points.length) return;
			press.moved(e);
			if (far(points[points.length - 1], e.point, MIN_STEP)) points.push(e.point);
			deps.preview({ kind: 'line', points: [...points] });
		},
		up(e) {
			if (!press.pressed) return;
			const dragged = press.end(e);
			const line = points;
			points = [];
			deps.preview(null);
			if (!dragged || line.length === 0) return;
			const last = line[line.length - 1];
			if (far(last, e.point, MIN_STEP)) line.push(e.point);
			if (line.length >= 2) settled = deps.run({ op: 'split', points: line }, e.time).catch(() => {});
		},
		key(e) {
			if (!isKey(e, 'cancel-shape') || !points.length) return false;
			cancel();
			return true;
		},
		cancel,
		idle: () => settled.then(() => {})
	};
}

function wand(deps: ToolDeps): ToolController {
	let settled: Promise<unknown> = Promise.resolve();
	return {
		down(e) {
			const [x, y] = e.point.map(Math.round);
			if (x < 0 || y < 0) return;
			settled = deps.run({ op: 'flood_add', x, y, threshold: WAND_THRESHOLD, channel: deps.wandChannel() }, e.time).catch(() => {});
		},
		move() {},
		up() {},
		key: () => false,
		cancel() {},
		idle: () => settled.then(() => {})
	};
}
