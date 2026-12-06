/**
 * Measurement hooks for the CDP perf and smoke harnesses. Active only when
 * `localStorage['cq.perf'] === '1'`; otherwise every function is a no-op.
 *
 * - `window.__cqPerf.frames`: `performance.now()` of every drawn frame.
 * - `window.__cqPerf.marks`: `{name, ms}`. For an input mark, `ms` is the
 *   time from `markInput(name)` to the next drawn frame; for
 *   `tiles-complete`, `ms` is the `performance.now()` when it happened.
 * - `window.__cqEditor`: drive and read the canvas (see {@link EditorHooks}).
 */
import type { OpenInfo } from './protocol';
import type { Viewport } from './viewport';

export interface PerfRecord {
	frames: number[];
	/** `t`: when the input happened (`performance.now()`), for input marks. */
	marks: { name: string; ms: number; t?: number }[];
	/**
	 * Where an edit's time went: `performance.now()` of each step, from the
	 * input to the frame that shows it (`frame`: that frame's start, `drawn`:
	 * the end of its WebGL calls). See {@link markPhases}.
	 */
	phases?: Record<string, number | string>[];
	/** How long each frame's draw calls took (ms), parallel to `frames`. */
	drawMs?: number[];
	/** Tile bytes each frame uploaded to the GPU, parallel to `frames`. */
	uploadBytes?: number[];
	/** Tile batches: `t` sent, `ms` until the answer, `handle` ms in JS, `mb` received. */
	tileBatches?: { t: number; ms: number; handle: number; mb: number }[];
	/** Pointer presses and the selections they made, in order (the last 200). */
	presses?: Record<string, number | string | boolean>[];
}

export interface EditorHooks {
	/** The label id at screen point (device pixels), exact. */
	pick(sx: number, sy: number): Promise<number>;
	/** The selected cell ids. */
	selection(): number[];
	capture(): { width: number; height: number; rgba: Uint8Array };
	viewport(): Viewport | null;
	setViewport(v: Partial<Viewport>): void;
	info(): OpenInfo | null;
	rendererName(): string;
}

type PerfWindow = Window & { __cqPerf?: PerfRecord; __cqEditor?: EditorHooks };

export function perfEnabled(): boolean {
	try {
		return typeof window !== 'undefined' && window.localStorage.getItem('cq.perf') === '1';
	} catch {
		return false;
	}
}

function record(): PerfRecord | null {
	if (!perfEnabled()) return null;
	const w = window as PerfWindow;
	w.__cqPerf ??= { frames: [], marks: [] };
	return w.__cqPerf;
}

const pending: { name: string; t: number }[] = [];
const pendingPhases: Record<string, number | string>[] = [];

/**
 * The steps of one edit (perf mode): `input` (the key or pointer event),
 * `sent` (the IPC call), `answered` (Rust's result in JS), `applied` (tiles
 * patched, stores updated). The next drawn frame adds `frame` and `drawn`.
 */
export function markPhases(name: string, phases: Record<string, number>): void {
	if (!record()) return;
	pendingPhases.push({ name, ...phases });
}

/**
 * An input happened (at `t`, by default now); the next drawn frame closes the
 * mark. An edit passes the time of its key or click when its result arrives,
 * so the mark spans input to the frame that shows the result.
 */
export function markInput(name: string, t: number = performance.now()): void {
	if (!record()) return;
	pending.push({ name, t });
}

/** A frame was drawn: it started at `start` (default now) and its draw calls ended now. */
export function markFrame(start?: number, uploadedBytes = 0): void {
	const r = record();
	if (!r) return;
	const now = performance.now();
	const t = start ?? now;
	r.frames.push(t);
	(r.drawMs ??= []).push(now - t);
	(r.uploadBytes ??= []).push(uploadedBytes);
	for (const p of pending.splice(0)) r.marks.push({ name: p.name, ms: t - p.t, t: p.t });
	if (pendingPhases.length) {
		r.phases ??= [];
		for (const p of pendingPhases.splice(0)) r.phases.push({ ...p, frame: t, drawn: now });
	}
}

/** A tile batch landed (perf mode). */
export function markTileBatch(t: number, ms: number, handle: number, mb: number): void {
	const r = record();
	if (r) (r.tileBatches ??= []).push({ t, ms, handle, mb });
}

/** A pointer press event or the selection it made (perf mode). */
export function markPress(e: Record<string, number | string | boolean>): void {
	const r = record();
	if (!r) return;
	(r.presses ??= []).push({ t: performance.now(), ...e });
	if (r.presses.length > 200) r.presses.shift();
}

/** Every visible tile at the target level has been drawn for the current image. */
/** A moment of the open (perf mode): `ms` is `performance.now()` then. */
export function markAt(name: string): void {
	record()?.marks.push({ name, ms: performance.now() });
}

export function markTilesComplete(): void {
	record()?.marks.push({ name: 'tiles-complete', ms: performance.now() });
}

/** Expose the canvas to the harness; returns the uninstaller. */
export function installEditorHooks(hooks: EditorHooks): () => void {
	if (!record()) return () => {};
	const w = window as PerfWindow;
	w.__cqEditor = hooks;
	return () => {
		if (w.__cqEditor === hooks) delete w.__cqEditor;
	};
}
