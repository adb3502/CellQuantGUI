/**
 * The rules for leaving the open image and for stepping through cells, kept
 * out of the editor page so each one is tested:
 *
 * - {@link NavGuard}: every way of leaving an image (a key, a thumbnail, the
 *   condition list, the cell list) is refused while a stroke or a polygon is
 *   in progress; otherwise it waits for the tool's last strokes to reach Rust,
 *   hands the target's preview over, and applies only the latest request. It
 *   remembers the images left behind, and says which of them hold edits a
 *   failing save could not write (the recovery journal keeps them).
 * - {@link StepCoalescer}: a held `]` opens the first image and the one the
 *   key is released on, not every image in between.
 * - {@link FrameCoalescer}: cell steps under key repeat centre once a frame.
 * - {@link cellKey}: cell stepping is a mode of the image (Tab with a cell
 *   selected starts it, Esc ends it); anywhere else Tab moves focus.
 */
import { actionFor } from './keys';
import type { MaskKind, SaveEvent } from './protocol';
import type { Tool } from './tools';

export const BUSY_TEXT = 'Finish the stroke or shape first';
export const OPERATING_TEXT = 'A mask operation is still running on this image: wait for it to finish before moving on';
export const STEPPING_ON = 'Cell stepping on — Tab and Shift+Tab move between cells, Esc stops';
export const STEPPING_OFF = 'Cell stepping off — Tab moves between controls';

/**
 * Where the person goes: an image (`base`), or a condition with none chosen
 * yet (`base` null); `kind` when the mask kind changes too (the kind switcher,
 * K / Shift+K, a deep link). Without `kind` the open kind is kept.
 */
export interface LeaveTarget {
	condition: string;
	base: string | null;
	kind?: MaskKind;
}

/**
 * How the person asked to leave (all are guarded the same way). `kind`: the
 * same image in another mask kind; the kind switcher itself says where the
 * left kind's edits are, so the guard does not list it again.
 */
export type LeavePath = 'key' | 'thumbnail' | 'condition' | 'list' | 'kind' | 'link';

export interface CanvasGate {
	/** A stroke, a polygon or another gesture is in progress. */
	busy(): boolean;
	/**
	 * A Mask-menu operation (Task 8) is running on the open image. Leaving is
	 * refused until it ends (its result lands on this image's store, and
	 * `settle()` would otherwise wait minutes with nothing said); cell steps
	 * are allowed, they edit nothing.
	 */
	operating?(): boolean;
	/** Resolves once the tool's last segment and every queued edit reached Rust. */
	settle(): Promise<void>;
}

export interface NavGuardDeps {
	canvas: () => CanvasGate | null;
	/** The open image: its store handle and its "condition/image" label. */
	current: () => { handle: number | null; label: string | null };
	/** Hand the target's preview to the canvas (and wait out a close of it in flight). */
	adopt: (t: LeaveTarget) => Promise<void>;
	/** Show the target (the page sets its condition and image). */
	apply: (t: LeaveTarget) => void;
	toast: (message: string) => void;
	/** The last save event of every store. */
	saveStates: () => ReadonlyMap<number, SaveEvent>;
}

export type LeaveResult = 'applied' | 'refused' | 'superseded' | 'none';

export class NavGuard {
	private seq = 0;
	private left = new Map<number, string>();

	constructor(private deps: NavGuardDeps) {}

	/** May a cell step happen now (no stroke or polygon in progress)? Says why not. */
	stepAllowed(): boolean {
		if (this.deps.canvas()?.busy()) {
			this.deps.toast(BUSY_TEXT);
			return false;
		}
		return true;
	}

	/**
	 * Leave the open image for `t`. Refused while busy. Only the latest call
	 * applies: one overtaken while it waited returns `superseded` (its
	 * handed-over preview is closed by the preloader's next update).
	 */
	async navigate(t: LeaveTarget | null, path: LeavePath): Promise<LeaveResult> {
		// Every path is guarded alike; only a kind switch leaves the notice to the switcher.
		if (!t) return 'none';
		const canvas = this.deps.canvas();
		if (canvas?.busy()) {
			this.deps.toast(BUSY_TEXT);
			return 'refused';
		}
		if (canvas?.operating?.()) {
			this.deps.toast(OPERATING_TEXT);
			return 'refused';
		}
		const seq = ++this.seq;
		await canvas?.settle();
		if (seq !== this.seq) return 'superseded';
		await this.deps.adopt(t);
		if (seq !== this.seq) return 'superseded';
		if (path !== 'kind') this.noteLeaving();
		this.deps.apply(t);
		return 'applied';
	}

	/** Remember the open image as left behind (forgetting those saved since). */
	private noteLeaving(): void {
		const { handle, label } = this.deps.current();
		const states = this.deps.saveStates();
		for (const [h] of this.left) {
			const s = states.get(h)?.state;
			if (!s || s === 'clean' || s === 'saved') this.left.delete(h);
		}
		if (handle !== null && label) this.left.set(handle, label);
	}

	/** What to say about images left behind whose edits are not in their mask files. */
	notices(currentHandle: number | null): string[] {
		const states = this.deps.saveStates();
		const out: string[] = [];
		for (const [h, label] of this.left) {
			if (h === currentHandle) continue;
			const e = states.get(h);
			if (e?.state === 'error') {
				out.push(
					`${label} is not saved yet${e.message ? ` (${e.message})` : ''}. Its edits are kept in the recovery journal and are saved as soon as possible.`
				);
			} else if (e?.state === 'conflict') {
				out.push(`${label}: its mask changed on disk while it had unsaved edits. The edits are kept; open it again to choose.`);
			}
		}
		return out;
	}
}

type Timers = { set: (fn: () => void, ms: number) => unknown; clear: (id: unknown) => void };
const realTimers: Timers = {
	set: (fn, ms) => setTimeout(fn, ms),
	clear: (id) => clearTimeout(id as ReturnType<typeof setTimeout>)
};

/**
 * Image and condition steps. A press opens its target at once; key repeats
 * only move the pending target (`onPending`, for the thumbnails), and the
 * last one opens when the key is released or after `settleMs` without one.
 */
export class StepCoalescer<T> {
	private pending: T | null = null;
	private timer: unknown = null;

	constructor(
		private go: (t: T) => void,
		private onPending: (t: T | null) => void,
		private settleMs = 250,
		private timers: Timers = realTimers
	) {}

	/** The target a held key has reached, not yet opened. */
	get target(): T | null {
		return this.pending;
	}

	press(t: T | null, repeat: boolean): void {
		if (t === null) return;
		if (!repeat && this.pending === null) {
			this.go(t);
			return;
		}
		this.pending = t;
		this.onPending(t);
		if (this.timer !== null) this.timers.clear(this.timer);
		this.timer = this.timers.set(() => this.release(), this.settleMs);
	}

	/** The key is up: open where it stopped. */
	release(): void {
		if (this.timer !== null) this.timers.clear(this.timer);
		this.timer = null;
		const t = this.pending;
		if (t === null) return;
		this.pending = null;
		this.onPending(null);
		this.go(t);
	}
}

/** Runs the latest pushed value once on the next frame. */
export class FrameCoalescer<T> {
	private queued = false;
	private latest: T | null = null;

	constructor(
		private run: (v: T) => void,
		private schedule: (cb: () => void) => void = (cb) => requestAnimationFrame(() => cb())
	) {}

	push(v: T): void {
		this.latest = v;
		if (this.queued) return;
		this.queued = true;
		this.schedule(() => {
			this.queued = false;
			const v2 = this.latest as T;
			this.latest = null;
			this.run(v2);
		});
	}
}

export interface CellKeyContext {
	stepping: boolean;
	hasSelection: boolean;
	cellCount: number;
	tool: Tool;
}

export type CellKeyResult = { kind: 'step'; dir: 1 | -1; stepping: true } | { kind: 'pass'; stepping: boolean };

/**
 * What a key does for cell stepping. Only on the image itself (the canvas in
 * the editor area): Tab / Shift+Tab step while stepping, and start stepping
 * when a cell is selected. Everything else passes (Tab moves focus as usual):
 * the cell list, the toolbar, text fields, F6, Ctrl/Alt+Tab, and an image
 * with no cells, which also ends stepping.
 */
export function cellKey(e: KeyboardEvent, ctx: CellKeyContext): CellKeyResult {
	const pass = { kind: 'pass' as const, stepping: ctx.stepping };
	const t = e.target;
	if (!(t instanceof HTMLCanvasElement) || !t.closest('[data-editor-area]')) return pass;
	const action = actionFor(e, { tool: ctx.tool, typing: false, mode: 'cell-stepping' });
	if (action !== 'next-cell' && action !== 'prev-cell') return pass;
	if (ctx.cellCount === 0) return { kind: 'pass', stepping: false };
	if (!ctx.stepping && !ctx.hasSelection) return pass;
	return { kind: 'step', dir: action === 'next-cell' ? 1 : -1, stepping: true };
}
