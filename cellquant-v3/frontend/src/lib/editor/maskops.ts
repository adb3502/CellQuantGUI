/**
 * The Mask menu's operations: their names, parameters and the request each
 * one sends (`editor_run_op`). The limits are Rust's (`MenuOp::validate`);
 * checking them here only spares the person a round trip for a typo.
 */
import type { MenuOp, MenuOpKind } from './protocol';

/** The parameters as typed: `null` is an empty box. */
export interface MaskOpParams {
	/** Dilate and erode: pixels. */
	iterations: number | null;
	/** Smooth: strength in whole pixels. */
	sigma: number | null;
	/** Fill holes: the largest hole to fill, in pixels; empty fills every hole. */
	maxHole: number | null;
	/** Remove small cells: cells with fewer pixels than this go. */
	minSize: number | null;
}

/** What the engine's operations use when no one chose (the legacy endpoints' defaults). */
export const MASK_OP_DEFAULTS: Readonly<MaskOpParams> = { iterations: 1, sigma: 1, maxHole: null, minSize: 50 };

export const MAX_ITERATIONS = 100;
export const MAX_SIGMA = 50;
const MAX_PIXELS = 1_000_000_000;

export interface MaskOpInfo {
	op: MenuOpKind;
	label: string;
	/** What it does, for the title and the screen reader. */
	hint: string;
	/** The parameter it takes, if any. */
	param: keyof MaskOpParams | null;
	paramLabel: string;
}

export const MASK_OPS: readonly MaskOpInfo[] = [
	{ op: 'dilate', label: 'Dilate', param: 'iterations', paramLabel: 'Pixels', hint: 'Grow each cell by this many pixels into background' },
	{ op: 'erode', label: 'Erode', param: 'iterations', paramLabel: 'Pixels', hint: 'Shrink each cell by this many pixels' },
	{ op: 'smooth', label: 'Smooth', param: 'sigma', paramLabel: 'Strength (px)', hint: 'Round off outlines: shave spurs and fill small notches' },
	{ op: 'fill_holes', label: 'Fill holes', param: 'maxHole', paramLabel: 'Largest hole (px)', hint: 'Fill holes inside cells; leave the box empty for every hole' },
	{ op: 'clean_small', label: 'Remove small cells', param: 'minSize', paramLabel: 'Smaller than (px)', hint: 'Delete cells with fewer pixels than this' }
];

/** "3 selected" or "all cells": which cells a Mask-menu operation acts on. */
export function scopeLabel(selected: number): string {
	return selected > 0 ? `${selected} selected` : 'all cells';
}

function whole(v: number | null, min: number, max: number): v is number {
	return v !== null && Number.isInteger(v) && v >= min && v <= max;
}

/** Why `op` cannot run with `p`, or null when it can. */
export function paramError(op: MenuOpKind, p: MaskOpParams): string | null {
	switch (op) {
		case 'dilate':
		case 'erode':
			return whole(p.iterations, 1, MAX_ITERATIONS) ? null : `Pixels must be a whole number from 1 to ${MAX_ITERATIONS}`;
		case 'smooth':
			return p.sigma !== null && Number.isFinite(p.sigma) && p.sigma >= 1 && p.sigma <= MAX_SIGMA
				? null
				: `Strength must be from 1 to ${MAX_SIGMA} pixels`;
		case 'fill_holes':
			return p.maxHole === null || whole(p.maxHole, 0, MAX_PIXELS) ? null : 'The largest hole must be a whole number of pixels, or empty';
		case 'clean_small':
			return whole(p.minSize, 0, MAX_PIXELS) ? null : 'The size must be a whole number of pixels';
	}
}

/** The request for `op`: the selected cells (none selected: every cell) and the parameter it takes. */
export function buildMenuOp(op: MenuOpKind, p: MaskOpParams, selection: Iterable<number>): MenuOp {
	const req: MenuOp = { op, cell_ids: [...selection].sort((a, b) => a - b) };
	switch (op) {
		case 'dilate':
		case 'erode':
			req.iterations = p.iterations ?? MASK_OP_DEFAULTS.iterations!;
			break;
		case 'smooth':
			req.sigma = p.sigma ?? MASK_OP_DEFAULTS.sigma!;
			break;
		case 'fill_holes':
			req.max_hole_size = p.maxHole;
			break;
		case 'clean_small':
			req.min_size = p.minSize ?? MASK_OP_DEFAULTS.minSize!;
			break;
	}
	return req;
}

/** An image of this many pixels or more is "large": an operation on it can take minutes. */
export const LARGE_IMAGE_PIXELS = 16_000_000;
