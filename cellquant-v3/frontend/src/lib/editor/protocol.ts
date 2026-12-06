/**
 * The editor's IPC types (mirrors of `desktop/src-tauri/src/editor/mod.rs`)
 * and the decoder of the binary `editor_tiles` batch (`protocol.rs`).
 *
 * Coordinates: `x` = column, `y` = row, row 0 at the top.
 */

export type MaskKind = 'cell' | 'nuclear' | 'video' | 'tracked';

export interface OpenRequest {
	session_id: string;
	condition: string;
	base_name: string;
	kind: MaskKind;
	/** Display only: edits are refused, nothing is written. */
	preview: boolean;
}

export interface ChannelInfo {
	name: string;
	dtype: 'u16' | 'f32';
	display_min: number;
	display_max: number;
	/** The finite min and max of the level-0 plane (0 and 1 when no pixel is finite). */
	plane_min: number;
	plane_max: number;
	/** The finest pyramid level that can be read now; 0 once the image's pyramid is complete. */
	ready_from: number;
}

export interface OpenInfo {
	handle: number;
	width: number;
	height: number;
	tile: number;
	levels: number;
	channels: ChannelInfo[];
	editable: boolean;
	view_only_reason: string | null;
	available_kinds: string[];
	kind: MaskKind;
	preview: boolean;
	cells_ready: boolean;
	recovered_edits: number;
	journal_notice: string | null;
}

/** One requested tile: layer 0 is labels, layer 1+i is channel i. */
export interface TileReq {
	layer: number;
	level: number;
	tx: number;
	ty: number;
}

export interface CellStat {
	id: number;
	index: number;
	area: number;
	/** `[x0, y0, x1, y1)`, exclusive at x1 / y1. */
	bbox: [number, number, number, number];
}

export type EditorErrorKind =
	| 'ViewOnly'
	| 'ReadOnly'
	| 'Conflict'
	| 'EngineUnavailable'
	| 'NotFound'
	| 'Invalid'
	| 'Io';

export interface EditorErrorInfo {
	kind: EditorErrorKind;
	message: string;
}

/** A store's cell index: scanning, ready (complete `cells`), or failed (`error` set). */
export interface CellsInfo {
	ready: boolean;
	max_id: number;
	cells: CellStat[];
	error: EditorErrorInfo | null;
}

/** Payload of the `editor://pyramid` event: the image's pyramid is still being built, coarse levels first. */
export interface PyramidEvent {
	handle: number;
	/** Per channel, the finest level that can be read now. */
	ready_from: number[];
	percent: number;
	complete: boolean;
	/** The engine stopped building (the image shows the levels it has). */
	error: string | null;
}

/** Payload of the `editor://cells` event. */
export interface CellsEvent {
	handle: number;
	ready: boolean;
	max_id: number;
	error: EditorErrorInfo | null;
}

/** A store's edit journal stopped working (Rust `journal::JOURNAL_EVENT`). */
export interface JournalEvent {
	handle: number;
	message: string;
	/** Only because the unsaved edits no longer fit the journal: the next save protects them again. */
	until_saved?: boolean;
}

/** Where a store's saving stands (Rust `save::SaveState`). */
export type SaveState = 'clean' | 'dirty' | 'saving' | 'saved' | 'error' | 'conflict';

/** Payload of the `editor://save` event, sent on every change of a store's save state. */
export interface SaveEvent {
	handle: number;
	state: SaveState;
	/** Why the last save failed (`error`, `conflict`). */
	message: string | null;
	/** When the store last saved (ISO 8601). */
	saved_at: string | null;
	/** While saving: the percentage of the file written (100: written, being committed). */
	progress?: number;
}

export interface MaskFingerprint {
	size: number;
	mtime_ns: number;
}

/** What `editor_save` and `editor_resolve_conflict` report. */
export interface SaveStatus {
	state: SaveState;
	saved_at: string | null;
	fingerprint: MaskFingerprint | null;
}

/** What `editor_flush_all` did: stores saved, and `"<cond>/<base> (<kind>): <why>"` for each that was not. */
export interface FlushReport {
	saved: number;
	failed: string[];
}

export type ConflictChoice = 'overwrite' | 'discard';

export interface MemStats {
	label_bytes: number;
	dirty_bytes: number;
	cap_bytes: number;
	open_stores: number;
	/** Bytes held by the undo histories (open and closed images); older steps are let go past a budget. */
	history_bytes: number;
}

/** Every editor failure, as Rust reports it. */
export class EditorError extends Error {
	readonly kind: EditorErrorKind;
	constructor(kind: EditorErrorKind, message: string) {
		super(message);
		this.name = 'EditorError';
		this.kind = kind;
	}
}

/** What an `invoke` rejection becomes: Rust's `{kind, message}`, or `Io` for anything else. */
export function toEditorError(e: unknown): EditorError {
	if (e instanceof EditorError) return e;
	if (e && typeof e === 'object' && 'kind' in e && 'message' in e) {
		const { kind, message } = e as EditorErrorInfo;
		return new EditorError(kind, String(message));
	}
	return new EditorError('Io', e instanceof Error ? e.message : String(e));
}

export interface Tile {
	layer: number;
	level: number;
	tx: number;
	ty: number;
	/** The tile's real size, cropped at the image edge (without the apron). */
	w: number;
	h: number;
	/** 1 for label tiles: `data` is `(w+2)·(h+2)`, with a 1-pixel border from the neighbours. */
	apron: 0 | 1;
	data: Uint16Array | Float32Array | Uint32Array;
}

export interface TileBatch {
	tiles: Tile[];
	/** `(dense index, id)` pairs first assigned in this batch. */
	newIndices: [number, number][];
}

const HEADER_BYTES = 20;
const DTYPE_U16 = 1;
const DTYPE_F32 = 2;
const DTYPE_U32 = 3;
const LAYER_INDEX_PAIRS = 255;

/**
 * Decode one `editor_tiles` batch: records of a 20-byte little-endian header
 * `[layer u8][level u8][dtype u8][apron u8][tx u32][ty u32][w u16][h u16][len u32]`
 * and `len` payload bytes. Payloads are copied, so they need no alignment.
 */
export function decodeTiles(buf: ArrayBuffer): TileBatch {
	const view = new DataView(buf);
	const tiles: Tile[] = [];
	const newIndices: [number, number][] = [];
	let off = 0;
	const bad = (why: string) => new EditorError('Invalid', `bad tile batch at byte ${off}: ${why}`);
	while (off < buf.byteLength) {
		if (off + HEADER_BYTES > buf.byteLength) throw bad('truncated header');
		const layer = view.getUint8(off);
		const level = view.getUint8(off + 1);
		const dtype = view.getUint8(off + 2);
		const apron = view.getUint8(off + 3);
		const tx = view.getUint32(off + 4, true);
		const ty = view.getUint32(off + 8, true);
		const w = view.getUint16(off + 12, true);
		const h = view.getUint16(off + 14, true);
		const len = view.getUint32(off + 16, true);
		const start = off + HEADER_BYTES;
		if (start + len > buf.byteLength) throw bad('truncated payload');
		const payload = buf.slice(start, start + len);

		if (layer === LAYER_INDEX_PAIRS) {
			if (len % 8 !== 0) throw bad('index pairs are not whole');
			const pairs = new Uint32Array(payload);
			for (let i = 0; i < pairs.length; i += 2) newIndices.push([pairs[i], pairs[i + 1]]);
		} else {
			const values = (w + 2 * apron) * (h + 2 * apron);
			let data: Tile['data'];
			if (dtype === DTYPE_U16) data = new Uint16Array(payload);
			else if (dtype === DTYPE_F32) data = new Float32Array(payload);
			else if (dtype === DTYPE_U32) data = new Uint32Array(payload);
			else throw bad(`unknown dtype ${dtype}`);
			if (data.length !== values) throw bad(`expected ${values} values, got ${data.length}`);
			tiles.push({ layer, level, tx, ty, w, h, apron: apron ? 1 : 0, data });
		}
		off = start + len;
	}
	return { tiles, newIndices };
}

/** An edit the Rust core applies (`editor_edit`): `ops.rs` `EditOp`. */
export type EditOp =
	/** Set every pixel of these cells to 0. */
	| { op: 'delete'; ids: number[] }
	/** Relabel these cells to the smallest of the ids; fewer than 2 ids is a no-op. */
	| { op: 'merge'; ids: number[] }
	/** A new cell (`max_id + 1`) on the background pixels of a polygon. Points `[x, y]`, pixel centres at whole numbers. */
	| { op: 'add_polygon'; points: [number, number][] }
	/**
	 * One segment of a brush or eraser stroke; segments with one `stroke_id`
	 * are one undo entry until `editor_end_stroke`. `label`: the cell painted
	 * (erase: the only cell erased); null lets Rust choose.
	 */
	| {
			op: 'brush';
			stroke_id: number;
			points: [number, number][];
			radius: number;
			label: number | null;
			erase: boolean;
			overwrite: boolean;
	  }
	/** Cut the cells the polyline separates. */
	| { op: 'split'; points: [number, number][] }
	/** Grow or shrink these cells by one pixel. */
	| { op: 'grow'; ids: number[] }
	| { op: 'shrink'; ids: number[] }
	/** The wand: a new cell from the region around pixel (x, y) on a channel. */
	| { op: 'flood_add'; x: number; y: number; threshold: number; channel: number };

/** The JSON part of an edit result (`ops.rs` `EditMeta`). */
export interface EditMeta {
	/** 0 when nothing changed (an empty undo or redo, a no-op edit). */
	edit_id: number;
	/** What was done or undone ("Delete cell 12"); empty when nothing changed. */
	label: string;
	/** Cells whose area or bbox changed, with their display index. */
	changed: CellStat[];
	/** Ids no longer in the mask. */
	removed: number[];
	/** `(dense index, id)` pairs first assigned by this result. */
	new_indices: [number, number][];
	max_id: number;
	/** The store holds edits the mask file does not. */
	dirty: boolean;
	/** Coarser label tiles `[level, tx, ty]` whose samples changed: drop and refetch them. */
	coarse_invalid: [number, number, number][];
	/** Why nothing changed, for the person; null when something did. */
	message: string | null;
	/**
	 * The edit changed too much for patches (a whole-image menu operation):
	 * there are none, and the labels are refetched. Absent when false.
	 */
	resync?: boolean;
}

/** A Mask-menu operation, run on the whole mask by the engine (`mod.rs` `MenuOp`). */
export type MenuOpKind = 'dilate' | 'erode' | 'smooth' | 'fill_holes' | 'clean_small';

export interface MenuOp {
	op: MenuOpKind;
	/** The cells to act on; empty or absent: every cell. */
	cell_ids?: number[];
	/** Dilate and erode: pixels, 1 to 100. */
	iterations?: number;
	/** Smooth: strength in whole pixels (at least 1, at most 20). */
	sigma?: number;
	/** Fill holes: only holes up to this many pixels; absent: every hole. */
	max_hole_size?: number | null;
	/** Remove small cells: the area below which a cell goes. */
	min_size?: number;
}

/**
 * A changed rectangle of a level-0 label tile: `[x, x + w) × [y, y + h)` in
 * the tile's apron coordinates ((0, 0) is the apron corner, (1, 1) the
 * tile's first own pixel), and the dense indices now there, row-major.
 */
export interface LabelPatch {
	tx: number;
	ty: number;
	x: number;
	y: number;
	w: number;
	h: number;
	data: Uint32Array;
}

export interface EditResult {
	meta: EditMeta;
	patches: LabelPatch[];
}

/**
 * Decode an edit result (`protocol.rs` `encode_edit_result`):
 * `[json_len u32][json]`, then patches to the end, each
 * `[tx u32][ty u32][x u16][y u16][w u16][h u16][w·h × u32]`, little-endian.
 */
export function decodeEditResult(buf: ArrayBuffer): EditResult {
	const view = new DataView(buf);
	let off = 0;
	const bad = (why: string) => new EditorError('Invalid', `bad edit result at byte ${off}: ${why}`);
	if (buf.byteLength < 4) throw bad('truncated header');
	const len = view.getUint32(0, true);
	if (4 + len > buf.byteLength) throw bad('truncated JSON');
	const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, len))) as EditMeta;
	off = 4 + len;
	const patches: LabelPatch[] = [];
	while (off < buf.byteLength) {
		if (off + 16 > buf.byteLength) throw bad('truncated patch header');
		const w = view.getUint16(off + 12, true);
		const h = view.getUint16(off + 14, true);
		const start = off + 16;
		const bytes = w * h * 4;
		if (start + bytes > buf.byteLength) throw bad('truncated patch');
		patches.push({
			tx: view.getUint32(off, true),
			ty: view.getUint32(off + 4, true),
			x: view.getUint16(off + 8, true),
			y: view.getUint16(off + 10, true),
			w,
			h,
			// Copied, so the patch needs no alignment.
			data: new Uint32Array(buf.slice(start, start + bytes))
		});
		off = start + bytes;
	}
	return { meta, patches };
}

/**
 * What an edit's level-0 patches change in the coarser label tile
 * `(level, ctx, cty)` (`level` ≥ 1), as patches of that tile in its apron
 * coordinates. Level n's pixel (x, y) is level 0's pixel (x·2ⁿ, y·2ⁿ)
 * (`labels.rs`), so the new values are in the patches already and the tile
 * needs no refetch. Only each patch's own-tile pixels are read: its apron
 * part repeats a neighbour's own pixels, which that neighbour's patch has.
 */
export function coarsePatches(
	patches: readonly LabelPatch[],
	level: number,
	ctx: number,
	cty: number,
	imgW: number,
	imgH: number,
	tile: number
): LabelPatch[] {
	const s = 2 ** level;
	const lw = Math.ceil(imgW / s);
	const lh = Math.ceil(imgH / s);
	const [cw, ch] = [Math.min(tile, lw - ctx * tile), Math.min(tile, lh - cty * tile)];
	if (cw <= 0 || ch <= 0) return [];
	// The coarse tile's apron grid, in level-n pixels, within the level.
	const [ex0, ex1] = [Math.max(ctx * tile - 1, 0), Math.min(ctx * tile + cw + 1, lw)];
	const [ey0, ey1] = [Math.max(cty * tile - 1, 0), Math.min(cty * tile + ch + 1, lh)];
	const out: LabelPatch[] = [];
	for (const p of patches) {
		const [w0, h0] = [Math.min(tile, imgW - p.tx * tile), Math.min(tile, imgH - p.ty * tile)];
		// The patch's own-tile part, in level-0 image pixels [gx0, gx1) × [gy0, gy1).
		const [ox, oy] = [p.tx * tile - 1, p.ty * tile - 1]; // image pixel of apron (0, 0)
		const gx0 = ox + Math.max(p.x, 1);
		const gx1 = ox + Math.min(p.x + p.w, w0 + 1);
		const gy0 = oy + Math.max(p.y, 1);
		const gy1 = oy + Math.min(p.y + p.h, h0 + 1);
		if (gx0 >= gx1 || gy0 >= gy1) continue;
		// Level-n pixels sampling inside it, within the coarse tile's apron grid.
		const x0 = Math.max(Math.ceil(gx0 / s), ex0);
		const x1 = Math.min(Math.ceil(gx1 / s), ex1);
		const y0 = Math.max(Math.ceil(gy0 / s), ey0);
		const y1 = Math.min(Math.ceil(gy1 / s), ey1);
		if (x0 >= x1 || y0 >= y1) continue;
		const data = new Uint32Array((x1 - x0) * (y1 - y0));
		let k = 0;
		for (let y = y0; y < y1; y++) {
			const row = (y * s - oy - p.y) * p.w - ox - p.x;
			for (let x = x0; x < x1; x++) data[k++] = p.data[row + x * s];
		}
		out.push({ tx: ctx, ty: cty, x: x0 - ctx * tile + 1, y: y0 - cty * tile + 1, w: x1 - x0, h: y1 - y0, data });
	}
	return out;
}

/** Write a patch into a cached level-0 label tile (which has a 1-pixel apron). */
export function patchTile(t: Tile, p: LabelPatch): void {
	const stride = t.w + 2;
	for (let j = 0; j < p.h; j++) {
		t.data.set(p.data.subarray(j * p.w, (j + 1) * p.w), (p.y + j) * stride + p.x);
	}
}
