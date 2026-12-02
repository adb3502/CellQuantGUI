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

/** Payload of the `editor://cells` event. */
export interface CellsEvent {
	handle: number;
	ready: boolean;
	max_id: number;
	error: EditorErrorInfo | null;
}

export interface MemStats {
	label_bytes: number;
	dirty_bytes: number;
	cap_bytes: number;
	open_stores: number;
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
