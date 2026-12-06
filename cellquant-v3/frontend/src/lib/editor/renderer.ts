/**
 * Draws the open image with WebGL2: one texture per 512×512 tile (channels
 * `R16UI` / `R32F`, labels `R32UI` dense indices with a 1-pixel apron), a
 * per-index state texture (`RGBA8UI`: colour and flags), and one fragment
 * shader that composites them. See `shaders.ts`.
 */
import type { DisplaySettings } from './display';
import { MAX_VISIBLE_CHANNELS } from './display';
import { patchTile, type LabelPatch, type OpenInfo, type Tile } from './protocol';
import { fragmentShader, STATE_WIDTH, VERTEX_SHADER, type ChannelKind } from './shaders';
import { tileKey } from './tilecache';
import { levelFor, visibleTiles, type Viewport } from './viewport';

/** Per-index flag bits, the state texture's alpha. The shader reads only these. */
export const FLAG_SELECTED = 1;
export const FLAG_FLAGGED = 2;
export const FLAG_DIMMED = 4;
/** Drawn as background: a cell whose delete is on its way to Rust (shown gone in the frame of the key press). */
export const FLAG_HIDDEN = 8;

/**
 * Tile bytes one frame may upload to the GPU (at least one tile always goes).
 * A zoom across a pyramid level can make dozens of tiles visible at once; the
 * rest wait for the next frames, and the coarser level already on the GPU is
 * drawn in their place meanwhile. Measured at 16k: 3.5 MB in one frame cost
 * under 3 ms of draw time, so this is a bound, not the fix for the dropped
 * frames there (those were the tile IPC: see EditorCanvas `BATCH`).
 */
export const UPLOAD_BUDGET_BYTES = 4 * 1024 * 1024;

/** GPU memory for tile textures before the least recently drawn are dropped. */
export const GPU_TEXTURE_CAP_BYTES = 384 * 1024 * 1024;

export const NO_WEBGL2 = 'This view needs WebGL2';

const BACKGROUND = [0.07, 0.07, 0.08];

/** Texture units: channels 0–5, labels 6, state 7, uploads 8. */
const LABEL_UNIT = MAX_VISIBLE_CHANNELS;
const STATE_UNIT = MAX_VISIBLE_CHANNELS + 1;
const SCRATCH_UNIT = MAX_VISIBLE_CHANNELS + 2;

interface GpuTile {
	tex: WebGLTexture;
	bytes: number;
	used: number;
}

interface Placed {
	tex: WebGLTexture;
	level: number;
	tx: number;
	ty: number;
}

type Uniforms = Record<string, WebGLUniformLocation | null>;

interface Program {
	program: WebGLProgram;
	u: Uniforms;
}

/** Where tiles the GPU dropped can be found again without IPC (the CPU tile cache). */
export type TileSource = (key: string) => Tile | undefined;

export class EditorRenderer {
	/** False when the webview has no WebGL2; every call is then a no-op. */
	readonly supported: boolean;
	/** Whether the last frame drew every visible layer from tiles of the target level. */
	lastDrawComplete = false;
	/** Whether the last frame drew every visible layer everywhere, from tiles of any level. */
	lastDrawCovered = false;
	/** The last draw left tiles it could have drawn un-uploaded (the frame's budget ran out): draw again. */
	uploadsDeferred = false;
	/** Tile bytes the last draw uploaded (perf marks). */
	lastUploadBytes = 0;
	private uploadBudget = UPLOAD_BUDGET_BYTES;

	private gl: WebGL2RenderingContext | null;
	private info: OpenInfo | null = null;
	private display: DisplaySettings | null = null;
	private hover = 0;
	private tiles = new Map<string, GpuTile>();
	private gpuBytes = 0;
	private frame = 0;
	private lastViewport: Viewport | null = null;
	private source: TileSource = () => undefined;
	private programs = new Map<string, Program>();
	private quad: WebGLVertexArrayObject | null = null;
	private quadBuf: WebGLBuffer | null = null;
	private dummyU: WebGLTexture | null = null;
	private dummyF: WebGLTexture | null = null;
	private stateTex: WebGLTexture | null = null;
	private stateRows = 0;
	private stateCpu = new Uint8Array(0);
	private stateDirty: [number, number] | null = null;
	private stateRealloc = false;
	/** The context is lost (GPU reset, driver update, software-rendering drop) until restored. */
	private lost = false;
	private restored: () => void = () => {};
	private readonly onLost = (e: Event) => {
		// Without preventDefault the browser never restores the context.
		e.preventDefault();
		this.lost = true;
	};
	private readonly onRestored = () => this.recreate();

	constructor(private readonly canvas: HTMLCanvasElement) {
		this.gl = canvas.getContext('webgl2', {
			antialias: false,
			alpha: false,
			depth: false,
			stencil: false,
			premultipliedAlpha: false,
			preserveDrawingBuffer: false
		});
		this.supported = this.gl !== null;
		if (!this.gl) return;
		canvas.addEventListener('webglcontextlost', this.onLost);
		canvas.addEventListener('webglcontextrestored', this.onRestored);
		this.init();
		this.resetState();
	}

	/** Called after a lost context is restored and rebuilt; the caller redraws. */
	onContextRestored(cb: () => void): void {
		this.restored = cb;
	}

	get contextLost(): boolean {
		return this.lost;
	}

	/** The GL objects that do not depend on the image: the quad and the placeholder textures. */
	private init(): void {
		const gl = this.gl!;
		gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

		this.quad = gl.createVertexArray();
		gl.bindVertexArray(this.quad);
		this.quadBuf = gl.createBuffer();
		gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
		gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
		gl.enableVertexAttribArray(0);
		gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
		gl.bindVertexArray(null);

		this.dummyU = this.texture(gl.R16UI, 1, 1, gl.RED_INTEGER, gl.UNSIGNED_SHORT, new Uint16Array(1));
		this.dummyF = this.texture(gl.R32F, 1, 1, gl.RED, gl.FLOAT, new Float32Array(1));
	}

	/**
	 * After a context restore every GL object is gone: forget them, build the
	 * fixed ones again, and re-upload the state texture from its CPU copy. Tiles
	 * come back from the tile source as frames need them.
	 */
	private recreate(): void {
		if (!this.gl) return;
		this.tiles.clear();
		this.gpuBytes = 0;
		this.programs.clear();
		this.quad = this.quadBuf = this.dummyU = this.dummyF = this.dummyLabelTex = this.stateTex = null;
		this.stateRealloc = true;
		this.stateDirty = null;
		this.lost = false;
		this.init();
		this.restored();
	}

	/** The context, when it can be drawn with. */
	private live(): WebGL2RenderingContext | null {
		return this.gl && !this.lost ? this.gl : null;
	}

	/** The GPU's own name, for diagnostics (SwiftShader under remote desktop). */
	rendererName(): string {
		const gl = this.gl;
		if (!gl) return 'none';
		const ext = gl.getExtension('WEBGL_debug_renderer_info');
		return String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
	}

	setTileSource(source: TileSource): void {
		this.source = source;
	}

	/** A new image (or none): every tile, index state and display setting of the previous one is dropped. */
	setImage(info: OpenInfo | null): void {
		this.info = info;
		this.display = null;
		this.hover = 0;
		this.dropTiles();
		this.resetState();
	}

	/** Upload a tile (replacing one with the same key). */
	upload(t: Tile): void {
		const gl = this.live();
		if (!gl) return;
		const key = tileKey(t.layer, t.level, t.tx, t.ty);
		this.drop(key);
		const w = t.w + 2 * t.apron;
		const h = t.h + 2 * t.apron;
		let tex: WebGLTexture | null;
		if (t.data instanceof Uint32Array) tex = this.texture(gl.R32UI, w, h, gl.RED_INTEGER, gl.UNSIGNED_INT, t.data);
		else if (t.data instanceof Uint16Array) tex = this.texture(gl.R16UI, w, h, gl.RED_INTEGER, gl.UNSIGNED_SHORT, t.data);
		else tex = this.texture(gl.R32F, w, h, gl.RED, gl.FLOAT, t.data);
		if (!tex) return;
		this.tiles.set(key, { tex, bytes: t.data.byteLength, used: this.frame });
		this.gpuBytes += t.data.byteLength;
		this.evict();
	}

	/**
	 * Write an edit's patch into level-0 label tile (tx, ty): its CPU copy
	 * (which picking reads, and a restored context is redrawn from) and its
	 * texture, when uploaded. A tile held in neither is fetched later with the
	 * edit already in it.
	 */
	patch(p: LabelPatch): void {
		this.patchLevel(0, p);
	}

	/** {@link patch} for label tile (tx, ty) of `level` (a coarser one: see `coarsePatches`). */
	patchLevel(level: number, p: LabelPatch): void {
		const key = tileKey(0, level, p.tx, p.ty);
		const cpu = this.source(key);
		if (cpu) patchTile(cpu, p);
		const gl = this.live();
		const gpu = this.tiles.get(key);
		if (!gl || !gpu) return;
		gl.activeTexture(gl.TEXTURE0 + SCRATCH_UNIT);
		gl.bindTexture(gl.TEXTURE_2D, gpu.tex);
		gl.texSubImage2D(gl.TEXTURE_2D, 0, p.x, p.y, p.w, p.h, gl.RED_INTEGER, gl.UNSIGNED_INT, p.data);
	}

	/** Drop every label texture (they are fetched again as frames need them). */
	dropLabels(): void {
		for (const key of [...this.tiles.keys()]) if (key.startsWith('0:')) this.drop(key);
	}

	/** Drop one tile's texture, if uploaded. */
	forget(key: string): void {
		this.drop(key);
	}

	has(key: string): boolean {
		return this.tiles.has(key);
	}

	/** Colour (RGB) and flags (A) for each dense index in `indices`, 4 bytes each. */
	setIndexState(indices: Uint32Array, rgbaFlags: Uint8Array): void {
		if (!this.gl || !indices.length) return;
		let max = 0;
		for (const i of indices) max = Math.max(max, i);
		const rows = Math.floor(max / STATE_WIDTH) + 1;
		if (rows > this.stateRows) {
			const grown = new Uint8Array(STATE_WIDTH * rows * 4);
			grown.set(this.stateCpu);
			this.stateCpu = grown;
			this.stateRows = rows;
			this.stateRealloc = true;
		}
		let r0 = Infinity;
		let r1 = -1;
		for (let k = 0; k < indices.length; k++) {
			const i = indices[k];
			this.stateCpu.set(rgbaFlags.subarray(k * 4, k * 4 + 4), i * 4);
			const row = Math.floor(i / STATE_WIDTH);
			r0 = Math.min(r0, row);
			r1 = Math.max(r1, row);
		}
		const d = this.stateDirty;
		this.stateDirty = d ? [Math.min(d[0], r0), Math.max(d[1], r1)] : [r0, r1];
	}

	setDisplay(d: DisplaySettings): void {
		this.display = d;
	}

	/** The dense index under the pointer (0 for none). */
	setHover(index: number): void {
		this.hover = index;
	}

	draw(v: Viewport): void {
		const gl = this.live();
		this.lastViewport = v;
		this.lastDrawComplete = false;
		this.uploadsDeferred = false;
		this.uploadBudget = UPLOAD_BUDGET_BYTES;
		this.lastUploadBytes = 0;
		if (!gl) return;
		this.frame++;
		gl.viewport(0, 0, this.canvas.width, this.canvas.height);
		gl.clearColor(BACKGROUND[0], BACKGROUND[1], BACKGROUND[2], 1);
		gl.clear(gl.COLOR_BUFFER_BIT);
		const info = this.info;
		const display = this.display;
		if (!info || !display || v.width <= 0 || v.height <= 0) return;
		this.flushState();

		const visible = display.channels
			.map((c, i) => ({ c, i }))
			.filter(({ c }) => c.visible)
			.slice(0, MAX_VISIBLE_CHANNELS);
		const kinds: ChannelKind[] = visible.map(({ i }) => info.channels[i].dtype);
		const prog = this.program(kinds);
		if (!prog) return;
		const { u } = prog;
		gl.useProgram(prog.program);
		gl.bindVertexArray(this.quad);
		gl.uniform3f(u.u_view, v.cx, v.cy, v.zoom);
		gl.uniform2f(u.u_size, v.width, v.height);
		gl.uniform1f(u.u_zoom, v.zoom);
		const mode = !display.showMasks ? 0 : display.maskMode === 'fill' ? 1 : display.maskMode === 'outline' ? 2 : 3;
		gl.uniform1i(u.u_mode, mode);
		gl.uniform1f(u.u_fillAlpha, display.fillAlpha);
		gl.uniform1ui(u.u_hover, this.hover);
		visible.forEach(({ c }, k) => {
			gl.uniform2f(u[`u_chRange${k}`], c.min, c.max);
			gl.uniform3f(u[`u_chColor${k}`], c.color[0] / 255, c.color[1] / 255, c.color[2] / 255);
			gl.uniform1i(u[`u_ch${k}`], k);
		});
		gl.uniform1i(u.u_labels, LABEL_UNIT);
		gl.uniform1i(u.u_state, STATE_UNIT);
		gl.activeTexture(gl.TEXTURE0 + STATE_UNIT);
		gl.bindTexture(gl.TEXTURE_2D, this.stateTex);

		const T = info.tile;
		const level = levelFor(v.zoom, info.levels);
		const span = T * 2 ** level;
		let complete = true;
		let covered = true;
		for (const q of visibleTiles(v, info.width, info.height, T, level, 0)) {
			const x0 = q.tx * span;
			const y0 = q.ty * span;
			gl.uniform4f(u.u_rect, x0, y0, Math.min(info.width, x0 + span), Math.min(info.height, y0 + span));

			visible.forEach(({ i }, k) => {
				const placed = this.find(1 + i, level, q.tx, q.ty);
				complete &&= placed?.level === level;
				covered &&= placed !== null;
				gl.activeTexture(gl.TEXTURE0 + k);
				if (placed) {
					gl.bindTexture(gl.TEXTURE_2D, placed.tex);
					this.geometry(u[`u_chGeo${k}`], placed);
					gl.uniform1f(u[`u_chOn${k}`], 1);
				} else {
					gl.bindTexture(gl.TEXTURE_2D, kinds[k] === 'u16' ? this.dummyU : this.dummyF);
					gl.uniform1f(u[`u_chOn${k}`], 0);
				}
			});

			const labels = this.find(0, level, q.tx, q.ty);
			complete &&= labels?.level === level;
			covered &&= labels !== null;
			gl.activeTexture(gl.TEXTURE0 + LABEL_UNIT);
			if (labels) {
				gl.bindTexture(gl.TEXTURE_2D, labels.tex);
				this.geometry(u.u_lbGeo, labels);
				gl.uniform1f(u.u_lbOn, 1);
			} else {
				gl.bindTexture(gl.TEXTURE_2D, this.dummyLabels());
				gl.uniform1f(u.u_lbOn, 0);
			}
			gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
		}
		gl.bindVertexArray(null);
		this.lastDrawComplete = complete;
		this.lastDrawCovered = covered;
	}

	/** Redraw the last view and read it back: RGBA, row 0 at the top. */
	capture(): { width: number; height: number; rgba: Uint8Array } {
		const gl = this.live();
		const width = this.canvas.width;
		const height = this.canvas.height;
		if (!gl || !this.lastViewport) return { width: 0, height: 0, rgba: new Uint8Array(0) };
		this.draw(this.lastViewport);
		const raw = new Uint8Array(width * height * 4);
		gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, raw);
		// readPixels starts at the bottom row.
		const rgba = new Uint8Array(raw.length);
		const stride = width * 4;
		for (let y = 0; y < height; y++) rgba.set(raw.subarray((height - 1 - y) * stride, (height - y) * stride), y * stride);
		return { width, height, rgba };
	}

	destroy(): void {
		const gl = this.gl;
		if (!gl) return;
		this.canvas.removeEventListener('webglcontextlost', this.onLost);
		this.canvas.removeEventListener('webglcontextrestored', this.onRestored);
		if (!this.lost) {
			this.dropTiles();
			for (const p of this.programs.values()) gl.deleteProgram(p.program);
			for (const t of [this.dummyU, this.dummyF, this.stateTex, this.dummyLabelTex]) if (t) gl.deleteTexture(t);
			gl.deleteBuffer(this.quadBuf);
			gl.deleteVertexArray(this.quad);
			gl.getExtension('WEBGL_lose_context')?.loseContext();
		}
		this.tiles.clear();
		this.programs.clear();
		this.gl = null;
	}

	// ── internals ─────────────────────────────────────────

	private dummyLabelTex: WebGLTexture | null = null;

	private dummyLabels(): WebGLTexture | null {
		const gl = this.gl!;
		this.dummyLabelTex ??= this.texture(gl.R32UI, 3, 3, gl.RED_INTEGER, gl.UNSIGNED_INT, new Uint32Array(9));
		return this.dummyLabelTex;
	}

	private geometry(loc: WebGLUniformLocation | null, p: Placed): void {
		const T = this.info!.tile;
		const scale = 2 ** p.level;
		this.gl!.uniform3f(loc, p.tx * T * scale, p.ty * T * scale, scale);
	}

	/** The tile of `layer` covering tile (tx, ty) of `level`: that tile, else the nearest coarser one. */
	private find(layer: number, level: number, tx: number, ty: number): Placed | null {
		const levels = this.info!.levels;
		for (let l = level; l < levels; l++) {
			const shift = l - level;
			const ltx = tx >> shift;
			const lty = ty >> shift;
			const key = tileKey(layer, l, ltx, lty);
			let gpu = this.tiles.get(key);
			if (!gpu) {
				const t = this.source(key);
				// Within the frame's upload budget, and at least one tile a frame (a tile larger than the
				// budget must still go up); the coarsest level always (else nothing is drawn).
				if (t && (t.data.byteLength <= this.uploadBudget || this.lastUploadBytes === 0 || l === levels - 1)) {
					this.uploadBudget -= t.data.byteLength;
					this.lastUploadBytes += t.data.byteLength;
					this.upload(t);
					gpu = this.tiles.get(key);
				} else if (t) {
					this.uploadsDeferred = true;
				}
			}
			if (gpu) {
				gpu.used = this.frame;
				return { tex: gpu.tex, level: l, tx: ltx, ty: lty };
			}
		}
		return null;
	}

	private texture(
		internal: number,
		w: number,
		h: number,
		format: number,
		type: number,
		data: ArrayBufferView
	): WebGLTexture | null {
		const gl = this.gl!;
		const tex = gl.createTexture();
		// Its own unit: an upload during a draw must not rebind a unit the draw has set up.
		gl.activeTexture(gl.TEXTURE0 + SCRATCH_UNIT);
		gl.bindTexture(gl.TEXTURE_2D, tex);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
		gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, data);
		return tex;
	}

	private drop(key: string): void {
		const t = this.tiles.get(key);
		if (!t) return;
		this.gl?.deleteTexture(t.tex);
		this.gpuBytes -= t.bytes;
		this.tiles.delete(key);
	}

	private dropTiles(): void {
		for (const key of [...this.tiles.keys()]) this.drop(key);
	}

	/** Over the cap: drop the least recently drawn tiles, never one drawn in this frame. */
	private evict(): void {
		if (this.gpuBytes <= GPU_TEXTURE_CAP_BYTES) return;
		const order = [...this.tiles.entries()].sort((a, b) => a[1].used - b[1].used);
		for (const [key, t] of order) {
			if (this.gpuBytes <= GPU_TEXTURE_CAP_BYTES || t.used >= this.frame) break;
			this.drop(key);
		}
	}

	private resetState(): void {
		this.stateRows = 1;
		this.stateCpu = new Uint8Array(STATE_WIDTH * 4);
		this.stateRealloc = true;
		this.stateDirty = null;
	}

	private flushState(): void {
		const gl = this.gl!;
		if (this.stateRealloc) {
			if (this.stateTex) gl.deleteTexture(this.stateTex);
			this.stateTex = this.texture(
				gl.RGBA8UI,
				STATE_WIDTH,
				this.stateRows,
				gl.RGBA_INTEGER,
				gl.UNSIGNED_BYTE,
				this.stateCpu
			);
			this.stateRealloc = false;
			this.stateDirty = null;
		} else if (this.stateDirty) {
			const [r0, r1] = this.stateDirty;
			gl.activeTexture(gl.TEXTURE0 + SCRATCH_UNIT);
			gl.bindTexture(gl.TEXTURE_2D, this.stateTex);
			gl.texSubImage2D(
				gl.TEXTURE_2D,
				0,
				0,
				r0,
				STATE_WIDTH,
				r1 - r0 + 1,
				gl.RGBA_INTEGER,
				gl.UNSIGNED_BYTE,
				this.stateCpu.subarray(r0 * STATE_WIDTH * 4, (r1 + 1) * STATE_WIDTH * 4)
			);
			this.stateDirty = null;
		}
	}

	private program(kinds: ChannelKind[]): Program | null {
		const key = kinds.join(',');
		const cached = this.programs.get(key);
		if (cached) return cached;
		const gl = this.gl!;
		const compile = (type: number, src: string) => {
			const s = gl.createShader(type)!;
			gl.shaderSource(s, src);
			gl.compileShader(s);
			if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
				throw new Error(`editor shader: ${gl.getShaderInfoLog(s)}`);
			}
			return s;
		};
		const program = gl.createProgram()!;
		const vs = compile(gl.VERTEX_SHADER, VERTEX_SHADER);
		const fs = compile(gl.FRAGMENT_SHADER, fragmentShader(kinds));
		gl.attachShader(program, vs);
		gl.attachShader(program, fs);
		gl.bindAttribLocation(program, 0, 'a_pos');
		gl.linkProgram(program);
		// Freed with the program.
		gl.deleteShader(vs);
		gl.deleteShader(fs);
		if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
			throw new Error(`editor shader: ${gl.getProgramInfoLog(program)}`);
		}
		const names = ['u_rect', 'u_view', 'u_size', 'u_zoom', 'u_labels', 'u_lbGeo', 'u_lbOn', 'u_state', 'u_mode', 'u_fillAlpha', 'u_hover'];
		kinds.forEach((_, k) => names.push(`u_ch${k}`, `u_chGeo${k}`, `u_chRange${k}`, `u_chColor${k}`, `u_chOn${k}`));
		const u: Uniforms = {};
		for (const n of names) u[n] = gl.getUniformLocation(program, n);
		const p = { program, u };
		this.programs.set(key, p);
		return p;
	}
}
