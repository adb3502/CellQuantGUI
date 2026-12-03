import { describe, expect, it, vi } from 'vitest';
import type { EditOp } from './protocol';
import { actionFor } from './keys';
import { BRUSH_MAX, BRUSH_MIN, createToolController, resizeBrush, type ToolDeps, type ToolPointer, type ToolPreview } from './tools';

/** A pointer at image point `[x, y]` (screen = image, for the slop and double-click tests). */
const at = (x: number, y: number, time = 0, altKey = false): ToolPointer => ({ point: [x, y], screen: [x, y], altKey, time });

/** Deps whose `run` resolves only when the test says so. */
function deps(over: Partial<ToolDeps> = {}) {
	const ops: EditOp[] = [];
	const ended: number[] = [];
	const previews: ToolPreview[] = [];
	const pending: (() => void)[] = [];
	let radius = 5;
	const d: ToolDeps = {
		run: vi.fn((op: EditOp) => {
			ops.push(op);
			return new Promise<void>((resolve) => pending.push(resolve));
		}),
		endStroke: vi.fn(async (id: number) => {
			ended.push(id);
		}),
		selection: () => [],
		radius: () => radius,
		setRadius: (r: number) => {
			radius = r;
		},
		wandChannel: () => 0,
		preview: (p) => previews.push(p),
		...over
	};
	/** Let the oldest request finish, and its follow-ups start. */
	const finish = async () => {
		pending.shift()?.();
		await new Promise((r) => setTimeout(r, 0));
	};
	return { d, ops, ended, previews, finish, pending };
}

const key = (k: string, init: KeyboardEventInit = {}) => new KeyboardEvent('keydown', { key: k, ...init });

describe('tools', () => {
	it('polygon closes on Enter and cancels on Esc', async () => {
		const { d, ops, previews } = deps();
		const draw = createToolController('draw', d);
		for (const [i, p] of [[10, 10], [60, 12], [40, 50]].entries()) {
			draw.down(at(p[0], p[1], i * 1000));
			draw.up(at(p[0], p[1], i * 1000 + 50));
		}
		draw.move(at(30, 30, 3000));
		expect(previews.at(-1)).toEqual({ kind: 'polygon', points: [[10, 10], [60, 12], [40, 50]], cursor: [30, 30] });
		expect(ops).toEqual([]);
		expect(draw.key(key('Enter'))).toBe(true);
		expect(ops).toEqual([{ op: 'add_polygon', points: [[10, 10], [60, 12], [40, 50]] }]);
		expect(previews.at(-1)).toBeNull();

		// Esc drops what was clicked; with nothing in progress it is not the tool's key.
		draw.down(at(100, 100, 9000));
		draw.up(at(100, 100, 9050));
		draw.down(at(150, 100, 10000));
		draw.up(at(150, 100, 10050));
		expect(draw.key(key('Escape'))).toBe(true);
		expect(previews.at(-1)).toBeNull();
		expect(draw.key(key('Enter'))).toBe(false);
		expect(draw.key(key('Escape'))).toBe(false);
		expect(ops).toHaveLength(1);
	});

	it('a double-click closes the polygon; a drag draws it freehand and closes on release', () => {
		const { d, ops } = deps();
		const draw = createToolController('draw', d);
		draw.down(at(10, 10, 0));
		draw.up(at(10, 10, 40));
		draw.down(at(60, 10, 1000));
		draw.up(at(60, 10, 1040));
		draw.down(at(60, 60, 2000));
		draw.up(at(60, 60, 2040));
		draw.down(at(60, 60, 2200)); // the second click of a double-click: closes, adds nothing
		draw.up(at(60, 60, 2240));
		expect(ops).toEqual([{ op: 'add_polygon', points: [[10, 10], [60, 10], [60, 60]] }]);

		draw.down(at(0, 0, 5000));
		for (let i = 1; i <= 20; i++) draw.move(at(i * 3, (i * i) / 5, 5000 + i * 10));
		draw.up(at(60, 80, 5300));
		expect(ops).toHaveLength(2);
		const freehand = ops[1] as { op: 'add_polygon'; points: [number, number][] };
		expect(freehand.op).toBe('add_polygon');
		expect(freehand.points.length).toBeGreaterThan(10);
		expect(freehand.points[0]).toEqual([0, 0]);
	});

	it('one drag is one stroke id and ends the stroke on pointerup', async () => {
		const { d, ops, ended, finish } = deps();
		const brush = createToolController('brush', d);
		brush.down(at(10, 10, 0));
		for (let i = 1; i <= 5; i++) brush.move(at(10 + i * 4, 10, i * 16));
		brush.up(at(40, 10, 200));
		for (let i = 0; i < 10; i++) await finish();
		expect(ops.length).toBeGreaterThan(0);
		const strokes = new Set(ops.map((o) => (o as { stroke_id: number }).stroke_id));
		expect(strokes.size).toBe(1);
		expect(ended).toEqual([...strokes]);
		// Every segment starts where the one before ended: the stroke is continuous.
		const segs = ops as Extract<EditOp, { op: 'brush' }>[];
		for (let i = 1; i < segs.length; i++) expect(segs[i].points[0]).toEqual(segs[i - 1].points.at(-1));
		expect(segs[0].points[0]).toEqual([10, 10]);
		expect(segs.at(-1)!.points.at(-1)).toEqual([40, 10]);

		// The next drag is a new stroke.
		brush.down(at(100, 100, 1000));
		brush.up(at(100, 100, 1010));
		for (let i = 0; i < 4; i++) await finish();
		const next = (ops.at(-1) as { stroke_id: number }).stroke_id;
		expect(strokes.has(next)).toBe(false);
		expect(ended).toEqual([...strokes, next]);
	});

	it('moves made while a segment is in flight are merged: never more than one request in flight', async () => {
		const { d, ops, ended, finish, pending } = deps();
		const brush = createToolController('brush', d);
		brush.down(at(0, 0, 0));
		expect(ops).toHaveLength(1); // the first point is painted at once
		for (let i = 1; i <= 30; i++) brush.move(at(i * 2, 0, i * 4));
		expect(ops).toHaveLength(1);
		expect(pending).toHaveLength(1);
		await finish();
		expect(ops).toHaveLength(2);
		expect((ops[1] as Extract<EditOp, { op: 'brush' }>).points).toHaveLength(31); // [last sent, ...30 moves]
		brush.up(at(70, 0, 200));
		expect(ended).toEqual([]); // not before its segments are done
		await finish();
		await finish();
		expect(ops).toHaveLength(3);
		expect(ended).toHaveLength(1);
		await brush.idle();
	});

	it('the brush paints the single selected cell, Alt overwrites, the eraser erases', async () => {
		const one = deps({ selection: () => [7] });
		const brush = createToolController('brush', one.d);
		brush.down(at(1, 1, 0, true));
		expect(one.ops[0]).toEqual({ op: 'brush', stroke_id: expect.any(Number), points: [[1, 1]], radius: 5, label: 7, erase: false, overwrite: true });

		const two = deps({ selection: () => [7, 9] });
		createToolController('erase', two.d).down(at(1, 1, 0));
		expect(two.ops[0]).toMatchObject({ op: 'brush', label: null, erase: true, overwrite: false });
	});

	it('split sends the dragged line; the wand sends the clicked pixel with the default threshold', () => {
		const { d, ops, previews } = deps({ wandChannel: () => 2 });
		const split = createToolController('split', d);
		split.down(at(5, 5, 0));
		split.move(at(20, 6, 10));
		expect(previews.at(-1)).toEqual({ kind: 'line', points: [[5, 5], [20, 6]] });
		split.move(at(40, 8, 20));
		split.up(at(40, 8, 30));
		expect(ops).toEqual([{ op: 'split', points: [[5, 5], [20, 6], [40, 8]] }]);
		split.down(at(5, 5, 100));
		split.up(at(5, 5, 110)); // a click is not a line
		expect(ops).toHaveLength(1);
		split.down(at(5, 5, 200));
		split.move(at(40, 8, 210));
		expect(split.key(key('Escape'))).toBe(true);
		split.up(at(40, 8, 220));
		expect(ops).toHaveLength(1);

		const wand = createToolController('wand', d);
		wand.down(at(12.2, 30.7, 0)); // pixel centres are at whole coordinates
		expect(ops[1]).toEqual({ op: 'flood_add', x: 12, y: 31, threshold: 0.3, channel: 2 });
		wand.down(at(-3, 30, 10)); // outside: nothing
		expect(ops).toHaveLength(2);
	});

	it('[ and ] resize the brush; PgDn is image navigation while brushing', () => {
		const ctx = (tool: 'brush' | 'erase' | 'select') => ({ tool, typing: false });
		expect(actionFor(key('['), ctx('brush'))).toBe('brush-smaller');
		expect(actionFor(key(']'), ctx('brush'))).toBe('brush-larger');
		expect(actionFor(key(']'), ctx('erase'))).toBe('brush-larger');
		expect(actionFor(key('PageDown'), ctx('brush'))).toBe('next-image');
		expect(actionFor(key('PageUp'), ctx('erase'))).toBe('prev-image');
		expect(actionFor(key('PageDown'), ctx('select'))).toBeNull();
		expect(actionFor(key(']'), ctx('select'))).not.toBe('brush-larger');
		expect(resizeBrush(5, 1)).toBe(6);
		expect(resizeBrush(5, -1)).toBe(4);
		expect(resizeBrush(BRUSH_MIN, -1)).toBe(BRUSH_MIN);
		expect(resizeBrush(BRUSH_MAX, 1)).toBe(BRUSH_MAX);
		expect(resizeBrush(7.4, 1)).toBe(8);
	});

	it('B, E, D, S and W pick the tools; + and = grow, - shrinks', () => {
		const ctx = { tool: 'select' as const, typing: false };
		const cases: [KeyboardEventInit, string][] = [
			[{ key: 'b', code: 'KeyB' }, 'tool-brush'],
			[{ key: 'e', code: 'KeyE' }, 'tool-erase'],
			[{ key: 'd', code: 'KeyD' }, 'tool-draw'],
			[{ key: 's', code: 'KeyS' }, 'tool-split'],
			[{ key: 'W', code: 'KeyW' }, 'tool-wand'],
			[{ key: '+', code: 'Equal', shiftKey: true }, 'grow'],
			[{ key: '=', code: 'Equal' }, 'grow'],
			[{ key: '-', code: 'Minus' }, 'shrink']
		];
		for (const [init, action] of cases) {
			expect(actionFor(new KeyboardEvent('keydown', init), ctx), JSON.stringify(init)).toBe(action);
		}
		expect(actionFor(new KeyboardEvent('keydown', { key: 's', code: 'KeyS', ctrlKey: true }), ctx)).toBe('save');
	});
});

describe('brush stroke exits (fix round)', () => {
	it('Alt is read from each event: the segment sent carries the latest', async () => {
		const { d, ops, finish } = deps();
		const brush = createToolController('brush', d);
		brush.down(at(10, 10, 0, false));
		brush.move(at(20, 10, 1, true));
		await finish();
		expect(ops.map((o) => (o as { overwrite: boolean }).overwrite)).toEqual([false, true]);
		brush.move(at(30, 10, 2, false));
		await finish();
		expect((ops.at(-1) as { overwrite: boolean }).overwrite).toBe(false);
	});

	it('cancel, up and a new press end each stroke exactly once, after its last segment', async () => {
		const { d, ended, finish, pending } = deps();
		const brush = createToolController('brush', d);
		brush.down(at(10, 10));
		brush.cancel();
		brush.cancel();
		brush.up(at(11, 10));
		expect(ended).toEqual([]); // its segment is still running
		await finish();
		expect(ended).toHaveLength(1);
		brush.down(at(50, 50));
		brush.down(at(60, 60)); // a press while one is open closes the open one
		while (pending.length) await finish();
		brush.up(at(60, 60));
		while (pending.length) await finish();
		expect(ended).toHaveLength(3);
		expect(new Set(ended).size).toBe(3);
	});

	it('a stroke end that fails is passed on, and idle() returns for an open stroke', async () => {
		const failed = vi.fn();
		const { d, finish } = deps({ endStroke: vi.fn(async () => Promise.reject({ kind: 'Io', message: 'disk' })), failed });
		const brush = createToolController('brush', d);
		brush.down(at(10, 10));
		await finish();
		// An open stroke with nothing in flight: idle resolves (no busy loop).
		const raced = await Promise.race([brush.idle().then(() => 'idle'), new Promise((r) => setTimeout(() => r('stuck'), 200))]);
		expect(raced).toBe('idle');
		brush.up(at(10, 10));
		await new Promise((r) => setTimeout(r, 0));
		expect(failed).toHaveBeenCalledWith({ kind: 'Io', message: 'disk' });
	});
});
