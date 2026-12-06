/** Switching the mask kind of the open image (Task 11): a `.svelte.test.ts` so the props can be reactive. */
import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo } from '$lib/editor/protocol';

const { patchSpy, dropLabelsSpy } = vi.hoisted(() => ({ patchSpy: vi.fn(), dropLabelsSpy: vi.fn() }));
const core = vi.hoisted(() => ({
	openImage: vi.fn(),
	fetchTiles: vi.fn(),
	getCells: vi.fn(),
	pickExact: vi.fn(),
	idsInRect: vi.fn(),
	closeImage: vi.fn(),
	memStats: vi.fn(),
	onCellsReady: vi.fn(),
	onPyramidProgress: vi.fn(),
	onJournalEvent: vi.fn(),
	edit: vi.fn(),
	undo: vi.fn(),
	redo: vi.fn(),
	runOp: vi.fn(),
	endStroke: vi.fn(),
	save: vi.fn(),
	onSaveEvent: vi.fn(async () => () => {})
}));
vi.mock('$lib/editor/core', () => core);

// jsdom has no WebGL: a renderer that draws nothing.
vi.mock('$lib/editor/renderer', async (original) => {
	const actual = await original<typeof import('$lib/editor/renderer')>();
	class FakeRenderer {
		supported = true;
		contextLost = false;
		lastDrawComplete = false;
		setTileSource() {}
		onContextRestored() {}
		setImage() {}
		setDisplay() {}
		setHover() {}
		setIndexState() {}
		upload() {}
		patch(p: unknown) {
			patchSpy(p);
		}
		has() {
			return false;
		}
		dropLabels() {
			dropLabelsSpy();
		}
		forget() {}
		draw() {}
		capture() {
			return { width: 0, height: 0, rgba: new Uint8Array(0) };
		}
		rendererName() {
			return 'fake';
		}
		destroy() {}
	}
	return { ...actual, EditorRenderer: FakeRenderer };
});

import EditorCanvas from './EditorCanvas.svelte';
import { editor } from '$lib/editor/state';
import { get } from 'svelte/store';

const info = (handle: number): OpenInfo => ({
	handle,
	width: 400,
	height: 300,
	tile: 512,
	levels: 1,
	channels: [{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20, ready_from: 0 }],
	editable: true,
	view_only_reason: null,
	available_kinds: ['cell'],
	kind: 'cell',
	preview: false,
	cells_ready: false,
	recovered_edits: 0,
	journal_notice: null
});

const settle = async () => {
	for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
	flushSync();
};

let target: HTMLElement;
const props = { sessionId: 's1', condition: 'cond A', baseName: 'img1' };

beforeEach(() => {
	for (const f of Object.values(core)) f.mockReset();
	patchSpy.mockReset();
	dropLabelsSpy.mockReset();
	core.fetchTiles.mockResolvedValue({ tiles: [], newIndices: [] });
	core.getCells.mockResolvedValue({ ready: false, max_id: 0, cells: [], error: null });
	core.closeImage.mockResolvedValue(undefined);
	// Navigation (Task 9): leaving an editable image saves it first (not awaited).
	core.save.mockResolvedValue(null);
	core.onCellsReady.mockResolvedValue(() => {});
	core.onPyramidProgress.mockResolvedValue(() => {});
	core.onJournalEvent.mockResolvedValue(() => {});
	vi.stubGlobal(
		'ResizeObserver',
		class {
			observe() {}
			disconnect() {}
		}
	);
	vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => setTimeout(() => cb(0), 0));
	// The canvas host is 400x300 CSS pixels at a device pixel ratio of 1.
	vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(400);
	vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(300);
	target = document.createElement('div');
	document.body.append(target);
});

afterEach(() => {
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
	target.remove();
});

describe('EditorCanvas kinds', () => {
	it('a new kind of the same image closes the old store and opens the same image in that kind', async () => {
		core.openImage.mockResolvedValueOnce(info(6)).mockResolvedValueOnce({ ...info(7), kind: 'nuclear' });
		const p = $state<{ sessionId: string; condition: string; baseName: string; kind: 'cell' | 'nuclear' }>({ ...props, kind: 'cell' });
		const app = mount(EditorCanvas, { target, props: p });
		await settle();
		p.kind = 'nuclear';
		await settle();
		expect(core.openImage.mock.calls.map((c) => c[0])).toEqual([
			{ session_id: 's1', condition: 'cond A', base_name: 'img1', kind: 'cell', preview: false },
			{ session_id: 's1', condition: 'cond A', base_name: 'img1', kind: 'nuclear', preview: false }
		]);
		// Closing the old store is what saves it (Rust saves a dirty store on close; its journal keeps the edits).
		expect(core.closeImage).toHaveBeenCalledWith(6);
		expect(get(editor).handle).toBe(7);
		expect(get(editor).info?.kind).toBe('nuclear');
		unmount(app);
	});
});
