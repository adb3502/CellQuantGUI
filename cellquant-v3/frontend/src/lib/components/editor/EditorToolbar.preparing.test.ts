import { flushSync, mount, unmount } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo } from '$lib/editor/protocol';

const core = vi.hoisted(() => ({
	save: vi.fn(),
	resolveConflict: vi.fn(),
	onSaveEvent: vi.fn(async () => () => {}),
	pickExact: vi.fn()
}));
vi.mock('$lib/editor/core', () => core);

import EditorToolbar from './EditorToolbar.svelte';
import { closeEditor, editor, setOpened } from '$lib/editor/state';

const info = (ready_from: number): OpenInfo => ({
	handle: 7,
	width: 16384,
	height: 16384,
	tile: 512,
	levels: 6,
	channels: [{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20, ready_from }],
	editable: true,
	view_only_reason: null,
	available_kinds: ['cell'],
	kind: 'cell',
	preview: false,
	cells_ready: true,
	recovered_edits: 0,
	journal_notice: null
});

afterEach(() => closeEditor());

describe('EditorToolbar while the image is being prepared', () => {
	it('shows a plain progress line until the pyramid is complete, and editing stays on', () => {
		setOpened(info(2));
		const target = document.createElement('div');
		const app = mount(EditorToolbar, { target, props: { onAction: () => {} } });
		flushSync();
		const line = () => target.querySelector('[data-testid="editor-preparing"]')?.textContent ?? null;
		expect(line()).toBe('Preparing image… 0%');
		const undo = [...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Undo'))!;
		expect(undo.disabled).toBe(false);

		editor.update((s) => ({ ...s, preparing: 63 }));
		flushSync();
		expect(line()).toBe('Preparing image… 63%');
		editor.update((s) => ({ ...s, preparing: null }));
		flushSync();
		expect(line()).toBeNull();
		unmount(app);
	});

	it('shows nothing for an image whose pyramid was already complete', () => {
		setOpened(info(0));
		const target = document.createElement('div');
		const app = mount(EditorToolbar, { target, props: { onAction: () => {} } });
		flushSync();
		expect(target.querySelector('[data-testid="editor-preparing"]')).toBeNull();
		unmount(app);
	});
});
