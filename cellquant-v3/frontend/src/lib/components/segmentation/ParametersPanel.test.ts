import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { get, writable } from 'svelte/store';
import type { SystemStatus } from '$lib/api/types';

const { status } = vi.hoisted(() => ({ status: { current: null as null | ReturnType<typeof writable<SystemStatus | null>> } }));
vi.mock('$lib/shell/status', async () => {
	const { writable: w } = await import('svelte/store');
	status.current = w<SystemStatus | null>(null);
	return { systemStatus: status.current };
});

import { segParams } from '$stores/segmentation';
import ParametersPanel from './ParametersPanel.svelte';

let target: HTMLElement;
let app: ReturnType<typeof mount> | null = null;

const note = () => target.querySelector('[data-testid="no-gpu-note"]');
const gpu = (available: boolean): SystemStatus => ({
	gpu: { name: available ? 'NVIDIA GeForce RTX 5060' : null, available },
	gpu_holder: null,
	tasks: []
});

beforeEach(() => {
	target = document.createElement('div');
	document.body.append(target);
	segParams.update((p) => ({ ...p, use_gpu: true }));
	app = mount(ParametersPanel, { target, props: { alsoQuantify: false, modelOptions: [], markerSuffixes: [] } });
	flushSync();
});
afterEach(() => {
	if (app) unmount(app);
	app = null;
	target.remove();
	status.current!.set(null);
});

describe('Use GPU on a computer without one', () => {
	it('says the analysis runs on the CPU and offers to untick the box', () => {
		status.current!.set(gpu(false));
		flushSync();
		expect(note()?.textContent).toContain('No GPU was found on this computer, so the analysis runs on the CPU');
		const offer = [...target.querySelectorAll('button')].find((b) => b.textContent?.trim() === 'Use the CPU');
		offer!.click();
		flushSync();
		expect(get(segParams).use_gpu).toBe(false);
		expect(note()).toBeNull();
	});

	it('says nothing when there is a GPU, or before the engine has answered', () => {
		expect(note()).toBeNull();
		status.current!.set(gpu(true));
		flushSync();
		expect(note()).toBeNull();
	});
});
