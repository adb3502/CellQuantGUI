import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { get } from 'svelte/store';

vi.mock('$api/websocket', () => ({
	ProgressSocket: class {
		onMessage() {
			return () => {};
		}
		onExhausted() {}
		connect() {}
		disconnect() {}
	}
}));

const { runMock, pickFileMock, pickFolderMock } = vi.hoisted(() => ({
	runMock: vi.fn(),
	pickFileMock: vi.fn(),
	pickFolderMock: vi.fn()
}));

vi.mock('$lib/desktop', async (orig) => ({
	...(await orig<typeof import('$lib/desktop')>()),
	pickFile: pickFileMock,
	pickFolder: pickFolderMock
}));

import { setEngineForTest } from '$api/base';
import { sessionId } from '$stores/session';
import { toasts } from '$stores/toast';
import { quantTaskId } from '$stores/quantification';
import { channelRoles } from '$stores/experiment';
import { segParams } from '$stores/segmentation';
import Page from './+page.svelte';

const tick = () => new Promise((r) => setTimeout(r, 20));

describe('quantification page', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;

	beforeEach(() => {
		runMock.mockReset();
		vi.stubGlobal('fetch', runMock);
		setEngineForTest({ state: 'Ready', base_url: 'http://127.0.0.1:5123', token: 't', error: null, log_path: '' });
		sessionId.set('s1');
		quantTaskId.set(null);
		toasts.set([]);
		target = document.createElement('div');
		document.body.append(target);
	});

	afterEach(() => {
		unmount(app);
		target.remove();
		sessionId.set(null);
		toasts.set([]);
		vi.unstubAllGlobals();
	});

	it('a refused first-run start is shown as a notice (no task exists to show it in)', async () => {
		const detail = 'Wait for running tasks to finish before changing the output folder';
		runMock.mockImplementation(async (url: string) =>
			String(url).includes('/quantification/run')
				? new Response(JSON.stringify({ detail }), { status: 409 })
				: new Response('{}', { status: 200 })
		);
		app = mount(Page, { target });
		flushSync();
		const run = [...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Run Quantification'))!;
		run.click();
		await tick();
		flushSync();
		expect(get(quantTaskId)).toBeNull();
		expect(get(toasts).map((t) => t.message)).toEqual([detail]);
	});

	async function runAndCaptureBody(prepare: () => void): Promise<Record<string, any>> {
		runMock.mockImplementation(async () => new Response(JSON.stringify({ task_id: 't1' }), { status: 200 }));
		app = mount(Page, { target });
		flushSync();
		prepare();
		flushSync();
		[...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Run Quantification'))!.click();
		await tick();
		const call = runMock.mock.calls.find(([url]) => String(url).includes('/quantification/run'))!;
		return JSON.parse(call[1].body);
	}

	function tickBox(label: string) {
		const row = [...target.querySelectorAll('label')].find((l) => l.textContent?.includes(label))!;
		(row.querySelector('input[type=checkbox]') as HTMLInputElement).click();
	}

	it('a filter ticked without moving its slider is sent as ticked, at the value shown', async () => {
		const body = await runAndCaptureBody(() => {
			[...target.querySelectorAll('button')].find((b) => b.textContent?.includes('QC Filters'))!.click();
			flushSync();
			tickBox('Eccentricity Filter');
		});
		expect(body.qc_filters.use_eccentricity).toBe(true);
		expect(body.qc_filters.max_eccentricity).toBe(0.9);
		expect(body.qc_filters.use_solidity).toBe(false);
	});

	it('dark-frame Browse picks an image file and sends that file', async () => {
		const file = 'C:\\Saini Lab\\calib frames\\dark 1.tif';
		pickFileMock.mockReset();
		pickFolderMock.mockReset();
		pickFileMock.mockResolvedValue(file);
		runMock.mockImplementation(async () =>
			new Response(JSON.stringify({ status: 'ok', has_dark: true, has_flat: false, warnings: [] }), { status: 200 })
		);
		app = mount(Page, { target });
		flushSync();
		[...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Preprocessing'))!.click();
		flushSync();
		const darkRow = [...target.querySelectorAll('.pp-row')].find((r) => r.textContent?.includes('Dark Frame'))!;
		darkRow.querySelector('button')!.click();
		await tick();
		flushSync();
		expect(pickFolderMock).not.toHaveBeenCalled();
		expect(pickFileMock).toHaveBeenCalledTimes(1);
		const call = runMock.mock.calls.find(([url]) => String(url).includes('/preprocessing'))!;
		expect(JSON.parse(call[1].body)).toEqual({ dark_frame_paths: [file], flat_field_paths: [] });
		expect(darkRow.textContent).toContain('Loaded');
	});

	it('sends the mitochondrial markers marked in the channel table', async () => {
		channelRoles.set([
			{ suffix: 'w2', role: 'marker', name: 'TOM20', color: '#0f0', useForSegmentation: false, quantify: true,
				isMitochondrial: true, isNuclearQuant: false, isCytoQuant: false, excluded: false },
			{ suffix: 'w3', role: 'marker', name: 'GFP', color: '#0f0', useForSegmentation: false, quantify: true,
				isMitochondrial: false, isNuclearQuant: false, isCytoQuant: false, excluded: false }
		]);
		const body = await runAndCaptureBody(() => {});
		channelRoles.set([]);
		expect(body.marker_names).toEqual(['TOM20', 'GFP']);
		expect(body.mitochondrial_markers).toEqual(['TOM20']);
	});

	it('sends the GPU choice of the Segmentation page (GPU off stays off)', async () => {
		segParams.update((p) => ({ ...p, use_gpu: false }));
		const off = await runAndCaptureBody(() => {});
		unmount(app);
		segParams.update((p) => ({ ...p, use_gpu: true }));
		runMock.mockReset();
		const on = await runAndCaptureBody(() => {});
		expect(off.use_gpu).toBe(false);
		expect(on.use_gpu).toBe(true);
	});

	it('ticking the Area Filter sends it as ticked with its IQR factor', async () => {
		const body = await runAndCaptureBody(() => {
			[...target.querySelectorAll('button')].find((b) => b.textContent?.includes('QC Filters'))!.click();
			flushSync();
			tickBox('Area Filter');
		});
		expect(body.qc_filters.use_area_iqr).toBe(true);
		expect(body.qc_filters.area_iqr_factor).toBe(1.5);
	});
});
