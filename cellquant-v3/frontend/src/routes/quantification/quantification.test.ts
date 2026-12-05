import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { get } from 'svelte/store';

const socketHandlers = vi.hoisted(() => [] as ((msg: Record<string, unknown>) => void)[]);

vi.mock('$api/websocket', () => ({
	ProgressSocket: class {
		onMessage(h: (msg: Record<string, unknown>) => void) {
			socketHandlers.push(h);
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
import WithContextBar from '$lib/components/studio/__fixtures__/WithContextBar.svelte';
import { runCommand } from '$lib/shell/commands';
import { getControl } from '$lib/shell/controls';
import { kbControlIds, roundTrip } from '$lib/ai/roundtrip-test';

vi.mock('$app/navigation', () => ({ goto: vi.fn() }));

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
		socketHandlers.length = 0;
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
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		const run = [...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Run quantification'))!;
		run.click();
		await tick();
		flushSync();
		expect(get(quantTaskId)).toBeNull();
		expect(get(toasts).map((t) => t.message)).toEqual([detail]);
	});

	async function runAndCaptureBody(prepare: () => void): Promise<Record<string, any>> {
		runMock.mockImplementation(async () => new Response(JSON.stringify({ task_id: 't1' }), { status: 200 }));
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		prepare();
		flushSync();
		[...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Run quantification'))!.click();
		await tick();
		const call = runMock.mock.calls.find(([url]) => String(url).includes('/quantification/run'))!;
		return JSON.parse(call[1].body);
	}

	/** Turn on the QC filter switch whose label contains `label`. */
	function tickBox(label: string) {
		const row = [...target.querySelectorAll('.cq-switch-row')].find((l) => l.textContent?.includes(label))!;
		(row.querySelector('button[role=switch]') as HTMLButtonElement).click();
	}
	const switchFor = (label: string) =>
		[...target.querySelectorAll('.cq-switch-row')].find((l) => l.textContent?.includes(label))!.querySelector('button[role=switch]') as HTMLButtonElement;

	it('a filter ticked without moving its slider is sent as ticked, at the value shown', async () => {
		const body = await runAndCaptureBody(() => {
			tickBox('Eccentricity filter');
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
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		const darkRow = [...target.querySelectorAll('.pp-row')].find((r) => r.textContent?.includes('Dark frame'))!;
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
			tickBox('Area filter');
		});
		expect(body.qc_filters.use_area_iqr).toBe(true);
		expect(body.qc_filters.area_iqr_factor).toBe(1.5);
	});

	it('a QC filter switch disables its slider and keeps its value', () => {
		runMock.mockImplementation(async () => new Response('{}', { status: 200 }));
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		const anchor = target.querySelector('[data-cq-control="quantification.qc.min_solidity"]')!;
		const range = anchor.querySelector('input[type=range]') as HTMLInputElement;
		expect(range.disabled).toBe(true); // off by default
		tickBox('Solidity filter');
		flushSync();
		expect(range.disabled).toBe(false);
		range.value = '0.6';
		range.dispatchEvent(new Event('input', { bubbles: true }));
		flushSync();
		switchFor('Solidity filter').click();
		flushSync();
		expect(range.disabled).toBe(true);
		expect(Number(range.value)).toBe(0.6); // the value is kept while the filter is off
		expect((anchor.querySelector('input[role=spinbutton]') as HTMLInputElement).value).toBe('0.60');
		// Turning QC off disables every filter switch too.
		switchFor('Enable QC filtering').click();
		flushSync();
		expect(switchFor('Area filter').disabled).toBe(true);
	});

	it('Ctrl+R starts quantification with the same parameters the button sends', async () => {
		const viaButton = await runAndCaptureBody(() => tickBox('Area filter'));
		unmount(app);
		runMock.mockReset();
		runMock.mockImplementation(async () => new Response(JSON.stringify({ task_id: 't2' }), { status: 200 }));
		quantTaskId.set(null);
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		tickBox('Area filter');
		flushSync();
		expect(await runCommand('run.main')).toBe(true);
		await tick();
		const call = runMock.mock.calls.find(([url]) => String(url).includes('/quantification/run'))!;
		expect(JSON.parse(call[1].body)).toEqual(viaButton);
	});

	it('without masks the empty state links to Segment', async () => {
		runMock.mockImplementation(async (url: string) =>
			new Response(JSON.stringify(String(url).includes('mask') ? { total_masks: 0, expected_total: 2 } : {}), { status: 200 })
		);
		app = mount(WithContextBar, { target, props: { page: Page } });
		await tick();
		flushSync();
		const status = target.querySelector('[data-testid=quantify-status]')!;
		expect(status.textContent).toContain('Segment images first.');
		expect([...status.querySelectorAll('button')].some((b) => b.textContent?.trim() === 'Go to Segment')).toBe(true);
	});

	/** The engine's mask status for 6 image sets with cell and nucleus masks (12 mask files). */
	const sixSets = (hasResults: boolean) => ({
		conditions: [
			{ name: 'DMSO', mask_count: 3, base_names: ['u2os1', 'u2os2', 'u2os3'] },
			{ name: 'BAY', mask_count: 3, base_names: ['u2os1', 'u2os2', 'u2os3'] }
		],
		total_masks: 6,
		expected_total: 6,
		is_complete: true,
		has_results: hasResults,
		results_n_cells: hasResults ? 412 : 0,
		has_nuclear: true
	});

	it('counts image sets, not mask files: 6 sets with nucleus masks are not "12 masks"', async () => {
		runMock.mockImplementation(async (url: string) =>
			new Response(JSON.stringify(String(url).includes('mask') ? sixSets(false) : {}), { status: 200 })
		);
		app = mount(WithContextBar, { target, props: { page: Page } });
		await tick();
		flushSync();
		const status = target.querySelector('[data-testid=quantify-status]')!.textContent!;
		expect(status).toContain('Ready to quantify');
		expect(status).toContain('Masks for 6 of 6 image sets (cell and nucleus masks)');
		expect(status).not.toMatch(/12 masks?/);
	});

	it('after a run started from Segment ("Run quantification after") has finished, Quantify says so, not "Ready to quantify"', async () => {
		// Segment started the run and it finished there: this page never heard from the task.
		quantTaskId.set('q-from-segment');
		runMock.mockImplementation(async (url: string) =>
			new Response(JSON.stringify(String(url).includes('mask') ? sixSets(true) : {}), { status: 200 })
		);
		app = mount(WithContextBar, { target, props: { page: Page } });
		await tick();
		flushSync();
		const status = target.querySelector('[data-testid=quantify-status]')!;
		expect(status.textContent).not.toContain('Ready to quantify');
		expect(status.textContent).toContain('Quantified');
		expect(status.textContent).toContain('412 cells measured');
		expect([...status.querySelectorAll('button')].some((b) => b.textContent?.trim() === 'View results')).toBe(true);
	});

	it('a run from Segment still going when Quantify opens is followed here, and its end re-reads what is on disk', async () => {
		quantTaskId.set('q-from-segment');
		let done = false;
		runMock.mockImplementation(async (url: string) =>
			new Response(JSON.stringify(String(url).includes('mask') ? sixSets(done) : {}), { status: 200 })
		);
		app = mount(WithContextBar, { target, props: { page: Page } });
		await tick();
		flushSync();
		expect(socketHandlers.length).toBeGreaterThan(0);
		const send = (msg: Record<string, unknown>) => socketHandlers.forEach((h) => h(msg));
		send({ type: 'progress', task_id: 'q-from-segment', progress: 40, message: 'Measuring DMSO/u2os2' });
		flushSync();
		const status = () => target.querySelector('[data-testid=quantify-status]')!.textContent!;
		expect(status()).not.toContain('Ready to quantify');
		const statusCalls = () => runMock.mock.calls.filter(([url]) => String(url).includes('masks/status')).length;
		const before = statusCalls();
		done = true;
		send({ type: 'task_complete', task_id: 'q-from-segment', status: 'complete', message: 'Quantification complete: 412 cells' });
		await tick();
		flushSync();
		expect(statusCalls()).toBeGreaterThan(before);
		expect(status()).not.toContain('Ready to quantify');
	});

	it('registers every Quantify control of the knowledge base; a QC proposal applies through the page and is what Run sends', async () => {
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		for (const id of kbControlIds('quantification')) expect(getControl(id), id).toBeDefined();
		const tickIt = await roundTrip('quantification.qc.use_solidity', true);
		expect(tickIt).toMatchObject({ result: { state: 'applied' }, from: false, after: true });
		expect(tickIt.sent.current).toEqual([{ param_id: 'quantification.qc.use_solidity', condition: null, value: false }]);
		const value = await roundTrip('quantification.qc.min_solidity', 0.85);
		expect(value).toMatchObject({ result: { state: 'applied' }, from: 0.8, after: 0.85 });
		flushSync();
		expect(switchFor('Solidity filter').getAttribute('aria-checked')).toBe('true');
		runMock.mockImplementation(async () => new Response(JSON.stringify({ task_id: 't2' }), { status: 200 }));
		[...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Run quantification'))!.click();
		await tick();
		const call = runMock.mock.calls.find(([url]) => String(url).includes('/quantification/run'))!;
		const after = JSON.parse(call[1].body);
		expect(after.qc_filters).toMatchObject({ use_solidity: true, min_solidity: 0.85 });
	});

	it('a value the control would refuse, or a stale proposal, changes nothing', async () => {
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		const bad = await roundTrip('quantification.qc.min_solidity', 1.5);
		expect(bad.result.state).toBe('failed');
		expect(bad.after).toBe(0.8);
		const badMethod = await roundTrip('quantification.background_method', 'magic');
		expect(badMethod.result.state).toBe('failed');
		expect(badMethod.after).toBe('auto');
		const stale = await roundTrip('quantification.outlier_threshold', 5, { refuse: { status: 409, stale: ['quantification.outlier_threshold'] } });
		expect(stale.result.state).toBe('stale');
		expect(stale.after).toBe(stale.from);
		const readOnly = await roundTrip('quantification.outlier_threshold', 5, { refuse: { status: 423 } });
		expect(readOnly.result).toMatchObject({ state: 'refused', status: 423 });
		expect(readOnly.after).toBe(readOnly.from);
	});

});
