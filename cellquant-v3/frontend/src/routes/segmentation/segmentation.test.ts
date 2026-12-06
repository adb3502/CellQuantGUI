import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

const { sockets, cancelTaskMock, getMaskStatusMock, runSegMock, runQuantMock, statusMock } = vi.hoisted(() => ({
	statusMock: vi.fn(),
	sockets: [] as Array<{ handler: ((m: unknown) => void) | null }>,
	cancelTaskMock: vi.fn(),
	getMaskStatusMock: vi.fn(),
	runSegMock: vi.fn(),
	runQuantMock: vi.fn()
}));

vi.mock('$api/websocket', () => ({
	ProgressSocket: class {
		handler: ((m: unknown) => void) | null = null;
		constructor() {
			sockets.push(this);
		}
		onMessage(h: (m: unknown) => void) {
			this.handler = h;
			return () => {};
		}
		onExhausted() {}
		connect() {}
		disconnect() {}
	}
}));

vi.mock('$api/client', async (orig) => ({
	...(await orig<typeof import('$api/client')>()),
	cancelTask: cancelTaskMock,
	getMaskStatus: getMaskStatusMock,
	runSegmentation: runSegMock,
	runQuantification: runQuantMock,
	listCustomModels: vi.fn().mockResolvedValue({
		models: [{ name: 'senescent_v2', path: 'C:\\Saini Lab\\models\\senescent_v2\\model', n_training_images: 12 }]
	}),
	getSegmentationStatus: statusMock
}));

import { sessionId } from '$stores/session';
import { setProjectAccess, channelRoles } from '$stores/experiment';
import { DEFAULT_QC_SETTINGS, qcFilterRequest, quantChannels } from '../quantification/request';
import {
	resetSegState, segParams, segRunning, segTaskId, segWsStatus, segMessage,
	nellieRunning, nellieTaskId, nellieStage, nellieMessage, nellieStatus
} from '$stores/segmentation';
import { EditedMasksError } from '$api/client';
import Page from './+page.svelte';
import WithContextBar from '$lib/components/studio/__fixtures__/WithContextBar.svelte';
import { runCommand } from '$lib/shell/commands';
import { getControl } from '$lib/shell/controls';
import { kbControlIds, roundTrip } from '$lib/ai/roundtrip-test';
import { conditions } from '$stores/experiment';
import { conditionOverrides } from '$stores/segmentation';
import { get } from 'svelte/store';

const tick = () => new Promise((r) => setTimeout(r, 0));
const WAITING = 'Waiting for GPU — in use by alice';

describe('segmentation page', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;

	const render = () => {
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
	};
	const buttonByText = (text: string) =>
		[...target.querySelectorAll('button')].find((b) => b.textContent?.trim().includes(text));

	beforeEach(() => {
		sockets.length = 0;
		cancelTaskMock.mockReset();
		getMaskStatusMock.mockReset();
		getMaskStatusMock.mockRejectedValue(new Error('none'));
		statusMock.mockReset();
		statusMock.mockResolvedValue({ status: 'running' });
		resetSegState();
		setProjectAccess({});
		sessionId.set('s1');
		target = document.createElement('div');
		document.body.append(target);
	});

	afterEach(() => {
		unmount(app);
		target.remove();
		sessionId.set(null);
		resetSegState();
		setProjectAccess({});
	});

	function startRunning() {
		segRunning.set(true);
		segTaskId.set('task-1');
		segWsStatus.set('running');
		segMessage.set('Submitting...');
		render();
		expect(sockets.length).toBe(1);
	}

	const waitingMessage = {
		type: 'progress',
		task_id: 'task-1',
		status: 'running',
		stage: 'waiting_gpu',
		message: WAITING,
		progress: 0
	};

	it('a waiting_gpu progress message shows the message, an indeterminate bar and Cancel', async () => {
		startRunning();
		sockets[0].handler!(waitingMessage);
		flushSync();
		expect(target.textContent).toContain(WAITING);
		expect(target.querySelector('[aria-label="Waiting for GPU"]')).not.toBeNull();
		expect(target.textContent).not.toContain('0%');
		// the waiting state's own Cancel, next to the message
		const waiting = target.querySelector('.gpu-wait')!;
		expect([...waiting.querySelectorAll('button')].some((b) => b.textContent?.includes('Cancel'))).toBe(true);
	});

	it('shows normal progress again once the task has the GPU', async () => {
		startRunning();
		sockets[0].handler!(waitingMessage);
		flushSync();
		sockets[0].handler!({
			type: 'progress',
			task_id: 'task-1',
			status: 'running',
			stage: '',
			message: 'Segmenting A/img1',
			progress: 12
		});
		flushSync();
		expect(target.querySelector('.gpu-wait')).toBeNull();
		expect(target.textContent).toContain('Segmenting A/img1');
	});

	it('cancelling the wait returns the page to idle, with no error shown', async () => {
		startRunning();
		sockets[0].handler!(waitingMessage);
		flushSync();
		cancelTaskMock.mockResolvedValueOnce(true);
		const cancel = [...target.querySelector('.gpu-wait')!.querySelectorAll('button')].find((b) =>
			b.textContent?.includes('Cancel')
		)!;
		cancel.click();
		await tick();
		flushSync();
		expect(cancelTaskMock).toHaveBeenCalledWith('task-1');
		expect(target.querySelector('.gpu-wait')).toBeNull();
		expect(target.textContent).not.toContain(WAITING);
		expect(target.textContent).not.toContain('Cancelled');
		expect(target.querySelector('.badge-error')).toBeNull();
		expect(buttonByText('Run analysis')?.disabled).toBe(false);
	});

	it('disables the run buttons with a tooltip while the project is read-only', () => {
		setProjectAccess({ read_only: true, locked_by: 'alice' });
		render();
		const run = buttonByText('Run analysis') ?? buttonByText('Run segmentation');
		expect(run).toBeDefined();
		expect(run!.disabled).toBe(true);
		expect(run!.title).toBe('Read-only project');
	});

	/** Click Run analysis and confirm; returns the body sent to /segmentation/run. */
	async function runAndConfirm(): Promise<Record<string, unknown>> {
		runSegMock.mockReset();
		runSegMock.mockResolvedValue({ task_id: 'seg-1' });
		render();
		buttonByText('Run analysis')!.click();
		await tick();
		flushSync();
		// ConfirmDialog renders in a portal on document.body (Studio Panels Task 8).
		const dialog = document.querySelector('[role="alertdialog"]')!;
		[...dialog.querySelectorAll('button')].find((b) => b.textContent?.trim() === 'Run analysis')!.click();
		await tick();
		expect(runSegMock).toHaveBeenCalledTimes(1);
		return runSegMock.mock.calls[0][1];
	}

	it('offers no batch size and sends none, even from old saved settings', async () => {
		segParams.update((p) => ({ ...p, batch_size: 8 }));
		const body = await runAndConfirm();
		expect(target.textContent).not.toContain('Batch size');
		expect(target.textContent).not.toMatch(/batch \d/);
		expect(body).not.toHaveProperty('batch_size');
		segParams.update((p) => ({ ...p, batch_size: 4 }));
	});

	it('a quantification that fails at once never strands the page: socket first, other tasks ignored, status polled', async () => {
		runQuantMock.mockReset();
		let socketsAtPost = -1;
		runQuantMock.mockImplementation(async () => {
			socketsAtPost = sockets.length;
			return { task_id: 'q-1' };
		});
		statusMock.mockImplementation(async (id: string) =>
			id === 'q-1' ? { status: 'error', error: 'No masks to quantify.' } : { status: 'running' }
		);
		getMaskStatusMock.mockResolvedValue({ total_masks: 2, expected_total: 2, is_complete: true, has_results: false, results_n_cells: 0, conditions: [] });
		render();
		await tick();
		await tick();
		flushSync();
		vi.useFakeTimers();
		try {
			const before = sockets.length;
			buttonByText('Quantify existing masks')!.click();
			await vi.advanceTimersByTimeAsync(0);
			flushSync();
			// The progress socket was open before the request went out.
			expect(socketsAtPost).toBe(before + 1);
			expect(buttonByText('Quantify existing masks')).toBeUndefined();
			// Another task's end is not this run's end.
			sockets[sockets.length - 1].handler!({ type: 'task_complete', task_id: 'someone-else', status: 'complete' });
			flushSync();
			expect(buttonByText('Quantify existing masks')).toBeUndefined();
			// The terminal event was missed; the status poll ends the run.
			await vi.advanceTimersByTimeAsync(3100);
			flushSync();
			expect(buttonByText('Quantify existing masks')).toBeDefined();
			expect(target.textContent).toContain('No masks to quantify.');
		} finally {
			vi.useRealTimers();
		}
	});

	it('the combined run sends the same markers and mitochondrial markers as the Quantification page', async () => {
		const roles = [
			{ suffix: 'w2', role: 'marker' as const, name: 'TOM20', color: '#0f0', useForSegmentation: false, quantify: true,
				isMitochondrial: true, isNuclearQuant: false, isCytoQuant: false, excluded: false },
			{ suffix: 'w4', role: 'marker' as const, name: '', color: '#0f0', useForSegmentation: false, quantify: true,
				isMitochondrial: true, isNuclearQuant: false, isCytoQuant: false, excluded: false }
		];
		channelRoles.set(roles);
		runQuantMock.mockReset();
		runQuantMock.mockResolvedValue({ task_id: 'q-1' });
		await runAndConfirm();
		sockets[sockets.length - 1].handler!({ type: 'task_complete', task_id: 'seg-1', status: 'complete' });
		await tick();
		channelRoles.set([]);
		expect(runQuantMock).toHaveBeenCalledTimes(1);
		const body = runQuantMock.mock.calls[0][1];
		expect(body).toMatchObject(quantChannels(roles));
		expect(body.mitochondrial_markers).toEqual(['TOM20', 'w4']);
		expect(body.qc_filters).toEqual(qcFilterRequest(DEFAULT_QC_SETTINGS));
		expect(body.use_gpu).toBe(true);
	});

	it('the combined run sends GPU off when the GPU box is off', async () => {
		segParams.update((p) => ({ ...p, use_gpu: false }));
		runQuantMock.mockReset();
		runQuantMock.mockResolvedValue({ task_id: 'q-1' });
		const segBody = await runAndConfirm();
		sockets[sockets.length - 1].handler!({ type: 'task_complete', task_id: 'seg-1', status: 'complete' });
		await tick();
		segParams.update((p) => ({ ...p, use_gpu: true }));
		expect(segBody.use_gpu).toBe(false);
		expect(runQuantMock.mock.calls[0][1].use_gpu).toBe(false);
	});

	it('the model picker offers only models that load and shows an old saved model as Cellpose-SAM', async () => {
		segParams.update((p) => ({ ...p, model_type: 'cyto3' }));
		const body = await runAndConfirm();
		const select = target.querySelector('select') as HTMLSelectElement;
		const labels = [...select.options].map((o) => o.textContent?.trim());
		segParams.update((p) => ({ ...p, model_type: 'cpsam' }));
		expect(labels).toEqual(['Cellpose-SAM', 'senescent_v2 (fine-tuned)', 'Cellpose-SAM (was: Cyto3)']);
		expect(select.value).toBe('cyto3');
		expect(body.model_type).toBe('cyto3'); // runs unchanged
		expect(body.custom_model_path).toBeNull();
	});

	it('a fine-tuned model is sent with its model file', async () => {
		segParams.update((p) => ({ ...p, model_type: 'senescent_v2' }));
		const body = await runAndConfirm();
		segParams.update((p) => ({ ...p, model_type: 'cpsam' }));
		expect(body.custom_model_path).toBe('C:\\Saini Lab\\models\\senescent_v2\\model');
	});

	describe('masks edited by hand', () => {
		const EDITED = [
			{ condition: 'c1', base_name: 'A1' },
			{ condition: '<b>c2</b>', base_name: 'A 2' }
		];

		/** Run Analysis, confirm, and have the engine refuse with edited_masks once. */
		async function runIntoEditedPrompt() {
			runSegMock.mockReset();
			runSegMock
				.mockRejectedValueOnce(new EditedMasksError(2, EDITED))
				.mockResolvedValue({ task_id: 'seg-2' });
			render();
			buttonByText('Run analysis')!.click();
			await tick();
			flushSync();
			const confirm = document.querySelector('[role="alertdialog"]')!;
			[...confirm.querySelectorAll('button')].find((b) => b.textContent?.trim() === 'Run analysis')!.click();
			await tick();
			await tick();
			flushSync();
			await tick();
			return editedDialog();
		}
		// The dialog renders in the top-level dialog layer.
		const editedDialog = () => document.querySelector('[data-testid="edited-masks"]') as HTMLElement;
		const inDialog = (d: HTMLElement, text: string) =>
			[...d.querySelectorAll('button')].find((b) => b.textContent?.trim() === text)!;

		it('segmentation 409 edited_masks opens the confirm with Skip as default', async () => {
			const dialog = await runIntoEditedPrompt();
			expect(dialog).not.toBeNull();
			expect(dialog.textContent).toContain('2 images have masks edited by hand');
			expect(dialog.textContent).toContain('c1 / A1');
			expect(dialog.textContent).toContain('<b>c2</b> / A 2');      // text, not markup
			expect(dialog.querySelector('b')).toBeNull();
			expect(document.activeElement?.textContent?.trim()).toBe('Skip edited images');
			expect(runSegMock).toHaveBeenCalledTimes(1);
			expect(runSegMock.mock.calls[0][1]).not.toHaveProperty('edited');
			inDialog(dialog, 'Skip edited images').click();
			await tick();
			flushSync();
			expect(runSegMock).toHaveBeenCalledTimes(2);
			expect(runSegMock.mock.calls[1][1].edited).toBe('skip');
			expect(editedDialog()).toBeNull();
		});

		it('choosing Overwrite resubmits with edited: "overwrite"; Cancel submits nothing', async () => {
			let dialog = await runIntoEditedPrompt();
			inDialog(dialog, 'Overwrite edits…').click();
			flushSync();
			expect(runSegMock).toHaveBeenCalledTimes(1);               // a second, deliberate step
			expect(dialog.textContent).toContain('Overwrite the hand edits of 2 images?');
			await tick();
			expect(document.activeElement?.textContent?.trim()).toBe('Back');
			inDialog(dialog, 'Overwrite 2 edited images').click();
			await tick();
			flushSync();
			expect(runSegMock).toHaveBeenCalledTimes(2);
			expect(runSegMock.mock.calls[1][1].edited).toBe('overwrite');
			unmount(app);
			resetSegState();

			dialog = await runIntoEditedPrompt();
			inDialog(dialog, 'Cancel').click();
			await tick();
			flushSync();
			expect(runSegMock).toHaveBeenCalledTimes(1);
			expect(editedDialog()).toBeNull();
		});

		it('the choice is not remembered: the next run asks the engine without one', async () => {
			const dialog = await runIntoEditedPrompt();
			inDialog(dialog, 'Overwrite edits…').click();
			flushSync();
			inDialog(dialog, 'Overwrite 2 edited images').click();
			await tick();
			flushSync();
			segRunning.set(false);
			flushSync();
			buttonByText('Run analysis')!.click();
			await tick();
			flushSync();
			const confirm = document.querySelector('[role="alertdialog"]')!;
			[...confirm.querySelectorAll('button')].find((b) => b.textContent?.trim() === 'Run analysis')!.click();
			await tick();
			expect(runSegMock).toHaveBeenCalledTimes(3);
			expect(runSegMock.mock.calls[2][1]).not.toHaveProperty('edited');
		});
	});

	it('leaves the run button enabled for a writable project', () => {
		render();
		const run = buttonByText('Run analysis') ?? buttonByText('Run segmentation');
		expect(run!.disabled).toBe(false);
		expect(run!.title).toBe('');
	});

	const cancelButtons = () =>
		[...target.querySelectorAll('button')].filter((b) => /cancel/i.test(b.textContent ?? ''));

	it('while waiting, the waiting state has the only Cancel (the header one is gone)', () => {
		startRunning();
		expect(cancelButtons().length).toBe(1); // running, not waiting: the header Cancel
		expect(target.querySelector('.gpu-wait')).toBeNull();
		sockets[0].handler!(waitingMessage);
		flushSync();
		const buttons = cancelButtons();
		expect(buttons.length).toBe(1);
		expect(buttons[0].closest('.gpu-wait')).not.toBeNull();
	});

	it('Nellie waiting for the GPU: one Cancel, and cancelling ends idle', async () => {
		getMaskStatusMock.mockResolvedValue({
			conditions: [], total_masks: 3, expected_total: 3, is_complete: true, has_results: false, results_n_cells: 0
		});
		nellieRunning.set(true);
		nellieTaskId.set('nellie-1');
		nellieStatus.set('running');
		nellieStage.set('waiting_gpu');
		nellieMessage.set(WAITING);
		render();
		await tick();
		flushSync();
		expect(target.textContent).toContain(WAITING);
		const buttons = cancelButtons();
		expect(buttons.length).toBe(1);
		expect(buttons[0].closest('.gpu-wait')).not.toBeNull();
		cancelTaskMock.mockResolvedValueOnce(true);
		buttons[0].click();
		await tick();
		flushSync();
		expect(cancelTaskMock).toHaveBeenCalledWith('nellie-1');
		expect(target.querySelector('.gpu-wait')).toBeNull();
		expect(target.textContent).not.toContain(WAITING);
		expect(target.textContent).not.toContain('Cancelled');
		expect(target.querySelector('.quant-error')).toBeNull();
		nellieRunning.set(false);
		nellieStatus.set('pending');
		nellieStage.set('');
		nellieMessage.set('');
		nellieTaskId.set(null);
	});

	it('Ctrl+R (the run.main command) opens the Run analysis confirmation', async () => {
		render();
		expect(await runCommand('run.main')).toBe(true);
		await tick();
		flushSync();
		const dialog = document.querySelector('[role="alertdialog"]')!;
		expect(dialog).not.toBeNull();
		expect([...dialog.querySelectorAll('button')].map((b) => b.textContent?.trim())).toContain('Run analysis');
		[...dialog.querySelectorAll('button')].find((b) => b.textContent?.trim() === 'Cancel')!.click();
		flushSync();
	});

	it('parameters carry their knowledge-base ids as anchors and registered controls', () => {
		render();
		for (const id of ['segmentation.model_type', 'segmentation.diameter', 'segmentation.flow_threshold',
			'segmentation.cellprob_threshold', 'segmentation.min_size', 'segmentation.use_gpu', 'segmentation.run'])
			expect(target.querySelector(`[data-cq-control="${id}"]`), id).not.toBeNull();
		const flow = getControl('segmentation.flow_threshold')!;
		expect(flow.get!()).toBe(get(segParams).flow_threshold);
		flow.set!(0.8);
		expect(get(segParams).flow_threshold).toBe(0.8);
		flow.set!(0.4);
	});

	it('a typed flow threshold with a comma is refused and never sent', () => {
		render();
		const input = target.querySelector<HTMLInputElement>('[data-cq-control="segmentation.flow_threshold"] input')!;
		const before = get(segParams).flow_threshold;
		input.value = '0,6';
		input.dispatchEvent(new Event('input', { bubbles: true }));
		input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
		flushSync();
		expect(get(segParams).flow_threshold).toBe(before);
		expect(target.textContent).toContain('Use a dot for decimals');
	});

	it('without a project the empty state links to Setup', () => {
		sessionId.set(null);
		render();
		const preview = target.querySelector('[data-testid=segment-preview]')!;
		expect(preview.textContent).toContain('Open an experiment folder in Setup first.');
		expect([...preview.querySelectorAll('button')].some((b) => b.textContent?.trim() === 'Go to Setup')).toBe(true);
	});

	it('the page renders inside <Workspace id="segment"> with its panels', () => {
		render();
		expect(target.querySelector('.cq-workspace[data-workspace=segment]')).not.toBeNull();
		for (const id of ['segment-parameters', 'segment-preview', 'segment-status'])
			expect(target.querySelector(`[data-testid=${id}]`), id).not.toBeNull();
		for (const legacy of ['.section-header', '.panel', '.btn-primary', '.form-grid'])
			expect(target.querySelector(legacy), legacy).toBeNull();
	});

	it('registers every Segment control of the knowledge base; a settings proposal applies through the Parameters panel and is what Run sends', async () => {
		render();
		for (const id of kbControlIds('segmentation')) expect(getControl(id), id).toBeDefined();
		const flow = await roundTrip('segmentation.flow_threshold', 0.6);
		expect(flow).toMatchObject({ result: { state: 'applied' }, from: 0.4, after: 0.6 });
		expect(flow.sent.current).toEqual([{ param_id: 'segmentation.flow_threshold', condition: null, value: 0.4 }]);
		flushSync();
		const input = target.querySelector<HTMLInputElement>('[data-cq-control="segmentation.flow_threshold"] input')!;
		expect(Number(input.value)).toBe(0.6);
		unmount(app);
		const body = await runAndConfirm();
		expect(body.flow_threshold).toBe(0.6);
		segParams.update((p) => ({ ...p, flow_threshold: 0.4 }));
	});

	it("the panel's rules hold for the assistant: out of range, not a model, or stale changes nothing", async () => {
		render();
		const before = get(segParams);
		expect((await roundTrip('segmentation.flow_threshold', 5)).result.state).toBe('failed');
		expect((await roundTrip('segmentation.model_type', 'no-such-model')).result.state).toBe('failed');
		expect((await roundTrip('segmentation.min_size', 15.5 as unknown as number, { refuse: { status: 409, stale: ['segmentation.min_size'] } })).result.state).toBe('stale');
		expect(get(segParams)).toEqual(before);
	});

	it('a per-condition override round-trips for that condition only', async () => {
		conditions.set([{ name: 'ctrl', n_image_sets: 1, image_sets: [] } as never]);
		conditionOverrides.set({});
		render();
		const r = await roundTrip('segmentation.override.diameter', 45, { condition: 'ctrl' });
		expect(r).toMatchObject({ result: { state: 'applied' }, from: null, after: 45 });
		expect(r.sent.current).toEqual([{ param_id: 'segmentation.override.diameter', condition: 'ctrl', value: null }]);
		expect(get(conditionOverrides)).toEqual({ ctrl: { diameter: 45 } });
		expect((await roundTrip('segmentation.override.diameter', 45, { condition: 'nope' })).result.state).toBe('failed');
		conditionOverrides.set({});
		conditions.set([]);
	});

});
