import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

const { sockets, cancelTaskMock } = vi.hoisted(() => ({
	sockets: [] as Array<{ handler: ((m: unknown) => void) | null }>,
	cancelTaskMock: vi.fn()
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
	getMaskStatus: vi.fn().mockRejectedValue(new Error('none')),
	getSegmentationStatus: vi.fn().mockResolvedValue({ status: 'running' })
}));

import { sessionId } from '$stores/session';
import { setProjectAccess } from '$stores/experiment';
import { resetSegState, segRunning, segTaskId, segWsStatus, segMessage } from '$stores/segmentation';
import Page from './+page.svelte';

const tick = () => new Promise((r) => setTimeout(r, 0));
const WAITING = 'Waiting for GPU — in use by alice';

describe('segmentation page', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;

	const render = () => {
		app = mount(Page, { target });
		flushSync();
	};
	const buttonByText = (text: string) =>
		[...target.querySelectorAll('button')].find((b) => b.textContent?.trim().includes(text));

	beforeEach(() => {
		sockets.length = 0;
		cancelTaskMock.mockReset();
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
		expect(buttonByText('Run Analysis')?.disabled).toBe(false);
	});

	it('disables the run buttons with a tooltip while the project is read-only', () => {
		setProjectAccess({ read_only: true, locked_by: 'alice' });
		render();
		const run = buttonByText('Run Analysis') ?? buttonByText('Run Segmentation');
		expect(run).toBeDefined();
		expect(run!.disabled).toBe(true);
		expect(run!.title).toBe('Read-only project');
	});

	it('leaves the run button enabled for a writable project', () => {
		render();
		const run = buttonByText('Run Analysis') ?? buttonByText('Run Segmentation');
		expect(run!.disabled).toBe(false);
		expect(run!.title).toBe('');
	});
});
