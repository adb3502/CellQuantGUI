import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { writable } from 'svelte/store';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn(async () => {}) }));
vi.mock('$app/stores', async () => {
	const { writable } = await import('svelte/store');
	return { page: writable({ url: new URL('http://x/segmentation') }) };
});

import type { SystemStatus, TaskStatusItem } from '$api/types';
import { createStatusPoller, FAST_POLL_MS, gpuLabel, IDLE_POLL_MS, jobsToNotify, taskbarState } from './status';
import { cleanup, click, render } from '$lib/ui/test-utils';
import StatusBar from './StatusBar.svelte';
import JobsPopover from './JobsPopover.svelte';
import { setEngineForTest } from '$api/base';

function job(over: Partial<TaskStatusItem> = {}): TaskStatusItem {
	return {
		task_id: 't1',
		session_id: 's',
		kind: 'segmentation',
		state: 'running',
		progress: 40,
		message: null,
		started_at: new Date(0).toISOString(),
		...over
	};
}
const status = (tasks: TaskStatusItem[], gpu: string | null = 'NVIDIA RTX A4000', holder: string | null = null): SystemStatus => ({
	gpu: { name: gpu, available: gpu !== null },
	gpu_holder: holder,
	tasks
});

const flush = async () => {
	for (let i = 0; i < 5; i++) await Promise.resolve();
};

describe('status poller', () => {
	beforeEach(() => vi.useFakeTimers());
	afterEach(() => vi.useRealTimers());

	it('polls every second while a job runs, every five seconds when idle, and not while hidden', async () => {
		let answer = status([job()]);
		const fetch = vi.fn(async () => answer);
		let hidden = false;
		const ready = writable(true);
		const store = createStatusPoller(fetch, { hidden: () => hidden, ready });
		const seen: (SystemStatus | null)[] = [];
		const unsub = store.subscribe((s) => seen.push(s));
		await flush();
		expect(fetch).toHaveBeenCalledTimes(1);
		expect(seen.at(-1)?.tasks).toHaveLength(1);
		// A job runs: every second.
		await vi.advanceTimersByTimeAsync(FAST_POLL_MS);
		expect(fetch).toHaveBeenCalledTimes(2);
		// Idle: every five seconds.
		answer = status([job({ state: 'done' })]);
		await vi.advanceTimersByTimeAsync(FAST_POLL_MS);
		expect(fetch).toHaveBeenCalledTimes(3);
		await vi.advanceTimersByTimeAsync(IDLE_POLL_MS - 1);
		expect(fetch).toHaveBeenCalledTimes(3);
		await vi.advanceTimersByTimeAsync(1);
		expect(fetch).toHaveBeenCalledTimes(4);
		// Hidden: no polling at all.
		hidden = true;
		document.dispatchEvent(new Event('visibilitychange'));
		await vi.advanceTimersByTimeAsync(IDLE_POLL_MS * 4);
		expect(fetch).toHaveBeenCalledTimes(4);
		// Visible again: polls at once.
		hidden = false;
		document.dispatchEvent(new Event('visibilitychange'));
		await flush();
		expect(fetch).toHaveBeenCalledTimes(5);
		// Engine not Ready: stops.
		ready.set(false);
		await vi.advanceTimersByTimeAsync(IDLE_POLL_MS * 4);
		expect(fetch).toHaveBeenCalledTimes(5);
		unsub();
	});

	it('a failed poll keeps the last answer and tries again', async () => {
		const fetch = vi.fn(async () => status([]));
		const store = createStatusPoller(fetch, { hidden: () => false, ready: writable(true) });
		const seen: (SystemStatus | null)[] = [];
		const unsub = store.subscribe((s) => seen.push(s));
		await flush();
		fetch.mockRejectedValueOnce(new Error('busy'));
		await vi.advanceTimersByTimeAsync(IDLE_POLL_MS);
		expect(seen.at(-1)).not.toBeNull();
		await vi.advanceTimersByTimeAsync(IDLE_POLL_MS);
		expect(fetch).toHaveBeenCalledTimes(3);
		unsub();
	});
});

describe('taskbar and notifications', () => {
	it('taskbar: normal with mean progress, paused while waiting for GPU, error after a failure, none when idle', () => {
		expect(taskbarState([job({ progress: 20 }), job({ task_id: 't2', progress: 60 })], false)).toEqual({
			status: 'normal',
			progress: 40
		});
		expect(taskbarState([job({ state: 'waiting_gpu' })], false).status).toBe('paused');
		expect(taskbarState([job({ state: 'queued' })], false).status).toBe('indeterminate');
		expect(taskbarState([job()], true).status).toBe('error');
		expect(taskbarState([], false)).toEqual({ status: 'none' });
	});

	it('notifies only for jobs that ran ten seconds or more while the window was unfocused', () => {
		const start = Date.parse('2026-12-03T10:00:00Z');
		const prev = [
			job({ task_id: 'long', started_at: new Date(start).toISOString() }),
			job({ task_id: 'short', kind: 'quantification', started_at: new Date(start + 5000).toISOString() }),
			job({ task_id: 'bad', kind: 'quantification', started_at: new Date(start).toISOString() })
		];
		const next = [
			job({ task_id: 'long', state: 'done' }),
			job({ task_id: 'short', kind: 'quantification', state: 'done', started_at: new Date(start + 5000).toISOString() }),
			job({ task_id: 'bad', kind: 'quantification', state: 'failed', message: 'No masks found' }),
			job({ task_id: 'old', state: 'done' })
		];
		next[0].started_at = new Date(start).toISOString();
		next[2].started_at = new Date(start).toISOString();
		const now = start + 12_000;
		expect(jobsToNotify(prev, next, false, now, 'HeLa_TMRM')).toEqual([
			{ title: 'Segmentation finished', body: 'HeLa_TMRM' },
			{ title: 'Quantification failed', body: 'No masks found' }
		]);
		expect(jobsToNotify(prev, next, true, now, 'HeLa_TMRM')).toEqual([]);
	});
});

describe('status bar and jobs popover', () => {
	afterEach(() => cleanup());

	it('status bar shows the GPU name, CPU only, and Waiting for GPU — in use by {login}', () => {
		setEngineForTest({ state: 'Ready', base_url: '', token: '', error: null, log_path: '' });
		const s = writable<SystemStatus | null>(status([]));
		const { target } = render(StatusBar, { status: s });
		const gpu = () => target.querySelector('[data-testid=status-gpu]')?.textContent?.trim();
		expect(gpu()).toBe('NVIDIA RTX A4000');
		s.set(status([], null));
		flushSync();
		expect(gpu()).toBe('CPU only');
		s.set(status([job({ state: 'waiting_gpu' })], 'NVIDIA RTX A4000', 'priya'));
		flushSync();
		expect(gpu()).toBe('Waiting for GPU — in use by priya');
		expect(gpuLabel(null)).toBeNull();
	});

	it('Jobs popover lists jobs and Cancel calls cancelTask', async () => {
		const oncancel = vi.fn(async () => true);
		const { target } = render(JobsPopover, {
			jobs: [job(), job({ task_id: 't2', kind: 'quantification', state: 'queued', progress: null })],
			oncancel
		});
		const chip = target.querySelector('[data-testid=queue-chip]') as HTMLElement;
		expect(chip.textContent).toContain('Queue: 2 jobs');
		click(chip);
		await flush();
		flushSync();
		const pop = document.querySelector('[data-testid=jobs-popover]')!;
		expect(pop.textContent).toContain('Segmentation');
		expect(pop.textContent).toContain('Queued');
		const cancel = pop.querySelector('button[aria-label="Cancel Quantification"]') as HTMLButtonElement;
		click(cancel);
		expect(oncancel).toHaveBeenCalledWith('t2');
	});

	it('the queue chip is hidden when there are no jobs', () => {
		const { target } = render(JobsPopover, { jobs: [] });
		expect(target.querySelector('[data-testid=queue-chip]')).toBeNull();
	});
});
