/**
 * The status area's data (spec §8.4): this engine's jobs and the GPU, polled every second
 * while a job is queued or running and every five seconds otherwise, paused while the window
 * is hidden or the engine is not Ready. The same job state drives the taskbar progress and,
 * while the window is not focused, a Windows notification for a job that ran 10 s or more.
 */
import { invoke } from '@tauri-apps/api/core';
import { getCurrentWindow, ProgressBarStatus } from '@tauri-apps/api/window';
import { derived, get, readable, type Readable } from 'svelte/store';
import { engine, isDesktop } from '$api/base';
import { getSystemStatus } from '$api/client';
import type { SystemStatus, TaskStatusItem } from '$api/types';
import { experimentPath } from '$stores/experiment';

export const FAST_POLL_MS = 1000;
export const IDLE_POLL_MS = 5000;
/** A job must have run this long for its end to be worth a notification. */
export const NOTIFY_MIN_MS = 10_000;
/** How long the taskbar stays red after a failure. */
export const ERROR_SHOW_MS = 5000;

const ACTIVE = new Set(['queued', 'waiting_gpu', 'running']);
export const isActive = (t: TaskStatusItem) => ACTIVE.has(t.state);

/** A poller over `fetch`, exported for tests; the app uses {@link systemStatus}. */
export function createStatusPoller(
	fetch: () => Promise<SystemStatus>,
	env: { hidden?: () => boolean; ready?: Readable<boolean> } = {}
): Readable<SystemStatus | null> {
	const hidden = env.hidden ?? (() => typeof document !== 'undefined' && document.hidden);
	const ready = env.ready ?? derived(engine, (e) => e.state === 'Ready');
	return readable<SystemStatus | null>(null, (set) => {
		let timer: ReturnType<typeof setTimeout> | null = null;
		let stopped = false;
		let inFlight = false;
		let last: SystemStatus | null = null;
		let isReady = false;

		const clear = () => {
			if (timer) clearTimeout(timer);
			timer = null;
		};
		const schedule = () => {
			clear();
			if (stopped || hidden() || !isReady) return;
			const fast = last?.tasks.some(isActive) ?? false;
			timer = setTimeout(poll, fast ? FAST_POLL_MS : IDLE_POLL_MS);
		};
		async function poll() {
			timer = null;
			if (stopped || inFlight || hidden() || !isReady) return;
			inFlight = true;
			try {
				last = await fetch();
				if (!stopped) set(last);
			} catch {
				// The engine is busy or restarting: keep the last answer and try again later.
			} finally {
				inFlight = false;
				schedule();
			}
		}
		const unReady = ready.subscribe((r) => {
			isReady = r;
			if (r) void poll();
			else clear();
		});
		const onVisibility = () => {
			if (hidden()) clear();
			else void poll();
		};
		if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisibility);
		return () => {
			stopped = true;
			clear();
			unReady();
			if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisibility);
		};
	});
}

export const systemStatus: Readable<SystemStatus | null> = createStatusPoller(getSystemStatus);
export const activeJobs: Readable<TaskStatusItem[]> = derived(systemStatus, (s) => (s?.tasks ?? []).filter(isActive));

export type TaskbarStatus = 'none' | 'normal' | 'indeterminate' | 'paused' | 'error';

export function taskbarState(
	tasks: TaskStatusItem[],
	failedRecently: boolean
): { status: TaskbarStatus; progress?: number } {
	if (failedRecently) return { status: 'error', progress: 100 };
	const running = tasks.filter((t) => t.state === 'running');
	if (running.length) {
		const mean = running.reduce((sum, t) => sum + (t.progress ?? 0), 0) / running.length;
		return { status: 'normal', progress: Math.max(0, Math.min(100, Math.round(mean))) };
	}
	if (tasks.some((t) => t.state === 'waiting_gpu')) return { status: 'paused', progress: 0 };
	if (tasks.some((t) => t.state === 'queued')) return { status: 'indeterminate' };
	return { status: 'none' };
}

/** "segmentation" -> "Segmentation". */
export function jobName(kind: string): string {
	const k = kind.replace(/[_-]+/g, ' ').trim();
	return k ? k[0].toUpperCase() + k.slice(1) : 'Job';
}

/**
 * The notifications for jobs that ended between two polls: only while the window is not
 * focused, and only for a job that had worked at least 10 s.
 */
export function jobsToNotify(
	prev: TaskStatusItem[],
	next: TaskStatusItem[],
	focused: boolean,
	now: number,
	project: string | null = null
): { title: string; body: string }[] {
	if (focused) return [];
	const wasActive = new Set(prev.filter(isActive).map((t) => t.task_id));
	const out: { title: string; body: string }[] = [];
	for (const t of next) {
		if (!wasActive.has(t.task_id) || (t.state !== 'done' && t.state !== 'failed')) continue;
		const started = t.started_at ? Date.parse(t.started_at) : NaN;
		if (!Number.isFinite(started) || now - started < NOTIFY_MIN_MS) continue;
		if (t.state === 'done') out.push({ title: `${jobName(t.kind)} finished`, body: project ?? 'CellQuant' });
		else out.push({ title: `${jobName(t.kind)} failed`, body: t.message ?? 'See the Logs workspace for details.' });
	}
	return out;
}

const BAR: Record<TaskbarStatus, ProgressBarStatus> = {
	none: ProgressBarStatus.None,
	normal: ProgressBarStatus.Normal,
	indeterminate: ProgressBarStatus.Indeterminate,
	paused: ProgressBarStatus.Paused,
	error: ProgressBarStatus.Error
};

/** Desktop only: drive the taskbar progress and job notifications. Returns the stopper. */
export function watchJobs(status: Readable<SystemStatus | null> = systemStatus): () => void {
	if (!isDesktop()) return () => {};
	const win = getCurrentWindow();
	let prev: TaskStatusItem[] = [];
	let failedUntil = 0;
	let lastKey = '';
	let errorTimer: ReturnType<typeof setTimeout> | null = null;

	const apply = (tasks: TaskStatusItem[]) => {
		const state = taskbarState(tasks.filter(isActive), Date.now() < failedUntil);
		const key = `${state.status}:${state.progress ?? ''}`;
		if (key === lastKey) return;
		lastKey = key;
		win.setProgressBar({ status: BAR[state.status], progress: state.progress }).catch(() => {});
	};

	const unsub = status.subscribe((s) => {
		if (!s) return;
		const next = s.tasks;
		const ended = next.filter((t) => t.state === 'failed' && prev.some((p) => p.task_id === t.task_id && isActive(p)));
		if (ended.length) {
			failedUntil = Date.now() + ERROR_SHOW_MS;
			if (errorTimer) clearTimeout(errorTimer);
			errorTimer = setTimeout(() => apply(get(status)?.tasks ?? []), ERROR_SHOW_MS + 50);
		}
		const path = get(experimentPath);
		const project = path ? (path.split(/[\\/]/).filter(Boolean).pop() ?? null) : null;
		for (const n of jobsToNotify(prev, next, document.hasFocus(), Date.now(), project))
			invoke('notify_job', n).catch(() => {});
		prev = next;
		apply(next);
	});
	return () => {
		unsub();
		if (errorTimer) clearTimeout(errorTimer);
		win.setProgressBar({ status: ProgressBarStatus.None }).catch(() => {});
	};
}

/** The status bar's GPU text: the device name, "CPU only", or who the job is waiting for. */
export function gpuLabel(s: SystemStatus | null): string | null {
	if (!s) return null;
	if (s.tasks.some((t) => t.state === 'waiting_gpu'))
		return s.gpu_holder ? `Waiting for GPU — in use by ${s.gpu_holder}` : 'Waiting for GPU';
	return s.gpu.name ?? 'CPU only';
}
