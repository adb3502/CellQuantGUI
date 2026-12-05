import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { get } from 'svelte/store';
import { cleanup, render } from '$lib/ui/test-utils';
import { MAX_VISIBLE_TOASTS, showToast, toasts } from '$stores/toast';
import Toasts from './Toasts.svelte';

beforeEach(() => {
	vi.useFakeTimers();
	toasts.set([]);
});
afterEach(() => {
	cleanup();
	toasts.set([]);
	vi.useRealTimers();
});

const shown = (t: HTMLElement) => [...t.querySelectorAll('.cq-toast')] as HTMLElement[];

describe('toasts', () => {
	it('showToast(message, kind) calls from before still work and dedupe', () => {
		const a = showToast('Engine restarted');
		expect(a).toBeGreaterThan(0);
		expect(showToast('Engine restarted')).toBe(0);
		expect(get(toasts)).toEqual([{ id: a, message: 'Engine restarted', kind: 'error' }]);
		showToast('Saved', 'info');
		expect(get(toasts).map((t) => t.kind)).toEqual(['error', 'info']);
	});

	it('dismisses itself: errors after 8 s, info and success after 5 s, a toast with an action after 10 s', () => {
		showToast('failed');
		showToast('note', 'info');
		showToast('Saved results.csv', 'success', { action: { label: 'Show in folder', run: () => {} } });
		vi.advanceTimersByTime(5000);
		expect(get(toasts).map((t) => t.message)).toEqual(['failed', 'Saved results.csv']);
		vi.advanceTimersByTime(3000);
		expect(get(toasts).map((t) => t.message)).toEqual(['Saved results.csv']);
		vi.advanceTimersByTime(2000);
		expect(get(toasts)).toEqual([]);
		showToast('done', 'success');
		vi.advanceTimersByTime(4999);
		expect(get(toasts)).toHaveLength(1);
		vi.advanceTimersByTime(1);
		expect(get(toasts)).toEqual([]);
		showToast('custom', 'info', { timeoutMs: 100 });
		vi.advanceTimersByTime(100);
		expect(get(toasts)).toEqual([]);
	});

	it('a toast with an action renders its button and runs it once', () => {
		const run = vi.fn();
		const { target } = render(Toasts, {});
		showToast('Saved cellquant_results.csv', 'success', { action: { label: 'Show in folder', run } });
		flushSync();
		const [toast] = shown(target);
		expect(toast.getAttribute('role')).toBe('status');
		const action = [...toast.querySelectorAll('button')].find((b) => b.textContent?.trim() === 'Show in folder')!;
		action.click();
		action.click();
		flushSync();
		expect(run).toHaveBeenCalledTimes(1);
		expect(shown(target)).toHaveLength(0);
	});

	it('at most three toasts are visible; the oldest drops', () => {
		const { target } = render(Toasts, {});
		for (const m of ['one', 'two', 'three', 'four']) showToast(m, 'info');
		flushSync();
		expect(MAX_VISIBLE_TOASTS).toBe(3);
		expect(shown(target).map((t) => t.querySelector('.message')!.textContent)).toEqual(['two', 'three', 'four']);
	});

	it('errors are alerts; others are polite status messages; Dismiss closes', () => {
		const { target } = render(Toasts, {});
		showToast('Could not save: disk full');
		showToast('Copied 3 rows', 'info');
		flushSync();
		const [err, info] = shown(target);
		expect(err.getAttribute('role')).toBe('alert');
		expect(info.getAttribute('role')).toBe('status');
		(err.querySelector('button[aria-label=Dismiss]') as HTMLButtonElement).click();
		flushSync();
		expect(shown(target)).toHaveLength(1);
	});
});
