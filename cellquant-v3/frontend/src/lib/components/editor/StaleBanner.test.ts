import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { SaveEvent } from '$lib/editor/protocol';

const api = vi.hoisted(() => ({
	getStaleResults: vi.fn(),
	updateQuantification: vi.fn(),
	updateVideo: vi.fn(),
	getSegmentationStatus: vi.fn(),
	clearEditsUnknown: vi.fn()
}));
vi.mock('$api/client', async (orig) => ({ ...(await orig<typeof import('$api/client')>()), ...api }));

const core = vi.hoisted(() => ({
	saveListener: null as ((e: SaveEvent) => void) | null,
	onSaveEvent: vi.fn()
}));
vi.mock('$lib/editor/core', () => ({ onSaveEvent: core.onSaveEvent }));

import StaleBanner from './StaleBanner.svelte';
import { sessionId as windowSession } from '$stores/session';

const flush = () => new Promise((r) => setTimeout(r, 0));

const STALE = {
	ctcf: [
		{ condition: 'c1', base_name: 'A1', kinds: ['cell'] },
		{ condition: '<img src=x onerror=alert(1)>', base_name: 'A2', kinds: ['nuclear'] }
	],
	video: [{ condition: 'c1', base_name: 'V1' }],
	ctcf_update: 'partial',
	video_update: 'partial'
};

describe('StaleBanner', () => {
	let target: HTMLElement;
	let app: Record<string, unknown> | null = null;

	beforeEach(() => {
		windowSession.set('s1');
		target = document.createElement('div');
		document.body.append(target);
		Object.values(api).forEach((f) => f.mockReset());
		core.onSaveEvent.mockReset().mockImplementation(async (cb: (e: SaveEvent) => void) => {
			core.saveListener = cb;
			return () => {};
		});
	});
	afterEach(() => {
		if (app) unmount(app);
		app = null;
		target.remove();
		vi.useRealTimers();
	});

	async function render(props: Record<string, unknown>) {
		app = mount(StaleBanner, { target, props: { sessionId: 's1', ...props } as never });
		await flush();
		await flush();
		flushSync();
	}
	const button = () => target.querySelector('button.stale-update') as HTMLButtonElement | null;

	it('StaleBanner shows the count and hides the button when unavailable', async () => {
		api.getStaleResults.mockResolvedValue(STALE);
		await render({ kind: 'ctcf' });
		expect(target.textContent).toContain('2 image(s) edited since the last quantification');
		expect(target.textContent).toContain('Every other image keeps its results');
		expect(button()?.textContent?.trim()).toBe('Update');
		unmount(app!);
		app = null;
		api.getStaleResults.mockResolvedValue({ ...STALE, ctcf_update: 'unavailable' });
		await render({ kind: 'ctcf' });
		expect(target.textContent).toContain('Run quantification once from the Quantification page');
		expect(button()).toBeNull();
	});

	it('says plainly when which masks were edited is unknown, and clears it on request', async () => {
		const unknown = { since: '2026-12-03T10:00:00+00:00', set_aside: ['state.json.corrupt-1'] };
		api.getStaleResults.mockResolvedValueOnce({ ...STALE, edits_unknown: unknown }).mockResolvedValue(STALE);
		api.clearEditsUnknown.mockResolvedValue({ renamed: ['state.json.resolved-1'] });
		await render({ kind: 'ctcf' });
		expect(target.querySelector('[data-testid="stale-unknown"]')?.textContent).toContain(
			'cannot tell which masks were edited'
		);
		const clear = target.querySelector('button.stale-clear') as HTMLButtonElement;
		clear.click();
		await flush();
		await flush();
		flushSync();
		expect(api.clearEditsUnknown).toHaveBeenCalledWith('s1');
		expect(target.querySelector('[data-testid="stale-unknown"]')).toBeNull();
	});

	it('a person who may not clear the flag is told who can', async () => {
		const { ApiError } = await import('$api/client');
		api.getStaleResults.mockResolvedValue({ ...STALE, edits_unknown: { since: null, set_aside: ['x'] } });
		api.clearEditsUnknown.mockRejectedValue(new ApiError(403, 'forbidden'));
		await render({ kind: 'ctcf' });
		(target.querySelector('button.stale-clear') as HTMLButtonElement).click();
		await flush();
		await flush();
		flushSync();
		expect(target.textContent).toContain("Only an administrator or the project's owner can clear this.");
		expect(target.querySelector('[data-testid="stale-unknown"]')).not.toBeNull();
	});

	it('dataset names are shown as text, never markup', async () => {
		api.getStaleResults.mockResolvedValue(STALE);
		await render({ kind: 'ctcf' });
		expect(target.querySelector('img')).toBeNull();
		expect(target.textContent).toContain('<img src=x onerror=alert(1)> / A2');
	});

	it('nothing stale, or not the desktop app: no banner', async () => {
		api.getStaleResults.mockResolvedValue({ ...STALE, ctcf: [] });
		await render({ kind: 'ctcf' });
		expect(target.querySelector('[data-testid="stale-banner"]')).toBeNull();
		unmount(app!);
		app = null;
		api.getStaleResults.mockRejectedValue(new Error('404'));
		await render({ kind: 'ctcf' });
		expect(target.querySelector('[data-testid="stale-banner"]')).toBeNull();
	});

	it('the video banner counts ROI sets and updates the video traces', async () => {
		api.getStaleResults.mockResolvedValueOnce(STALE).mockResolvedValue({ ...STALE, video: [] });
		api.updateVideo.mockResolvedValue({ task_id: 't9' });
		api.getSegmentationStatus.mockResolvedValue({ status: 'complete' });
		const onupdated = vi.fn();
		await render({ kind: 'video', onupdated });
		expect(target.textContent).toContain('1 video ROI set(s) edited since traces were computed');
		vi.useFakeTimers();
		button()!.click();
		await vi.advanceTimersByTimeAsync(1100);
		vi.useRealTimers();
		await flush();
		flushSync();
		expect(api.updateVideo).toHaveBeenCalledWith('s1');
		expect(api.updateQuantification).not.toHaveBeenCalled();
		expect(onupdated).toHaveBeenCalledTimes(1);
		expect(target.querySelector('[data-testid="stale-banner"]')).toBeNull();
	});

	it('refreshes when the editor reports a save', async () => {
		api.getStaleResults.mockResolvedValueOnce({ ...STALE, ctcf: [] }).mockResolvedValue(STALE);
		await render({ kind: 'ctcf' });
		expect(button()).toBeNull();
		core.saveListener!({ handle: 1, state: 'dirty', message: null, saved_at: null });
		await flush();
		expect(api.getStaleResults).toHaveBeenCalledTimes(1);
		core.saveListener!({ handle: 1, state: 'saved', message: null, saved_at: '2026-12-03T10:00:00Z' });
		await flush();
		expect(api.getStaleResults).toHaveBeenCalledTimes(1); // asked a moment later, not at once
		await new Promise((r) => setTimeout(r, 300));
		await flush();
		flushSync();
		expect(api.getStaleResults).toHaveBeenCalledTimes(2);
		expect(button()).not.toBeNull();
	});

	it('a save reported as the banner goes asks nothing for a session that may be gone', async () => {
		api.getStaleResults.mockResolvedValue(STALE);
		await render({ kind: 'ctcf' });
		expect(api.getStaleResults).toHaveBeenCalledTimes(1);
		core.saveListener!({ handle: 1, state: 'saved', message: null, saved_at: '2026-12-03T10:00:00Z' });
		unmount(app!);
		app = null;
		await new Promise((r) => setTimeout(r, 300));
		expect(api.getStaleResults).toHaveBeenCalledTimes(1);
	});

	it('asks nothing for a session the window no longer shows', async () => {
		api.getStaleResults.mockResolvedValue(STALE);
		windowSession.set('s2');
		await render({ kind: 'ctcf' });
		expect(api.getStaleResults).not.toHaveBeenCalled();
		expect(target.querySelector('[data-testid="stale-banner"]')).toBeNull();
	});

	it('a failed update says why and keeps the banner', async () => {
		api.getStaleResults.mockResolvedValue(STALE);
		api.updateQuantification.mockRejectedValue(new Error('Nothing to update'));
		await render({ kind: 'ctcf' });
		button()!.click();
		await flush();
		await flush();
		flushSync();
		expect(target.textContent).toContain('Nothing to update');
		expect(button()).not.toBeNull();
	});
});
