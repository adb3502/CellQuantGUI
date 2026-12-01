import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { get } from 'svelte/store';

const { gotoMock, scanMock, route } = vi.hoisted(() => ({
	gotoMock: vi.fn(),
	scanMock: vi.fn(),
	route: { path: '/segmentation' }
}));
vi.mock('$app/navigation', () => ({ goto: gotoMock }));
vi.mock('$app/stores', () => ({
	page: {
		subscribe: (run: (v: unknown) => void) => {
			run({ url: { pathname: route.path } });
			return () => {};
		}
	}
}));
vi.mock('$api/client', async (orig) => ({
	...(await orig<typeof import('$api/client')>()),
	scanExperiment: scanMock
}));

import { conditions, experimentPath, pendingScanFolder, setProjectAccess } from '$stores/experiment';
import { sessionId } from '$stores/session';
import ReadOnlyBanner from './ReadOnlyBanner.svelte';

describe('ReadOnlyBanner', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;

	const render = () => {
		app = mount(ReadOnlyBanner, { target });
		flushSync();
	};

	beforeEach(() => {
		gotoMock.mockReset();
		scanMock.mockReset();
		route.path = '/segmentation';
		conditions.set([]);
		sessionId.set(null);
		setProjectAccess({});
		experimentPath.set(null);
		pendingScanFolder.set(null);
		target = document.createElement('div');
		document.body.append(target);
	});

	afterEach(() => {
		unmount(app);
		target.remove();
	});

	it('shows nothing for a writable project', () => {
		render();
		expect(target.textContent?.trim()).toBe('');
	});

	it('names the holder when another window has the project', () => {
		setProjectAccess({ read_only: true, locked_by: 'alice' });
		render();
		expect(target.textContent).toContain(
			'Read-only — this project is open in another CellQuant window (alice). You can look, but changes are disabled.'
		);
		expect(target.querySelector('strong')?.textContent).toBe('alice');
	});

	it('says the folder is not writable when there is no holder', () => {
		setProjectAccess({ read_only: true, locked_by: null });
		render();
		expect(target.textContent).toContain(
			'Read-only — this folder cannot be written by this Windows account. You can look, but changes are disabled.'
		);
		expect(target.textContent).not.toContain('another CellQuant window');
	});

	const tryAgain = () =>
		[...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Try again'))!.click();
	const tick = () => new Promise((r) => setTimeout(r, 0));

	it('Try again from another page re-scans the same folder in place, without navigating', async () => {
		setProjectAccess({ read_only: true, locked_by: 'alice' });
		experimentPath.set('C:\\Saini Lab\\run 1');
		scanMock.mockImplementation(async () => {
			setProjectAccess({ read_only: false, locked_by: null });
			return { session_id: 's2', conditions: [{ name: 'A' }] };
		});
		render();
		tryAgain();
		await tick();
		flushSync();
		expect(scanMock).toHaveBeenCalledWith('C:\\Saini Lab\\run 1', undefined);
		expect(gotoMock).not.toHaveBeenCalled();
		expect(get(sessionId)).toBe('s2');
		expect(target.querySelector('button')).toBeNull();
	});

	it("on the experiment page it hands the folder to that page's own scan", () => {
		route.path = '/experiment';
		setProjectAccess({ read_only: true, locked_by: 'alice' });
		experimentPath.set('C:\\Saini Lab\\run 1');
		render();
		tryAgain();
		expect(get(pendingScanFolder)).toBe('C:\\Saini Lab\\run 1');
		expect(scanMock).not.toHaveBeenCalled();
		expect(gotoMock).not.toHaveBeenCalled();
	});

	it('disappears once a scan reports the project writable', () => {
		setProjectAccess({ read_only: true, locked_by: 'alice' });
		render();
		expect(target.querySelector('button')).not.toBeNull();
		setProjectAccess({ read_only: false, locked_by: null });
		flushSync();
		expect(target.querySelector('button')).toBeNull();
		expect(target.textContent?.trim()).toBe('');
	});
});
