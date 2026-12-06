import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { get } from 'svelte/store';

const { gotoMock, drop } = vi.hoisted(() => ({
	gotoMock: vi.fn(),
	drop: {
		handler: null as null | ((p: string) => void),
		onHover: null as null | ((a: boolean) => void),
		onUnreachable: null as null | (() => void)
	}
}));

vi.mock('$app/navigation', () => ({ goto: gotoMock }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));
vi.mock('$lib/desktop', () => ({
	onFolderDropped: (h: (p: string) => void, o: { onHover?: (a: boolean) => void; onUnreachable?: () => void }) => {
		drop.handler = h;
		drop.onHover = o.onHover ?? null;
		drop.onUnreachable = o.onUnreachable ?? null;
		return () => {};
	}
}));

import { setEngineForTest } from '$api/base';
import { authToken } from '$stores/auth';
import { segRunning } from '$stores/segmentation';
import { quantRunning } from '$stores/quantification';
import { pendingScanFolder, scanInProgress } from '$stores/experiment';
import FolderDrop from './FolderDrop.svelte';

const ready = (state: 'Ready' | 'Starting' | 'Failed' = 'Ready') =>
	setEngineForTest({ state, base_url: '', token: '', error: null, log_path: '' });

describe('FolderDrop', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;

	beforeEach(() => {
		gotoMock.mockReset();
		pendingScanFolder.set(null);
		segRunning.set(false);
		quantRunning.set(false);
		scanInProgress.set(false);
		authToken.set('jwt');
		ready();
		target = document.createElement('div');
		document.body.appendChild(target);
		app = mount(FolderDrop, { target });
		flushSync();
	});
	afterEach(() => {
		unmount(app);
		target.remove();
	});

	it('opens the dropped folder on the experiment page', () => {
		drop.handler!('D:\\test dataset');
		expect(get(pendingScanFolder)).toBe('D:\\test dataset');
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('ignores a drop while signed out', () => {
		authToken.set(null);
		drop.handler!('D:\\test dataset');
		expect(get(pendingScanFolder)).toBeNull();
		expect(gotoMock).not.toHaveBeenCalled();
	});

	it('ignores a drop while the engine is not Ready', () => {
		ready('Starting');
		drop.handler!('D:\\test dataset');
		expect(get(pendingScanFolder)).toBeNull();
		expect(gotoMock).not.toHaveBeenCalled();
	});

	it('ignores a drop while a scan is already running', () => {
		scanInProgress.set(true);
		drop.handler!('D:\\test dataset');
		flushSync();
		expect(get(pendingScanFolder)).toBeNull();
		expect(gotoMock).not.toHaveBeenCalled();
		expect(target.textContent).not.toContain('Open a different experiment?');
	});

	it('says so, without blocking, when the dropped location is not reachable', () => {
		drop.onUnreachable!();
		flushSync();
		expect(target.querySelector('[role="status"]')?.textContent).toBe('That location is not reachable.');
		expect(gotoMock).not.toHaveBeenCalled();
	});

	it('asks first while an analysis is running, and only opens on confirmation', () => {
		// The confirmation renders in the top-level dialog layer, not inside the drop target.
		quantRunning.set(true);
		drop.handler!('D:\\test dataset');
		flushSync();
		expect(gotoMock).not.toHaveBeenCalled();
		expect(document.body.textContent).toContain('Open a different experiment?');

		const buttons = [...document.querySelectorAll('button')];
		buttons.find((b) => b.textContent?.includes('Keep working'))!.click();
		flushSync();
		expect(get(pendingScanFolder)).toBeNull();
		expect(document.body.textContent).not.toContain('Open a different experiment?');

		drop.handler!('D:\\test dataset');
		flushSync();
		[...document.querySelectorAll('button')].find((b) => b.textContent?.includes('Open folder'))!.click();
		expect(get(pendingScanFolder)).toBe('D:\\test dataset');
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('shows the overlay while a drag hovers, only when a drop would be accepted', () => {
		drop.onHover!(true);
		flushSync();
		expect(target.textContent).toContain('Drop a folder to open it');
		drop.onHover!(false);
		flushSync();
		expect(target.textContent).not.toContain('Drop a folder');

		authToken.set(null);
		drop.onHover!(true);
		flushSync();
		expect(target.textContent).not.toContain('Drop a folder');
	});
});
