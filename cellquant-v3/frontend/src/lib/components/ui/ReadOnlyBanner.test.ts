import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { get } from 'svelte/store';

const { gotoMock } = vi.hoisted(() => ({ gotoMock: vi.fn() }));
vi.mock('$app/navigation', () => ({ goto: gotoMock }));

import { experimentPath, pendingScanFolder, setProjectAccess } from '$stores/experiment';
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

	it("Try again hands the same folder to the experiment page's own scan", () => {
		setProjectAccess({ read_only: true, locked_by: 'alice' });
		experimentPath.set('C:\\Saini Lab\\run 1');
		render();
		const button = [...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Try again'))!;
		button.click();
		expect(get(pendingScanFolder)).toBe('C:\\Saini Lab\\run 1');
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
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
