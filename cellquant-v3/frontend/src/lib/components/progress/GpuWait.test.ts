import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

const { cancelTaskMock } = vi.hoisted(() => ({ cancelTaskMock: vi.fn() }));
vi.mock('$api/client', async (orig) => ({
	...(await orig<typeof import('$api/client')>()),
	cancelTask: cancelTaskMock
}));

import GpuWait from './GpuWait.svelte';

const tick = () => new Promise((r) => setTimeout(r, 0));

describe('GpuWait', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;
	const oncancelled = vi.fn();

	const cancelButton = () =>
		[...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Cancel'))!;

	beforeEach(() => {
		cancelTaskMock.mockReset();
		oncancelled.mockReset();
		target = document.createElement('div');
		document.body.append(target);
		app = mount(GpuWait, {
			target,
			props: { taskId: 'task-1', message: 'Waiting for GPU — in use by alice', oncancelled }
		});
		flushSync();
	});

	afterEach(() => {
		unmount(app);
		target.remove();
	});

	it('shows the engine message verbatim and an indeterminate bar with no percent', () => {
		expect(target.textContent).toContain('Waiting for GPU — in use by alice');
		expect(target.textContent).not.toContain('%');
		const bar = target.querySelector('[role="progressbar"]')!;
		expect(bar.hasAttribute('aria-valuenow')).toBe(false);
	});

	it('Cancel cancels that task and tells the page', async () => {
		cancelTaskMock.mockResolvedValueOnce(true);
		cancelButton().click();
		await tick();
		expect(cancelTaskMock).toHaveBeenCalledWith('task-1');
		expect(oncancelled).toHaveBeenCalledTimes(1);
	});

	it('does not report a cancel that did not happen', async () => {
		cancelTaskMock.mockResolvedValueOnce(false);
		cancelButton().click();
		await tick();
		expect(oncancelled).not.toHaveBeenCalled();
	});

	it('shows why a cancel failed and stays waiting', async () => {
		cancelTaskMock.mockRejectedValueOnce(new Error('engine gone'));
		cancelButton().click();
		await tick();
		flushSync();
		expect(target.textContent).toContain('engine gone');
		expect(oncancelled).not.toHaveBeenCalled();
	});
});
