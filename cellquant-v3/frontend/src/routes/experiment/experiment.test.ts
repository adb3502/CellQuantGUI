import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

const { scanMock, configureMock } = vi.hoisted(() => ({ scanMock: vi.fn(), configureMock: vi.fn() }));

vi.mock('$api/client', async (orig) => ({
	...(await orig<typeof import('$api/client')>()),
	scanExperiment: scanMock,
	configureChannels: configureMock,
	loadChannelRoles: vi.fn().mockResolvedValue({ roles: null }),
	saveChannelRoles: vi.fn().mockResolvedValue({ status: 'ok', path: 'x' })
}));

import { pendingScanFolder, setProjectAccess, experimentPath } from '$stores/experiment';
import { sessionId } from '$stores/session';
import Page from './+page.svelte';

const tick = () => new Promise((r) => setTimeout(r, 20));

const scanResult = (readOnly: boolean) => ({
	session_id: readOnly ? 's-ro' : 's-rw',
	conditions: [{ name: 'A', n_image_sets: 1, image_sets: [{ base_name: 'i1', channels: { C1: 'p.tif' } }] }],
	detection: {
		channel_suffixes: ['C1'],
		suggested_nuclear: null,
		suggested_cyto: null,
		suggested_markers: ['C1']
	},
	output_path: 'C:/data_output',
	read_only: readOnly,
	locked_by: readOnly ? 'alice' : null
});

describe('experiment page re-scan', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;

	beforeEach(() => {
		scanMock.mockReset();
		configureMock.mockReset();
		configureMock.mockResolvedValue(undefined);
		setProjectAccess({});
		sessionId.set(null);
		pendingScanFolder.set(null);
		target = document.createElement('div');
		document.body.append(target);
	});

	afterEach(() => {
		unmount(app);
		target.remove();
		setProjectAccess({});
		sessionId.set(null);
		experimentPath.set(null);
	});

	async function rescan(readOnly: boolean) {
		scanMock.mockImplementation(async () => {
			const r = scanResult(readOnly);
			setProjectAccess(r);
			return r;
		});
		app = mount(Page, { target });
		flushSync();
		pendingScanFolder.set('C:\\Saini Lab\\data');
		await tick();
		flushSync();
	}

	it('configures the new session when the re-scan comes back writable', async () => {
		await rescan(false);
		expect(scanMock).toHaveBeenCalledTimes(1);
		expect(configureMock).toHaveBeenCalledTimes(1);
		expect(configureMock.mock.calls[0][0]).toBe('s-rw');
	});

	it('does not try to configure a session that is still read-only', async () => {
		await rescan(true);
		expect(scanMock).toHaveBeenCalledTimes(1);
		expect(configureMock).not.toHaveBeenCalled();
		expect(target.querySelector('.error-text')).toBeNull();
	});

	it('the channel table offers no Nuc / Cyto region columns (nothing measures them)', async () => {
		await rescan(false);
		const headers = [...target.querySelectorAll('th')].map((th) => th.textContent?.trim());
		expect(headers).toContain('Mito');
		expect(headers).not.toContain('Nuc');
		expect(headers).not.toContain('Cyto');
	});
});
