import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

const { scanMock, configureMock, gotoMock, browseMock, saveRolesMock } = vi.hoisted(() => ({
	scanMock: vi.fn(),
	configureMock: vi.fn(),
	gotoMock: vi.fn(async () => {}),
	browseMock: vi.fn(),
	saveRolesMock: vi.fn()
}));

vi.mock('$app/navigation', () => ({ goto: gotoMock }));

vi.mock('$api/client', async (orig) => ({
	...(await orig<typeof import('$api/client')>()),
	scanExperiment: scanMock,
	configureChannels: configureMock,
	loadChannelRoles: vi.fn().mockResolvedValue({ roles: null }),
	saveChannelRoles: saveRolesMock,
	browseFolder: browseMock,
	getImageMetadata: vi.fn().mockResolvedValue({ width: 64, height: 32, n_channels: 1, dtype: 'uint16', tile_levels: 1 })
}));

import { pendingScanFolder, setProjectAccess, experimentPath } from '$stores/experiment';
import { sessionId } from '$stores/session';
import Page from './+page.svelte';
import WithContextBar from '$lib/components/studio/__fixtures__/WithContextBar.svelte';
import { conditions, detection } from '$stores/experiment';
import { addRecent, recents, removeRecent } from '$lib/shell/recents';
import { get } from 'svelte/store';
import { getCommand, runCommand } from '$lib/shell/commands';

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
		saveRolesMock.mockReset();
		saveRolesMock.mockResolvedValue({ status: 'ok', path: 'x' });
		gotoMock.mockClear();
		conditions.set([]);
		detection.set(null);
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
		conditions.set([]);
		detection.set(null);
		for (const r of get(recents)) removeRecent(r.path);
	});

	async function rescan(readOnly: boolean) {
		scanMock.mockImplementation(async () => {
			const r = scanResult(readOnly);
			setProjectAccess(r);
			return r;
		});
		app = mount(WithContextBar, { target, props: { page: Page } });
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

	it('the folder field keeps its placeholder and Enter scans', async () => {
		scanMock.mockResolvedValue(scanResult(false));
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		const box = target.querySelector<HTMLInputElement>("input[placeholder^='Select experiment folder']")!;
		expect(box).not.toBeNull();
		expect(box.closest('.test-context')).not.toBeNull(); // it lives in the context bar
		box.value = 'C:\\Saini Lab\\data';
		box.dispatchEvent(new Event('input', { bubbles: true }));
		box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
		await tick();
		expect(scanMock).toHaveBeenCalledWith('C:\\Saini Lab\\data', 'C:\\Saini Lab/data_output');
	});

	it('Detection shows Total active/total', async () => {
		await rescan(false);
		flushSync();
		const total = target.querySelector('[data-testid=setup-total]') as HTMLElement;
		expect(total.textContent?.replace(/\s+/g, ' ').trim()).toBe('Total 1/1');
	});

	it('the empty state offers Open folder… and the recent experiments', async () => {
		addRecent('D:\\Imaging\\2026-11-28_HeLa');
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		const empty = target.querySelector('[data-testid=setup-empty]') as HTMLElement;
		expect(empty.textContent).toContain('Choose a folder of TIFFs. Each sub-folder becomes a condition.');
		const open = [...empty.querySelectorAll('button')].find((b) => b.textContent?.trim() === 'Open folder…');
		expect(open).toBeTruthy();
		const recent = target.querySelector('[data-testid=setup-recents] button.recent') as HTMLButtonElement;
		expect(recent.textContent).toContain('2026-11-28_HeLa');
		scanMock.mockResolvedValue(scanResult(false));
		recent.click();
		await tick();
		expect(scanMock.mock.calls[0][0]).toBe('D:\\Imaging\\2026-11-28_HeLa');
	});

	it('the channel table has Use, Suffix, Name, Role, Seg, Quant, Mito and LUT, and edits call saveChannelConfig', async () => {
		await rescan(false);
		const table = target.querySelector('[data-testid=setup-channels] table') as HTMLTableElement;
		const headers = [...table.querySelectorAll('th')].map((th) => th.textContent?.trim());
		expect(headers).toEqual(['Use', 'Suffix', 'Name', 'Role', 'Seg', 'Quant', 'Mito', 'LUT']);
		configureMock.mockClear();
		const name = table.querySelector<HTMLInputElement>('tbody input[aria-label^="Name of channel"]')!;
		name.value = 'TMRM';
		name.dispatchEvent(new Event('input', { bubbles: true }));
		name.dispatchEvent(new Event('change', { bubbles: true }));
		await tick();
		expect(configureMock).toHaveBeenCalledTimes(1);
		expect(configureMock.mock.calls[0][1].marker_names).toEqual(['TMRM']);
	});

	it('a successful scan adds the folder to the recent experiments', async () => {
		await rescan(false);
		expect(get(recents).map((r) => r.path)).toEqual(['C:\\Saini Lab\\data']);
	});

	it('commands: Open folder… picks and scans; Next: Segment goes to Segment', async () => {
		scanMock.mockResolvedValue(scanResult(false));
		browseMock.mockResolvedValue('E:\\exp two');
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		expect(getCommand('run.main')?.enabled?.()).toBe(false); // nothing open yet
		await runCommand('file.open-folder');
		await tick();
		expect(scanMock.mock.calls[0][0]).toBe('E:\\exp two');
		flushSync();
		expect(await runCommand('run.main')).toBe(true);
		expect(gotoMock).toHaveBeenCalledWith('/segmentation');
	});

	it('the page renders inside <Workspace> with no legacy classes', async () => {
		await rescan(false);
		expect(target.querySelector('.cq-workspace[data-workspace=setup]')).not.toBeNull();
		for (const legacy of ['.section-header', '.stat-card', '.font-ui', '.panel', '.btn'])
			expect(target.querySelector(legacy), legacy).toBeNull();
	});
});
