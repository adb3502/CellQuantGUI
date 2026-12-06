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

import { get } from 'svelte/store';
import { pendingScanFolder, setProjectAccess, experimentPath, channelRoles } from '$stores/experiment';
import { sessionId } from '$stores/session';
import { segTaskId, segCompletedImages } from '$stores/segmentation';
import { quantTaskId } from '$stores/quantification';
import Page from './+page.svelte';
import WithContextBar from '$lib/components/studio/__fixtures__/WithContextBar.svelte';
import { conditions, detection } from '$stores/experiment';
import { addRecent, recents, removeRecent } from '$lib/shell/recents';
import { getCommand, runCommand } from '$lib/shell/commands';
import { getControl } from '$lib/shell/controls';
import { applyProposalFlow } from '$lib/ai/apply';
import { kbControlIds, roundTrip } from '$lib/ai/roundtrip-test';
import type { ApplyRequest, Proposal } from '$lib/ai/types';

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

	async function rescan(readOnly: boolean, detection?: Record<string, unknown>) {
		scanMock.mockImplementation(async () => {
			const r = scanResult(readOnly);
			if (detection) {
				Object.assign(r.detection, detection);
				const chans = Object.fromEntries((r.detection.channel_suffixes as string[]).map((s) => [s, `${s}.tif`]));
				r.conditions[0].image_sets[0].channels = chans as { C1: string };
			}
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

	const THREE_CHANNELS = {
		channel_suffixes: ['C1', 'C2', 'C3'], suggested_nuclear: 'C1', suggested_cyto: 'C2', suggested_markers: ['C3']
	};

	it('new channels start with Nuc and Cyto off whatever their role', async () => {
		await rescan(false, THREE_CHANNELS);
		const roles = get(channelRoles);
		expect(roles.map((r) => r.role)).toEqual(['nuclear', 'whole_cell', 'marker']);
		expect(roles.every((r) => !r.isNuclearQuant && !r.isCytoQuant)).toBe(true);
		const headers = [...target.querySelectorAll('th')].map((th) => th.textContent?.trim());
		expect(headers).toContain('Nucleus');
		expect(headers).toContain('Cytoplasm');
		const nuc = target.querySelector<HTMLTableCellElement>('th[data-col="nucleus"]')!;
		const cyto = target.querySelector<HTMLTableCellElement>('th[data-col="cytoplasm"]')!;
		expect(nuc.title).toContain('Measure this channel inside the nucleus');
		expect(cyto.title).toContain('Measure this channel in the cell outside the nucleus');
		const boxes = [...target.querySelectorAll<HTMLInputElement>('input[data-col="nucleus"], input[data-col="cytoplasm"]')];
		expect(boxes).toHaveLength(6);
		expect(boxes.every((b) => !b.checked && !b.disabled)).toBe(true);
		expect(target.querySelector('[data-testid="region-blocked"]')).toBeNull();
	});

	it('Nuc and Cyto are disabled with the reason shown when no nuclear channel is set', async () => {
		await rescan(false); // one channel, no nuclear stain
		const boxes = [...target.querySelectorAll<HTMLInputElement>('input[data-col="nucleus"], input[data-col="cytoplasm"]')];
		expect(boxes).toHaveLength(2);
		expect(boxes.every((b) => b.disabled)).toBe(true);
		expect(boxes[0].title).toMatch(/nuclear channel/i);
		expect(target.querySelector('[data-testid="region-blocked"]')?.textContent).toMatch(/nuclear channel/i);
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

	it('the channel table has Use, Suffix, Name, Role, Seg, Quant, Mito, Nucleus, Cytoplasm and LUT, and edits call saveChannelConfig', async () => {
		await rescan(false);
		const table = target.querySelector('[data-testid=setup-channels] table') as HTMLTableElement;
		const headers = [...table.querySelectorAll('th')].map((th) => th.textContent?.trim());
		expect(headers).toEqual(['Use', 'Suffix', 'Name', 'Role', 'Seg', 'Quant', 'Mito', 'Nucleus', 'Cytoplasm', 'LUT']);
		configureMock.mockClear();
		const name = table.querySelector<HTMLInputElement>('tbody input[aria-label^="Name of channel"]')!;
		name.value = 'TMRM';
		name.dispatchEvent(new Event('input', { bubbles: true }));
		name.dispatchEvent(new Event('change', { bubbles: true }));
		await tick();
		expect(configureMock).toHaveBeenCalledTimes(1);
		expect(configureMock.mock.calls[0][1].marker_names).toEqual(['TMRM']);
	});

	it('opening another folder forgets the segmentation and quantification runs', async () => {
		segTaskId.set('old-seg');
		segCompletedImages.set([{ condition: 'Old', baseName: 'img' }]);
		quantTaskId.set('old-quant');
		await rescan(false);
		expect(get(segTaskId)).toBeNull();
		expect(get(segCompletedImages)).toEqual([]);
		expect(get(quantTaskId)).toBeNull();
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

	it('registers every Setup control of the knowledge base with real get/set', async () => {
		await rescan(false);
		for (const id of kbControlIds('experiment')) expect(getControl(id), id).toBeDefined();
		expect(getControl('experiment.channel.role')!.get!(null)).toEqual({ C1: 'marker' });
	});

	it('a channel-role proposal applies through the table: current rows go to /apply first, then the same save as a person', async () => {
		await rescan(false);
		configureMock.mockClear();
		const rows = getControl('experiment.channel_table')!.get!(null) as { suffix: string; role: string }[];
		const proposal: Proposal = {
			id: 'p1', kind: 'channel_roles', title: 't', reason: '', session_id: 's-rw', navigate: null, changes: null,
			channel_roles: [{ suffix: 'C1', from: { role: 'marker', name: 'C1', useForSegmentation: false, quantify: true, isMitochondrial: false },
				to: { role: 'nuclear', name: 'DAPI', useForSegmentation: true, quantify: false, isMitochondrial: null } }],
			run: null, export: null
		};
		const order: string[] = [];
		const applyMock = vi.fn(async (_id: string, body: ApplyRequest) => {
			order.push('apply');
			expect(body.current_roles).toEqual(rows); // the table as it is now
			expect(configureMock).not.toHaveBeenCalled(); // nothing changed before the engine agreed
			return { status: 'ok' };
		});
		const r = await applyProposalFlow(proposal, {
			navigate: vi.fn(), params: async () => [], sessionId: () => 's-rw', applyProposal: applyMock, reportOutcome: vi.fn(async () => undefined)
		});
		await tick();
		flushSync();
		expect(r).toEqual({ state: 'applied' });
		expect(order).toEqual(['apply']);
		const row = (getControl('experiment.channel_table')!.get!(null) as Record<string, unknown>[])[0];
		expect(row).toMatchObject({ suffix: 'C1', role: 'nuclear', name: 'DAPI', useForSegmentation: true, quantify: false });
		// The page's own save path ran: the engine was configured with C1 as the nuclear channel.
		expect(configureMock).toHaveBeenCalledWith('s-rw', expect.objectContaining({ nuclear_suffix: 'C1' }));
		const select = target.querySelector<HTMLSelectElement>('[data-cq-control="experiment.channel.role"] select')!;
		expect(select.value).toBe('nuclear');
	});

	async function scanThree(saved: unknown[] | null) {
		const r = {
			...scanResult(false),
			detection: {
				channel_suffixes: ['Actin', 'DNA', 'Mito'],
				suggested_nuclear: 'DNA',
				suggested_cyto: 'Actin',
				suggested_markers: ['Mito']
			}
		};
		scanMock.mockImplementation(async () => {
			setProjectAccess(r);
			return r;
		});
		const client = await import('$api/client');
		vi.mocked(client.loadChannelRoles).mockResolvedValueOnce({ roles: saved } as never);
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		pendingScanFolder.set('C:\\Saini Lab\\sample');
		await tick();
		flushSync();
		return getControl('experiment.channel.name')!.get!(null);
	}

	it('a whole-cell channel is named after its file token, not "TL"', async () => {
		const names = (await scanThree(null)) as Record<string, string>;
		expect(names.Actin).toBe('Actin');
		expect(names.Mito).toBe('Mito');
	});

	it('a saved session keeps the channel names a person typed', async () => {
		const row = (suffix: string, role: string, name: string) => ({
			suffix, role, name, color: '#ffffff', useForSegmentation: role === 'whole_cell', quantify: role === 'marker',
			isMitochondrial: false, isNuclearQuant: role === 'nuclear', isCytoQuant: role === 'whole_cell', excluded: false
		});
		const names = await scanThree([row('Actin', 'whole_cell', 'TL'), row('DNA', 'nuclear', 'Hoechst'), row('Mito', 'marker', 'MitoTracker')]);
		expect(names).toEqual({ Actin: 'TL', DNA: 'Hoechst', Mito: 'MitoTracker' });
	});

	it('a per-channel column round-trips; an unknown channel or a bad value changes nothing', async () => {
		await rescan(false);
		const ok = await roundTrip('experiment.channel.name', { C1: 'Hoechst' });
		expect(ok.result).toEqual({ state: 'applied' });
		expect(ok.sent.current[0].value).toEqual({ C1: 'C1' });
		expect(ok.after).toEqual({ C1: 'Hoechst' });
		const bad = await roundTrip('experiment.channel.role', { C9: 'nuclear' });
		expect(bad.result.state).toBe('failed');
		expect(bad.after).toEqual({ C1: 'marker' });
		const stale = await roundTrip('experiment.channel.quantify', { C1: false }, { refuse: { status: 409, stale: ['experiment.channel.quantify'] } });
		expect(stale.result.state).toBe('stale');
		expect(stale.after).toEqual(stale.from);
	});

});
