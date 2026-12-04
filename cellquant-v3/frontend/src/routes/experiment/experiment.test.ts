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

import { get } from 'svelte/store';
import { pendingScanFolder, setProjectAccess, experimentPath, channelRoles } from '$stores/experiment';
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
});
