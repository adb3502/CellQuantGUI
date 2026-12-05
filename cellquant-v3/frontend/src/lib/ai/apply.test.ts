import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AiHttpError } from './client';
import { applyProposalFlow, dismissProposal, NOT_ON_SCREEN, SETTER_FAILED, type ApplyDeps } from './apply';
import { clearControlsForTest, HIGHLIGHT_CLASS, registerControl, uiSnapshot } from './controls';
import type { KbParam, Proposal } from './types';

const PARAMS = [
	{ id: 'segmentation.flow_threshold', control: 'segmentation.flow_threshold' },
	{ id: 'segmentation.diameter', control: 'segmentation.diameter' },
	{ id: 'segmentation.override.diameter', control: 'segmentation.override.diameter' },
	{ id: 'quantification.qc.min_solidity', control: 'quantification.qc.min_solidity' },
	{ id: 'quantification.outlier_threshold', control: 'quantification.outlier_threshold' }
] as KbParam[];

function settings(changes: [string, unknown, unknown, (string | null)?][]): Proposal {
	return {
		id: 'p1', kind: 'settings', title: 't', reason: 'r', session_id: 's1',
		navigate: { screen: 'segmentation', control: changes[0][0], route: '/segmentation' },
		changes: changes.map(([param_id, from_value, to_value, condition]) => ({
			param_id, label: param_id, unit: '', condition: condition ?? null, from_value, to_value })),
		channel_roles: null, run: null, export: null
	};
}

/** A page's state, with the order of everything that touched it. */
const log: string[] = [];
const page: Record<string, unknown> = {};

function field(id: string, initial: unknown) {
	page[id] = initial;
	const el = document.createElement('input');
	document.body.append(el);
	return registerControl(id, {
		get: () => page[id],
		set: (v) => {
			log.push(`set ${id}=${String(v)}`);
			page[id] = v;
		},
		element: () => el
	});
}

function makeDeps(apply: ApplyDeps['applyProposal'] = async () => {
	log.push('apply');
	return { status: 'ok' };
}): ApplyDeps & { outcomes: string[] } {
	const outcomes: string[] = [];
	return {
		outcomes,
		navigate: vi.fn(async (route: string) => {
			log.push(`goto ${route}`);
		}),
		params: async () => PARAMS,
		sessionId: () => 's1',
		applyProposal: vi.fn(apply),
		reportOutcome: vi.fn(async (_id, o) => {
			outcomes.push(o);
		}),
		waitMs: 50
	};
}

beforeEach(() => {
	log.length = 0;
	for (const k of Object.keys(page)) delete page[k];
	clearControlsForTest();
	document.body.innerHTML = '';
});
afterEach(() => clearControlsForTest());

describe('apply flow', () => {
	it('sends the CURRENT values to /apply first, and sets only after it agreed', async () => {
		field('segmentation.flow_threshold', 0.45); // changed by hand since the suggestion (0.4)
		const deps = makeDeps();
		const r = await applyProposalFlow(settings([['segmentation.flow_threshold', 0.4, 0.6]]), deps);
		expect(r).toEqual({ state: 'applied' });
		expect(deps.applyProposal).toHaveBeenCalledWith('p1', {
			session_id: 's1', force: false,
			current: [{ param_id: 'segmentation.flow_threshold', condition: null, value: 0.45 }]
		});
		expect(log).toEqual(['apply', 'set segmentation.flow_threshold=0.6']);
		expect(deps.outcomes).toEqual(['applied']);
		expect(document.querySelector(`.${HIGHLIGHT_CLASS}`)).not.toBeNull();
	});

	it('a stale proposal changes nothing and says which settings changed', async () => {
		field('segmentation.flow_threshold', 0.45);
		const deps = makeDeps(async () => {
			log.push('apply');
			throw new AiHttpError(409, 'These settings changed after the suggestion. Apply anyway?',
				['segmentation.flow_threshold']);
		});
		const r = await applyProposalFlow(settings([['segmentation.flow_threshold', 0.4, 0.6]]), deps);
		expect(r).toEqual({ state: 'stale', stale: ['segmentation.flow_threshold'],
			message: 'These settings changed after the suggestion. Apply anyway?' });
		expect(page['segmentation.flow_threshold']).toBe(0.45);
		expect(log).toEqual(['apply']);
		expect(deps.outcomes).toEqual(['stale']);
	});

	it('Apply anyway sends force and then sets', async () => {
		field('segmentation.flow_threshold', 0.45);
		const deps = makeDeps();
		await applyProposalFlow(settings([['segmentation.flow_threshold', 0.4, 0.6]]), deps, true);
		expect((deps.applyProposal as ReturnType<typeof vi.fn>).mock.calls[0][1].force).toBe(true);
		expect(page['segmentation.flow_threshold']).toBe(0.6);
	});

	it.each([
		[423, 'Project is open read-only — in use by zoe'],
		[409, 'This suggestion was for a different experiment and can no longer be applied.'],
		[422, 'Flow threshold must be between 0 and 3.']
	])('a refusal (%i) changes nothing and shows the plain sentence', async (status, detail) => {
		field('segmentation.flow_threshold', 0.4);
		const deps = makeDeps(async () => {
			throw new AiHttpError(status, detail);
		});
		const r = await applyProposalFlow(settings([['segmentation.flow_threshold', 0.4, 0.6]]), deps);
		expect(r).toEqual({ state: 'refused', status, message: detail });
		expect(page['segmentation.flow_threshold']).toBe(0.4);
		expect(deps.outcomes).toEqual(['failed']);
	});

	it('an unreachable engine changes nothing', async () => {
		field('segmentation.flow_threshold', 0.4);
		const deps = makeDeps(async () => {
			throw new TypeError('fetch failed');
		});
		expect((await applyProposalFlow(settings([['segmentation.flow_threshold', 0.4, 0.6]]), deps)).state).toBe(
			'unavailable'
		);
		expect(page['segmentation.flow_threshold']).toBe(0.4);
	});

	it('opens the proposal screen and waits for its controls to register', async () => {
		const deps = makeDeps();
		deps.navigate = vi.fn(async (route: string) => {
			log.push(`goto ${route}`);
			setTimeout(() => field('segmentation.diameter', 30), 5); // the page mounts a moment later
		});
		const r = await applyProposalFlow(settings([['segmentation.diameter', 30, 16]]), deps);
		expect(r.state).toBe('applied');
		expect(log).toEqual(['goto /segmentation', 'apply', 'set segmentation.diameter=16']);
	});

	it('when the controls never register, nothing is asked or changed', async () => {
		const deps = makeDeps();
		const r = await applyProposalFlow(settings([['segmentation.diameter', 30, 16]]), deps);
		expect(r).toEqual({ state: 'unavailable', message: NOT_ON_SCREEN });
		expect(deps.applyProposal).not.toHaveBeenCalled();
	});

	it('a control that cannot set is refused before asking the engine', async () => {
		registerControl('segmentation.diameter', { get: () => 30 });
		const deps = makeDeps();
		expect((await applyProposalFlow(settings([['segmentation.diameter', 30, 16]]), deps)).state).toBe('unavailable');
		expect(deps.applyProposal).not.toHaveBeenCalled();
	});

	it('per-condition values are read and set with their condition', async () => {
		const calls: unknown[] = [];
		registerControl('segmentation.override.diameter', {
			get: (c) => (calls.push(['get', c]), null),
			set: (v, c) => void calls.push(['set', v, c])
		});
		const deps = makeDeps();
		await applyProposalFlow(settings([['segmentation.override.diameter', null, 20, 'FCCP 1uM']]), deps);
		expect(calls).toEqual([['get', 'FCCP 1uM'], ['set', 20, 'FCCP 1uM']]);
		expect((deps.applyProposal as ReturnType<typeof vi.fn>).mock.calls[0][1].current[0].condition).toBe('FCCP 1uM');
	});

	it('a setter that throws reports failed', async () => {
		registerControl('segmentation.diameter', {
			get: () => 30,
			set: () => {
				throw new Error('page refused');
			}
		});
		const deps = makeDeps();
		expect(await applyProposalFlow(settings([['segmentation.diameter', 30, 16]]), deps)).toEqual({
			state: 'failed', message: SETTER_FAILED });
		expect(deps.outcomes).toEqual(['failed']);
	});

	it('a run presses the page button only after /apply re-checked it', async () => {
		const run = vi.fn(() => void log.push('run'));
		registerControl('segmentation.run', { activate: run });
		const p: Proposal = { ...settings([['segmentation.diameter', 1, 2]]), kind: 'run', changes: null,
			navigate: { screen: 'segmentation', control: 'segmentation.run', route: '/segmentation' },
			run: { action: 'segmentation', image_sets: 4, notes: [] } };
		const refused = makeDeps(async () => {
			throw new AiHttpError(409, 'Masks already exist for these images.');
		});
		expect((await applyProposalFlow(p, refused)).state).toBe('refused');
		expect(run).not.toHaveBeenCalled();
		const ok = makeDeps();
		expect((await applyProposalFlow(p, ok)).state).toBe('applied');
		expect(log).toEqual(['apply', 'run']);
		expect((ok.applyProposal as ReturnType<typeof vi.fn>).mock.calls[0][1]).toEqual({ session_id: 's1', current: [],
			force: false });
	});

	it('channel roles send the page table and set the rows after approval', async () => {
		const rows = [{ suffix: 'DAPI', role: 'marker' }];
		const set = vi.fn();
		registerControl('experiment.channel_table', { get: () => rows, set });
		const p: Proposal = { ...settings([['x', 1, 2]]), kind: 'channel_roles', changes: null,
			channel_roles: [{ suffix: 'DAPI', from: { role: 'marker', name: null, useForSegmentation: null, quantify: null,
				isMitochondrial: null }, to: { role: 'nuclear', name: 'DAPI', useForSegmentation: true, quantify: false,
				isMitochondrial: false } }] };
		const deps = makeDeps(async () => {
			expect(set).not.toHaveBeenCalled();
			return {};
		});
		await applyProposalFlow(p, deps);
		expect((deps.applyProposal as ReturnType<typeof vi.fn>).mock.calls[0][1].current_roles).toEqual(rows);
		expect(set).toHaveBeenCalledWith(p.channel_roles, null);
	});

	it('Take me there navigates and focuses, without /apply', async () => {
		const deps = makeDeps();
		const focus = vi.fn();
		registerControl('results.export_excel', { focus });
		const p: Proposal = { ...settings([['x', 1, 2]]), kind: 'navigate', changes: null,
			navigate: { screen: 'results', control: 'results.export_excel', route: '/results' } };
		expect((await applyProposalFlow(p, deps)).state).toBe('applied');
		expect(deps.applyProposal).not.toHaveBeenCalled();
		expect(focus).toHaveBeenCalled();
		expect(deps.navigate).toHaveBeenCalledWith('/results');
	});

	it('Dismiss only reports', async () => {
		const deps = makeDeps();
		await dismissProposal(settings([['segmentation.diameter', 1, 2]]), deps);
		expect(deps.outcomes).toEqual(['dismissed']);
		expect(deps.applyProposal).not.toHaveBeenCalled();
	});
});

describe('control registry', () => {
	it('builds the settings snapshot from registered getters only', () => {
		field('segmentation.flow_threshold', 0.4);
		field('quantification.qc.min_solidity', 0.85);
		registerControl('experiment.channel_table', { get: () => [{ suffix: 'DAPI' }] });
		expect(uiSnapshot(PARAMS)).toEqual({
			segmentation: { flow_threshold: 0.4 },
			quantification: { qc_filters: { min_solidity: 0.85 } },
			channel_roles: [{ suffix: 'DAPI' }]
		});
	});

	it("an old unregister does not remove the newer registration", () => {
		const off = registerControl('segmentation.diameter', { get: () => 1 });
		registerControl('segmentation.diameter', { get: () => 2 });
		off();
		expect(uiSnapshot(PARAMS)).toEqual({ segmentation: { diameter: 2 } });
	});
});
