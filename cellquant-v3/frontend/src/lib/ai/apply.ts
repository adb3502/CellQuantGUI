/**
 * Applying a proposal (spec §8.2), and nothing before the engine agrees.
 *
 * 1. Make sure the controls the proposal touches are registered: if not,
 *    navigate to the proposal's screen and wait (at most 3 s) for them.
 * 2. Read each control's CURRENT value through its registered getter and send
 *    them to `/apply`, which re-validates the proposal against the open
 *    experiment and the values now on screen.
 * 3. Only on success change anything, through the registered setters (or,
 *    for a run or export, press the page's own button handler), then focus
 *    and highlight the control and report `applied`.
 *
 * A stale proposal (409 with `stale`) changes nothing and returns which
 * settings changed, so the card can ask "Apply anyway?" and call again with
 * `force`. A refusal (423 read-only, 409 other experiment or masks exist,
 * 422 invalid) changes nothing and returns the engine's sentence.
 */

import { AiHttpError } from './client';
import { focusControl, getControl, waitForControls } from './controls';
import type { ApplyRequest, KbParam, Proposal, ProposalOutcome } from './types';

export interface ApplyDeps {
	navigate: (route: string) => unknown;
	params: () => Promise<KbParam[]>;
	sessionId: () => string | null;
	applyProposal: (id: string, body: ApplyRequest) => Promise<unknown>;
	reportOutcome: (id: string, outcome: ProposalOutcome) => Promise<unknown>;
	waitMs?: number;
}

export type ApplyResult =
	| { state: 'applied' }
	| { state: 'stale'; stale: string[]; message: string }
	| { state: 'refused'; status: number; message: string }
	| { state: 'unavailable'; message: string }
	| { state: 'failed'; message: string };

export const NOT_ON_SCREEN =
	'The screen for this suggestion did not open its controls, so nothing was changed. Open it and try again.';
export const SETTER_FAILED = 'The screen did not accept the change. Check the setting by hand.';
export const OFFLINE = "Can't reach the engine right now, so nothing was changed.";

async function report(deps: ApplyDeps, p: Proposal, outcome: ProposalOutcome) {
	try {
		await deps.reportOutcome(p.id, outcome);
	} catch {
		// the audit row is best effort; the person's action already happened (or not)
	}
}

/** The control id each change of a settings proposal goes through. */
async function controlsFor(p: Proposal, deps: ApplyDeps): Promise<string[]> {
	const params = await deps.params();
	const byId = new Map(params.map((q) => [q.id, q]));
	return (p.changes ?? []).map((c) => byId.get(c.param_id)?.control || '');
}

function neededControls(p: Proposal, settingsControls: string[]): string[] {
	switch (p.kind) {
		case 'settings':
			return settingsControls;
		case 'channel_roles':
			return ['experiment.channel_table'];
		case 'run':
		case 'export':
			return p.navigate?.control ? [p.navigate.control] : [''];
		default:
			return [];
	}
}

async function ensureOnScreen(p: Proposal, ids: string[], deps: ApplyDeps): Promise<boolean> {
	if (ids.some((id) => !id)) return false;
	if (ids.every((id) => getControl(id))) return true;
	if (p.navigate?.route) await deps.navigate(p.navigate.route);
	return waitForControls(ids, deps.waitMs ?? 3000);
}

export async function applyProposalFlow(p: Proposal, deps: ApplyDeps, force = false): Promise<ApplyResult> {
	if (p.kind === 'navigate') {
		if (p.navigate?.route) await deps.navigate(p.navigate.route);
		if (p.navigate?.control && (await waitForControls([p.navigate.control], deps.waitMs ?? 3000))) {
			focusControl(p.navigate.control);
		}
		await report(deps, p, 'applied');
		return { state: 'applied' };
	}

	let ids: string[];
	try {
		ids = neededControls(p, p.kind === 'settings' ? await controlsFor(p, deps) : []);
	} catch {
		return { state: 'unavailable', message: OFFLINE };
	}
	if (!(await ensureOnScreen(p, ids, deps))) {
		return { state: 'unavailable', message: NOT_ON_SCREEN };
	}
	// Every handle must be able to do its part before the engine is even asked.
	const capable = ids.every((id) => {
		const h = getControl(id);
		return p.kind === 'run' || p.kind === 'export' ? !!h?.activate : !!(h?.get && h?.set);
	});
	if (!capable) return { state: 'unavailable', message: NOT_ON_SCREEN };

	// What the page holds NOW, read through its own getters.
	const body: ApplyRequest = { session_id: deps.sessionId(), current: [], force };
	try {
		if (p.kind === 'settings') {
			body.current = (p.changes ?? []).map((c, i) => ({
				param_id: c.param_id,
				condition: c.condition,
				value: getControl(ids[i])?.get?.(c.condition) ?? null
			}));
		} else if (p.kind === 'channel_roles') {
			const rows = getControl('experiment.channel_table')?.get?.(null);
			body.current_roles = Array.isArray(rows) ? (rows as Record<string, unknown>[]) : [];
		}
	} catch {
		return { state: 'failed', message: SETTER_FAILED };
	}

	try {
		await deps.applyProposal(p.id, body);
	} catch (err) {
		if (err instanceof AiHttpError) {
			if (err.status === 409 && err.stale) {
				await report(deps, p, 'stale');
				return { state: 'stale', stale: err.stale, message: err.detail };
			}
			await report(deps, p, 'failed');
			return { state: 'refused', status: err.status, message: err.detail };
		}
		return { state: 'unavailable', message: OFFLINE };
	}

	// The engine agreed: now, and only now, change things through the page.
	try {
		if (p.kind === 'settings') {
			for (const [i, c] of (p.changes ?? []).entries()) {
				await getControl(ids[i])!.set!(c.to_value, c.condition);
			}
			focusControl(ids[0]);
		} else if (p.kind === 'channel_roles') {
			await getControl('experiment.channel_table')!.set!(p.channel_roles ?? [], null);
			focusControl('experiment.channel_table');
		} else {
			await getControl(ids[0])!.activate!();
		}
	} catch {
		await report(deps, p, 'failed');
		return { state: 'failed', message: SETTER_FAILED };
	}
	await report(deps, p, 'applied');
	return { state: 'applied' };
}

export async function dismissProposal(p: Proposal, deps: Pick<ApplyDeps, 'reportOutcome'>): Promise<void> {
	try {
		await deps.reportOutcome(p.id, 'dismissed');
	} catch {
		// best effort
	}
}

/** "0.4 → 0.6", "on → off", "empty" for a missing value: how a card shows one change. */
export function fmtValue(v: unknown): string {
	if (v === null || v === undefined || v === '') return 'empty';
	if (typeof v === 'boolean') return v ? 'on' : 'off';
	if (Array.isArray(v)) return v.map(fmtValue).join(', ');
	return String(v);
}
