/**
 * Test helpers (vitest only): the knowledge base's control list, read from the engine's
 * generated file, and a proposal round trip through a page's real registered handles:
 * get → a settings proposal from that value → /apply (mocked) with the page's current value →
 * the page's own setter → get again.
 */
import { expect, vi } from 'vitest';
import { applyProposalFlow, type ApplyDeps, type ApplyResult } from './apply';
import { AiHttpError } from './client';
import { getControl } from './controls';
import type { ApplyRequest, Proposal } from './types';

export interface KbControlRow {
	id: string;
	screen: string | null;
	param_id: string | null;
	route: string | null;
}

// Node's fs without @types/node (as contrast.test.ts does); vitest runs from cellquant-v3/frontend.
const fsModule = 'node:fs';
const { readFileSync } = (await import(/* @vite-ignore */ fsModule)) as { readFileSync(p: string, e: 'utf-8'): string };
const cwd = (globalThis as unknown as { process: { cwd(): string } }).process.cwd();
const KB_FILE = `${cwd}/../src/cellquant/ai/kb/controls.generated.json`;

export function kbControls(): KbControlRow[] {
	return JSON.parse(readFileSync(KB_FILE, 'utf-8')) as KbControlRow[];
}

/** Control ids the knowledge base places on a screen. */
export function kbControlIds(screen: string): string[] {
	return kbControls()
		.filter((c) => c.screen === screen)
		.map((c) => c.id)
		.sort();
}

export interface RoundTrip {
	result: ApplyResult;
	from: unknown;
	after: unknown;
	sent: ApplyRequest;
}

/**
 * Applies a one-change settings proposal for `controlId` (param id = control id) through the
 * real apply flow. `/apply` answers ok, or `refuse` (status, stale ids).
 */
export async function roundTrip(
	controlId: string,
	to: unknown,
	opts: { condition?: string | null; refuse?: { status: number; stale?: string[] } } = {}
): Promise<RoundTrip> {
	const condition = opts.condition ?? null;
	const h = getControl(controlId);
	expect(h?.get, `${controlId} has a getter`).toBeTypeOf('function');
	expect(h?.set, `${controlId} has a setter`).toBeTypeOf('function');
	const from = h!.get!(condition);
	const proposal: Proposal = {
		id: `p-${controlId}`,
		kind: 'settings',
		title: 'test',
		reason: '',
		session_id: 's1',
		navigate: null,
		changes: [{ param_id: controlId, label: controlId, unit: '', condition, from_value: from, to_value: to }],
		channel_roles: null,
		run: null,
		export: null
	};
	let sent: ApplyRequest | null = null;
	const deps: ApplyDeps = {
		navigate: vi.fn(),
		params: async () => [{ id: controlId, control: controlId } as never],
		sessionId: () => 's1',
		applyProposal: vi.fn(async (_id: string, body: ApplyRequest) => {
			sent = body;
			if (opts.refuse) throw new AiHttpError(opts.refuse.status, 'refused', opts.refuse.stale);
			return { status: 'ok' };
		}),
		reportOutcome: vi.fn(async () => undefined),
		waitMs: 50
	};
	const result = await applyProposalFlow(proposal, deps);
	return { result, from, after: getControl(controlId)!.get!(condition), sent: sent! };
}
