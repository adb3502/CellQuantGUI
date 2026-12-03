import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, tick, unmount } from 'svelte';

vi.mock('$app/navigation', () => ({ goto: vi.fn() }));

import { AiHttpError, type StreamResult } from '$lib/ai/client';
import { createChatStore, type ChatDeps } from '$lib/ai/chat';
import type { ApplyDeps } from '$lib/ai/apply';
import { clearControlsForTest, registerControl } from '$lib/ai/controls';
import type { AdminAiState, AiStatus, ChatEvent, KbParam, Proposal } from '$lib/ai/types';
import AdminAISection from './AdminAISection.svelte';
import AssistantPanel from './AssistantPanel.svelte';
import ExplainPopover from './ExplainPopover.svelte';
import ProposalCard from './ProposalCard.svelte';
import SetupHelperCard from './SetupHelperCard.svelte';

let target: HTMLElement;
let app: ReturnType<typeof mount> | null = null;

function render<P extends Record<string, unknown>>(C: never, props: P): HTMLElement {
	app = mount(C, { target, props });
	flushSync();
	return target;
}

async function settle(n = 6) {
	for (let i = 0; i < n; i++) {
		await Promise.resolve();
		await tick();
	}
	flushSync();
}

const button = (label: string) =>
	[...target.querySelectorAll('button')].find((b) => b.textContent?.trim() === label) as HTMLButtonElement | undefined;

beforeEach(() => {
	target = document.createElement('div');
	document.body.append(target);
	clearControlsForTest();
});
afterEach(() => {
	if (app) unmount(app);
	app = null;
	target.remove();
});

const STATUS: AiStatus = {
	available: true, enabled: true, provider: 'anthropic', provider_label: 'Anthropic API', reason: null,
	consent_required: false, notice_version: 1,
	notice: { title: 'Before you use the assistant', body: 'To answer you, CellQuant sends the following to Anthropic.', categories: [] },
	previews_enabled: true, used_today: 42_000, daily_budget: 300_000
};

function fakeChat(events: ChatEvent[] = [{ type: 'text', delta: 'Hello **there**' }, { type: 'done', stop: 'end_turn' }]) {
	const sent: string[] = [];
	const deps: ChatDeps = {
		stream: vi.fn(async (body, onEvent) => {
			sent.push(body.message);
			for (const e of events) onEvent(e);
			return { ended: 'done', malformed: 0 } as StreamResult;
		}),
		cancel: vi.fn(async () => {}),
		remove: vi.fn(async () => {})
	};
	return { chat: createChatStore(deps), sent, deps };
}

const context = async () => ({ sessionId: null, appState: { route: '/x', screen: null, focused_control: null }, ui: {} });

function panel(status: Partial<AiStatus> | Error, extra: Record<string, unknown> = {}) {
	const { chat, sent } = fakeChat();
	const accept = vi.fn(async () => {});
	let current: AiStatus | Error = status instanceof Error ? status : { ...STATUS, ...status };
	const loadStatus = vi.fn(async () => {
		if (current instanceof Error) throw current;
		return current;
	});
	render(AssistantPanel as never, { chat, loadStatus, accept, context, ...extra });
	return { chat, sent, accept, loadStatus, setStatus: (s: Partial<AiStatus>) => (current = { ...STATUS, ...s }) };
}

describe('AssistantPanel', () => {
	it('ready: labelled input before Send, a polite live region, the budget line', async () => {
		panel({});
		await settle();
		const ta = target.querySelector('textarea')!;
		expect(target.querySelector(`label[for="${ta.id}"]`)?.textContent).toBe('Ask the assistant');
		const order = [...target.querySelectorAll('textarea, button')].map((e) => e.textContent?.trim() || e.tagName);
		expect(order.indexOf('TEXTAREA')).toBeLessThan(order.indexOf('Send'));
		const live = target.querySelector('[role="status"]')!;
		expect(live.getAttribute('aria-live')).toBe('polite');
		expect(target.textContent).toContain('Today: 42k of 300k');
	});

	it('sends, streams the answer as safe text, and clears the input', async () => {
		const { sent } = panel({});
		await settle();
		const ta = target.querySelector('textarea')!;
		ta.value = 'What does flow threshold do?';
		ta.dispatchEvent(new Event('input'));
		flushSync();
		button('Send')!.click();
		await settle(10);
		expect(sent).toEqual(['What does flow threshold do?']);
		expect(target.querySelector('.msg.assistant strong')?.textContent).toBe('there');
		expect(ta.value).toBe('');
	});

	it('shows the engine reason when the assistant is not available', async () => {
		panel({ available: false, reason: 'An administrator has turned the assistant off.' });
		await settle();
		expect(target.textContent).toContain('An administrator has turned the assistant off.');
		expect(target.querySelector('textarea')).toBeNull();
	});

	it('offline when the status cannot be read, with Try again', async () => {
		panel(new TypeError('fetch failed'));
		await settle();
		expect(target.textContent).toContain("Can't reach the assistant right now");
		expect(button('Try again')).toBeDefined();
	});

	it('over budget: the input is disabled and the allowance sentence shown', async () => {
		panel({ used_today: 300_000 });
		await settle();
		expect(target.querySelector('textarea')!.disabled).toBe(true);
		expect(target.textContent).toContain("You have used today's AI allowance (300k of 300k)");
	});

	it('labels the test connection prominently', async () => {
		panel({ provider: 'claude-cli', provider_label: 'Test connection (Claude subscription)' });
		await settle();
		const label = target.querySelector('.provider.test');
		expect(label?.textContent).toBe('Test connection (Claude subscription)');
	});

	it('consent gating: nothing can be asked until the notice is accepted for its version', async () => {
		const p = panel({ consent_required: true, notice_version: 3 });
		await settle();
		expect(target.querySelector('textarea')).toBeNull();
		expect(target.textContent).toContain('Before you use the assistant');
		p.setStatus({ consent_required: false });
		button('Continue')!.click();
		await settle(10);
		expect(p.accept).toHaveBeenCalledWith(3);
		expect(target.querySelector('textarea')).not.toBeNull();
	});

	it('Not now records nothing and keeps the assistant closed off', async () => {
		const p = panel({ consent_required: true });
		await settle();
		button('Not now')!.click();
		await settle();
		expect(p.accept).not.toHaveBeenCalled();
		expect(target.querySelector('textarea')).toBeNull();
	});

	it('a question asked from elsewhere is sent once the panel is ready', async () => {
		const onasked = vi.fn();
		const { sent } = panel({}, { ask: { message: 'Explain Flow Threshold', feature: 'explain' }, onasked });
		await settle(10);
		expect(sent).toEqual(['Explain Flow Threshold']);
		expect(onasked).toHaveBeenCalledTimes(1);
	});
});

// ── ProposalCard ───────────────────────────────────────────────────

const CARD: Proposal = {
	id: 'p1', kind: 'settings', title: 'Analysis: Flow Threshold: 0.4 → 0.6', reason: 'More cells were missed.',
	session_id: 's1', navigate: { screen: 'segmentation', control: 'segmentation.flow_threshold', route: '/segmentation' },
	changes: [{ param_id: 'segmentation.flow_threshold', label: 'Flow Threshold', unit: '', condition: null,
		from_value: 0.4, to_value: 0.6 }],
	channel_roles: null, run: null, export: null
};

function cardDeps(apply: ApplyDeps['applyProposal']): ApplyDeps {
	return {
		navigate: vi.fn(), params: async () => [{ id: 'segmentation.flow_threshold', control: 'segmentation.flow_threshold' }] as KbParam[],
		sessionId: () => 's1', applyProposal: vi.fn(apply), reportOutcome: vi.fn(async () => {}), waitMs: 20
	};
}

describe('ProposalCard', () => {
	it('shows the exact change and applies through the registered setter', async () => {
		let value: unknown = 0.4;
		registerControl('segmentation.flow_threshold', { get: () => value, set: (v) => { value = v; } });
		const deps = cardDeps(async () => ({}));
		render(ProposalCard as never, { proposal: CARD, deps });
		expect(target.querySelector('.from')?.textContent).toBe('0.4');
		expect(target.querySelector('.to')?.textContent).toBe('0.6');
		button('Apply')!.click();
		await settle(10);
		expect(value).toBe(0.6);
		expect(target.textContent).toContain('Done.');
		expect(deps.reportOutcome).toHaveBeenCalledWith('p1', 'applied');
	});

	it('stale: asks "Apply anyway?" with what changed, then forces', async () => {
		let value: unknown = 0.5;
		registerControl('segmentation.flow_threshold', { get: () => value, set: (v) => { value = v; } });
		let n = 0;
		const deps = cardDeps(async (_id, body) => {
			if (n++ === 0) throw new AiHttpError(409, 'These settings changed after the suggestion. Apply anyway?',
				['segmentation.flow_threshold']);
			expect(body.force).toBe(true);
			return {};
		});
		render(ProposalCard as never, { proposal: CARD, deps });
		button('Apply')!.click();
		await settle(10);
		expect(value).toBe(0.5);
		expect(target.textContent).toContain('These settings changed after the suggestion. Apply anyway?');
		expect(target.querySelector('.status li')?.textContent).toBe('Flow Threshold');
		button('Apply anyway')!.click();
		await settle(10);
		expect(value).toBe(0.6);
	});

	it('a read-only refusal shows the sentence and changes nothing', async () => {
		let value: unknown = 0.4;
		registerControl('segmentation.flow_threshold', { get: () => value, set: (v) => { value = v; } });
		render(ProposalCard as never, {
			proposal: CARD,
			deps: cardDeps(async () => {
				throw new AiHttpError(423, 'Project is open read-only — in use by zoe');
			})
		});
		button('Apply')!.click();
		await settle(10);
		expect(target.textContent).toContain('Project is open read-only — in use by zoe');
		expect(value).toBe(0.4);
	});

	it('dataset text in a card is text', () => {
		render(ProposalCard as never, {
			proposal: { ...CARD, title: '<img src=x onerror=alert(1)>', reason: '<b>x</b>' },
			deps: cardDeps(async () => ({}))
		});
		expect(target.querySelector('img, b')).toBeNull();
		expect(target.textContent).toContain('<img src=x onerror=alert(1)>');
	});
});

// ── ExplainPopover ─────────────────────────────────────────────────

const PARAM: KbParam = {
	id: 'segmentation.flow_threshold', label: 'Flow Threshold', screen: 'segmentation',
	control: 'segmentation.flow_threshold', type: 'float', default: 0.4, choices: null, range: [0, 3], unit: '',
	plain: 'How strictly shapes are checked.', when_to_change: 'When real cells are missed.'
};

describe('ExplainPopover', () => {
	it('works with the assistant off: notes, range and default, no Ask button', async () => {
		render(ExplainPopover as never, { controlId: 'segmentation.flow_threshold', aiAvailable: false, loadParams: async () => [PARAM] });
		await settle();
		expect(target.textContent).toContain('How strictly shapes are checked.');
		expect(target.textContent).toContain('Range: 0 to 3');
		expect(target.textContent).toContain('Default: 0.4');
		expect(button('Ask the assistant about this')).toBeUndefined();
	});

	it('with the assistant on, Ask sends an explain question', async () => {
		const onask = vi.fn();
		render(ExplainPopover as never, { controlId: 'segmentation.flow_threshold', aiAvailable: true, loadParams: async () => [PARAM], onask });
		await settle();
		button('Ask the assistant about this')!.click();
		expect(onask).toHaveBeenCalledWith(expect.stringContaining('Flow Threshold'), 'explain');
	});
});

// ── SetupHelperCard ────────────────────────────────────────────────

describe('SetupHelperCard', () => {
	it('asks for a setup and shows the newest channel-table suggestion', async () => {
		const roles: Proposal = { ...CARD, id: 'r1', kind: 'channel_roles', title: 'Experiment: channel table (1 channels)', changes: null,
			channel_roles: [{ suffix: 'DAPI', from: { role: null, name: null, useForSegmentation: null, quantify: null, isMitochondrial: null },
				to: { role: 'nuclear', name: 'DAPI', useForSegmentation: true, quantify: false, isMitochondrial: false } }] };
		const { chat } = fakeChat([{ type: 'proposal', proposal: roles }, { type: 'done', stop: 'end_turn' }]);
		const onask = vi.fn();
		render(SetupHelperCard as never, { aiAvailable: true, chat, onask, deps: cardDeps(async () => ({})) });
		button('Suggest set-up')!.click();
		expect(onask).toHaveBeenCalledWith('Suggest how to set up this experiment.', 'setup');
		await chat.send('Suggest how to set up this experiment.', 'setup', await context());
		await settle();
		expect(target.querySelector('table.roles td')?.textContent).toBe('DAPI');
		expect(target.textContent).toContain('empty → Nuclear');
	});

	it('is hidden when the assistant cannot be used', () => {
		render(SetupHelperCard as never, { aiAvailable: false });
		expect(target.textContent?.trim()).toBe('');
	});
});

// ── AdminAISection ─────────────────────────────────────────────────

const ADMIN: AdminAiState = {
	settings: { enabled: true, previews_enabled: true, daily_budget: 300_000, model: 'claude-opus-5-5', effort: 'medium' },
	key_configured: false, key_source: null, provider: null, provider_label: null,
	reason: 'The assistant is not set up on this computer.'
};

function adminApi(overrides: Record<string, unknown> = {}) {
	let state = structuredClone(ADMIN);
	return {
		getAdminSettings: vi.fn(async () => structuredClone(state)),
		putAdminSettings: vi.fn(async (s) => {
			state = { ...state, settings: s };
			return structuredClone(state);
		}),
		setApiKey: vi.fn(async () => {
			state = { ...state, key_configured: true, key_source: 'file' };
		}),
		removeApiKey: vi.fn(async () => {
			state = { ...state, key_configured: false, key_source: null };
		}),
		getAdminUsage: vi.fn(async () => [{ username: 'alice', units: 42_000, requests: 3, data_categories: {} }]),
		...overrides
	};
}

const KEY = 'sk-ant-api03-0123456789abcdefghijWXYZ';

describe('AdminAISection', () => {
	it('model choice is limited to the allowed list; usage per login', async () => {
		render(AdminAISection as never, { api: adminApi() });
		await settle();
		const options = [...target.querySelectorAll('select')[0].querySelectorAll('option')].map((o) => o.value);
		expect(options).toEqual(['claude-opus-5-5', 'claude-sonnet-5-5', 'claude-fable-5-2']);
		expect(target.querySelector('table.usage tbody')?.textContent).toContain('alice');
		expect(target.querySelector('table.usage tbody')?.textContent).toContain('42k');
	});

	it('the key field is cleared after submit and only the last 4 characters are ever shown', async () => {
		const api = adminApi();
		render(AdminAISection as never, { api });
		await settle();
		const field = target.querySelector('input[type="password"]') as HTMLInputElement;
		expect(field.autocomplete).toBe('off');
		field.value = KEY;
		field.dispatchEvent(new Event('input'));
		flushSync();
		button('Set')!.click();
		await settle(10);
		expect(api.setApiKey).toHaveBeenCalledWith(KEY);
		expect(field.value).toBe('');
		expect(target.textContent).toContain('Key configured (file), ending in …WXYZ.');
		expect(target.innerHTML).not.toContain(KEY.slice(0, 20));
	});

	it('a rejected key is cleared too and the engine sentence shown', async () => {
		const api = adminApi({
			setApiKey: vi.fn(async () => {
				throw new AiHttpError(422, 'That is not an Anthropic API key.');
			})
		});
		render(AdminAISection as never, { api });
		await settle();
		const field = target.querySelector('input[type="password"]') as HTMLInputElement;
		field.value = 'not-a-key';
		field.dispatchEvent(new Event('input'));
		flushSync();
		button('Set')!.click();
		await settle(10);
		expect(field.value).toBe('');
		expect(target.textContent).toContain('That is not an Anthropic API key.');
		expect(target.textContent).not.toContain('not-a-key');
	});

	it('saves the switches and refuses a budget out of range', async () => {
		const api = adminApi();
		render(AdminAISection as never, { api });
		await settle();
		const budget = target.querySelector('input[type="number"]') as HTMLInputElement;
		budget.value = '5';
		budget.dispatchEvent(new Event('input'));
		flushSync();
		expect(button('Save settings')!.disabled).toBe(true);
		budget.value = '500000';
		budget.dispatchEvent(new Event('input'));
		const previews = target.querySelectorAll('input[type="checkbox"]')[1] as HTMLInputElement;
		previews.click();
		flushSync();
		button('Save settings')!.click();
		await settle(10);
		expect(api.putAdminSettings).toHaveBeenCalledWith({ enabled: true, previews_enabled: false, daily_budget: 500_000,
			model: 'claude-opus-5-5', effort: 'medium' });
	});

	it('Remove is offered only for a key stored in the file', async () => {
		const api = adminApi();
		api.getAdminSettings = vi.fn(async () => ({ ...ADMIN, key_configured: true, key_source: 'env' as const }));
		render(AdminAISection as never, { api });
		await settle();
		expect(target.textContent).toContain('Key configured (environment).');
		expect(button('Remove')).toBeUndefined();
	});
});

// ── The drawer mount ───────────────────────────────────────────────

import { get } from 'svelte/store';
import { assistantOpen } from '$lib/ai/assistant';
import AssistantDrawer from './AssistantDrawer.svelte';

describe('AssistantDrawer', () => {
	afterEach(() => assistantOpen.set(false));

	it('hides the toggle from a non-admin when the assistant is not set up; an admin sees it', async () => {
		const loadStatus = async () => ({ ...STATUS, available: false, reason: 'not set up' });
		render(AssistantDrawer as never, { loadStatus, admin: false });
		await settle();
		expect(button('Assistant')).toBeUndefined();
		unmount(app!);
		app = null;
		render(AssistantDrawer as never, { loadStatus, admin: true });
		await settle();
		expect(button('Assistant')).toBeDefined();
	});

	it('Ctrl+Shift+A opens the panel, Escape closes it and focus returns to the toggle', async () => {
		render(AssistantDrawer as never, { loadStatus: async () => ({ ...STATUS, available: false, reason: 'off' }), admin: true });
		await settle();
		window.dispatchEvent(new KeyboardEvent('keydown', { key: 'A', ctrlKey: true, shiftKey: true }));
		await settle();
		expect(get(assistantOpen)).toBe(true);
		expect(target.querySelector('#ai-drawer')).not.toBeNull();
		expect(button('Assistant')!.getAttribute('aria-expanded')).toBe('true');
		window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
		await settle();
		expect(target.querySelector('#ai-drawer')).toBeNull();
		expect(document.activeElement).toBe(button('Assistant'));
	});
});

import { authToken } from '$stores/auth';

describe('AssistantDrawer and sign-in (live smoke: a 401 before sign-in hid the toggle)', () => {
	afterEach(() => authToken.set(null));

	it('asks for the status only once signed in, and again for a new login', async () => {
		authToken.set(null);
		const loadStatus = vi.fn(async () => ({ ...STATUS }));
		render(AssistantDrawer as never, { loadStatus, admin: false });
		await settle();
		expect(loadStatus).not.toHaveBeenCalled();
		expect(button('Assistant')).toBeUndefined();
		authToken.set('token-of-alice');
		await settle();
		expect(loadStatus).toHaveBeenCalledTimes(1);
		expect(button('Assistant')).toBeDefined(); // a non-admin sees it once the assistant is usable
		authToken.set(null);
		await settle();
		expect(button('Assistant')).toBeUndefined();
		authToken.set('token-of-bob');
		await settle();
		expect(loadStatus).toHaveBeenCalledTimes(2);
	});
});
