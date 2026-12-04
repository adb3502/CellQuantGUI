import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, tick } from 'svelte';
import { get } from 'svelte/store';

vi.mock('$app/navigation', () => ({ goto: vi.fn(async () => {}) }));

import { authToken, authUser } from '$stores/auth';
import { cleanup, render } from '$lib/ui/test-utils';
import type { AiStatus, KbParam } from '$lib/ai/types';
import { askAssistant, lastControl, pendingAsk } from '$lib/ai/assistant';
import { resetKbCacheForTest, setKbParamsForTest } from '$lib/ai/kb';
import { appActionFor } from '$lib/keys/dispatch';
import { flushPersisted, storageKey } from './persist';
import { assistantOpen, assistantWidth, refreshAssistant, toggleAssistant, watchAssistant, setAssistantOpen } from './assistant';
import { assistantAvailable, explainOpenFor, requestExplain } from './explain';
import { paletteProviders, type PaletteItem } from './palette';
import { registerAssistantProviders } from './assistant-palette';
import { registerAppCommands } from './app-commands';
import { getCommand, runCommand } from './commands';
import Harness from './__fixtures__/AssistantHarness.svelte';

const STATUS: AiStatus = {
	available: true, enabled: true, provider: 'anthropic', provider_label: 'Anthropic API', reason: null,
	consent_required: false, notice_version: 1,
	notice: { title: 'Before you use the assistant', body: 'Sent to Anthropic.', categories: [] },
	previews_enabled: true, used_today: 0, daily_budget: 300_000
};
const OFF: AiStatus = { ...STATUS, available: false, enabled: false, reason: 'An administrator has not turned the assistant on.' };

async function settle(n = 8) {
	for (let i = 0; i < n; i++) {
		await Promise.resolve();
		await tick();
	}
	flushSync();
}

const signIn = (username: string, role: 'user' | 'admin' = 'user') => {
	authUser.set({ id: 1, username, email: `${username}@x`, role, is_active: true } as never);
	authToken.set(`token-${username}`);
};

let stop: (() => void) | null = null;
let width = 1366;

beforeEach(() => {
	localStorage.clear();
	width = 1366;
	Object.defineProperty(window, 'innerWidth', { configurable: true, get: () => width });
	authUser.set(null);
	authToken.set(null);
	assistantOpen.set(false);
	pendingAsk.set(null);
	lastControl.set(null);
	resetKbCacheForTest();
});
afterEach(() => {
	stop?.();
	stop = null;
	cleanup();
	assistantOpen.set(false);
	flushPersisted();
	authUser.set(null);
	authToken.set(null);
	assistantAvailable.set(false);
	localStorage.clear();
});

function mountDock(load: () => Promise<AiStatus>) {
	stop = watchAssistant(load);
	return render(Harness, { loadStatus: load });
}
const toggle = (root: ParentNode) => root.querySelector<HTMLButtonElement>('[data-testid=assistant-toggle]');
const slot = () => document.querySelector<HTMLElement>('[data-testid=assistant-slot]');

describe('assistant status and the toggle', () => {
	it('asks for the status only once signed in, and again for a new login', async () => {
		const load = vi.fn(async () => STATUS);
		const m = mountDock(load);
		await settle();
		expect(load).not.toHaveBeenCalled();
		expect(toggle(m.target)).toBeNull();
		signIn('alice');
		await settle();
		expect(load).toHaveBeenCalledTimes(1);
		expect(toggle(m.target)).not.toBeNull(); // a non-admin sees it once the assistant is usable
		expect(get(assistantAvailable)).toBe(true);
		authToken.set(null);
		authUser.set(null);
		await settle();
		expect(toggle(m.target)).toBeNull();
		expect(get(assistantAvailable)).toBe(false);
		signIn('bob');
		await settle();
		expect(load).toHaveBeenCalledTimes(2);
	});

	it('hides the toggle from a non-admin when the assistant is off; an admin sees it (to set it up)', async () => {
		const m = mountDock(async () => OFF);
		signIn('priya');
		await settle();
		expect(toggle(m.target)).toBeNull();
		signIn('root', 'admin');
		await settle();
		expect(toggle(m.target)).not.toBeNull();
		expect(get(assistantAvailable)).toBe(false);
	});

	it('Ctrl+Shift+A is the window.assistant command, which shows and hides the panel', async () => {
		const e = new KeyboardEvent('keydown', { key: 'A', ctrlKey: true, shiftKey: true });
		expect(appActionFor(e)).toBe('window.assistant');
		const off = registerAppCommands({
			goto: vi.fn(), pathname: () => '/experiment', hasExperiment: () => false, closeExperiment: vi.fn(),
			signOut: vi.fn(), exit: vi.fn(), openEngineLog: vi.fn(), notify: vi.fn()
		});
		mountDock(async () => STATUS);
		signIn('alice');
		await settle();
		expect(getCommand('window.assistant')?.visible?.()).toBe(true);
		await runCommand('window.assistant');
		await settle();
		expect(slot()).not.toBeNull();
		expect(getCommand('window.assistant')?.checked?.()).toBe(true);
		await runCommand('window.assistant');
		await settle();
		expect(slot()).toBeNull();
		off();
	});
});

describe('the docked panel', () => {
	it('docks in the shell slot as a labelled region with the panel inside', async () => {
		const m = mountDock(async () => STATUS);
		signIn('alice');
		await settle();
		toggle(m.target)!.click();
		await settle();
		const s = slot()!;
		expect(s.tagName).toBe('ASIDE');
		expect(s.getAttribute('aria-label')).toBe('Assistant');
		expect(s.dataset.region).toBe('panel');
		expect(s.querySelector('section.ai-panel textarea')).not.toBeNull();
		expect(s.querySelector('[role=separator][aria-label="Resize assistant"]')).not.toBeNull();
		expect(toggle(m.target)!.getAttribute('aria-pressed')).toBe('true');
	});

	it('remembers open and width per login', async () => {
		mountDock(async () => STATUS);
		signIn('alice');
		await settle();
		toggleAssistant(true);
		assistantWidth.set(420);
		await settle();
		flushPersisted();
		expect(localStorage.getItem(storageKey('assistant.open', 'login', 'alice'))).toBe('true');
		expect(localStorage.getItem(storageKey('assistant.width', 'login', 'alice'))).toBe('420');
		expect(slot()!.style.width).toBe('420px');
		signIn('bob');
		await settle();
		expect(get(assistantOpen)).toBe(false); // bob has his own (default) state
		expect(get(assistantWidth)).toBe(360);
		signIn('alice');
		await settle();
		expect(get(assistantOpen)).toBe(true);
		expect(get(assistantWidth)).toBe(420);
	});

	it('never takes focus when it opens by itself; an explicit open focuses its input; Escape closes and returns focus', async () => {
		const m = mountDock(async () => STATUS);
		signIn('alice');
		await settle();
		const flow = m.target.querySelector<HTMLInputElement>('#flow')!;
		flow.focus();
		assistantOpen.set(true); // a remembered layout, or a question from Explain
		await settle();
		expect(slot()).not.toBeNull();
		expect(document.activeElement).toBe(flow);
		assistantOpen.set(false);
		await settle();
		flow.focus();
		toggleAssistant(true);
		await settle(20);
		await new Promise((r) => setTimeout(r, 60));
		await settle();
		const input = slot()!.querySelector('textarea')!;
		expect(document.activeElement).toBe(input);
		input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
		await settle();
		expect(slot()).toBeNull();
		expect(document.activeElement).toBe(flow);
	});

	it('collapses below 1100 px like the side docks, unless opened while narrow', async () => {
		width = 1366;
		const m = mountDock(async () => STATUS);
		signIn('alice');
		await settle();
		setAssistantOpen(true);
		await settle();
		expect(slot()).not.toBeNull();
		width = 1024;
		window.dispatchEvent(new Event('resize'));
		await settle();
		expect(slot()).toBeNull();
		expect(get(assistantOpen)).toBe(true); // still open: it comes back when the window widens
		toggle(m.target)!.click(); // opened while narrow: shows
		await settle();
		expect(slot()).not.toBeNull();
		width = 1366;
		window.dispatchEvent(new Event('resize'));
		await settle();
		expect(slot()).not.toBeNull();
	});

	it('an Explain request for something without notes becomes a question for the panel', async () => {
		stop = watchAssistant(async () => STATUS);
		signIn('alice');
		await settle();
		requestExplain({ kind: 'column', id: 'TMRM_CTCF', label: 'TMRM_CTCF' });
		await settle();
		expect(get(assistantOpen)).toBe(true);
		expect(get(pendingAsk)).toEqual({ message: expect.stringContaining('the results column "TMRM_CTCF"'), feature: 'explain' });
	});
});

describe('palette entries', () => {
	const items = (id: string, q = '') => {
		const p = get(paletteProviders).find((x) => x.id === id);
		return p ? (p.items(q) as PaletteItem[]) : [];
	};

	it('"Ask the assistant…" appears only while the assistant is available and sends the typed text', async () => {
		const off = registerAssistantProviders();
		expect(items('assistant')).toEqual([]);
		assistantAvailable.set(true);
		expect(items('assistant').map((i) => i.title)).toEqual(['Ask the assistant…']);
		const [ask] = items('assistant', 'why are my cells dim');
		expect(ask.title).toBe('Ask the assistant: why are my cells dim');
		ask.run();
		expect(get(pendingAsk)).toEqual({ message: 'why are my cells dim', feature: 'chat' });
		assistantAvailable.set(false);
		expect(get(paletteProviders).some((p) => p.id === 'assistant')).toBe(false);
		off();
	});

	it('"Explain this control" names the last control used and opens its notes (works with the assistant off)', async () => {
		const off = registerAssistantProviders();
		expect(items('explain')).toEqual([]);
		setKbParamsForTest([{ id: 'segmentation.flow_threshold', control: 'segmentation.flow_threshold', label: 'Flow Threshold' } as KbParam]);
		lastControl.set('segmentation.flow_threshold');
		const [ex] = items('explain');
		expect(ex.title).toBe('Explain this control: Flow Threshold');
		vi.useFakeTimers();
		ex.run();
		vi.runAllTimers();
		vi.useRealTimers();
		expect(get(explainOpenFor)).toBe('segmentation.flow_threshold');
		explainOpenFor.set(null);
		off();
	});

	it('the shell keeps the last focused control, but not focus inside the assistant', async () => {
		const m = mountDock(async () => STATUS);
		signIn('alice');
		await settle();
		m.target.querySelector<HTMLInputElement>('#flow')!.focus();
		expect(get(lastControl)).toBe('segmentation.flow_threshold');
		toggleAssistant(true);
		await settle();
		slot()!.querySelector('textarea')!.focus();
		expect(get(lastControl)).toBe('segmentation.flow_threshold');
		void askAssistant;
		void refreshAssistant;
	});
});
