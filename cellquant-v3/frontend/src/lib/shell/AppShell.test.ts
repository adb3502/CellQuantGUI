import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createRawSnippet, flushSync, mount, tick, unmount } from 'svelte';
import { writable } from 'svelte/store';

const pageStore = vi.hoisted(() => ({ value: null as unknown }));
vi.mock('$app/stores', async () => {
	const { writable } = await import('svelte/store');
	const p = writable({ url: new URL('http://x/experiment') });
	pageStore.value = p;
	return { page: p };
});
const gotoMock = vi.hoisted(() => vi.fn(async () => {}));
vi.mock('$app/navigation', () => ({ goto: gotoMock, preloadCode: vi.fn(async () => {}) }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn(async () => {}) }));

import AppShell from './AppShell.svelte';
import StatusBar from './StatusBar.svelte';
import Harness from './__fixtures__/ShellHarness.svelte';
import { setEngineForTest } from '$api/base';
import { authToken, authUser } from '$stores/auth';
import { cleanup, html, render } from '$lib/ui/test-utils';
import { installAppKeys } from '$lib/keys/dispatch';
import { registerCommands } from './commands';
import { registerWorkspaceCommands } from './workspaces';
import { runCommand } from './commands';

function setPath(path: string) {
	(pageStore.value as ReturnType<typeof writable>).set({ url: new URL('http://x' + path) });
	flushSync();
}

beforeEach(() => {
	setEngineForTest({ state: 'Ready', base_url: '', token: '', error: null, log_path: '' });
	authUser.set({ id: 1, username: 'priya', email: 'p@x', role: 'user', is_active: true } as never);
	authToken.set('t');
	setPath('/experiment');
});
afterEach(() => {
	cleanup();
	authUser.set(null);
	authToken.set(null);
	gotoMock.mockClear();
});

describe('AppShell', () => {
	it('renders title, context, main and bottom regions with the workspace tabs', () => {
		const { target } = render(AppShell, { children: html('<p>page</p>') });
		expect(target.querySelector('header.cq-titlebar')).not.toBeNull();
		expect(target.querySelector('[data-region=context]')).not.toBeNull();
		expect(target.querySelector('main[data-region=main]')).not.toBeNull();
		expect(target.querySelector('footer[data-region=bottom] nav.cq-workspaces')).not.toBeNull();
	});

	it('a page without <Workspace> renders inside the legacy padding; one with it does not', () => {
		const { target } = render(Harness, { migrated: false });
		const main = target.querySelector('.cq-main')!;
		expect(main.querySelector(':scope > .legacy-page')).not.toBeNull();
		expect(main.querySelector(':scope > .cq-workspace')).toBeNull();
		cleanup();
		const again = render(Harness, { migrated: true });
		const ws = again.target.querySelector('.cq-main > .cq-workspace') as HTMLElement;
		expect(ws).not.toBeNull();
		expect(ws.dataset.workspace).toBe('results');
	});

	it('the context bar shows a page snippet and clears it when that page is destroyed', async () => {
		const { target } = render(Harness, { migrated: true, withContext: true });
		const bar = () => target.querySelector('[data-region=context]')!;
		expect(bar().textContent).toContain('Folder field');
		const toggle = target.querySelector('button.toggle-page') as HTMLButtonElement;
		toggle.click();
		flushSync();
		await tick();
		expect(bar().textContent).not.toContain('Folder field');
		// With no snippet the bar shows the workspace label.
		expect(bar().textContent).toContain('Setup');
	});

	it('on /login the context bar and workspace tabs are not rendered; the status bar is', () => {
		setPath('/login');
		const { target } = render(AppShell, { children: html('<p>login</p>') });
		expect(target.querySelector('[data-region=context]')).toBeNull();
		expect(target.querySelector('nav.cq-workspaces')).toBeNull();
		expect(target.querySelector('footer [role=status]')).not.toBeNull();
	});

	it('Shift+3 goes to /editor; Shift+3 typed in an input does not', async () => {
		const offCmds = registerWorkspaceCommands(gotoMock as never);
		const offKeys = installAppKeys((a) => void runCommand(a));
		const fire = (target: EventTarget) =>
			target.dispatchEvent(
				new KeyboardEvent('keydown', { key: '#', code: 'Digit3', shiftKey: true, bubbles: true, cancelable: true })
			);
		fire(window);
		await tick();
		expect(gotoMock).toHaveBeenCalledWith('/editor');
		gotoMock.mockClear();
		const input = document.createElement('input');
		document.body.append(input);
		fire(input);
		await tick();
		expect(gotoMock).not.toHaveBeenCalled();
		offKeys();
		offCmds();
		void registerCommands;
	});
});

describe('StatusBar', () => {
	it('status shows Starting, Ready and Failed from the engine store, and the login as text in the user chip', () => {
		setEngineForTest({ state: 'Starting', base_url: '', token: '', error: null, log_path: '' });
		const { target } = render(StatusBar, {});
		const status = () => target.querySelector('[data-testid=status-engine]')!.textContent!;
		expect(status()).toContain('Starting');
		setEngineForTest({ state: 'Ready', base_url: '', token: '', error: null, log_path: '' });
		flushSync();
		expect(status()).toContain('Ready');
		setEngineForTest({ state: 'Failed', base_url: '', token: '', error: 'boom', log_path: '' });
		flushSync();
		expect(status()).toContain('Failed');
		expect(target.textContent).toContain('Restart engine');
		expect(target.textContent).toContain('Open engine log');
		cleanup();
		const shell = render(AppShell, { children: html('<p>x</p>') });
		expect(shell.target.querySelector('header.cq-titlebar')!.textContent).toContain('priya');
	});
});

void mount;
void unmount;
void createRawSnippet;
