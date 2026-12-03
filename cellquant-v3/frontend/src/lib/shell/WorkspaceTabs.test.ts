import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';

vi.mock('$app/stores', async () => {
	const { writable } = await import('svelte/store');
	return { page: writable({ url: new URL('http://x/editor?condition=a') }) };
});

import WorkspaceTabs from './WorkspaceTabs.svelte';
import { authUser } from '$stores/auth';
import { cleanup, render } from '$lib/ui/test-utils';

// A ResizeObserver the test drives: it reports the width it is told.
let observers: { cb: ResizeObserverCallback; el: Element }[] = [];
class FakeRO {
	constructor(private cb: ResizeObserverCallback) {}
	observe(el: Element) {
		observers.push({ cb: this.cb, el });
	}
	unobserve() {}
	disconnect() {
		observers = observers.filter((o) => o.cb !== this.cb);
	}
}
function resize(width: number) {
	for (const o of observers)
		o.cb([{ target: o.el, contentRect: { width } } as unknown as ResizeObserverEntry], {} as ResizeObserver);
	flushSync();
}

beforeEach(() => {
	observers = [];
	vi.stubGlobal('ResizeObserver', FakeRO);
	authUser.set({ id: 1, username: 'ana', email: 'a@x', role: 'user', is_active: true } as never);
});
afterEach(() => {
	cleanup();
	vi.unstubAllGlobals();
	authUser.set(null);
});

const links = (t: HTMLElement) => [...t.querySelectorAll<HTMLAnchorElement>('nav.cq-workspaces a[href]')];

describe('WorkspaceTabs', () => {
	it('renders one link per workspace; the current one has aria-current=page', () => {
		const { target } = render(WorkspaceTabs, {});
		resize(1600);
		const nav = target.querySelector('nav.cq-workspaces')!;
		expect(nav.getAttribute('aria-label')).toBe('Workspaces');
		const hrefs = links(target).map((a) => a.getAttribute('href'));
		expect(hrefs).toEqual([
			'/experiment',
			'/segmentation',
			'/editor',
			'/quantification',
			'/results',
			'/video',
			'/tracking',
			'/training',
			'/heatmap',
			'/sabetagal',
			'/nellie',
			'/logs'
		]);
		const current = links(target).filter((a) => a.getAttribute('aria-current') === 'page');
		expect(current.map((a) => a.getAttribute('href'))).toEqual(['/editor']);
		// Primary workspaces show their keys.
		expect(links(target)[2].textContent).toContain('Shift');
	});

	it('Admin is listed only for admins', () => {
		const a = render(WorkspaceTabs, {});
		resize(1600);
		expect(links(a.target).some((l) => l.getAttribute('href') === '/admin')).toBe(false);
		cleanup();
		authUser.set({ id: 1, username: 'root', email: 'r@x', role: 'admin', is_active: true } as never);
		const b = render(WorkspaceTabs, {});
		resize(1600);
		expect(links(b.target).some((l) => l.getAttribute('href') === '/admin')).toBe(true);
	});

	it('secondary workspaces fold into More below 1280 px', () => {
		const { target } = render(WorkspaceTabs, {});
		resize(1600);
		expect(target.querySelector('[data-testid=workspaces-more]')).toBeNull();
		resize(1200);
		expect(links(target).map((a) => a.getAttribute('href'))).toEqual([
			'/experiment',
			'/segmentation',
			'/editor',
			'/quantification',
			'/results'
		]);
		expect(target.querySelector('[data-testid=workspaces-more]')).not.toBeNull();
		resize(1400);
		expect(links(target)).toHaveLength(12);
	});
});
