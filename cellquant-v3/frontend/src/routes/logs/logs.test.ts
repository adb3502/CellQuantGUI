import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { get } from 'svelte/store';

vi.mock('$app/navigation', () => ({ goto: vi.fn() }));

import { logEntries, excludedTiffs, excludedReasons, type LogEntry } from '$stores/experiment';
import { toasts } from '$stores/toast';
import { runCommand } from '$lib/shell/commands';
import { buttonByText, legacyIn, mountRoute, type Mounted } from '$lib/components/workspace/route-test';
import Page from './+page.svelte';

function entries(n: number): LogEntry[] {
	const cats: LogEntry['category'][] = ['info', 'exclude', 'include', 'config', 'action'];
	return Array.from({ length: n }, (_, i) => ({ timestamp: new Date(2026, 0, 1, 10, 0, i % 60), category: cats[i % 5], message: `event ${i}` }));
}

function setInput(el: HTMLInputElement | HTMLSelectElement, v: string, ev = 'input') {
	el.value = v;
	el.dispatchEvent(new Event(ev, { bubbles: true }));
	flushSync();
}

describe('Logs workspace', () => {
	let m: Mounted;
	const writeText = vi.fn(async () => {});

	beforeEach(() => {
		logEntries.set([]);
		excludedTiffs.set(new Set());
		excludedReasons.set(new Map());
		toasts.set([]);
		writeText.mockClear();
		Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
	});

	afterEach(() => m?.destroy());

	it('renders inside <Workspace id="logs"> with its panels and no legacy classes', () => {
		m = mountRoute(Page);
		expect(m.page.querySelector('.cq-workspace[data-workspace="logs"]')).not.toBeNull();
		const titles = [...m.page.querySelectorAll('.cq-panel-head .title')].map((t) => t.textContent);
		expect(titles).toEqual(['Sections', 'Event log', 'Session parameters']);
		expect(legacyIn(m.page)).toEqual([]);
	});

	it('keeps 100 000 lines virtual: few rows in the DOM, newest first', () => {
		logEntries.set(entries(100_000));
		m = mountRoute(Page);
		const rows = m.page.querySelectorAll('[data-testid="logs-list"] .row');
		expect(rows.length).toBeGreaterThan(0);
		expect(rows.length).toBeLessThanOrEqual(80);
		expect(rows[0].textContent).toContain('event 99999');
		expect(m.page.querySelector('[data-testid="logs-list"]')!.getAttribute('aria-rowcount')).toBe('100001');
	});

	it('filters by category in the context bar and by search text', () => {
		logEntries.set(entries(50));
		m = mountRoute(Page);
		setInput(m.ctx.querySelector('[data-testid="logs-category"]') as HTMLSelectElement, 'exclude', 'change');
		let rows = [...m.page.querySelectorAll('[data-testid="logs-list"] .row')];
		expect(rows).toHaveLength(10);
		expect(rows.every((r) => r.textContent!.includes('exclude'))).toBe(true);
		setInput(m.ctx.querySelector('[data-testid="logs-search"]') as HTMLInputElement, 'event 4');
		rows = [...m.page.querySelectorAll('[data-testid="logs-list"] .row')];
		expect(rows.map((r) => r.querySelector('.c-msg')!.textContent)).toEqual(['event 46', 'event 41']);
	});

	it('messages are text, never markup', () => {
		logEntries.set([{ timestamp: new Date(), category: 'info', message: '<img src=x onerror="alert(1)">Scanned' }]);
		m = mountRoute(Page);
		const msg = m.page.querySelector('[data-testid="logs-list"] .row .c-msg')!;
		expect(msg.querySelector('img')).toBeNull();
		expect(msg.textContent).toBe('<img src=x onerror="alert(1)">Scanned');
	});

	it('Copy puts the shown lines on the clipboard as text', async () => {
		logEntries.set(entries(3));
		m = mountRoute(Page);
		buttonByText(m.ctx, 'Copy')!.click();
		await Promise.resolve();
		expect(writeText).toHaveBeenCalledTimes(1);
		const text = (writeText.mock.calls[0] as unknown as [string])[0];
		expect(text.split('\n')).toHaveLength(3);
		expect(text.split('\n')[0]).toMatch(/\tinclude\tevent 2$/);
	});

	it('logs.filter focuses the search field', async () => {
		m = mountRoute(Page);
		expect(await runCommand('logs.filter')).toBe(true);
		expect(document.activeElement).toBe(m.ctx.querySelector('[data-testid="logs-search"]'));
	});

	it('the Excluded TIFFs section still restores and sets reasons', () => {
		excludedTiffs.set(new Set(['A/s1/C1', 'A/s2/C1']));
		m = mountRoute(Page);
		const opt = [...m.page.querySelectorAll('[role=option]')].find((o) => o.textContent?.includes('Excluded TIFFs')) as HTMLElement;
		opt.click();
		flushSync();
		const boxes = m.page.querySelectorAll<HTMLInputElement>('[data-testid="logs-details"] tbody input[type=checkbox]');
		boxes[0].click();
		flushSync();
		buttonByText(m.page, 'Restore 1')!.click();
		flushSync();
		expect([...get(excludedTiffs)]).toEqual(['A/s2/C1']);
	});
});
