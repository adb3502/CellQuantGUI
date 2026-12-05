import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { cleanup, html, render } from './test-utils';
import PanelState from './PanelState.svelte';
import DelayedSpinner from './DelayedSpinner.svelte';
import Skeleton from './Skeleton.svelte';

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
	cleanup();
	vi.useRealTimers();
});

const content = html('<div class="probe">rows</div>');

describe('PanelState', () => {
	it('ready shows the content', () => {
		const { target } = render(PanelState, { state: 'ready', children: content });
		expect(target.querySelector('.probe')).not.toBeNull();
	});

	it('PanelState shows the empty title, body and one action; error shows the message and Retry', () => {
		const run = vi.fn();
		const e = render(PanelState, {
			state: 'empty',
			empty: { title: 'No images yet', body: 'Open an experiment folder in Setup.', action: { label: 'Open folder…', run } },
			children: content
		}).target;
		expect(e.querySelector('.probe')).toBeNull();
		expect(e.textContent).toContain('No images yet');
		expect(e.textContent).toContain('Open an experiment folder in Setup.');
		const buttons = e.querySelectorAll('button');
		expect(buttons).toHaveLength(1);
		buttons[0].click();
		expect(run).toHaveBeenCalledTimes(1);

		const onretry = vi.fn();
		const r = render(PanelState, { state: 'error', error: 'The engine stopped (exit code 1).', onretry, children: content }).target;
		const alert = r.querySelector('[role=alert]')!;
		expect(alert.textContent).toContain('The engine stopped (exit code 1).');
		(alert.querySelector('button') as HTMLButtonElement).click();
		expect(alert.querySelector('button')!.textContent?.trim()).toBe('Retry');
		expect(onretry).toHaveBeenCalledTimes(1);
	});

	it('loading shows a skeleton of the content shape at once, announced as busy', () => {
		const { target } = render(PanelState, { state: 'loading', skeleton: 'kv', children: content });
		const status = target.querySelector('[role=status]')!;
		expect(status.getAttribute('aria-busy')).toBe('true');
		expect(status.textContent).toContain('Loading…');
		expect(status.querySelectorAll('.kv').length).toBeGreaterThan(0);
	});

	it('loading without a shape shows a spinner only after 150 ms', () => {
		const { target } = render(PanelState, { state: 'loading', skeleton: 'none', children: content });
		expect(target.querySelector('[role=status]')).toBeNull();
		vi.advanceTimersByTime(150);
		flushSync();
		expect(target.querySelector('[role=status]')!.textContent).toContain('Loading…');
	});
});

describe('DelayedSpinner and Skeleton', () => {
	it('DelayedSpinner renders nothing before 150 ms', () => {
		const { target } = render(DelayedSpinner, { label: 'Indexing cells…' });
		vi.advanceTimersByTime(149);
		flushSync();
		expect(target.textContent?.trim()).toBe('');
		vi.advanceTimersByTime(1);
		flushSync();
		expect(target.textContent).toContain('Indexing cells…');
	});

	it('Skeleton draws the requested number of rows, hidden from assistive technology', () => {
		const { target } = render(Skeleton, { kind: 'rows', count: 5 });
		const root = target.querySelector('.cq-skeleton')!;
		expect(root.getAttribute('aria-hidden')).toBe('true');
		expect(root.querySelectorAll('.row')).toHaveLength(5);
	});
});
