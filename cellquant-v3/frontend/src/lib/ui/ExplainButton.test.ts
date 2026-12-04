import { afterEach, describe, expect, it } from 'vitest';
import { flushSync } from 'svelte';
import { get } from 'svelte/store';
import { cleanup, click, render } from './test-utils';
import { assistantAvailable, explainRequests, requestExplain, type ExplainTarget } from './seams';
import ExplainButton from './ExplainButton.svelte';
import { resetKbCacheForTest, setKbParamsForTest } from '$lib/ai/kb';
import { pendingAsk } from '$lib/ai/assistant';
import { explainOpenFor } from '$lib/shell/explain';
import type { KbParam } from '$lib/ai/types';

const FLOW = {
	id: 'segmentation.flow_threshold', control: 'segmentation.flow_threshold', label: 'Flow threshold',
	plain: 'How strictly Cellpose checks each shape before keeping it.', when_to_change: 'Raise it when cells are missed.',
	range: [0, 3], unit: '', choices: null, default: 0.4
} as unknown as KbParam;
const settle = async () => {
	for (let i = 0; i < 6; i++) {
		await Promise.resolve();
		flushSync();
	}
};

const target: ExplainTarget = { kind: 'column', id: 'TMRM_CTCF', label: 'TMRM_CTCF' };

afterEach(() => {
	cleanup();
	assistantAvailable.set(false);
	resetKbCacheForTest();
	pendingAsk.set(null);
});

describe('ExplainButton', () => {
	it('ExplainButton renders nothing until assistantAvailable is true, then calls requestExplain with its target', () => {
		const { target: host } = render(ExplainButton, { target });
		expect(host.innerHTML.replace(/<!---->/g, '').trim()).toBe('');

		assistantAvailable.set(true);
		flushSync();
		const b = host.querySelector('button') as HTMLButtonElement;
		expect(b.getAttribute('aria-label')).toBe('Explain TMRM_CTCF');
		click(b);
		expect(get(explainRequests)).toEqual(target);
	});

	it('requestExplain does nothing while the assistant is unavailable', () => {
		const before = get(explainRequests);
		requestExplain({ kind: 'flag', id: 'is_dim', label: 'is_dim' });
		expect(get(explainRequests)).toBe(before);
	});

	it('a control with knowledge-base notes opens them in a popover with the assistant off', async () => {
		setKbParamsForTest([FLOW]);
		const { target: host } = render(ExplainButton, { target: { kind: 'parameter', id: 'segmentation.flow_threshold', label: 'Flow threshold' } });
		const b = host.querySelector('button') as HTMLButtonElement;
		expect(b.getAttribute('aria-label')).toBe('Explain Flow threshold');
		click(b);
		await settle();
		const note = document.querySelector('[role=note][aria-label="About this setting"]') as HTMLElement;
		expect(note.textContent).toContain('How strictly Cellpose checks each shape');
		expect(note.textContent).toContain('Default: 0.4');
		expect([...note.querySelectorAll('button')].map((x) => x.textContent?.trim())).not.toContain('Ask the assistant about this');
	});

	it('with the assistant available the notes offer "Ask the assistant about this"', async () => {
		setKbParamsForTest([FLOW]);
		assistantAvailable.set(true);
		const { target: host } = render(ExplainButton, { target: { kind: 'parameter', id: 'segmentation.flow_threshold', label: 'Flow threshold' } });
		click(host.querySelector('button') as HTMLButtonElement);
		await settle();
		const ask = [...document.querySelectorAll('[role=note] button')].find((x) => x.textContent?.trim() === 'Ask the assistant about this') as HTMLButtonElement;
		click(ask);
		expect(get(pendingAsk)).toEqual({ message: expect.stringContaining('"Flow threshold"'), feature: 'explain' });
	});

	it('"Explain this control" opens the popover of the control it names', async () => {
		setKbParamsForTest([FLOW]);
		render(ExplainButton, { target: { kind: 'parameter', id: 'segmentation.flow_threshold', label: 'Flow threshold' } });
		explainOpenFor.set('segmentation.flow_threshold');
		await settle();
		expect(document.querySelector('[role=note][aria-label="About this setting"]')).not.toBeNull();
		expect(get(explainOpenFor)).toBeNull();
	});
});
