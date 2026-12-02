import { afterEach, describe, expect, it } from 'vitest';
import { flushSync } from 'svelte';
import { get } from 'svelte/store';
import { cleanup, click, render } from './test-utils';
import { assistantAvailable, explainRequests, requestExplain, type ExplainTarget } from './seams';
import ExplainButton from './ExplainButton.svelte';

const target: ExplainTarget = { kind: 'column', id: 'TMRM_CTCF', label: 'TMRM_CTCF' };

afterEach(() => {
	cleanup();
	assistantAvailable.set(false);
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
});
