import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { cleanup, html, render } from './test-utils';
import Tooltip from './Tooltip.svelte';

function hover(el: Element) {
	el.dispatchEvent(new PointerEvent('pointerenter', { bubbles: false, pointerType: 'mouse' }));
	el.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, pointerType: 'mouse' }));
	flushSync();
}
function leave(el: Element) {
	el.dispatchEvent(new PointerEvent('pointerleave', { bubbles: false, pointerType: 'mouse' }));
	flushSync();
}
const tip = () => document.querySelector('[data-cq-tooltip]');

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
	cleanup();
	vi.useRealTimers();
});

describe('Tooltip', () => {
	it('Tooltip appears after 500 ms with the label and the keys from ALL_BINDINGS', async () => {
		const { target } = render(Tooltip, { label: 'Fit', action: 'fit', scope: 'editor', hint: 'fit the image to the window', children: html('<button>Fit</button>') });
		const trigger = target.querySelector('.cq-tooltip-trigger')!;
		hover(trigger);
		await vi.advanceTimersByTimeAsync(450);
		flushSync();
		expect(tip()).toBeNull();
		await vi.advanceTimersByTimeAsync(100);
		flushSync();
		const t = tip()!;
		expect(t).not.toBeNull();
		expect(t.getAttribute('role')).toBe('tooltip');
		expect(t.textContent).toContain('Fit');
		expect([...t.querySelectorAll('kbd')].map((k) => k.textContent)).toEqual(['F']);
		expect(t.textContent).toContain('fit the image to the window');
	});

	it('leaving before 500 ms shows nothing', async () => {
		const { target } = render(Tooltip, { label: 'Undo', action: 'undo', scope: 'editor', children: html('<button>Undo</button>') });
		const trigger = target.querySelector('.cq-tooltip-trigger')!;
		hover(trigger);
		await vi.advanceTimersByTimeAsync(300);
		leave(trigger);
		await vi.advanceTimersByTimeAsync(600);
		flushSync();
		expect(tip()).toBeNull();
	});

	it('keyboard focus on the wrapped control shows it at once, and blur hides it', async () => {
		const { target } = render(Tooltip, { label: 'Merge', action: 'merge', scope: 'editor', children: html('<button>Merge</button>') });
		const button = target.querySelector('button')!;
		button.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
		flushSync();
		await vi.advanceTimersByTimeAsync(0);
		flushSync();
		expect(tip()?.textContent).toContain('Merge');
		button.dispatchEvent(new FocusEvent('focusout', { bubbles: true }));
		flushSync();
		await vi.advanceTimersByTimeAsync(200);
		flushSync();
		expect(tip()).toBeNull();
	});

	it('moving to another tooltip within 300 ms shows the next one at once', async () => {
		const a = render(Tooltip, { label: 'Brush', children: html('<button>B</button>') }).target.querySelector('.cq-tooltip-trigger')!;
		const b = render(Tooltip, { label: 'Eraser', children: html('<button>E</button>') }).target.querySelector('.cq-tooltip-trigger')!;
		hover(a);
		await vi.advanceTimersByTimeAsync(600);
		flushSync();
		expect(tip()?.textContent).toContain('Brush');
		leave(a);
		await vi.advanceTimersByTimeAsync(100);
		hover(b);
		await vi.advanceTimersByTimeAsync(10);
		flushSync();
		expect(tip()?.textContent).toContain('Eraser');
	});
});
