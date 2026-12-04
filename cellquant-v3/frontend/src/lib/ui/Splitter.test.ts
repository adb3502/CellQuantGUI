import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { cleanup, key, render } from './test-utils';
import Splitter from './Splitter.svelte';

// A hand-driven animation frame queue, so "once per frame" is observable.
let frames: FrameRequestCallback[] = [];
const runFrame = () => {
	const due = frames;
	frames = [];
	due.forEach((f) => f(performance.now()));
	flushSync();
};

beforeEach(() => {
	frames = [];
	vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => frames.push(cb));
	vi.stubGlobal('cancelAnimationFrame', () => {});
});
afterEach(() => {
	cleanup();
	vi.unstubAllGlobals();
});

function splitter(over: Record<string, unknown> = {}) {
	const props = {
		orientation: 'vertical' as const,
		value: 220,
		min: 180,
		max: 360,
		label: 'Resize Navigator',
		onchange: vi.fn(),
		oncommit: vi.fn(),
		ontoggle: vi.fn(),
		onreset: vi.fn(),
		...over
	};
	const { target } = render(Splitter, props);
	const el = target.querySelector('[role=separator]') as HTMLElement;
	el.setPointerCapture = vi.fn();
	el.releasePointerCapture = vi.fn();
	el.hasPointerCapture = vi.fn(() => true);
	return { el, ...props };
}

const pointer = (el: Element, type: string, x: number, y = 0, extra: PointerEventInit = {}) =>
	el.dispatchEvent(new PointerEvent(type, { bubbles: true, clientX: x, clientY: y, pointerId: 7, button: 0, ...extra }));

describe('Splitter', () => {
	it('is a focusable separator with its value, range, orientation and name', () => {
		const { el } = splitter();
		expect(el.tabIndex).toBe(0);
		expect(el.getAttribute('aria-orientation')).toBe('vertical');
		expect(el.getAttribute('aria-valuenow')).toBe('220');
		expect(el.getAttribute('aria-valuemin')).toBe('180');
		expect(el.getAttribute('aria-valuemax')).toBe('360');
		expect(el.getAttribute('aria-label')).toBe('Resize Navigator');
	});

	it('focus from a drag shows no keyboard ring; the next key brings it back', () => {
		const s = splitter();
		pointer(s.el, 'pointerdown', 100);
		flushSync();
		expect(s.el.classList.contains('pointer-focus')).toBe(true);
		pointer(s.el, 'pointerup', 100);
		key(s.el, 'ArrowRight');
		flushSync();
		expect(s.el.classList.contains('pointer-focus')).toBe(false);
	});

	it('splitter keys: arrows 10 px, Shift 50 px, Home/End to min/max, Enter toggles collapse', () => {
		const s = splitter();
		key(s.el, 'ArrowRight');
		expect(s.oncommit).toHaveBeenLastCalledWith(230);
		key(s.el, 'ArrowLeft', { shiftKey: true });
		expect(s.oncommit).toHaveBeenLastCalledWith(180); // 220 - 50, clamped to min
		key(s.el, 'End');
		expect(s.oncommit).toHaveBeenLastCalledWith(360);
		key(s.el, 'Home');
		expect(s.oncommit).toHaveBeenLastCalledWith(180);
		key(s.el, 'Enter');
		expect(s.ontoggle).toHaveBeenCalledTimes(1);
		key(s.el, 'ArrowUp'); // not this orientation's axis
		expect(s.oncommit).toHaveBeenCalledTimes(4);
	});

	it('an inverted splitter (a panel right of the canvas) grows when moved left', () => {
		const s = splitter({ value: 300, min: 240, max: 420, invert: true });
		key(s.el, 'ArrowLeft');
		expect(s.oncommit).toHaveBeenLastCalledWith(310);
		pointer(s.el, 'pointerdown', 500);
		pointer(s.el, 'pointermove', 450);
		runFrame();
		expect(s.onchange).toHaveBeenLastCalledWith(350);
	});

	it('a horizontal splitter (between stacked panels) uses the up and down keys', () => {
		const s = splitter({ orientation: 'horizontal' });
		expect(s.el.getAttribute('aria-orientation')).toBe('horizontal');
		key(s.el, 'ArrowDown');
		expect(s.oncommit).toHaveBeenLastCalledWith(230);
		key(s.el, 'ArrowRight');
		expect(s.oncommit).toHaveBeenCalledTimes(1);
	});

	it('dragging calls onchange at most once per frame and oncommit once on release', () => {
		const s = splitter();
		pointer(s.el, 'pointerdown', 100);
		expect(s.el.setPointerCapture).toHaveBeenCalledWith(7); // the drag survives leaving the window
		for (let x = 101; x <= 140; x++) pointer(s.el, 'pointermove', x); // 40 moves in one frame
		expect(s.onchange).not.toHaveBeenCalled();
		runFrame();
		expect(s.onchange).toHaveBeenCalledTimes(1);
		expect(s.onchange).toHaveBeenLastCalledWith(260);
		expect(s.el.getAttribute('aria-valuenow')).toBe('260');
		pointer(s.el, 'pointermove', 400); // past the max
		runFrame();
		expect(s.onchange).toHaveBeenLastCalledWith(360);
		expect(s.oncommit).not.toHaveBeenCalled();
		pointer(s.el, 'pointerup', 400);
		expect(s.oncommit).toHaveBeenCalledTimes(1);
		expect(s.oncommit).toHaveBeenLastCalledWith(360);
		pointer(s.el, 'pointermove', 200); // after release: nothing
		runFrame();
		expect(s.onchange).toHaveBeenCalledTimes(2);
	});

	it('losing pointer capture ends the drag and commits; Esc or pointercancel puts it back', () => {
		const a = splitter();
		pointer(a.el, 'pointerdown', 100);
		pointer(a.el, 'pointermove', 130);
		a.el.dispatchEvent(new PointerEvent('lostpointercapture', { pointerId: 7 }));
		expect(a.oncommit).toHaveBeenLastCalledWith(250);
		cleanup();

		const b = splitter();
		pointer(b.el, 'pointerdown', 100);
		pointer(b.el, 'pointermove', 130);
		runFrame();
		key(b.el, 'Escape');
		expect(b.onchange).toHaveBeenLastCalledWith(220);
		expect(b.oncommit).not.toHaveBeenCalled();
		cleanup();

		const c = splitter();
		pointer(c.el, 'pointerdown', 100);
		pointer(c.el, 'pointermove', 150);
		runFrame();
		expect(c.onchange).toHaveBeenLastCalledWith(270);
		pointer(c.el, 'pointercancel', 150);
		expect(c.onchange).toHaveBeenLastCalledWith(220);
		expect(c.oncommit).not.toHaveBeenCalled();
	});

	it('a click without moving commits nothing; a second pointer cannot take over the drag', () => {
		const s = splitter();
		pointer(s.el, 'pointerdown', 100);
		pointer(s.el, 'pointerup', 100);
		expect(s.oncommit).not.toHaveBeenCalled();
		expect(s.onchange).not.toHaveBeenCalled();

		pointer(s.el, 'pointerdown', 100);
		s.el.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: 300, pointerId: 8, button: 0 }));
		s.el.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, clientX: 330, pointerId: 8 }));
		pointer(s.el, 'pointermove', 120);
		runFrame();
		expect(s.onchange).toHaveBeenLastCalledWith(240);
		s.el.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, clientX: 330, pointerId: 8 }));
		expect(s.oncommit).not.toHaveBeenCalled();
		pointer(s.el, 'pointerup', 120);
		expect(s.oncommit).toHaveBeenLastCalledWith(240);
	});

	it('takes focus on pointerdown, says its size in words, and stops its frame when removed', () => {
		const s = splitter();
		pointer(s.el, 'pointerdown', 100);
		expect(document.activeElement).toBe(s.el);
		expect(s.el.getAttribute('aria-valuetext')).toBe('220 pixels');
		pointer(s.el, 'pointermove', 150);
		const cancel = vi.fn();
		vi.stubGlobal('cancelAnimationFrame', cancel);
		cleanup();
		expect(cancel).toHaveBeenCalled();
	});

	it('a collapsed (disabled) splitter says so instead of a size', () => {
		const s = splitter({ disabled: true });
		expect(s.el.getAttribute('aria-valuetext')).toBe('Collapsed');
	});

	it('double-click resets; a right button or a disabled splitter does nothing', () => {
		const s = splitter();
		s.el.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
		expect(s.onreset).toHaveBeenCalledTimes(1);
		pointer(s.el, 'pointerdown', 100, 0, { button: 2 });
		pointer(s.el, 'pointermove', 150);
		runFrame();
		expect(s.onchange).not.toHaveBeenCalled();
		cleanup();

		const d = splitter({ disabled: true });
		key(d.el, 'ArrowRight');
		pointer(d.el, 'pointerdown', 100);
		pointer(d.el, 'pointermove', 150);
		runFrame();
		expect(d.oncommit).not.toHaveBeenCalled();
		expect(d.onchange).not.toHaveBeenCalled();
		key(d.el, 'Enter'); // a collapsed panel's splitter still expands it
		expect(d.ontoggle).toHaveBeenCalledTimes(1);
	});
});
