// Helpers for mounting lib/ui components in jsdom tests (not shipped: only *.test.ts import it).
import { createRawSnippet, flushSync, mount, unmount, type Component, type Snippet } from 'svelte';

/** A snippet rendering fixed HTML (one root element). */
export function html(markup: string): Snippet {
	return createRawSnippet(() => ({ render: () => markup }));
}

/** Plain text as a snippet. */
export function text(t: string): Snippet {
	const escaped = t.replace(/&/g, '&amp;').replace(/</g, '&lt;');
	return html(`<span>${escaped}</span>`);
}

export interface Mounted {
	target: HTMLElement;
	destroy(): void;
}

const mounted: Mounted[] = [];

export function render<P extends Record<string, unknown>>(component: Component<P>, props: P): Mounted {
	const target = document.createElement('div');
	document.body.append(target);
	const app = mount(component, { target, props });
	flushSync();
	const m = {
		target,
		destroy() {
			unmount(app);
			target.remove();
		}
	};
	mounted.push(m);
	return m;
}

/** Unmount everything `render` mounted (call from afterEach). */
export function cleanup(): void {
	while (mounted.length) mounted.pop()!.destroy();
	document.body.innerHTML = '';
}

export function key(el: Element, k: string, init: KeyboardEventInit = {}): KeyboardEvent {
	const e = new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...init });
	el.dispatchEvent(e);
	flushSync();
	return e;
}

export function type(input: HTMLInputElement, value: string): void {
	input.value = value;
	input.dispatchEvent(new Event('input', { bubbles: true }));
	flushSync();
}

export function click(el: Element, init: MouseEventInit = {}): void {
	el.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, ...init }));
	flushSync();
}
