// Shared helpers for the secondary workspaces' route tests (only *.test.ts import this).
import { flushSync, mount, unmount, type Component } from 'svelte';
import ContextHost from './__fixtures__/ContextHost.svelte';

export interface Mounted {
	page: HTMLElement;
	ctx: HTMLElement;
	destroy(): void;
}

/** Mounts a route page plus a host that renders its context-bar snippet. */
export function mountRoute(Page: Component<any>, props: Record<string, unknown> = {}): Mounted {
	const page = document.createElement('div');
	const ctx = document.createElement('div');
	document.body.append(ctx, page);
	const app = mount(Page, { target: page, props });
	const host = mount(ContextHost, { target: ctx, props: {} });
	flushSync();
	return {
		page,
		ctx,
		destroy() {
			unmount(host);
			unmount(app);
			page.remove();
			ctx.remove();
		}
	};
}

/** Classes from the pre-Studio layouts that a migrated page must no longer render. */
export const LEGACY_SELECTORS = ['.section-header', '.stat-card', '.font-ui', '.page', '.card', '.glass-panel', '.btn-primary'];

export function legacyIn(root: HTMLElement): string[] {
	return LEGACY_SELECTORS.filter((s) => root.querySelector(s));
}

export function buttonByText(root: ParentNode, text: string | RegExp): HTMLButtonElement | undefined {
	return [...root.querySelectorAll('button')].find((b) =>
		typeof text === 'string' ? b.textContent?.trim().startsWith(text) : text.test(b.textContent ?? '')
	);
}

export const settle = () => new Promise((r) => setTimeout(r, 20));
