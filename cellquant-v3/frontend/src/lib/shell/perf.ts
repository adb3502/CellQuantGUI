/**
 * Shell performance marks for the perf harness (opt-in: localStorage `cq.perf` = '1', the
 * Phase 2 switch). A mark spans an input to the next drawn frame.
 */
import { markFrame, markInput, perfEnabled } from '$lib/editor/perf';

export type ShellMark =
	| 'workspace-switch'
	| 'palette-open'
	| 'palette-filter'
	| 'menu-open'
	| 'rows-filled'
	| 'shell-painted'
	| 'login-usable';

export function markShell(name: ShellMark, t?: number): void {
	if (!perfEnabled()) return;
	markInput(name, t);
	requestAnimationFrame(() => markFrame());
}

/** Perf mode only: push every frame time to `__cqPerf.frames`. Returns the stopper. */
export function startFrameSampler(): () => void {
	if (!perfEnabled()) return () => {};
	let on = true;
	const loop = () => {
		if (!on) return;
		markFrame();
		requestAnimationFrame(loop);
	};
	requestAnimationFrame(loop);
	return () => {
		on = false;
	};
}

export interface ShellHooks {
	registerDummyCommands(n: number): void;
	openPalette(): void;
	workspace(): string | null;
}

type ShellWindow = Window & { __cqShell?: ShellHooks };

/** `window.__cqShell` for the harness (perf mode only); returns the uninstaller. */
export function installShellHooks(h: ShellHooks): () => void {
	if (!perfEnabled()) return () => {};
	const w = window as ShellWindow;
	w.__cqShell = h;
	return () => {
		if (w.__cqShell === h) delete w.__cqShell;
	};
}

/** The input time of the key or click that started a workspace switch (set by the command). */
let pendingSwitch: number | null = null;
export function noteSwitchInput(t: number): void {
	pendingSwitch = t;
}
export function takeSwitchInput(): number | undefined {
	const t = pendingSwitch ?? undefined;
	pendingSwitch = null;
	return t;
}
