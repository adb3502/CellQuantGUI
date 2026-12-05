/**
 * How far the launch plate's outlines are drawn while the engine starts, shared by the launch
 * screen and the sign-in page so the drawing carries on from one to the other.
 * Counts from when this module first loads (the window's first paint); ticks every 200 ms only
 * while the engine is Starting and the window is visible; Ready draws the rest.
 */
import { derived, readable, type Readable } from 'svelte/store';
import { engine } from '$api/base';
import { bootProgress, pageVisible } from './motion';

const t0 = typeof performance !== 'undefined' ? performance.now() : 0;

/** Milliseconds since the first paint, updated while the engine is starting. */
export const bootElapsed: Readable<number> = readable(0, (set) => {
	let timer: ReturnType<typeof setInterval> | null = null;
	let starting = false;
	let visible = true;
	const sync = () => {
		const run = starting && visible;
		if (run && timer === null) {
			set(performance.now() - t0);
			timer = setInterval(() => set(performance.now() - t0), 200);
		} else if (!run && timer !== null) {
			clearInterval(timer);
			timer = null;
		}
	};
	const offEngine = engine.subscribe((e) => {
		starting = e.state === 'Starting';
		sync();
	});
	const offVisible = pageVisible.subscribe((v) => {
		visible = v;
		sync();
	});
	return () => {
		offEngine();
		offVisible();
		if (timer !== null) clearInterval(timer);
	};
});

/** 0..1: the share of the launch plate's outlines drawn. */
export const bootDrawn: Readable<number> = derived([engine, bootElapsed], ([e, ms]) =>
	e.state === 'Ready' ? 1 : bootProgress(ms)
);
