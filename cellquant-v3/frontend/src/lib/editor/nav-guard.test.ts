import { describe, expect, it, vi } from 'vitest';
import type { SaveEvent, SaveState } from './protocol';
import {
	BUSY_TEXT,
	cellKey,
	FrameCoalescer,
	NavGuard,
	OPERATING_TEXT,
	StepCoalescer,
	STEPPING_OFF,
	type LeavePath,
	type NavGuardDeps
} from './nav-guard';

const ev = (handle: number, state: SaveState, message: string | null = null): SaveEvent => ({
	handle,
	state,
	message,
	saved_at: null
});

/** A guard over a fake canvas and page, open on handle 1 ("c/a"). */
function setup(opts: { busy?: boolean; operating?: boolean; save?: SaveState | null; settle?: Promise<void> } = {}) {
	const states = new Map<number, SaveEvent>();
	if (opts.save) states.set(1, ev(1, opts.save, opts.save === 'error' ? 'the mask is in use' : null));
	const order: string[] = [];
	let current = { handle: 1 as number | null, label: 'c/a' as string | null };
	const deps: NavGuardDeps = {
		canvas: () => ({
			busy: () => opts.busy ?? false,
			operating: () => opts.operating ?? false,
			settle: () => {
				order.push('settle');
				return opts.settle ?? Promise.resolve();
			}
		}),
		current: () => current,
		adopt: vi.fn(async () => {
			order.push('adopt');
		}),
		apply: vi.fn((t) => {
			order.push(`apply ${t.condition}/${t.base}`);
			current = { handle: 2, label: `${t.condition}/${t.base}` };
		}),
		toast: vi.fn(),
		saveStates: () => states
	};
	return { guard: new NavGuard(deps), deps, states, order };
}

const PATHS: LeavePath[] = ['key', 'thumbnail', 'condition', 'list'];

describe('NavGuard: every leave path × every state', () => {
	for (const path of PATHS) {
		it(`${path}: a clean image is left, after its strokes settle and the target's preview is adopted`, async () => {
			const { guard, deps, order } = setup({ save: 'saved' });
			expect(await guard.navigate({ condition: 'c', base: 'b' }, path)).toBe('applied');
			expect(order).toEqual(['settle', 'adopt', 'apply c/b']);
			expect(guard.notices(2)).toEqual([]);
			expect(deps.toast).not.toHaveBeenCalled();
		});

		it(`${path}: mid-stroke or with an unfinished polygon (busy) is refused with a toast`, async () => {
			const { guard, deps, order } = setup({ busy: true, save: 'dirty' });
			expect(await guard.navigate({ condition: 'c', base: 'b' }, path)).toBe('refused');
			expect(deps.toast).toHaveBeenCalledWith(BUSY_TEXT);
			expect(deps.apply).not.toHaveBeenCalled();
			expect(order).toEqual([]);
		});

		it(`${path}: while a Mask-menu operation runs on the image it is refused, saying why, and nothing settles`, async () => {
			const { guard, deps, order } = setup({ operating: true, save: 'dirty' });
			expect(await guard.navigate({ condition: 'c', base: 'b' }, path)).toBe('refused');
			expect(deps.toast).toHaveBeenCalledWith(OPERATING_TEXT);
			expect(deps.apply).not.toHaveBeenCalled();
			expect(order).toEqual([]);
		});

		it(`${path}: dirty or saving is left; a notice appears only if that save then fails`, async () => {
			const { guard, states } = setup({ save: 'saving' });
			expect(await guard.navigate({ condition: 'c', base: 'b' }, path)).toBe('applied');
			expect(guard.notices(2)).toEqual([]);
			states.set(1, ev(1, 'error', 'disk full'));
			expect(guard.notices(2)).toEqual([
				'c/a is not saved yet (disk full). Its edits are kept in the recovery journal and are saved as soon as possible.'
			]);
			states.set(1, ev(1, 'saved'));
			expect(guard.notices(2)).toEqual([]);
		});

		it(`${path}: a failing save is left, and the status says the journal keeps the edits`, async () => {
			const { guard } = setup({ save: 'error' });
			expect(await guard.navigate({ condition: 'c', base: 'b' }, path)).toBe('applied');
			const [n] = guard.notices(2);
			expect(n).toContain('c/a is not saved yet (the mask is in use)');
			expect(n).toContain('kept in the recovery journal');
		});

		it(`${path}: a conflict is left, and the status says to open it again to choose`, async () => {
			const { guard } = setup({ save: 'conflict' });
			expect(await guard.navigate({ condition: 'c', base: 'b' }, path)).toBe('applied');
			expect(guard.notices(2)).toEqual([
				'c/a: its mask changed on disk while it had unsaved edits. The edits are kept; open it again to choose.'
			]);
		});

		it(`${path}: a view-only image (no save events) is left with nothing to say`, async () => {
			const { guard } = setup({ save: null });
			expect(await guard.navigate({ condition: 'c', base: 'b' }, path)).toBe('applied');
			expect(guard.notices(2)).toEqual([]);
		});
	}

	it('the open image itself is never listed', async () => {
		const { guard, states } = setup({ save: 'error' });
		await guard.navigate({ condition: 'c', base: 'b' }, 'key');
		states.set(2, ev(2, 'error', 'x'));
		expect(guard.notices(2)).toHaveLength(1);
	});

	it('only the latest navigation is applied (out-of-order completion)', async () => {
		let release!: () => void;
		const slow = new Promise<void>((r) => (release = r));
		const { guard, deps } = setup();
		let first = true;
		deps.adopt = vi.fn(() => {
			if (first) {
				first = false;
				return slow;
			}
			return Promise.resolve();
		});
		const a = guard.navigate({ condition: 'c', base: 'b' }, 'key');
		for (let i = 0; i < 5; i++) await Promise.resolve(); // a now waits on its (slow) adopt
		expect(deps.adopt).toHaveBeenCalledTimes(1);
		const b = guard.navigate({ condition: 'c', base: 'z' }, 'key');
		expect(await b).toBe('applied');
		release();
		expect(await a).toBe('superseded');
		expect((deps.apply as ReturnType<typeof vi.fn>).mock.calls.map(([t]) => t.base)).toEqual(['z']);
	});

	it('nothing is applied before the canvas has settled', async () => {
		let release!: () => void;
		const { guard, deps } = setup({ settle: new Promise<void>((r) => (release = r)) });
		const p = guard.navigate({ condition: 'c', base: 'b' }, 'key');
		await Promise.resolve();
		expect(deps.apply).not.toHaveBeenCalled();
		release();
		expect(await p).toBe('applied');
	});

	it('no target: nothing happens', async () => {
		const { guard, deps } = setup();
		expect(await guard.navigate(null, 'key')).toBe('none');
		expect(deps.apply).not.toHaveBeenCalled();
	});

	it('a cell step mid-stroke is refused with the same toast', () => {
		const { guard, deps } = setup({ busy: true });
		expect(guard.stepAllowed()).toBe(false);
		expect(deps.toast).toHaveBeenCalledWith(BUSY_TEXT);
		expect(setup().guard.stepAllowed()).toBe(true);
	});

	it('a kind switch (Task 11) is guarded like any leave: refused mid-stroke and during a Mask operation', async () => {
		for (const opts of [{ busy: true }, { operating: true }]) {
			const { guard, deps } = setup({ ...opts, save: 'dirty' });
			expect(await guard.navigate({ condition: 'c', base: 'a', kind: 'nuclear' }, 'kind')).toBe('refused');
			expect(deps.apply).not.toHaveBeenCalled();
		}
	});

	it('an applied kind switch carries the kind, and the switcher (not the guard) reports the kind left', async () => {
		const { guard, deps } = setup({ save: 'error' });
		expect(await guard.navigate({ condition: 'c', base: 'a', kind: 'nuclear' }, 'kind')).toBe('applied');
		expect(deps.apply).toHaveBeenCalledWith({ condition: 'c', base: 'a', kind: 'nuclear' });
		expect(guard.notices(2)).toEqual([]);
		// Any other way of leaving still lists a failing save.
		const other = setup({ save: 'error' });
		await other.guard.navigate({ condition: 'c', base: 'b' }, 'link');
		expect(other.guard.notices(2)).toHaveLength(1);
	});

	it('a cell step while a Mask-menu operation runs is allowed (it edits nothing)', () => {
		const { guard, deps } = setup({ operating: true });
		expect(guard.stepAllowed()).toBe(true);
		expect(deps.toast).not.toHaveBeenCalled();
	});
});

describe('StepCoalescer: holding ] opens the first and the last image only', () => {
	it('a single press opens at once; repeats are coalesced to the last target, opened on release', () => {
		vi.useFakeTimers();
		try {
			const go = vi.fn();
			const pending = vi.fn();
			const s = new StepCoalescer(go, pending, 250);
			s.press({ condition: 'c', base: '2' }, false);
			expect(go).toHaveBeenCalledTimes(1);
			for (const b of ['3', '4', '5']) s.press({ condition: 'c', base: b }, true);
			expect(go).toHaveBeenCalledTimes(1);
			expect(s.target?.base).toBe('5');
			expect(pending).toHaveBeenLastCalledWith({ condition: 'c', base: '5' });
			s.release();
			expect(go).toHaveBeenCalledTimes(2);
			expect(go).toHaveBeenLastCalledWith({ condition: 'c', base: '5' });
			expect(s.target).toBeNull();
			s.release(); // nothing pending
			expect(go).toHaveBeenCalledTimes(2);
		} finally {
			vi.useRealTimers();
		}
	});

	it('a held key with no release still opens the last target after a short settle', () => {
		vi.useFakeTimers();
		try {
			const go = vi.fn();
			const s = new StepCoalescer(go, () => {}, 250);
			s.press({ condition: 'c', base: '2' }, true);
			s.press({ condition: 'c', base: '3' }, true);
			vi.advanceTimersByTime(249);
			expect(go).not.toHaveBeenCalled();
			vi.advanceTimersByTime(1);
			expect(go).toHaveBeenCalledWith({ condition: 'c', base: '3' });
		} finally {
			vi.useRealTimers();
		}
	});
});

describe('FrameCoalescer: cell steps under key repeat centre once per frame', () => {
	it('runs only the latest value, once', () => {
		const frames: (() => void)[] = [];
		const run = vi.fn();
		const c = new FrameCoalescer<number>(run, (cb) => frames.push(cb));
		c.push(1);
		c.push(2);
		c.push(3);
		expect(frames).toHaveLength(1);
		frames[0]();
		expect(run.mock.calls).toEqual([[3]]);
		c.push(4);
		expect(frames).toHaveLength(2);
	});
});

describe('cellKey: cell stepping is a mode of the image, and never a trap', () => {
	const canvas = () => {
		const area = document.createElement('div');
		area.setAttribute('data-editor-area', '');
		const c = document.createElement('canvas');
		area.append(c);
		document.body.append(area);
		return c;
	};
	const key = (init: KeyboardEventInit, target: EventTarget) => {
		const e = new KeyboardEvent('keydown', init);
		Object.defineProperty(e, 'target', { value: target });
		return e;
	};
	const ctx = (over: Partial<Parameters<typeof cellKey>[1]> = {}) => ({
		stepping: false,
		hasSelection: true,
		cellCount: 5,
		tool: 'select' as const,
		...over
	});

	it('Tab on the image with a cell selected enters stepping and steps', () => {
		const c = canvas();
		expect(cellKey(key({ key: 'Tab' }, c), ctx())).toEqual({ kind: 'step', dir: 1, stepping: true });
		expect(cellKey(key({ key: 'Tab', shiftKey: true }, c), ctx())).toEqual({ kind: 'step', dir: -1, stepping: true });
	});

	it('while stepping, Tab and Shift+Tab step', () => {
		const c = canvas();
		expect(cellKey(key({ key: 'Tab' }, c), ctx({ stepping: true, hasSelection: false }))).toEqual({
			kind: 'step',
			dir: 1,
			stepping: true
		});
	});

	it('without a selection (and not stepping) Tab moves focus as usual', () => {
		const c = canvas();
		expect(cellKey(key({ key: 'Tab' }, c), ctx({ hasSelection: false })).kind).toBe('pass');
	});

	it('no trap with zero cells: Tab passes, and stepping ends', () => {
		const c = canvas();
		expect(cellKey(key({ key: 'Tab' }, c), ctx({ stepping: true, cellCount: 0 }))).toEqual({
			kind: 'pass',
			stepping: false
		});
	});

	it('Tab anywhere but the image itself passes (the cell list, toolbar, a text field)', () => {
		const area = document.createElement('div');
		area.setAttribute('data-editor-area', '');
		const list = document.createElement('div');
		const input = document.createElement('input');
		area.append(list, input);
		const button = document.createElement('button');
		document.body.append(area, button);
		for (const t of [list, input, button, document.body]) {
			expect(cellKey(key({ key: 'Tab' }, t), ctx({ stepping: true })).kind).toBe('pass');
		}
	});

	it('F6, Ctrl+Tab and Alt+Tab are never taken', () => {
		const c = canvas();
		for (const init of [{ key: 'F6' }, { key: 'Tab', ctrlKey: true }, { key: 'Tab', altKey: true }]) {
			expect(cellKey(key(init, c), ctx({ stepping: true })).kind).toBe('pass');
		}
	});

	it('the off announcement says how to move on', () => {
		expect(STEPPING_OFF).toBe('Cell stepping off — Tab moves between controls');
	});
});
