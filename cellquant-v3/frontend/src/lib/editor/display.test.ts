import { describe, expect, it } from 'vitest';
import { defaultDisplay, hashColor, MAX_VISIBLE_CHANNELS, resetRange, toggleChannel } from './display';
import type { OpenInfo } from './protocol';

// hashColor(1): HSV(h = fract(1 · 0.618034), s 0.65, v 0.95), worked by hand:
// h·6 = 3.708204 -> sector 3, f = 0.708204; p = 0.3325, q = 0.512684, v = 0.95 -> (p, q, v) · 255, rounded.
const HASH_1: [number, number, number] = [85, 131, 242];

function info(channels: number, dtype: 'u16' | 'f32' = 'u16'): OpenInfo {
	return {
		handle: 1,
		width: 100,
		height: 100,
		tile: 512,
		levels: 1,
		channels: Array.from({ length: channels }, (_, i) => ({
			name: `w${i + 1}`,
			dtype,
			display_min: 10 + i,
			display_max: 1000 + i,
			plane_min: -1.5 - i,
			plane_max: 3000 + i,
			ready_from: 0
		})),
		editable: true,
		view_only_reason: null,
		available_kinds: ['cell'],
		kind: 'cell',
		preview: false,
		cells_ready: false,
		recovered_edits: 0,
		journal_notice: null
	};
}

describe('display', () => {
	it('defaultDisplay shows the first six channels with the manifest limits', () => {
		const d = defaultDisplay(info(8));
		expect(d.channels).toHaveLength(8);
		expect(d.channels.map((c) => c.visible)).toEqual([true, true, true, true, true, true, false, false]);
		expect(d.channels[2]).toMatchObject({ min: 12, max: 1002 });
		expect(d.showMasks).toBe(true);
	});

	it('a seventh visible channel is refused', () => {
		const d = defaultDisplay(info(8));
		expect(d.channels.filter((c) => c.visible)).toHaveLength(MAX_VISIBLE_CHANNELS);
		const refused = toggleChannel(d, 6);
		expect(refused.refused).toBe(true);
		expect(refused.display).toBe(d);
		expect(refused.display.channels[6].visible).toBe(false);

		// Hiding one makes room.
		const hidden = toggleChannel(d, 0);
		expect(hidden.refused).toBe(false);
		expect(hidden.display.channels[0].visible).toBe(false);
		expect(d.channels[0].visible).toBe(true); // not mutated
		const shown = toggleChannel(hidden.display, 6);
		expect(shown.refused).toBe(false);
		expect(shown.display.channels[6].visible).toBe(true);
	});

	it('toggling a channel that does not exist changes nothing', () => {
		const d = defaultDisplay(info(2));
		expect(toggleChannel(d, 8)).toEqual({ display: d, refused: false });
	});

	it('hashColor is stable', () => expect(hashColor(1)).toEqual(HASH_1));

	it('hashColor is never black and spreads neighbouring ids', () => {
		for (const id of [2, 3, 70_000, 4_000_000_000]) {
			const c = hashColor(id);
			expect(Math.max(...c)).toBeGreaterThan(200);
			expect(c.every((v) => Number.isInteger(v) && v >= 0 && v <= 255)).toBe(true);
		}
		expect(hashColor(2)).not.toEqual(hashColor(3));
	});

	it('resetRange is the dtype range, or the plane range for f32', () => {
		expect(resetRange(info(2, 'u16').channels[1])).toEqual([0, 65535]);
		expect(resetRange(info(2, 'f32').channels[1])).toEqual([-2.5, 3001]);
	});
});
