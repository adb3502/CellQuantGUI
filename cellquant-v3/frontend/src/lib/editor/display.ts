import type { ChannelInfo, OpenInfo } from './protocol';

/** Colours are 0–255 per component. */
export type RGB = [number, number, number];

export interface ChannelDisplay {
	visible: boolean;
	color: RGB;
	min: number;
	max: number;
}

export type MaskMode = 'fill' | 'outline' | 'both';

export interface DisplaySettings {
	channels: ChannelDisplay[];
	showMasks: boolean;
	maskMode: MaskMode;
	/** Opacity of the label fill, 0–1. */
	fillAlpha: number;
}

/** The most channel textures one draw composites. */
export const MAX_VISIBLE_CHANNELS = 6;

export const TOO_MANY_CHANNELS = `At most ${MAX_VISIBLE_CHANNELS} channels can be shown at once — hide one first`;

const MASK_MODES: MaskMode[] = ['fill', 'outline', 'both'];

const PALETTE: RGB[] = [
	[0, 255, 0],
	[255, 0, 255],
	[0, 255, 255],
	[255, 255, 0],
	[255, 0, 0],
	[0, 0, 255]
];

export function defaultDisplay(info: OpenInfo): DisplaySettings {
	const single = info.channels.length === 1;
	return {
		channels: info.channels.map((c, i) => ({
			visible: i < MAX_VISIBLE_CHANNELS,
			color: single ? [255, 255, 255] : [...PALETTE[i % PALETTE.length]],
			min: c.display_min,
			max: c.display_max
		})),
		showMasks: true,
		maskMode: 'outline',
		fillAlpha: 0.4
	};
}

/** Show or hide channel `i`. Showing one more than {@link MAX_VISIBLE_CHANNELS} is refused. */
export function toggleChannel(d: DisplaySettings, i: number): { display: DisplaySettings; refused: boolean } {
	const ch = d.channels[i];
	if (!ch) return { display: d, refused: false };
	if (!ch.visible && d.channels.filter((c) => c.visible).length >= MAX_VISIBLE_CHANNELS) {
		return { display: d, refused: true };
	}
	const channels = d.channels.map((c, k) => (k === i ? { ...c, visible: !c.visible } : c));
	return { display: { ...d, channels }, refused: false };
}

export function nextMaskMode(mode: MaskMode): MaskMode {
	return MASK_MODES[(MASK_MODES.indexOf(mode) + 1) % MASK_MODES.length];
}

/** **Auto**: the manifest's display limits. */
export function autoRange(c: ChannelInfo): [number, number] {
	return [c.display_min, c.display_max];
}

/**
 * **Reset**: the dtype's full range for u16; for f32 the plane's own range,
 * `null` until it is known.
 */
export function resetRange(dtype: ChannelInfo['dtype'], planeRange: [number, number] | null): [number, number] | null {
	return dtype === 'u16' ? [0, 65535] : planeRange;
}

/** A label's colour: HSV(h = fract(id · 0.618034), s 0.65, v 0.95). */
export function hashColor(id: number): RGB {
	const h = (id * 0.618034) % 1;
	const s = 0.65;
	const v = 0.95;
	const sector = Math.floor(h * 6);
	const f = h * 6 - sector;
	const p = v * (1 - s);
	const q = v * (1 - s * f);
	const t = v * (1 - s * (1 - f));
	const rgb = [
		[v, t, p],
		[q, v, p],
		[p, v, t],
		[p, q, v],
		[t, p, v],
		[v, p, q]
	][sector % 6];
	return rgb.map((c) => Math.round(c * 255)) as RGB;
}

export function rgbToHex(c: RGB): string {
	return '#' + c.map((v) => v.toString(16).padStart(2, '0')).join('');
}

export function hexToRgb(hex: string): RGB {
	const n = parseInt(hex.replace('#', ''), 16);
	return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
