import { describe, expect, it } from 'vitest';

// Spec §13: essential text meets WCAG AA (4.5:1) on every fill it is used on. Computed from
// tokens.css itself, so changing a colour re-checks it. (Read from disk: vitest's css: false
// empties CSS imports.)
const fsModule = 'node:fs';
const { readFileSync } = (await import(/* @vite-ignore */ fsModule)) as { readFileSync(p: string, e: 'utf8'): string };
const cwd = (globalThis as unknown as { process: { cwd(): string } }).process.cwd();
const css = readFileSync(`${cwd}/src/lib/ui/tokens.css`, 'utf8');

type RGBA = [number, number, number, number];

function token(name: string): RGBA {
	const m = new RegExp(`${name}:\\s*([^;]+);`).exec(css);
	if (!m) throw new Error(`no ${name}`);
	const v = m[1].trim();
	const hex = /^#([0-9a-f]{6})$/i.exec(v);
	if (hex) return [0, 2, 4].map((i) => parseInt(hex[1].slice(i, i + 2), 16)).concat(1) as RGBA;
	const rgba = /^rgba\(([^)]+)\)$/.exec(v);
	if (rgba) return rgba[1].split(',').map(Number) as RGBA;
	throw new Error(`cannot read ${name}: ${v}`);
}

function over(fg: RGBA, bg: RGBA): RGBA {
	const a = fg[3];
	return [0, 1, 2].map((i) => fg[i] * a + bg[i] * (1 - a)).concat(1) as RGBA;
}

function luminance([r, g, b]: RGBA): number {
	const lin = (c: number) => {
		const s = c / 255;
		return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
	};
	return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

function ratio(fg: RGBA, bg: RGBA): number {
	const [a, b] = [luminance(fg), luminance(bg)].sort((x, y) => y - x);
	return (a + 0.05) / (b + 0.05);
}

const PANEL_FILLS = ['--cq-bg', '--cq-p0', '--cq-p1', '--cq-p2', '--cq-palette'];

describe('text contrast (WCAG AA 4.5:1)', () => {
	it.each([
		// ink and muted carry essential text everywhere, including on the p3 fill of Kbd and Tag
		...['--cq-ink', '--cq-muted'].flatMap((fg) => [...PANEL_FILLS, '--cq-p3'].map((bg) => [fg, bg])),
		// faint-aa: table headers and tree meta on p1, the bridge's --text-faint on --bg-hover (p2)
		...PANEL_FILLS.map((bg) => ['--cq-faint-aa', bg]),
		// flags are plain coloured words now, with no tinted pill behind them (ui-audit)
		...['--cq-bad', '--cq-warn', '--cq-ok'].flatMap((fg) => PANEL_FILLS.map((bg) => [fg, bg]))
	])('%s on %s', (fg, bg) => {
		expect(ratio(token(fg), token(bg))).toBeGreaterThanOrEqual(4.5);
	});

	it.each([['--cq-p1'], ['--cq-palette']])('muted on a selected row or palette item (--cq-sel-soft over %s)', (base) => {
		expect(ratio(token('--cq-muted'), over(token('--cq-sel-soft'), token(base)))).toBeGreaterThanOrEqual(4.5);
	});

	it('the primary button text on the accent', () => {
		expect(ratio(token('--cq-on-accent'), token('--cq-accent'))).toBeGreaterThanOrEqual(4.5);
	});
});
