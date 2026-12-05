import { afterEach, describe, expect, it } from 'vitest';
import { baseLayout, COLOR_PALETTES, getChartTheme, getColor } from './chart-theme';

const root = document.documentElement;

afterEach(() => root.removeAttribute('style'));

describe('chart theme', () => {
	it('chart theme uses the token colours and Source Sans 3', () => {
		root.style.setProperty('--cq-chart-ink', '#010203');
		root.style.setProperty('--cq-chart-muted', '#040506');
		root.style.setProperty('--cq-chart-grid', '#070809');
		const theme = getChartTheme();
		expect(theme).toMatchObject({ text: '#010203', textMuted: '#040506', grid: '#070809' });
		const layout = baseLayout(theme) as { font: { family: string; color: string }; yaxis: { gridcolor: string } };
		expect(layout.font.family.startsWith("'Source Sans 3 Variable'")).toBe(true);
		expect(layout.font.color).toBe('#010203');
		expect(layout.yaxis.gridcolor).toBe('#070809');
		expect(JSON.stringify(layout)).not.toMatch(/Inter/);
	});

	it('falls back to the spec values when the tokens are not on the page', () => {
		const theme = getChartTheme();
		expect(theme).toMatchObject({ text: '#E8E8EA', textMuted: '#8A8C93', grid: '#34353B' });
		expect('isDark' in theme).toBe(false);
	});

	it('the default palette starts with --cq-chart-1…4; the other palettes stay selectable', () => {
		expect(COLOR_PALETTES.default.colors.slice(0, 4)).toEqual(['#F2C14E', '#6BD49A', '#4F8EFF', '#FF7A84']);
		expect(getColor(0)).toBe('#F2C14E');
		expect(Object.keys(COLOR_PALETTES)).toEqual(expect.arrayContaining(['default', 'classic', 'vivid', 'colorblind']));
	});
});
