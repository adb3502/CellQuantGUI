/**
 * Axis drawing shared by every figure: Prism's left and bottom axes as one solid line with a
 * square corner, major ticks outside, tick labels in regular Arial, the y title in bold,
 * rotated 90 degrees and centred on the axis.
 */
import { CAP_HEIGHT, DESCENT } from './textmetrics';
import { runsWidth, type Element, type TextRun } from './scene';
import type { AxisTicks } from './format';
import type { Metrics } from './style';

/** Baseline for text whose capitals should be centred on `y`. */
export const centredBaseline = (y: number, size: number) => y + (CAP_HEIGHT * size) / 2;

export interface YAxisLayout {
	/** Distance from the figure's left edge to the y axis line. */
	left: number;
	labelWidth: number;
	titleSize: number;
	titleRaised: boolean;
}

/** The left margin a y axis needs for its labels and rotated title. */
export function yAxisLayout(ticks: AxisTicks, title: TextRun[], plotHeight: number, m: Metrics): YAxisLayout {
	const labelWidth = Math.max(0, ...ticks.labels.map((l) => runsWidth(l, m.tick)));
	const raised = title.some((r) => r.sup);
	// A title longer than the axis shrinks (to 6.5 pt at the least) rather than running off the page.
	const w = runsWidth(title, m.title, true);
	const titleSize = w > plotHeight * 1.15 ? Math.max(6.5, (m.title * plotHeight * 1.15) / w) : m.title;
	const left = 2 + titleSize * (raised ? 0.98 : CAP_HEIGHT + 0.04) + DESCENT * titleSize + m.pad * 1.8 + labelWidth + m.pad + m.tickLen;
	return { left, labelWidth, titleSize, titleRaised: raised };
}

/**
 * The y axis, ticks, labels and title in plot coordinates (y axis at x = 0, plot top at y = 0),
 * plus the x axis line out to `plotWidth`. `Y` maps a data value to y.
 */
export function drawAxes(
	ticks: AxisTicks,
	title: TextRun[],
	Y: (v: number) => number,
	plotWidth: number,
	plotHeight: number,
	layout: YAxisLayout,
	m: Metrics,
	ink: string
): Element[] {
	const out: Element[] = [];
	// One path, square ends: the corner is clean and the axis ends flush with its end ticks.
	out.push({ t: 'path', d: `M0 0V${plotHeight}H${plotWidth}`, stroke: ink, w: m.axis, join: 'miter', cap: 'square' });
	for (const v of ticks.minor) {
		const y = Y(v);
		if (y < -0.01 || y > plotHeight + 0.01) continue;
		out.push({ t: 'line', x1: -m.minorLen, y1: y, x2: 0, y2: y, stroke: ink, w: m.axis * 0.75 });
	}
	ticks.values.forEach((v, i) => {
		const y = Y(v);
		out.push({ t: 'line', x1: -m.tickLen, y1: y, x2: 0, y2: y, stroke: ink, w: m.axis });
		out.push({ t: 'text', x: -m.tickLen - m.pad, y: centredBaseline(y, m.tick), runs: ticks.labels[i], size: m.tick, fill: ink, anchor: 'end' });
	});
	const tx = -m.tickLen - m.pad - layout.labelWidth - m.pad * 1.8 - DESCENT * layout.titleSize;
	out.push({ t: 'text', x: tx, y: plotHeight / 2, runs: title, size: layout.titleSize, bold: true, fill: ink, anchor: 'middle', rotate: -90 });
	return out;
}

/** Top of the highest tick label (negative when it pokes above the plot). */
export function axisTop(m: Metrics): number {
	return -(CAP_HEIGHT * m.tick) / 2 - 1;
}
