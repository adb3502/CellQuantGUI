/**
 * Text widths for figure layout without a DOM: the Helvetica advance widths (Arial is
 * metric-compatible with Helvetica), in thousandths of an em. Layout needs them to size the
 * left margin to the tick labels, centre titles and decide when group labels must rotate. The
 * same numbers are used on screen, in the export and in tests, so the layout is identical.
 */

// ASCII 32..126, Helvetica regular and bold (Adobe AFM).
const REGULAR = [
	278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556,
	278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667,
	611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833,
	556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584
];
const BOLD = [
	278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556,
	333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667,
	611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889,
	611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584
];

const SPECIAL: Record<string, number> = { '−': 584, '×': 584, '±': 584, '–': 556, '—': 1000, 'µ': 556, '²': 333, '³': 333, '≥': 549, '≤': 549, 'β': 556, 'ε': 444 };

/** Width of `text` in the figure face at `size` (same unit as size). */
export function textWidth(text: string, size: number, bold = false): number {
	const table = bold ? BOLD : REGULAR;
	let w = 0;
	for (const ch of text) {
		const c = ch.codePointAt(0)!;
		w += c >= 32 && c <= 126 ? table[c - 32] : (SPECIAL[ch] ?? 556);
	}
	return (w / 1000) * size;
}

/** Cap height and descender of Arial, as fractions of the size: for placing text on a baseline. */
export const CAP_HEIGHT = 0.716;
export const X_HEIGHT = 0.519;
export const DESCENT = 0.21;
