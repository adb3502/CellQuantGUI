/**
 * The name a whole-cell channel gets when a folder is scanned (a person can change it in the
 * channel table, and a saved name always wins over this).
 *
 * The channel token in the file names says what the channel is (Actin, Phalloidin, WGA...),
 * so it is the name. Only a token that says transmitted light gives a transmitted-light name,
 * and a token that says nothing (w2, C1, ch3) gives "Whole cell". When the file metadata gives
 * no emission wavelength (nm <= 0, transmitted light) and the token says nothing, the channel
 * is "Brightfield".
 */

const TRANSMITTED: [RegExp, string][] = [
	[/^(bf|brightfield|bright[-_ ]?field)$/i, 'Brightfield'],
	[/^(tl|trans|transmitted([-_ ]?light)?)$/i, 'TL'],
	[/^dic$/i, 'DIC'],
	[/^(phase|ph|phase[-_ ]?contrast)$/i, 'Phase']
];

/** Tokens that only number the channel: w1, C2, ch03, channel4, 2. */
const GENERIC = /^(w|c|ch|chan|channel)?[-_ ]?\d+$/i;

export function wholeCellChannelName(suffix: string, nm?: number): string {
	const token = suffix.trim();
	for (const [pattern, name] of TRANSMITTED) if (pattern.test(token)) return name;
	if (token && !GENERIC.test(token)) return token;
	if (nm !== undefined && nm <= 0) return 'Brightfield';
	return 'Whole cell';
}
