import type { Plugin } from 'vite';

// The installed app may not fetch anything from the network (spec §4). This finds the URLs in an
// emitted file that would make it do so. The allow-list of remote hosts is empty.
//
// - Any file: a Google Fonts host anywhere (a dependency's stylesheet or script included).
// - CSS: a remote @import, in url() or string form (minified: @import"https://…"), and any
//   remote url() (fonts, backgrounds, cursors).
// - HTML: a remote src= or href= (script, stylesheet link, image), quoted or not.
//
// Scripts are not scanned for arbitrary URLs: bundled libraries carry many URL strings that are
// never fetched (XML namespaces, documentation links), and runtime fetches go through engineFetch.
const GOOGLE_FONTS = /https?:\/\/fonts\.(?:googleapis|gstatic)\.com[^\s"')]*/g;
const CSS_IMPORT = /@import\s*(?:url\(\s*)?['"]?(https?:\/\/[^'")\s;]+)/g;
const CSS_URL = /url\(\s*['"]?(https?:\/\/[^'")\s]+)/g;
const HTML_ATTR = /\b(?:src|href)\s*=\s*['"]?(https?:\/\/[^'"\s>]+)/gi;

export type EmittedKind = 'css' | 'js' | 'html';

export function networkFetchesIn(text: string, kind: EmittedKind): string[] {
	const found = new Set<string>();
	for (const m of text.matchAll(GOOGLE_FONTS)) found.add(m[0]);
	if (kind === 'css') {
		for (const m of text.matchAll(CSS_IMPORT)) found.add(m[1]);
		for (const m of text.matchAll(CSS_URL)) found.add(m[1]);
	}
	if (kind === 'html') for (const m of text.matchAll(HTML_ATTR)) found.add(m[1]);
	return [...found];
}

/** Fails `vite build` if any emitted CSS, JS or HTML file would fetch from the network. */
export function noNetwork(): Plugin {
	return {
		name: 'cellquant-no-network',
		apply: 'build',
		generateBundle(_options, bundle) {
			const offenders: string[] = [];
			for (const [name, out] of Object.entries(bundle)) {
				const kind = /\.css$/.test(name) ? 'css' : /\.html$/.test(name) ? 'html' : /\.js$/.test(name) ? 'js' : null;
				if (!kind) continue;
				const text = out.type === 'chunk' ? out.code : typeof out.source === 'string' ? out.source : '';
				for (const url of networkFetchesIn(text, kind)) offenders.push(`${name}: ${url}`);
			}
			if (offenders.length) this.error(`build output fetches from the network:\n${offenders.join('\n')}`);
		}
	};
}
