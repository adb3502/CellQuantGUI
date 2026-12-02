import type { Plugin } from 'vite';

// The installed app may not fetch fonts or styles from the network (spec §4). This finds the
// URLs in an emitted file that would make it do so: a Google Fonts host anywhere, or a remote
// stylesheet @import.
const GOOGLE_FONTS = /https?:\/\/fonts\.(?:googleapis|gstatic)\.com[^\s"')]*/g;
const REMOTE_IMPORT = /@import\s+url\(\s*['"]?(https?:\/\/[^'")\s]+)/g;

export function networkFetchesIn(text: string): string[] {
	const found = new Set<string>();
	for (const m of text.matchAll(GOOGLE_FONTS)) found.add(m[0]);
	for (const m of text.matchAll(REMOTE_IMPORT)) found.add(m[1]);
	return [...found];
}

/** Fails `vite build` if any emitted CSS, JS or HTML file would fetch fonts or styles from the network. */
export function noNetwork(): Plugin {
	return {
		name: 'cellquant-no-network',
		apply: 'build',
		generateBundle(_options, bundle) {
			const offenders: string[] = [];
			for (const [name, out] of Object.entries(bundle)) {
				if (!/\.(css|js|html)$/.test(name)) continue;
				const text = out.type === 'chunk' ? out.code : typeof out.source === 'string' ? out.source : '';
				for (const url of networkFetchesIn(text)) offenders.push(`${name}: ${url}`);
			}
			if (offenders.length) this.error(`build output fetches from the network:\n${offenders.join('\n')}`);
		}
	};
}
