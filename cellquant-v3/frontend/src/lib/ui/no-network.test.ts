import { describe, it, expect } from 'vitest';
import { networkFetchesIn } from '../../../vite-plugin-no-network';
import pkg from '../../../package.json';

// Every source file (and app.html) as text, relative to the frontend root.
const sources = import.meta.glob<string>(['/src/**/*.{ts,svelte,css}', '/src/app.html', '!/src/**/*.test.ts'], {
	query: '?raw',
	import: 'default',
	eager: true
});

// Source may never name a font host, a CDN or a remote stylesheet.
const SOURCE_FETCH = /https?:\/\/(fonts\.(googleapis|gstatic)\.com|cdn[.\w-]*\/|unpkg\.com|cdn\.jsdelivr\.net)|@import\s+url\(\s*['"]?https?:/;

describe('no network at runtime', () => {
	it('nothing in src or app.html fetches from the network', () => {
		expect(Object.keys(sources).length).toBeGreaterThan(20);
		expect(sources['/src/app.html']).toBeTruthy();
		const offenders = Object.entries(sources).filter(([, text]) => SOURCE_FETCH.test(text)).map(([path]) => path);
		expect(offenders).toEqual([]);
	});

	it('fonts are bundled from fontsource', () => {
		const fonts = sources['/src/lib/ui/fonts.ts'] ?? '';
		expect(fonts).toMatch(/import\s+['"]@fontsource-variable\/geist['"]/);
		expect(fonts).toMatch(/import\s+['"]@fontsource-variable\/geist-mono['"]/);
		expect((pkg.dependencies as Record<string, string>)['@fontsource-variable/geist']).toBe('5.3.0');
		expect((pkg.dependencies as Record<string, string>)['@fontsource-variable/geist-mono']).toBe('5.3.0');
	});

	it('the build check finds Google Fonts URLs and remote @imports in emitted files, and passes clean ones', () => {
		expect(networkFetchesIn('a{}@import url("https://fonts.googleapis.com/css2?family=X");')).toEqual([
			'https://fonts.googleapis.com/css2?family=X'
		]);
		expect(networkFetchesIn('src:url(https://fonts.gstatic.com/s/x.woff2)')).toEqual(['https://fonts.gstatic.com/s/x.woff2']);
		expect(networkFetchesIn('@import url(http://example.org/a.css);')).toEqual(['http://example.org/a.css']);
		expect(networkFetchesIn("src:url(/_app/immutable/assets/geist-latin-wght-normal.woff2) format('woff2-variations')")).toEqual([]);
	});
});
