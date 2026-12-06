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
		expect(fonts).toMatch(/import\s+['"]@fontsource-variable\/source-sans-3\/wght\.css['"]/);
		expect(fonts).toMatch(/import\s+['"]@fontsource\/source-code-pro\/400\.css['"]/);
		expect((pkg.dependencies as Record<string, string>)['@fontsource-variable/source-sans-3']).toBe('5.3.1');
		expect((pkg.dependencies as Record<string, string>)['@fontsource/source-code-pro']).toBe('5.3.1');
		expect((pkg.dependencies as Record<string, string>)['@fontsource-variable/geist']).toBeUndefined();
		expect((pkg.dependencies as Record<string, string>)['@fontsource/ibm-plex-sans']).toBeUndefined();
		expect((pkg.dependencies as Record<string, string>)['@fontsource/ibm-plex-mono']).toBeUndefined();
	});

	it('the build check finds Google Fonts URLs and remote @imports in emitted files, and passes clean ones', () => {
		expect(networkFetchesIn('a{}@import url("https://fonts.googleapis.com/css2?family=X");', 'css')).toEqual([
			'https://fonts.googleapis.com/css2?family=X'
		]);
		expect(networkFetchesIn('src:url(https://fonts.gstatic.com/s/x.woff2)', 'css')).toEqual(['https://fonts.gstatic.com/s/x.woff2']);
		expect(networkFetchesIn('@import url(http://example.org/a.css);', 'css')).toEqual(['http://example.org/a.css']);
		expect(networkFetchesIn("src:url(/_app/immutable/assets/source-sans-3-latin-wght-normal.woff2) format('woff2')", 'css')).toEqual([]);
		// Google hosts are refused in any emitted file, scripts included.
		expect(networkFetchesIn('const f="https://fonts.googleapis.com/x"', 'js')).toEqual(['https://fonts.googleapis.com/x']);
	});

	it.each([
		['css', '@import"https://example.org/a.css";', 'https://example.org/a.css'], // minified string form
		['css', "@import 'http://example.org/b.css';", 'http://example.org/b.css'],
		['css', 'a{background:url(https://cdn.example.org/bg.png)}', 'https://cdn.example.org/bg.png'],
		['css', "@font-face{src:url('https://example.org/f.woff2')}", 'https://example.org/f.woff2'],
		['html', '<script src="https://cdn.example.org/x.js"></script>', 'https://cdn.example.org/x.js'],
		['html', "<link rel=stylesheet href='https://example.org/s.css'>", 'https://example.org/s.css'],
		['html', '<img src=http://example.org/i.png>', 'http://example.org/i.png']
	] as const)('the build check refuses remote resources in %s: %s', (kind, text, url) => {
		expect(networkFetchesIn(text, kind)).toEqual([url]);
	});

	it('the build check leaves local and data URLs alone', () => {
		expect(networkFetchesIn('a{background:url(data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg"/>)}', 'css')).toEqual([]);
		expect(networkFetchesIn('<link href="/_app/x.css"><script src="./_app/y.js">', 'html')).toEqual([]);
	});
});
