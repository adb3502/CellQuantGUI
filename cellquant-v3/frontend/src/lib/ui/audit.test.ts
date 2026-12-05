import { describe, expect, it } from 'vitest';

/*
 * The "avoid the AI-generated look" audit, pinned so it does not drift back (ui-audit report,
 * 2026-12-05). Scans the Studio screens and shared components; the ROI editor, the login screen
 * and lib/art are owned elsewhere and are not scanned.
 */
const sources = import.meta.glob<string>(
	['/src/routes/**/*.svelte', '/src/lib/**/*.svelte', '/src/lib/**/*.css', '/src/app.css'],
	{ query: '?raw', import: 'default', eager: true }
);
const OWNED_ELSEWHERE = [/^\/src\/routes\/editor\//, /^\/src\/routes\/login\//, /^\/src\/lib\/art\//, /^\/src\/lib\/components\/editor\//];
const scanned = Object.entries(sources).filter(([file]) => !OWNED_ELSEWHERE.some((re) => re.test(file)));

function styleOf(file: string, text: string): string {
	return file.endsWith('.css') ? text : text.slice(Math.max(0, text.indexOf('<style')));
}

function hits(re: RegExp): string[] {
	const out: string[] = [];
	for (const [file, text] of scanned) {
		for (const line of styleOf(file, text).split('\n')) if (re.test(line)) out.push(`${file}: ${line.trim()}`);
	}
	return out;
}

describe('ui audit', () => {
	it('scans the screens', () => {
		expect(scanned.length).toBeGreaterThan(50);
	});

	it('no all-caps labels, eyebrows or table heads', () => {
		expect(hits(/text-transform:\s*uppercase/)).toEqual([]);
	});

	it('no tracked (letter-spaced) labels', () => {
		expect(hits(/letter-spacing:\s*-?(0?\.\d*[1-9]|[1-9])/)).toEqual([]);
	});

	it('one radius: every corner uses the token (circles excepted)', () => {
		expect(hits(/border-radius:\s*\d+(\.\d+)?px;(?!\s*\/\* inside)/)).toEqual([]);
	});

	it('a status word is plain text: Tag draws no pill', () => {
		const tag = sources['/src/lib/ui/Tag.svelte'];
		expect(styleOf('Tag.svelte', tag)).not.toMatch(/background|border-radius|padding/);
	});
});
