import { describe, expect, it } from 'vitest';

/*
 * The same "avoid the AI-generated look" rules as src/lib/ui/audit.test.ts, for the screens that
 * test leaves to their owner: lib/art (launch, engine down, reconnecting, empty states, tour) and
 * the sign-in page. Plus: secondary text uses the AA tokens, never the bare faint grey (disabled
 * controls excepted, which WCAG exempts).
 */
const sources = import.meta.glob<string>(['/src/lib/art/**/*.svelte', '/src/routes/login/**/*.svelte'], {
	query: '?raw',
	import: 'default',
	eager: true
});
const files = Object.entries(sources);

function styleLines(text: string): string[] {
	return text.slice(Math.max(0, text.indexOf('<style'))).split('\n');
}

function hits(re: RegExp): string[] {
	const out: string[] = [];
	for (const [file, text] of files) for (const line of styleLines(text)) if (re.test(line)) out.push(`${file}: ${line.trim()}`);
	return out;
}

describe('ui audit: art screens and sign-in', () => {
	it('scans them', () => {
		expect(files.length).toBeGreaterThan(10);
		expect(Object.keys(sources)).toContain('/src/routes/login/+page.svelte');
	});

	it('no all-caps labels', () => {
		expect(hits(/text-transform:\s*uppercase/)).toEqual([]);
	});

	it('no tracked (letter-spaced) labels', () => {
		expect(hits(/letter-spacing:\s*-?(0?\.\d*[1-9]|[1-9])/)).toEqual([]);
	});

	it('one radius: every corner uses the token', () => {
		expect(hits(/border-radius:\s*\d+(\.\d+)?px;/)).toEqual([]);
	});

	it('no pill status words', () => {
		expect(hits(/border-radius:\s*(999|9999|50)/)).toEqual([]);
		for (const [file, text] of files) expect(text, file).not.toMatch(/<Tag\b/);
	});

	it('readable secondary text: the bare faint grey only on disabled controls', () => {
		const out: string[] = [];
		for (const [file, text] of files) {
			const lines = styleLines(text);
			lines.forEach((line, i) => {
				if (!/color:\s*var\(--cq-faint\)/.test(line)) return;
				// The selector is the nearest line above that opens a rule.
				const selector = lines.slice(0, i).reverse().find((l) => l.includes('{')) ?? '';
				if (!/:disabled/.test(selector)) out.push(`${file}: ${selector.trim()} ${line.trim()}`);
			});
		}
		expect(out).toEqual([]);
	});
});
