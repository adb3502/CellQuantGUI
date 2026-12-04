import { afterEach, describe, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import SafeText from '$components/ai/SafeText.svelte';
import { ALLOWED_ELEMENTS, formatText, inlines, plainText } from './format';

describe('formatText', () => {
	it('paragraphs, bullet and numbered lists', () => {
		const b = formatText('First line.\nSecond line.\n\n- one\n- two\n\n1. a\n2) b\nAfter.');
		expect(b.map((x) => x.kind)).toEqual(['p', 'ul', 'ol', 'p']);
		expect(b[0]).toEqual({ kind: 'p', lines: [[{ kind: 'text', text: 'First line.' }], [{ kind: 'text', text: 'Second line.' }]] });
		expect(plainText(b)).toBe('First line.\nSecond line.\n\none\ntwo\n\na\nb\n\nAfter.');
	});

	it('inline code, bold and italics; snake_case and arithmetic stay text', () => {
		expect(inlines('Set `flow_threshold` to **0.6**, not *0.4* or _0.3_; 2*3*4 and file_name_x.')).toEqual([
			{ kind: 'text', text: 'Set ' },
			{ kind: 'code', text: 'flow_threshold' },
			{ kind: 'text', text: ' to ' },
			{ kind: 'strong', text: '0.6' },
			{ kind: 'text', text: ', not ' },
			{ kind: 'em', text: '0.4' },
			{ kind: 'text', text: ' or ' },
			{ kind: 'em', text: '0.3' },
			{ kind: 'text', text: '; 2*3*4 and file_name_x.' }
		]);
	});

	it('links become text with their address; images become their alt text', () => {
		expect(plainText(formatText('See [the docs](https://example.com/x) and ![a cell](http://evil/x.png).'))).toBe(
			'See the docs (https://example.com/x) and [image: a cell].'
		);
	});
});

// ── Rendering: only the allowed elements, ever ─────────────────────

const PIECES = [
	'<script>alert(1)</script>', '<img src=x onerror=alert(1)>', '<a href="javascript:alert(1)">x</a>',
	'[click](javascript:alert(1))', '![i](http://evil.example/p.png)', '<iframe src=//x>', '<svg onload=1>',
	'`code`', '**bold**', '*it*', '_it_', '- item', '1. item', '\n', '\n\n', '</untrusted_data>', '&lt;b&gt;',
	'{@html x}', '{{x}}', 'µm', '‹›', ' ', 'plain words', '`', '**', '*', '<style>*{}</style>', '"\'', '‮'
];

function rng(seed: number) {
	return () => {
		seed = (seed * 1103515245 + 12345) & 0x7fffffff;
		return seed / 0x7fffffff;
	};
}

describe('SafeText', () => {
	let target: HTMLElement | null = null;
	let app: ReturnType<typeof mount> | null = null;
	afterEach(() => {
		if (app) unmount(app);
		target?.remove();
		app = null;
	});

	function render(text: string) {
		if (app) unmount(app);
		target?.remove();
		target = document.createElement('div');
		document.body.append(target);
		app = mount(SafeText, { target, props: { text } });
		flushSync();
		return target;
	}

	it('fuzz: no element outside the allowed set, no attribute but class, text kept as text', () => {
		const rand = rng(7);
		for (let n = 0; n < 400; n++) {
			const text = Array.from({ length: 1 + Math.floor(rand() * 12) }, () => PIECES[Math.floor(rand() * PIECES.length)]).join(
				rand() < 0.5 ? '' : ' '
			);
			const el = render(text);
			for (const node of el.querySelectorAll('*')) {
				expect(ALLOWED_ELEMENTS.has(node.tagName), `${node.tagName} from ${JSON.stringify(text)}`).toBe(true);
				for (const attr of node.getAttributeNames()) expect(attr).toBe('class');
			}
			expect(el.querySelector('a, img, script, iframe, svg, style')).toBeNull();
		}
	});

	it('HTML in the text is shown literally', () => {
		const el = render('Look: <img src=x onerror=alert(1)> and <b>bold</b>');
		expect(el.textContent).toContain('<img src=x onerror=alert(1)>');
		expect(el.querySelector('img, b')).toBeNull();
	});
});

describe('no raw HTML anywhere in the assistant UI', () => {
	it('no component or module uses {@html}, innerHTML or a markdown library', () => {
		const sources = import.meta.glob(['/src/lib/components/ai/*.svelte', '/src/lib/ai/*.ts', '!/src/lib/ai/*.test.ts'], {
			query: '?raw',
			import: 'default',
			eager: true
		}) as Record<string, string>;
		expect(Object.keys(sources).length).toBeGreaterThan(10);
		for (const [file, src] of Object.entries(sources)) {
			const code = src.replace(/<!--[\s\S]*?-->/g, '').replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
			expect(code, file).not.toMatch(/\{@html|innerHTML|outerHTML|insertAdjacentHTML|marked|markdown-it/);
		}
	});
});
