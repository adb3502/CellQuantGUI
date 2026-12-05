import { describe, it, expect } from 'vitest';

// Vitest runs with `css: false`, which empties every CSS import (even `?raw`), so the style
// sheets are read from disk. node:fs is loaded by name because the project has no Node types.
const fsModule = 'node:fs';
const { readFileSync } = (await import(/* @vite-ignore */ fsModule)) as {
	readFileSync(path: string, encoding: 'utf8'): string;
};
// Vitest runs from the frontend root.
const frontendRoot = (globalThis as unknown as { process: { cwd(): string } }).process.cwd();
const read = (p: string): string => readFileSync(`${frontendRoot}/${p}`, 'utf8');

/** The value of a custom property declared in a CSS block (first declaration, whitespace-trimmed). */
function tokenValue(css: string, name: string, block?: RegExp): string | null {
	const scope = block ? (css.match(block)?.[1] ?? '') : css;
	const m = scope.match(new RegExp(`(?:^|[;{\\s])${name.replace(/[-]/g, '\\-')}\\s*:\\s*([^;}]+)`));
	return m ? m[1].trim() : null;
}

// Spec §7, written out literally.
const EXPECTED: Record<string, string> = {
	// 7.1 colour
	'--cq-bg': '#1E1F22',
	'--cq-p0': '#18191B',
	'--cq-p1': '#26272B',
	'--cq-p2': '#2E2F34',
	'--cq-p3': '#3A3B41',
	'--cq-line': '#38393F',
	'--cq-line-2': '#2F3035',
	'--cq-gutter': '#111111',
	'--cq-ink': '#E8E8EA',
	'--cq-muted': '#A6A8AE', // mockup #A2A4AA, lightened for 4.5:1 (contrast.test.ts)
	'--cq-faint': '#6C6E75',
	'--cq-faint-aa': '#94969D', // spec #8A8C93 was 4.44:1 on p1
	'--cq-accent': '#F2C14E',
	'--cq-accent-soft': 'rgba(242,193,78,.14)',
	'--cq-on-accent': '#1B1606',
	'--cq-accent-deep': '#4A3F22',
	'--cq-sel': '#4F8EFF',
	'--cq-sel-soft': 'rgba(79,142,255,.2)',
	'--cq-ok': '#6BD49A',
	'--cq-bad': '#FF7A84',
	'--cq-bad-soft': 'rgba(255,122,132,.16)',
	'--cq-warn': '#F2A65A',
	'--cq-warn-soft': 'rgba(242,166,90,.16)',
	'--cq-warn-banner': 'rgba(242,166,90,.12)',
	'--cq-canvas': '#000000',
	'--cq-float': 'rgba(38,39,43,.94)',
	'--cq-hint': 'rgba(24,25,27,.9)',
	'--cq-tooltip': '#0F1012',
	'--cq-palette': '#202124',
	'--cq-palette-line': '#45464D',
	'--cq-chart-ink': '#E8E8EA',
	'--cq-chart-muted': '#8A8C93',
	'--cq-chart-grid': '#34353B',
	'--cq-chart-1': '#F2C14E',
	'--cq-chart-2': '#6BD49A',
	'--cq-chart-3': '#4F8EFF',
	'--cq-chart-4': '#FF7A84',
	// 7.2 type
	'--cq-font-ui': "'Source Sans 3 Variable', 'Segoe UI', system-ui, sans-serif",
	'--cq-font-mono': "'Source Code Pro', Consolas, ui-monospace, monospace",
	'--cq-fs-xs': '10px',
	'--cq-fs-mono': '10.5px',
	'--cq-fs-base': '11.5px',
	'--cq-fs-md': '12px',
	'--cq-fs-lg': '14px',
	'--cq-fs-xl': '20px',
	// 7.3 spacing and sizes
	'--cq-s1': '2px',
	'--cq-s2': '4px',
	'--cq-s3': '6px',
	'--cq-s4': '8px',
	'--cq-s5': '10px',
	'--cq-s6': '12px',
	'--cq-s7': '16px',
	'--cq-s8': '24px',
	'--cq-h-title': '30px',
	'--cq-h-context': '30px',
	'--cq-h-bottom': '28px',
	'--cq-h-doc': '26px',
	'--cq-h-panel-head': '24px',
	'--cq-h-banner': '28px',
	'--cq-h-th': '22px',
	'--cq-h-row': '21px',
	'--cq-h-kv': '22px',
	'--cq-h-tree': '20px',
	'--cq-h-control': '21px',
	'--cq-h-channel': '26px',
	'--cq-h-tool': '30px',
	'--cq-h-palette-in': '40px',
	'--cq-h-palette-item': '30px',
	'--cq-w-winbtn': '46px',
	// 7.4 radii: one radius (ui-audit)
	'--cq-r': '3px',
	'--cq-r-xs': 'var(--cq-r)',
	'--cq-r-sm': 'var(--cq-r)',
	'--cq-r-md': 'var(--cq-r)',
	'--cq-r-lg': 'var(--cq-r)',
	'--cq-r-xl': 'var(--cq-r)',
	'--cq-r-2xl': 'var(--cq-r)',
	// 7.5 elevation
	'--cq-e1': '0 8px 24px rgba(0,0,0,.45)',
	'--cq-e2': '0 24px 60px rgba(0,0,0,.6)',
	// 7.6 motion
	'--cq-dur-fast': '80ms',
	'--cq-dur': '120ms',
	'--cq-dur-slow': '180ms',
	'--cq-ease': 'cubic-bezier(.2,0,0,1)',
	// 7.7 layers
	'--cq-z-sticky': '10',
	'--cq-z-float': '100',
	'--cq-z-dialog': '1000',
	'--cq-z-menu': '1100',
	'--cq-z-toast': '1200',
	'--cq-z-palette': '1300',
	'--cq-z-tooltip': '1400'
};

// Spec §7.8.
const BRIDGE: Record<string, string> = {
	'--bg': 'var(--cq-bg)',
	'--bg-elevated': 'var(--cq-p1)',
	'--bg-hover': 'var(--cq-p2)',
	'--bg-sunken': 'var(--cq-p0)',
	'--text': 'var(--cq-ink)',
	'--text-muted': 'var(--cq-muted)',
	'--text-faint': 'var(--cq-faint-aa)',
	'--accent': 'var(--cq-accent)',
	'--accent-secondary': 'var(--cq-accent)',
	'--success': 'var(--cq-ok)',
	'--warning': 'var(--cq-warn)',
	'--error': 'var(--cq-bad)',
	'--border': 'var(--cq-line)',
	'--border-strong': 'var(--cq-p3)',
	'--font-display': 'var(--cq-font-ui)',
	'--font-body': 'var(--cq-font-ui)',
	'--font-ui': 'var(--cq-font-ui)',
	'--font-mono': 'var(--cq-font-mono)'
};

const DARK_ROOT = /:root\[data-theme="dark"\]\s*\{([^}]*)\}/;

describe('Studio Panels tokens', () => {
	const tokensCss = read('src/lib/ui/tokens.css');

	it('defines every Studio Panels token with the spec value', () => {
		for (const [name, value] of Object.entries(EXPECTED)) {
			expect(tokenValue(tokensCss, name, DARK_ROOT), name).toBe(value);
		}
	});

	it('menus, toasts, the palette and tooltips stack above dialogs', () => {
		// A menu or select popup opened inside a dialog must be usable; a toast raised by a dialog's
		// action must show over it (review N-5).
		const z = (n: string) => Number(tokenValue(tokensCss, `--cq-z-${n}`, DARK_ROOT));
		for (const above of ['menu', 'toast', 'palette', 'tooltip']) expect(z(above), above).toBeGreaterThan(z('dialog'));
		expect(z('tooltip')).toBeGreaterThan(z('menu'));
		expect(z('dialog')).toBeGreaterThan(z('float'));
	});

	it('reduced motion zeroes every duration', () => {
		const block = tokensCss.match(/@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{\s*(:root[^{]*)\{([^}]*)\}/);
		// The selector must be at least as specific as the theme block, or it would never apply.
		expect(block?.[1].trim()).toBe(':root[data-theme]');
		for (const d of ['--cq-dur-fast', '--cq-dur', '--cq-dur-slow']) expect(tokenValue(block?.[2] ?? '', d), d).toBe('0ms');
	});
});

describe('legacy bridge', () => {
	const appCss = read('src/app.css');

	it('legacy variables point at tokens', () => {
		for (const [name, value] of Object.entries(BRIDGE)) expect(tokenValue(appCss, name), name).toBe(value);
	});

	it('every legacy variable still used in src is still defined', () => {
		// Unmigrated pages keep working: none of their var(--x) references may dangle.
		const defined = new Set([...appCss.matchAll(/(--[a-z][a-z0-9-]*)\s*:/g)].map((m) => m[1]));
		for (const name of ['--radius-sm', '--radius-md', '--radius-lg', '--radius-pill', '--accent-soft', '--accent-hover',
			'--success-soft', '--warning-soft', '--error-soft', '--shadow-card', '--shadow-hover', '--shadow-dropdown',
			'--shadow-modal', '--transition-fast', '--transition-med', '--transition-theme', '--sidebar-width',
			'--sidebar-collapsed', '--header-height']) {
			expect(defined.has(name), name).toBe(true);
		}
	});

	it('the old theme blocks and Google Fonts import are gone', () => {
		expect(appCss).not.toMatch(/fonts\.googleapis/);
		expect(appCss).not.toMatch(/#F9F6F0/i); // the light theme
		expect(appCss).not.toMatch(/#0D0D0D/i); // the old dark theme
		expect(appCss).toMatch(/@import\s+['"][^'"]*tokens\.css['"]/);
		expect(appCss).toMatch(/@import\s+['"][^'"]*base\.css['"]/);
	});

	it('app.html starts dark with no flash', () => {
		const html = read('src/app.html');
		expect(html).toMatch(/<html lang="en" class="dark" data-theme="dark">/);
		expect(html).toMatch(/<meta name="color-scheme" content="dark"/);
		expect(html).toMatch(/<body[^>]*style="background:#1E1F22"/);
	});
});

describe('legacy bridge: readable accent buttons', () => {
	const appCss = read('src/app.css');
	// Every unmigrated rule that puts white text on the (now amber) --accent fill.
	const svelte = import.meta.glob<string>(['/src/routes/**/*.svelte', '/src/lib/components/**/*.svelte'], {
		query: '?raw',
		import: 'default',
		eager: true
	});
	const whiteOnAccent: string[] = [];
	for (const [file, text] of Object.entries(svelte)) {
		const style = text.slice(Math.max(0, text.indexOf('<style')));
		for (const m of style.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
			const body = m[2];
			if (/background(-color)?:\s*var\(--accent\)/.test(body) && /(^|[^-])color:\s*(white|#fff\b|#ffffff)/i.test(body)) {
				whiteOnAccent.push(`${file}: ${m[1].trim().replace(/\s+/g, ' ').replace(/:global\((.*)\)/, '$1')}`);
			}
		}
	}
	const bridgeRule = appCss.match(/\/\* accent-buttons \*\/([^{]+)\{([^}]*)\}/);

	it('finds the unmigrated white-on-amber buttons', () => {
		// The scanner must still find some; the number shrinks as screens migrate (Tasks 11–23).
		expect(whiteOnAccent.length).toBeGreaterThan(0);
	});

	it('gives every white-on-accent button dark text until its screen migrates', () => {
		expect(bridgeRule, 'the /* accent-buttons */ rule in app.css').not.toBeNull();
		expect(bridgeRule![2]).toMatch(/color:\s*var\(--cq-on-accent\)\s*!important/);
		const selectors = bridgeRule![1];
		const missing = whiteOnAccent.filter((entry) => {
			const sel = entry.slice(entry.indexOf(': ') + 2).replace(/^\.image-viewer /, '');
			return !selectors.includes(sel);
		});
		expect(missing).toEqual([]);
	});

	it('disabled accent buttons get the dark text too (the login button while the engine starts)', () => {
		expect(bridgeRule![1]).not.toMatch(/:not\(:disabled\)/);
	});

	it('--accent-hover is a distinct colour', () => {
		expect(tokenValue(appCss, '--accent-hover')).not.toBe('var(--cq-accent)');
		expect(tokenValue(appCss, '--accent-hover')).toMatch(/var\(--cq-accent\)/);
	});
});

describe('base.css', () => {
	const base = read('src/lib/ui/base.css');
	it('has the focus ring, chrome and app root rules', () => {
		expect(base).toMatch(/:focus-visible\s*\{[^}]*outline:\s*2px solid var\(--cq-sel\)[^}]*outline-offset:\s*1px/);
		expect(base).toMatch(/\.cq-chrome\s*\{[^}]*user-select:\s*none[^}]*cursor:\s*default/);
		expect(base).toMatch(/\.cq-app\s*\{[^}]*font:\s*var\(--cq-fs-base\)\/1\.35 var\(--cq-font-ui\)[^}]*tabular-nums/);
	});
});
