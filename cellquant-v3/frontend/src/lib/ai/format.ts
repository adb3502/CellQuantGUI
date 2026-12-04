/**
 * A minimal, safe formatter for the assistant's text.
 *
 * It never produces HTML: it turns text into a small tree of blocks
 * (paragraphs, bullet and numbered lists) and inline runs (plain text, inline
 * code, bold, italics) that `SafeText.svelte` renders with ordinary Svelte
 * text nodes. Anything else in the text stays text: HTML tags appear as
 * typed, a link `[label](url)` becomes `label (url)` and is never clickable,
 * an image `![alt](url)` becomes its alt text and is never loaded.
 */

export type Inline = { kind: 'text' | 'code' | 'strong' | 'em'; text: string };
export type Block = { kind: 'p'; lines: Inline[][] } | { kind: 'ul' | 'ol'; items: Inline[][] };

/** The only elements SafeText may produce (the fuzz test checks it). */
export const ALLOWED_ELEMENTS = new Set(['DIV', 'P', 'UL', 'OL', 'LI', 'CODE', 'STRONG', 'EM', 'BR']);

const BULLET = /^\s*[-*•]\s+(.*)$/;
const NUMBERED = /^\s*\d{1,3}[.)]\s+(.*)$/;
const MAX_CHARS = 100_000;

function delinked(text: string): string {
	return text
		.replace(/!\[([^\]\n]*)\]\(([^)\s]*)\)/g, (_m, alt) => (alt ? `[image: ${alt}]` : '[image]'))
		.replace(/\[([^\]\n]+)\]\(([^)\s]+)\)/g, (_m, label, url) => `${label} (${url})`);
}

/** Inline runs of one line: `code`, **bold**, *italic* or _italic_; the rest is text. */
export function inlines(line: string): Inline[] {
	const out: Inline[] = [];
	const push = (kind: Inline['kind'], text: string) => {
		if (!text) return;
		const last = out[out.length - 1];
		if (kind === 'text' && last?.kind === 'text') last.text += text;
		else out.push({ kind, text });
	};
	const src = delinked(line);
	const re = /`([^`\n]+)`|\*\*([^*\n]+)\*\*|(?<![\w*])\*([^*\n]+)\*(?![\w*])|(?<![\w_])_([^_\n]+)_(?![\w_])/g;
	let at = 0;
	for (const m of src.matchAll(re)) {
		push('text', src.slice(at, m.index));
		if (m[1] !== undefined) push('code', m[1]);
		else if (m[2] !== undefined) push('strong', m[2]);
		else push('em', m[3] ?? m[4]);
		at = (m.index ?? 0) + m[0].length;
	}
	push('text', src.slice(at));
	return out;
}

export function formatText(text: string): Block[] {
	const lines = String(text ?? '').slice(0, MAX_CHARS).replace(/\r\n?/g, '\n').split('\n');
	const blocks: Block[] = [];
	let para: Inline[][] | null = null;
	let list: { kind: 'ul' | 'ol'; items: Inline[][] } | null = null;
	const close = () => {
		if (para) blocks.push({ kind: 'p', lines: para });
		if (list) blocks.push(list);
		para = null;
		list = null;
	};
	for (const line of lines) {
		if (!line.trim()) {
			close();
			continue;
		}
		const bullet = BULLET.exec(line);
		const numbered = bullet ? null : NUMBERED.exec(line);
		const kind = bullet ? 'ul' : numbered ? 'ol' : null;
		if (kind) {
			if (!list || list.kind !== kind) {
				close();
				list = { kind, items: [] };
			}
			list.items.push(inlines((bullet ?? numbered)![1]));
		} else {
			if (list) close();
			para ??= [];
			para.push(inlines(line.trim()));
		}
	}
	close();
	return blocks;
}

/** The text a block tree shows (tests compare it with the input). */
export function plainText(blocks: Block[]): string {
	const line = (l: Inline[]) => l.map((i) => i.text).join('');
	return blocks
		.map((b) => (b.kind === 'p' ? b.lines.map(line).join('\n') : b.items.map(line).join('\n')))
		.join('\n\n');
}
