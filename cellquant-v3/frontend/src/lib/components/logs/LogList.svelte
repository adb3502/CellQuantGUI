<script lang="ts" module>
	export interface LogLine {
		timestamp: Date;
		category: string;
		message: string;
	}

	export function formatLogTime(d: Date): string {
		return d.toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
	}

	/** One line as plain text, for the clipboard. */
	export function logLineText(l: LogLine): string {
		return `${formatLogTime(l.timestamp)}\t${l.category}\t${l.message}`;
	}
</script>

<script lang="ts">
	/**
	 * The event log as a virtual list: 21 px rows positioned by spacer padding, a sticky header,
	 * and only the visible window in the DOM, so 100 000 lines stay responsive. Messages are
	 * untrusted text (file and folder names): they are rendered as text only and stay selectable.
	 */
	import Tag, { type TagTone } from '$lib/ui/Tag.svelte';
	import { visibleRange } from '$lib/ui/virtual';
	import { measureHeight } from '$lib/ui/viewport';

	let {
		lines,
		label = 'Event log',
		rowHeight = 21,
		'data-testid': testid
	}: { lines: readonly LogLine[]; label?: string; rowHeight?: number; 'data-testid'?: string } = $props();

	const TONES: Record<string, TagTone> = { info: 'accent', exclude: 'bad', include: 'ok', config: 'warn', action: 'muted' };

	let body: HTMLElement;
	let scrollTop = $state(0);
	let measured = $state(0);
	const viewport = $derived(measured || 600);
	const range = $derived(visibleRange(scrollTop, viewport, rowHeight, lines.length));
	const shown = $derived(lines.slice(range.start, range.end));

	$effect(() => measureHeight(body, (h) => (measured = h)));

	// A new filter can leave the old position past the end: clamp it.
	$effect(() => {
		const max = Math.max(0, lines.length * rowHeight - viewport);
		if (body && body.scrollTop > max) {
			body.scrollTop = max;
			scrollTop = max;
		}
	});
</script>

<div class="cq-loglist" role="table" aria-label={label} aria-rowcount={lines.length + 1} data-testid={testid}>
	<div class="head" role="row" aria-rowindex={1}>
		<span class="c-time" role="columnheader">Time</span>
		<span class="c-cat" role="columnheader">Category</span>
		<span class="c-msg" role="columnheader">Message</span>
	</div>
	<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
	<div
		class="body"
		bind:this={body}
		tabindex="0"
		role="rowgroup"
		aria-label="{label} lines"
		onscroll={() => (scrollTop = body.scrollTop)}
	>
		<div style:padding-top="{range.padTop}px" style:padding-bottom="{range.padBottom}px">
			{#each shown as l, k (range.start + k)}
				<div class="row" role="row" aria-rowindex={range.start + k + 2} style:height="{rowHeight}px">
					<span class="c-time" role="cell">{formatLogTime(l.timestamp)}</span>
					<span class="c-cat" role="cell"><Tag tone={TONES[l.category] ?? 'muted'}>{l.category}</Tag></span>
					<span class="c-msg" role="cell" title={l.message}>{l.message}</span>
				</div>
			{/each}
		</div>
	</div>
</div>

<style>
	.cq-loglist {
		display: flex;
		flex-direction: column;
		flex: 1;
		min-height: 0;
		min-width: 0;
	}
	.head,
	.row {
		display: grid;
		grid-template-columns: 70px 76px minmax(0, 1fr);
		align-items: center;
	}
	.head {
		position: sticky;
		top: 0;
		z-index: var(--cq-z-sticky);
		height: var(--cq-h-th);
		flex: none;
		background: var(--cq-p1);
		border-bottom: 1px solid var(--cq-line);
		color: var(--cq-faint-aa);
		font-weight: 500;
		user-select: none;
	}
	.head > span,
	.row > span {
		padding: 0 6px;
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.body {
		flex: 1;
		min-height: 0;
		overflow: auto;
	}
	.body:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.row {
		border-bottom: 1px solid var(--cq-line-2);
	}
	.row:hover {
		background: var(--cq-p2);
	}
	.c-time {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		color: var(--cq-muted);
		user-select: none;
	}
	.c-cat {
		user-select: none;
	}
	.row .c-msg {
		color: var(--cq-ink);
		user-select: text;
		cursor: text;
	}
</style>
