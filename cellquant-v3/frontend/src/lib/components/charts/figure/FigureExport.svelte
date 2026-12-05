<script lang="ts">
	/**
	 * Copy figure / Save SVG / Save PNG at a journal column width, white page by default. Size
	 * and page are part of the figure style (remembered per login) and the panel shows the
	 * figure at that size on that page, so the export is what is on screen. "Copy legend text"
	 * copies the caption (what was tested, n, what was not drawn) for the figure legend.
	 */
	import { ImageDown } from 'lucide-svelte';
	import Popover from '$lib/ui/Popover.svelte';
	import Button from '$lib/ui/Button.svelte';
	import { SIZES, sizeById, ptToMm } from './style';
	import { figureStyle } from './prefs';
	import { copyFigure, copyText, saveFigure, type FigureSource } from './export';

	let {
		source,
		title,
		caption = '',
		disabled = false,
		onsavestats
	}: {
		source: FigureSource | null;
		/** File name stem: "Mito CTCF by condition". */
		title: string;
		caption?: string;
		disabled?: boolean;
		/** Save the figure's statistics table (CSV: summary by condition, cell and field level). */
		onsavestats?: () => Promise<unknown>;
	} = $props();

	let open = $state(false);
	let busy = $state(false);
	const size = $derived(sizeById($figureStyle.size));
	const choice = $derived({ size, mode: $figureStyle.page });
	// The figure's own size at this column width (column graphs are only as wide as they need).
	const actual = $derived.by(() => {
		if (!source || source.kind !== 'scene' || !open) return null;
		const sc = source.build(choice.mode, size);
		return `${Math.round(ptToMm(sc.width))} × ${Math.round(ptToMm(sc.height))} mm`;
	});

	async function run(f: () => Promise<unknown>) {
		if (!source || busy) return;
		busy = true;
		try {
			await f();
		} finally {
			busy = false;
			open = false;
		}
	}
</script>

<Popover bind:open label="Export figure" data-testid="figure-export">
	{#snippet trigger()}
		<ImageDown size={13} aria-hidden="true" /><span>Export</span>
	{/snippet}
	<div class="export cq-chrome">
		<fieldset>
			<legend>Size</legend>
			{#each SIZES as s (s.id)}
				<label class="row">
					<input type="radio" name="figure-size" value={s.id} checked={$figureStyle.size === s.id} onchange={() => figureStyle.update((p) => ({ ...p, size: s.id }))} />
					<span>{s.label}</span>
				</label>
			{/each}
			{#if actual}<p class="note">This figure: {actual}</p>{/if}
		</fieldset>
		<fieldset>
			<legend>Background</legend>
			<label class="row">
				<input type="radio" name="figure-mode" checked={$figureStyle.page === 'light'} onchange={() => figureStyle.update((p) => ({ ...p, page: 'light' }))} />
				<span>White, dark text</span><span class="dim">journals, slides</span>
			</label>
			<label class="row">
				<input type="radio" name="figure-mode" checked={$figureStyle.page === 'dark'} onchange={() => figureStyle.update((p) => ({ ...p, page: 'dark' }))} />
				<span>Dark</span><span class="dim">dark slides</span>
			</label>
		</fieldset>
		<p class="note">The panel shows the figure at this size on this page. SVG keeps text editable (Arial); PNG is 300 dpi.</p>
		<div class="actions">
			<Button variant="primary" disabled={disabled || busy || !source} onclick={() => run(() => copyFigure(source!, choice))} data-testid="figure-copy">Copy figure</Button>
			<Button disabled={disabled || busy || !source} onclick={() => run(() => saveFigure(source!, choice, title, 'svg'))} data-testid="figure-save-svg">Save SVG…</Button>
			<Button disabled={disabled || busy || !source} onclick={() => run(() => saveFigure(source!, choice, title, 'png'))} data-testid="figure-save-png">Save PNG…</Button>
		</div>
		{#if caption || onsavestats}
			<div class="actions">
				{#if caption}<Button variant="ghost" onclick={() => run(() => copyText(caption, 'Legend text'))}>Copy legend text</Button>{/if}
				{#if onsavestats}<Button variant="ghost" disabled={busy} onclick={() => run(onsavestats)} data-testid="figure-save-stats">Save statistics table…</Button>{/if}
			</div>
		{/if}
	</div>
</Popover>

<style>
	.export {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s4);
		width: 300px;
	}
	fieldset {
		margin: 0;
		padding: 0;
		border: 0;
		display: flex;
		flex-direction: column;
		gap: 2px;
	}
	legend {
		padding: 0 0 4px;
		color: var(--cq-muted);
		font-weight: 600;
	}
	.row {
		display: grid;
		grid-template-columns: auto 1fr auto;
		align-items: center;
		gap: 6px;
		min-height: 20px;
	}
	.row input {
		margin: 0;
		accent-color: var(--cq-accent);
	}
	.dim {
		color: var(--cq-faint-aa);
		font-variant-numeric: tabular-nums;
	}
	.note {
		margin: 0;
		color: var(--cq-faint-aa);
	}
	.actions {
		display: flex;
		flex-wrap: wrap;
		gap: var(--cq-s3);
	}
</style>
