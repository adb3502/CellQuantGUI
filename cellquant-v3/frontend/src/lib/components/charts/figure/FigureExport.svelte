<script lang="ts">
	/**
	 * Copy figure / Save SVG / Save PNG, at a journal column width, white page by default. The
	 * size and background are remembered per login. "Copy legend text" copies the caption (what
	 * was tested, n, what was not drawn) for the figure legend.
	 */
	import { ImageDown } from 'lucide-svelte';
	import Popover from '$lib/ui/Popover.svelte';
	import Button from '$lib/ui/Button.svelte';
	import { persisted } from '$lib/shell/persist';
	import { EXPORT_SIZES, type FigureMode } from './theme';
	import { copyFigure, copyText, saveFigure, type FigureBuilder } from './export';

	let {
		build,
		title,
		caption = '',
		disabled = false
	}: {
		build: FigureBuilder | null;
		/** File name stem: "Mito CTCF by condition". */
		title: string;
		caption?: string;
		disabled?: boolean;
	} = $props();

	type Prefs = { size: string; mode: FigureMode };
	const isPrefs = (v: unknown): v is Prefs =>
		typeof v === 'object' && v !== null && EXPORT_SIZES.some((s) => s.id === (v as Prefs).size) && ['light', 'dark'].includes((v as Prefs).mode);
	const prefs = persisted<Prefs>('figure.export', { size: 'single', mode: 'light' }, { validate: isPrefs });

	let open = $state(false);
	let busy = $state(false);
	const size = $derived(EXPORT_SIZES.find((s) => s.id === $prefs.size) ?? EXPORT_SIZES[0]);
	const choice = $derived({ size, mode: $prefs.mode });

	async function run(f: () => Promise<unknown>) {
		if (!build || busy) return;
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
			{#each EXPORT_SIZES as s (s.id)}
				<label class="row">
					<input type="radio" name="figure-size" value={s.id} checked={$prefs.size === s.id} onchange={() => prefs.update((p) => ({ ...p, size: s.id }))} />
					<span>{s.label}</span><span class="dim">{s.widthMm} × {s.heightMm} mm</span>
				</label>
			{/each}
		</fieldset>
		<fieldset>
			<legend>Background</legend>
			<label class="row">
				<input type="radio" name="figure-mode" checked={$prefs.mode === 'light'} onchange={() => prefs.update((p) => ({ ...p, mode: 'light' }))} />
				<span>White, dark text</span><span class="dim">journals, slides</span>
			</label>
			<label class="row">
				<input type="radio" name="figure-mode" checked={$prefs.mode === 'dark'} onchange={() => prefs.update((p) => ({ ...p, mode: 'dark' }))} />
				<span>Dark, as on screen</span><span class="dim">dark slides</span>
			</label>
		</fieldset>
		<p class="note">SVG keeps text editable (Arial). PNG is 300 dpi at the size above.</p>
		<div class="actions">
			<Button variant="primary" disabled={disabled || busy || !build} onclick={() => run(() => copyFigure(build!, choice))} data-testid="figure-copy">Copy figure</Button>
			<Button disabled={disabled || busy || !build} onclick={() => run(() => saveFigure(build!, choice, title, 'svg'))} data-testid="figure-save-svg">Save SVG…</Button>
			<Button disabled={disabled || busy || !build} onclick={() => run(() => saveFigure(build!, choice, title, 'png'))} data-testid="figure-save-png">Save PNG…</Button>
		</div>
		{#if caption}
			<div class="actions">
				<Button variant="ghost" onclick={() => run(() => copyText(caption, 'Legend text'))}>Copy legend text</Button>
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
