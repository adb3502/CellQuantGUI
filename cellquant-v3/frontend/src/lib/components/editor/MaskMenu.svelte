<script lang="ts">
	/**
	 * The Mask menu: dilate, erode, smooth, fill holes and remove small cells,
	 * each on the selected cells, or on all of them when none are selected.
	 * The engine does the work (minutes on a very large image), so the menu
	 * shows "Working…" and the image's other edits are off until it is done;
	 * panning goes on. Keyboard: Enter or Space on "Mask" opens it, Tab moves
	 * through the parameters and buttons, Enter in a parameter runs its
	 * operation, Esc closes it and returns to "Mask".
	 */
	import { SlidersHorizontal } from 'lucide-svelte';
	import { editor } from '$lib/editor/state';
	import { isKey } from '$lib/editor/keys';
	import {
		buildMenuOp,
		LARGE_IMAGE_PIXELS,
		MASK_OP_DEFAULTS,
		MASK_OPS,
		paramError,
		scopeLabel,
		type MaskOpParams
	} from '$lib/editor/maskops';
	import type { MenuOp } from '$lib/editor/protocol';

	let { onRun, disabled = false }: { onRun: (req: MenuOp) => void; disabled?: boolean } = $props();

	let open = $state(false);
	let params = $state<MaskOpParams>({ ...MASK_OP_DEFAULTS });
	let root: HTMLDivElement;
	let trigger: HTMLButtonElement;

	let selected = $derived($editor.selection.size);
	let running = $derived($editor.opRunning !== null);
	let large = $derived(($editor.info?.width ?? 0) * ($editor.info?.height ?? 0) >= LARGE_IMAGE_PIXELS);
	let off = $derived(disabled || running);

	function run(op: (typeof MASK_OPS)[number]['op']) {
		if (off || paramError(op, params) !== null) return;
		onRun(buildMenuOp(op, params, $editor.selection));
	}

	function close(restoreFocus: boolean) {
		open = false;
		if (restoreFocus) trigger?.focus();
	}

	function onKeydown(e: KeyboardEvent) {
		if (open && isKey(e, 'close-menu')) {
			e.preventDefault();
			e.stopPropagation(); // not "clear the selection"
			close(true);
		}
	}

	function onFocusOut(e: FocusEvent) {
		// Focus left the menu (Tab past the last button, or a click elsewhere).
		if (open && e.relatedTarget instanceof Node && !root.contains(e.relatedTarget)) open = false;
	}

	function onWindowPointer(e: PointerEvent) {
		if (open && e.target instanceof Node && !root.contains(e.target)) open = false;
	}
</script>

<svelte:window onpointerdown={onWindowPointer} />

<!-- svelte-ignore a11y_no_static_element_interactions -->
<div class="mask-menu" data-cq-control="editor.mask_menu" bind:this={root} onkeydown={onKeydown} onfocusout={onFocusOut}>
	<button
		bind:this={trigger}
		class="tool-btn"
		class:active={open}
		aria-haspopup="true"
		aria-expanded={open}
		aria-controls="mask-menu-panel"
		disabled={disabled && !running}
		onclick={() => (open = !open)}
		title="Mask operations on the selected cells, or all cells"
	>
		<SlidersHorizontal size={13} /> <span class="tool-label">Mask</span>
	</button>

	{#if open}
		<div class="panel" id="mask-menu-panel" role="group" aria-label="Mask operations">
			<p class="scope" aria-live="polite">Acts on: <strong>{scopeLabel(selected)}</strong></p>

			{#each MASK_OPS as info (info.op)}
				{@const error = paramError(info.op, params)}
				<div class="row">
					<button class="run" disabled={off || error !== null} onclick={() => run(info.op)} title={info.hint}>
						{info.label}
					</button>
					{#if info.param === 'iterations'}
						<label>
							<span>{info.paramLabel}</span>
							<input
								type="number"
								min="1"
								max="100"
								step="1"
								bind:value={params.iterations}
								aria-invalid={error !== null}
								onkeydown={(e) => e.key === 'Enter' && run(info.op)}
							/>
						</label>
					{:else if info.param === 'sigma'}
						<label>
							<span>{info.paramLabel}</span>
							<input
								type="number"
								min="1"
								max="20"
								step="1"
								bind:value={params.sigma}
								aria-invalid={error !== null}
								onkeydown={(e) => e.key === 'Enter' && run(info.op)}
							/>
						</label>
					{:else if info.param === 'maxHole'}
						<label>
							<span>{info.paramLabel}</span>
							<input
								type="number"
								min="0"
								step="1"
								placeholder="all"
								bind:value={params.maxHole}
								aria-invalid={error !== null}
								onkeydown={(e) => e.key === 'Enter' && run(info.op)}
							/>
						</label>
					{:else if info.param === 'minSize'}
						<label>
							<span>{info.paramLabel}</span>
							<input
								type="number"
								min="0"
								step="1"
								bind:value={params.minSize}
								aria-invalid={error !== null}
								onkeydown={(e) => e.key === 'Enter' && run(info.op)}
							/>
						</label>
					{/if}
					{#if error}<span class="error" role="alert">{error}</span>{/if}
				</div>
			{/each}

			{#if large}
				<p class="note">This image is large: an operation can take several minutes. You can keep panning.</p>
			{/if}
		</div>
	{/if}

	{#if running}
		<span class="working" role="status">
			<progress aria-label="Working"></progress>
			Working…
		</span>
	{/if}
</div>

<style>
	.mask-menu {
		position: relative;
		display: flex;
		align-items: center;
		gap: 8px;
	}
	.tool-btn {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: var(--cq-h-control);
		padding: 0 var(--cq-s3);
		background: transparent;
		border: 0;
		border-radius: var(--cq-r);
		color: var(--cq-ink);
		font: inherit;
		cursor: default;
	}
	.tool-btn:hover:not(:disabled),
	.tool-btn.active {
		background: var(--cq-p3);
	}
	.tool-btn:disabled {
		color: var(--cq-faint);
	}
	/* The Studio menu look (lib/ui MenuItems): a floating p2 panel, 24 px items. */
	.panel {
		position: absolute;
		top: 100%;
		left: 0;
		z-index: var(--cq-z-menu);
		display: flex;
		flex-direction: column;
		gap: 1px;
		min-width: 240px;
		margin-top: 4px;
		padding: 4px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r);
		background: var(--cq-p2);
		box-shadow: var(--cq-e1);
		color: var(--cq-ink);
		font: var(--cq-fs-base) / 1.35 var(--cq-font-ui);
	}
	.run {
		display: flex;
		align-items: center;
		height: 24px;
		padding: 0 8px;
		text-align: left;
		background: transparent;
		border: 0;
		border-radius: var(--cq-r);
		color: var(--cq-ink);
		font: inherit;
		white-space: nowrap;
		cursor: default;
	}
	.run:hover:not(:disabled),
	.run:focus-visible {
		background: var(--cq-sel-soft);
		outline: none;
	}
	.run:disabled {
		color: var(--cq-faint);
	}

	.scope {
		margin: 0 0 8px;
		color: var(--cq-muted);
	}
	.row {
		display: grid;
		grid-template-columns: 150px 1fr;
		align-items: center;
		gap: 4px 8px;
		margin-bottom: 6px;
	}
	.row .error {
		grid-column: 1 / -1;
		color: var(--cq-bad);
		font-size: var(--cq-fs-base);
	}
	label {
		display: flex;
		align-items: center;
		gap: 6px;
		color: var(--cq-muted);
	}
	input {
		width: 70px;
		padding: 3px 5px;
		background: var(--cq-p0);
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r);
		color: var(--cq-ink);
	}
	input[aria-invalid='true'] {
		border-color: var(--cq-bad);
	}
	.note {
		margin: 8px 0 0;
		color: var(--cq-muted);
	}
	.working {
		display: flex;
		align-items: center;
		gap: 6px;
		font-size: var(--cq-fs-base);
		color: var(--cq-muted);
	}
	progress {
		width: 70px;
		height: 6px;
	}
</style>
