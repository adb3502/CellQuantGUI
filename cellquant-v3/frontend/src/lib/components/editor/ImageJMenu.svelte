<script lang="ts">
	/**
	 * The ImageJ menu: Import ROIs… (an ImageJ .roi or RoiSet .zip, then
	 * Replace or Add, then a summary of what that would do, confirmed with
	 * Import or dropped with Cancel), Write RoiSet (beside the mask, any cell count), Open in
	 * Fiji (the image with its RoiSet in the ROI Manager) and Choose Fiji…
	 * (the desktop app opens the native dialog itself and keeps the choice; no
	 * program path is ever sent from here). RoiSet problems show under the button.
	 * Keyboard: Enter or Space on "ImageJ" opens it, Tab moves through it, Esc
	 * closes it and returns to "ImageJ".
	 */
	import { Microscope } from 'lucide-svelte';
	import { editor } from '$lib/editor/state';
	import { isKey } from '$lib/editor/keys';
	import { chooseFiji, fijiStatus, type FijiStatus, type ImportPreview } from '$lib/editor/core';
	import { forgetLegacyFijiPath, pickRoiFile, ROI_FILTERS, roisetStatus } from '$lib/editor/imagej';
	import { toEditorError } from '$lib/editor/protocol';
	import { showToast } from '$stores/toast';

	let {
		onPreview,
		onImport,
		onWriteRoiset,
		onOpenInFiji,
		disabled = false
	}: {
		/** What importing `path` as `mode` would do; `null` when refused (the caller says why). */
		onPreview: (path: string, mode: 'replace' | 'add') => Promise<ImportPreview | null>;
		/** Apply the previewed import. */
		onImport: (token: number) => void;
		onWriteRoiset: () => Promise<void> | void;
		onOpenInFiji: () => Promise<void>;
		disabled?: boolean;
	} = $props();

	let open = $state(false);
	/** The ROI file chosen, waiting for Replace or Add. */
	let chosen = $state<string | null>(null);
	/** What the chosen import would do, waiting for Import or Cancel. */
	let preview = $state<ImportPreview | null>(null);
	let busy = $state(false);
	/** The program Open in Fiji starts, as the desktop app keeps it. */
	let fiji = $state<FijiStatus | null>(null);
	/** Why Fiji could not be started and must be chosen; `null` when nothing is asked. */
	let needFiji = $state<string | null>(null);
	let root: HTMLDivElement;

	forgetLegacyFijiPath();

	async function refreshFiji() {
		try {
			fiji = await fijiStatus();
		} catch {
			fiji = null;
		}
	}

	function toggle() {
		if (open) {
			close(false);
			return;
		}
		open = true;
		void refreshFiji();
	}
	let trigger: HTMLButtonElement;

	let running = $derived($editor.opRunning !== null);
	let off = $derived(disabled || running || busy);

	function fileName(path: string): string {
		return path.slice(Math.max(path.lastIndexOf('\\'), path.lastIndexOf('/')) + 1);
	}

	function close(restoreFocus: boolean) {
		open = false;
		chosen = null;
		preview = null;
		needFiji = null;
		if (restoreFocus) trigger?.focus();
	}

	async function chooseRois() {
		if (off) return;
		const path = await pickRoiFile({ title: 'Import ImageJ ROIs', filters: ROI_FILTERS });
		if (path) chosen = path;
	}

	async function importAs(mode: 'replace' | 'add') {
		if (!chosen || off) return;
		const path = chosen;
		busy = true;
		try {
			preview = await onPreview(path, mode);
		} finally {
			busy = false;
		}
		if (preview === null) chosen = null;
	}

	function confirmImport() {
		if (!preview || off) return;
		const token = preview.token;
		close(true);
		onImport(token);
	}

	async function writeRoiset() {
		if (off) return;
		busy = true;
		try {
			await onWriteRoiset();
		} finally {
			busy = false;
		}
	}

	/** Fiji's program is missing or may not be started: the person has to choose it. */
	function mustChoose(e: { kind: string; message: string }): boolean {
		return e.kind === 'NotFound' || (e.kind === 'Invalid' && e.message.includes('cannot be used as Fiji'));
	}

	async function startFiji(): Promise<boolean> {
		try {
			await onOpenInFiji();
			showToast('Opening in Fiji: the image, with its cells in the ROI Manager', 'info');
			close(false);
			return true;
		} catch (e) {
			const err = toEditorError(e);
			if (mustChoose(err)) needFiji = err.message;
			else showToast(`Could not open in Fiji: ${err.message}`, 'error');
			return false;
		}
	}

	async function openInFiji() {
		if (off) return;
		busy = true;
		try {
			await startFiji();
		} finally {
			busy = false;
		}
	}

	/** Choose Fiji in the native dialog (opened by the desktop app); after a refused start, start it. */
	async function chooseFijiProgram() {
		if (off) return;
		const retry = needFiji !== null;
		busy = true;
		try {
			let picked: FijiStatus | null;
			try {
				picked = await chooseFiji();
			} catch (e) {
				const err = toEditorError(e);
				needFiji = err.message;
				return;
			}
			if (!picked) return;
			fiji = picked;
			needFiji = null;
			if (retry) await startFiji();
		} finally {
			busy = false;
		}
	}

	function onKeydown(e: KeyboardEvent) {
		if (open && isKey(e, 'close-menu')) {
			e.preventDefault();
			e.stopPropagation(); // not "clear the selection"
			close(true);
		}
	}

	function onFocusOut(e: FocusEvent) {
		if (open && e.relatedTarget instanceof Node && !root.contains(e.relatedTarget)) open = false;
	}

	/** A press elsewhere (the image: the canvas takes no focus) closes it, as the Mask menu does. Left
	 * open, the panel lay over the image and took the next drag meant for a drawing tool. */
	function onWindowPointer(e: PointerEvent) {
		if (open && e.target instanceof Node && !root.contains(e.target)) open = false;
	}
</script>

<svelte:window onpointerdown={onWindowPointer} />

<!-- svelte-ignore a11y_no_static_element_interactions -->
<div class="imagej-menu" data-cq-control="editor.imagej_menu" bind:this={root} onkeydown={onKeydown} onfocusout={onFocusOut}>
	<button
		bind:this={trigger}
		class="tool-btn"
		class:active={open}
		aria-haspopup="true"
		aria-expanded={open}
		aria-controls="imagej-menu-panel"
		disabled={disabled && !running}
		onclick={toggle}
		title="ImageJ / Fiji: import ROIs, write the RoiSet, open in Fiji"
	>
		<Microscope size={13} /> <span class="tool-label">ImageJ</span>
	</button>

	{#if open}
		<div class="panel" id="imagej-menu-panel" role="group" aria-label="ImageJ and Fiji">
			{#if preview !== null}
				<p class="scope">
					{preview.mode === 'replace' ? 'Replace the cells with' : 'Add to the cells'} <strong>{preview.file}</strong>:
				</p>
				<ul class="summary" role="status" aria-label="What the import would do">
					{#each preview.lines as line (line)}
						<li>{line}</li>
					{/each}
				</ul>
				{#if preview.mode === 'replace' && preview.summary.n_losing > 0}
					<p class="problem" role="alert">
						{preview.summary.n_losing} existing {preview.summary.n_losing === 1 ? 'cell loses' : 'cells lose'} pixels if you import (Undo brings them back).
					</p>
				{/if}
				<button class="run" disabled={off} onclick={confirmImport}>Import</button>
				<button class="run" onclick={() => ((preview = null), (chosen = null))}>Cancel</button>
			{:else if chosen === null}
				<button class="run" disabled={off} onclick={chooseRois}>Import ROIs…</button>
				<button class="run" disabled={off} onclick={writeRoiset}>Write RoiSet</button>
				<button class="run" disabled={off} onclick={openInFiji}>Open in Fiji</button>
				{#if needFiji}
					<p class="problem" role="alert">{needFiji}</p>
				{/if}
				<button class="run" disabled={off} onclick={chooseFijiProgram}
					title="Pick fiji-windows-x64.exe (or ImageJ-win64.exe) in the Fiji folder">Choose Fiji…</button>
				<p class="note fiji-program" title={fiji?.path ?? ''}>
					{#if fiji?.path}CellQuant will start the program you chose: {fiji.path}{:else}No Fiji chosen yet: CellQuant will start the program you choose.{/if}
				</p>
				<p class="note">The RoiSet is written beside the mask when you leave an image (up to 20 000 cells).</p>
			{:else}
				<p class="scope">Import <strong>{fileName(chosen)}</strong>:</p>
				<button class="run" disabled={off} onclick={() => importAs('replace')}
					title="The mask becomes these ROIs (undo brings the cells back)">Replace the cells</button>
				<button class="run" disabled={off} onclick={() => importAs('add')}
					title="Add the ROIs as new cells; where they overlap a cell, the ROI wins">Add to the cells</button>
				<button class="run" onclick={() => (chosen = null)}>Cancel</button>
			{/if}
		</div>
	{/if}

	{#if $roisetStatus}
		<span class="status" role="status" title={$roisetStatus}>{$roisetStatus}</span>
	{/if}
</div>

<style>
	.imagej-menu {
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
	.note {
		margin: 0;
		color: var(--cq-muted);
	}
	.summary {
		margin: 0;
		padding-left: 16px;
		max-width: 360px;
		max-height: 240px;
		overflow-y: auto;
		overflow-wrap: anywhere;
	}
	.summary li {
		margin: 2px 0;
	}
	.fiji-program {
		max-width: 320px;
		overflow-wrap: anywhere;
	}
	.problem {
		margin: 0;
		max-width: 320px;
		color: var(--cq-bad);
	}
	.status {
		max-width: 360px;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		font-size: var(--cq-fs-base);
		color: var(--cq-warn);
	}
</style>
