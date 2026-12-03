<script lang="ts">
	/**
	 * The ImageJ menu: Import ROIs… (an ImageJ .roi or RoiSet .zip, then
	 * Replace or Add), Write RoiSet (beside the mask, any cell count) and Open
	 * in Fiji (the image with its RoiSet in the ROI Manager). Fiji's program is
	 * asked for once and remembered. RoiSet problems show under the button.
	 * Keyboard: Enter or Space on "ImageJ" opens it, Tab moves through it, Esc
	 * closes it and returns to "ImageJ".
	 */
	import { Microscope } from 'lucide-svelte';
	import { editor } from '$lib/editor/state';
	import { FIJI_FILTERS, pickRoiFile, rememberFijiPath, ROI_FILTERS, roisetStatus, storedFijiPath } from '$lib/editor/imagej';
	import { toEditorError } from '$lib/editor/protocol';
	import { showToast } from '$stores/toast';

	let {
		onImport,
		onWriteRoiset,
		onOpenInFiji,
		disabled = false
	}: {
		onImport: (path: string, mode: 'replace' | 'add') => void;
		onWriteRoiset: () => Promise<void> | void;
		onOpenInFiji: (fijiExe: string) => Promise<void>;
		disabled?: boolean;
	} = $props();

	let open = $state(false);
	/** The ROI file chosen, waiting for Replace or Add. */
	let chosen = $state<string | null>(null);
	let busy = $state(false);
	let root: HTMLDivElement;
	let trigger: HTMLButtonElement;

	let running = $derived($editor.opRunning !== null);
	let off = $derived(disabled || running || busy);

	function fileName(path: string): string {
		return path.slice(Math.max(path.lastIndexOf('\\'), path.lastIndexOf('/')) + 1);
	}

	function close(restoreFocus: boolean) {
		open = false;
		chosen = null;
		if (restoreFocus) trigger?.focus();
	}

	async function chooseRois() {
		if (off) return;
		const path = await pickRoiFile({ title: 'Import ImageJ ROIs', filters: ROI_FILTERS });
		if (path) chosen = path;
	}

	function importAs(mode: 'replace' | 'add') {
		if (!chosen || off) return;
		const path = chosen;
		close(true);
		onImport(path, mode);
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

	async function askForFiji(): Promise<string | null> {
		const path = await pickRoiFile({
			title: 'Where is Fiji? Choose fiji-windows-x64.exe (or ImageJ-win64.exe) in the Fiji.app folder',
			filters: FIJI_FILTERS
		});
		if (path) rememberFijiPath(path);
		return path;
	}

	async function openInFiji() {
		if (off) return;
		busy = true;
		try {
			let exe = storedFijiPath();
			for (let attempt = 0; attempt < 2; attempt++) {
				try {
					await onOpenInFiji(exe);
					showToast('Opening in Fiji: the image, with its cells in the ROI Manager', 'info');
					close(false);
					return;
				} catch (e) {
					const err = toEditorError(e);
					// Fiji not found where we looked, or the remembered program is no longer usable: ask (once).
					const aboutFiji = err.kind === 'NotFound' || (err.kind === 'Invalid' && err.message.includes('cannot be used as Fiji'));
					if (!aboutFiji || attempt > 0) {
						showToast(`Could not open in Fiji: ${err.message}`, 'error');
						return;
					}
					if (exe) {
						rememberFijiPath(null);
						showToast(`${err.message}. Choose Fiji again.`, 'info');
					}
					const picked = await askForFiji();
					if (!picked) return;
					exe = picked;
				}
			}
		} finally {
			busy = false;
		}
	}

	function onKeydown(e: KeyboardEvent) {
		if (e.key === 'Escape' && open) {
			e.preventDefault();
			e.stopPropagation(); // not "clear the selection"
			close(true);
		}
	}

	function onFocusOut(e: FocusEvent) {
		if (open && e.relatedTarget instanceof Node && !root.contains(e.relatedTarget)) open = false;
	}
</script>

<!-- svelte-ignore a11y_no_static_element_interactions -->
<div class="imagej-menu" bind:this={root} onkeydown={onKeydown} onfocusout={onFocusOut}>
	<button
		bind:this={trigger}
		class="tool-btn font-ui"
		class:active={open}
		aria-haspopup="true"
		aria-expanded={open}
		aria-controls="imagej-menu-panel"
		disabled={disabled && !running}
		onclick={() => (open ? close(false) : (open = true))}
		title="ImageJ / Fiji: import ROIs, write the RoiSet, open in Fiji"
	>
		<Microscope size={16} /> <span class="tool-label">ImageJ</span>
	</button>

	{#if open}
		<div class="panel font-ui" id="imagej-menu-panel" role="group" aria-label="ImageJ and Fiji">
			{#if chosen === null}
				<button class="run" disabled={off} onclick={chooseRois}>Import ROIs…</button>
				<button class="run" disabled={off} onclick={writeRoiset}>Write RoiSet</button>
				<button class="run" disabled={off} onclick={openInFiji}>Open in Fiji</button>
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
		display: flex;
		align-items: center;
		gap: 4px;
		padding: 5px 8px;
		background: transparent;
		border: 1px solid transparent;
		border-radius: var(--radius-sm);
		color: var(--text-muted);
		font-size: 11px;
		cursor: pointer;
		transition: all var(--transition-fast);
	}
	.tool-btn:hover {
		color: var(--text);
		background: var(--bg-hover);
	}
	.tool-btn.active {
		color: var(--accent);
		border-color: var(--accent-soft);
		background: var(--accent-soft);
	}
	.tool-btn:disabled {
		opacity: 0.4;
		cursor: not-allowed;
	}
	.tool-label {
		font-weight: 500;
	}
	.panel {
		position: absolute;
		top: 100%;
		left: 0;
		z-index: 20;
		display: flex;
		flex-direction: column;
		gap: 6px;
		min-width: 240px;
		margin-top: 4px;
		padding: 10px 12px;
		background: var(--bg-elevated);
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
		font-size: 12px;
		color: var(--text);
	}
	.run {
		padding: 4px 8px;
		text-align: left;
		background: var(--bg-hover);
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		color: var(--text);
		cursor: pointer;
	}
	.run:disabled {
		opacity: 0.45;
		cursor: not-allowed;
	}
	.scope,
	.note {
		margin: 0;
		color: var(--text-muted);
	}
	.status {
		max-width: 360px;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		font-size: 11px;
		color: var(--warning, var(--text-muted));
	}
</style>
