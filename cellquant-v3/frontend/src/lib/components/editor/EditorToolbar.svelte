<script lang="ts">
	/**
	 * The strip above the canvas: view and edit actions, the Mask and ImageJ menus, undo and
	 * redo, the cell-index status, the view-only badge and the save state. The tool in hand is
	 * picked in the Tools panel (EditorTools).
	 */
	import { CircleMinus, CirclePlus, Eye, EyeOff, Maximize, Merge, Layers, Redo2, Trash2, Undo2 } from 'lucide-svelte';
	import type { EditorAction } from '$lib/editor/keys';
	import type { MenuOp } from '$lib/editor/protocol';
	import { conflictReason, editBlockedReason, editor, preparingLabel, saveStates } from '$lib/editor/state';
	import MaskMenu from './MaskMenu.svelte';
	import ImageJMenu from './ImageJMenu.svelte';
	import type { ImportPreview } from '$lib/editor/core';
	import SaveIndicator from './SaveIndicator.svelte';
	import ViewOnlyBadge from './ViewOnlyBadge.svelte';

	let {
		onAction,
		onMaskOp,
		onDiscarded,
		onPreviewImport,
		onImportRois,
		onWriteRoiset,
		onOpenInFiji
	}: {
		onAction: (action: EditorAction) => void;
		onMaskOp?: (req: MenuOp) => void;
		onDiscarded?: () => void;
		onPreviewImport?: (path: string, mode: 'replace' | 'add') => Promise<ImportPreview | null>;
		onImportRois?: (token: number) => void;
		onWriteRoiset?: () => Promise<void> | void;
		onOpenInFiji?: () => Promise<void>;
	} = $props();

	const MODE_LABEL = { fill: 'Fill', outline: 'Outline', both: 'Both' } as const;

	let display = $derived($editor.display);
	let open = $derived($editor.info !== null);
	let blocked = $derived(editBlockedReason($editor));
	/** A save conflict waits for the person: nothing edits until it is settled. */
	let conflict = $derived(conflictReason($editor.handle, $saveStates));
	/**
	 * Why edit buttons are off: no image, a view-only mask, the cell index not
	 * ready, a Mask-menu operation running on the image, or a save conflict.
	 */
	let editOff = $derived(!open || $editor.viewOnly !== null || blocked !== null || $editor.opRunning !== null || conflict !== null);
	let selected = $derived($editor.selection.size);
</script>

<div class="editor-toolbar" role="toolbar" aria-label="Edit">
	<button class="tool-btn" disabled={!open} onclick={() => onAction('fit')} title="Fit (F)">
		<Maximize size={13} /> <span class="tool-label">Fit</span>
	</button>
	<button class="tool-btn" disabled={!open} onclick={() => onAction('one-to-one')} title="1:1 (1)">
		<span class="tool-label">1:1</span>
	</button>

	<div class="tool-separator"></div>

	<button
		class="tool-btn"
		disabled={!open}
		data-masks={display?.showMasks ? 'on' : 'off'}
		onclick={() => onAction('toggle-masks')}
		title={display?.showMasks ? 'Hide masks (H)' : 'Show masks (H)'}
	>
		{#if display?.showMasks}<Eye size={13} />{:else}<EyeOff size={13} />{/if}
		<span class="tool-label">Masks</span>
	</button>
	<button
		class="tool-btn"
		disabled={!open}
		data-mask-mode={display?.maskMode}
		onclick={() => onAction('cycle-mask-mode')}
		title="Fill, outline or both (O)"
	>
		<Layers size={13} /> <span class="tool-label">{display ? MODE_LABEL[display.maskMode] : 'Outline'}</span>
	</button>

	<div class="tool-separator"></div>

	<button
		class="tool-btn"
		disabled={editOff || selected === 0}
		onclick={() => onAction('delete')}
		title="Delete the selected cells (Del)"
	>
		<Trash2 size={13} /> <span class="tool-label">Delete</span>
	</button>
	<button
		class="tool-btn"
		disabled={editOff || selected < 2}
		onclick={() => onAction('merge')}
		title="Merge the selected cells (M)"
	>
		<Merge size={13} /> <span class="tool-label">Merge</span>
	</button>
	<button
		class="tool-btn"
		disabled={editOff || selected === 0}
		onclick={() => onAction('grow')}
		title="Grow the selected cells by one pixel (+)"
	>
		<CirclePlus size={13} /> <span class="tool-label">Grow</span>
	</button>
	<button
		class="tool-btn"
		disabled={editOff || selected === 0}
		onclick={() => onAction('shrink')}
		title="Shrink the selected cells by one pixel (-)"
	>
		<CircleMinus size={13} /> <span class="tool-label">Shrink</span>
	</button>
	<MaskMenu disabled={!open || $editor.viewOnly !== null || blocked !== null} onRun={(req) => onMaskOp?.(req)} />
	<ImageJMenu
		disabled={!open || $editor.viewOnly !== null || blocked !== null}
		onPreview={(path, mode) => onPreviewImport?.(path, mode) ?? Promise.resolve(null)}
		onImport={(token) => onImportRois?.(token)}
		onWriteRoiset={() => onWriteRoiset?.()}
		onOpenInFiji={() => onOpenInFiji?.() ?? Promise.resolve()}
	/>
	<button class="tool-btn" disabled={editOff} onclick={() => onAction('undo')} title="Undo (Ctrl+Z)">
		<Undo2 size={13} /> <span class="tool-label">Undo</span>
	</button>
	<button class="tool-btn" disabled={editOff} onclick={() => onAction('redo')} title="Redo (Ctrl+Y)">
		<Redo2 size={13} /> <span class="tool-label">Redo</span>
	</button>

	<div class="status">
		{#if $editor.preparing !== null}
			<span role="status" data-testid="editor-preparing">{preparingLabel($editor.preparing)}</span>
		{:else if $editor.preparingError}
			<span class="scan-error" role="status" title={$editor.preparingError}>Image detail incomplete</span>
		{/if}
		{#if blocked}
			<span class:scan-error={$editor.cells?.error} role="status">{blocked}</span>
		{:else if $editor.cells}
			<span class="font-mono">{$editor.cells.cells.length} cells</span>
		{/if}
		{#if $editor.selection.size}
			<span class="font-mono">{$editor.selection.size} selected</span>
		{/if}
		<ViewOnlyBadge />
		<SaveIndicator {onDiscarded} />
	</div>
</div>

<style>
	/* Studio tool strip: 30 px, ghost buttons, one radius, sentence case. */
	.editor-toolbar {
		display: flex;
		align-items: center;
		gap: 2px;
		min-height: var(--cq-h-tool);
		padding: 0 var(--cq-s4);
		background: var(--cq-p1);
		border-bottom: 1px solid var(--cq-gutter);
		flex-shrink: 0;
		flex-wrap: wrap;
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
	.tool-btn:hover:not(:disabled) {
		background: var(--cq-p3);
	}
	.tool-btn:disabled {
		color: var(--cq-faint);
	}
	.tool-separator {
		width: 1px;
		height: 16px;
		background: var(--cq-line);
		margin: 0 var(--cq-s2);
	}
	/*
	 * The status takes the rest of the row and clips, never wraps the toolbar:
	 * its text changes with the selection and the save state, and a wrap moved
	 * the image 20 px under the pointer between a click and the next.
	 */
	.status {
		display: flex;
		align-items: center;
		justify-content: flex-end;
		gap: var(--cq-s5);
		flex: 1 1 0;
		min-width: 0;
		margin-left: auto;
		overflow: hidden;
		white-space: nowrap;
		color: var(--cq-muted);
	}
	.status > :global(*) {
		flex-shrink: 0;
	}
	.status > :global(.save-indicator) {
		flex-shrink: 1;
		min-width: 0;
	}
	.status .font-mono {
		font-size: var(--cq-fs-mono);
	}
	.scan-error {
		color: var(--cq-bad);
	}
</style>
