<script lang="ts">
	/** View and edit controls, the cell-index status and the view-only badge above the canvas. */
	import { Eye, EyeOff, Maximize, Merge, MousePointer2, Layers, Redo2, Trash2, Undo2 } from 'lucide-svelte';
	import type { EditorAction } from '$lib/editor/keys';
	import { editBlockedReason, editor } from '$lib/editor/state';
	import SaveIndicator from './SaveIndicator.svelte';
	import ViewOnlyBadge from './ViewOnlyBadge.svelte';

	let {
		onAction,
		onDiscarded
	}: { onAction: (action: EditorAction) => void; onDiscarded?: () => void } = $props();

	const MODE_LABEL = { fill: 'Fill', outline: 'Outline', both: 'Both' } as const;

	let display = $derived($editor.display);
	let open = $derived($editor.info !== null);
	let blocked = $derived(editBlockedReason($editor));
	/** Why edit buttons are off: no image, a view-only mask, or the cell index not ready. */
	let editOff = $derived(!open || $editor.viewOnly !== null || blocked !== null);
	let selected = $derived($editor.selection.size);
</script>

<div class="editor-toolbar">
	<button
		class="tool-btn font-ui"
		class:active={$editor.tool === 'select'}
		disabled={!open}
		title="Select cells (click, Shift+click, drag a box on the background)"
	>
		<MousePointer2 size={16} />
		<span class="tool-label">Select</span>
	</button>

	<div class="tool-separator"></div>

	<button class="tool-btn font-ui" disabled={!open} onclick={() => onAction('fit')} title="Fit (F)">
		<Maximize size={16} /> <span class="tool-label">Fit</span>
	</button>
	<button class="tool-btn font-ui" disabled={!open} onclick={() => onAction('one-to-one')} title="1:1 (1)">
		<span class="tool-label">1:1</span>
	</button>

	<div class="tool-separator"></div>

	<button
		class="tool-btn font-ui"
		disabled={!open}
		data-masks={display?.showMasks ? 'on' : 'off'}
		onclick={() => onAction('toggle-masks')}
		title={display?.showMasks ? 'Hide masks (H)' : 'Show masks (H)'}
	>
		{#if display?.showMasks}<Eye size={16} />{:else}<EyeOff size={16} />{/if}
		<span class="tool-label">Masks</span>
	</button>
	<button
		class="tool-btn font-ui"
		disabled={!open}
		data-mask-mode={display?.maskMode}
		onclick={() => onAction('cycle-mask-mode')}
		title="Fill, outline or both (O)"
	>
		<Layers size={16} /> <span class="tool-label">{display ? MODE_LABEL[display.maskMode] : 'Outline'}</span>
	</button>

	<div class="tool-separator"></div>

	<button
		class="tool-btn font-ui"
		disabled={editOff || selected === 0}
		onclick={() => onAction('delete')}
		title="Delete the selected cells (Del)"
	>
		<Trash2 size={16} /> <span class="tool-label">Delete</span>
	</button>
	<button
		class="tool-btn font-ui"
		disabled={editOff || selected < 2}
		onclick={() => onAction('merge')}
		title="Merge the selected cells (M)"
	>
		<Merge size={16} /> <span class="tool-label">Merge</span>
	</button>
	<button class="tool-btn font-ui" disabled={editOff} onclick={() => onAction('undo')} title="Undo (Ctrl+Z)">
		<Undo2 size={16} /> <span class="tool-label">Undo</span>
	</button>
	<button class="tool-btn font-ui" disabled={editOff} onclick={() => onAction('redo')} title="Redo (Ctrl+Y)">
		<Redo2 size={16} /> <span class="tool-label">Redo</span>
	</button>

	<div class="status font-ui">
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
	.editor-toolbar {
		display: flex;
		align-items: center;
		gap: 4px;
		padding: 6px 12px;
		background: var(--bg-elevated);
		border-bottom: 1px solid var(--border);
		flex-shrink: 0;
		flex-wrap: wrap;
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

	.tool-separator {
		width: 1px;
		height: 24px;
		background: var(--border);
		margin: 0 4px;
	}

	.status {
		display: flex;
		align-items: center;
		gap: 10px;
		margin-left: auto;
		font-size: 11px;
		color: var(--text-muted);
	}

	.scan-error {
		color: var(--error);
	}
</style>
