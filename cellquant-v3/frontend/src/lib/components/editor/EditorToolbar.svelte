<script lang="ts">
	/** View and edit controls, the cell-index status and the view-only badge above the canvas. */
	import {
		CircleMinus,
		CirclePlus,
		Eraser,
		Eye,
		EyeOff,
		Maximize,
		Merge,
		MousePointer2,
		Layers,
		Paintbrush,
		PenTool,
		Redo2,
		Scissors,
		Trash2,
		Undo2,
		Wand
	} from 'lucide-svelte';
	import type { EditorAction } from '$lib/editor/keys';
	import type { MenuOp } from '$lib/editor/protocol';
	import { conflictReason, editBlockedReason, editor, preparingLabel, saveStates } from '$lib/editor/state';
	import type { Tool } from '$lib/editor/tools';
	import MaskMenu from './MaskMenu.svelte';
	import ImageJMenu from './ImageJMenu.svelte';
	import SaveIndicator from './SaveIndicator.svelte';
	import ViewOnlyBadge from './ViewOnlyBadge.svelte';

	let {
		onAction,
		onMaskOp,
		onDiscarded,
		onImportRois,
		onWriteRoiset,
		onOpenInFiji
	}: {
		onAction: (action: EditorAction) => void;
		onMaskOp?: (req: MenuOp) => void;
		onDiscarded?: () => void;
		onImportRois?: (path: string, mode: 'replace' | 'add') => void;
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
	let brushing = $derived($editor.tool === 'brush' || $editor.tool === 'erase');

	const TOOLS = [
		{ tool: 'brush', label: 'Brush', title: 'Brush (B): paint the selected cell, or a new one; Alt paints over other cells; [ ] size', icon: Paintbrush },
		{ tool: 'erase', label: 'Eraser', title: 'Eraser (E): erase the selected cell, or any; [ ] size', icon: Eraser },
		{ tool: 'draw', label: 'Draw', title: 'Draw a cell (D): click points or drag; Enter or double-click closes, Esc cancels', icon: PenTool },
		{ tool: 'split', label: 'Split', title: 'Split (S): drag a line across cells', icon: Scissors },
		{ tool: 'wand', label: 'Wand', title: 'Wand (W): click the background to add the similar region around it', icon: Wand }
	] as const;

	function pick(tool: Tool) {
		editor.update((s) => ({ ...s, tool }));
	}
</script>

<div class="editor-toolbar">
	<button
		class="tool-btn font-ui"
		class:active={$editor.tool === 'select'}
		disabled={!open}
		onclick={() => pick('select')}
		title="Select cells (click, Shift+click, drag a box on the background)"
	>
		<MousePointer2 size={16} />
		<span class="tool-label">Select</span>
	</button>
	{#each TOOLS as t (t.tool)}
		<button
			class="tool-btn font-ui"
			class:active={$editor.tool === t.tool}
			data-tool={t.tool}
			disabled={editOff}
			onclick={() => pick($editor.tool === t.tool ? 'select' : t.tool)}
			title={conflict ?? t.title}
		>
			<t.icon size={16} />
			<span class="tool-label">{t.label}</span>
		</button>
	{/each}
	{#if brushing}
		<span class="brush-size font-mono" title="Brush radius in image pixels ([ smaller, ] larger)">r {$editor.brushRadius}</span>
	{/if}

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
	<button
		class="tool-btn font-ui"
		disabled={editOff || selected === 0}
		onclick={() => onAction('grow')}
		title="Grow the selected cells by one pixel (+)"
	>
		<CirclePlus size={16} /> <span class="tool-label">Grow</span>
	</button>
	<button
		class="tool-btn font-ui"
		disabled={editOff || selected === 0}
		onclick={() => onAction('shrink')}
		title="Shrink the selected cells by one pixel (-)"
	>
		<CircleMinus size={16} /> <span class="tool-label">Shrink</span>
	</button>
	<MaskMenu disabled={!open || $editor.viewOnly !== null || blocked !== null} onRun={(req) => onMaskOp?.(req)} />
	<ImageJMenu
		disabled={!open || $editor.viewOnly !== null || blocked !== null}
		onImport={(path, mode) => onImportRois?.(path, mode)}
		onWriteRoiset={() => onWriteRoiset?.()}
		onOpenInFiji={() => onOpenInFiji?.() ?? Promise.resolve()}
	/>
	<button class="tool-btn font-ui" disabled={editOff} onclick={() => onAction('undo')} title="Undo (Ctrl+Z)">
		<Undo2 size={16} /> <span class="tool-label">Undo</span>
	</button>
	<button class="tool-btn font-ui" disabled={editOff} onclick={() => onAction('redo')} title="Redo (Ctrl+Y)">
		<Redo2 size={16} /> <span class="tool-label">Redo</span>
	</button>

	<div class="status font-ui">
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

	.brush-size {
		font-size: 11px;
		color: var(--text-muted);
		padding: 0 4px;
	}

	.tool-separator {
		width: 1px;
		height: 24px;
		background: var(--border);
		margin: 0 4px;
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
		gap: 10px;
		flex: 1 1 0;
		min-width: 0;
		overflow: hidden;
		white-space: nowrap;
		font-size: 11px;
		color: var(--text-muted);
	}
	.status > :global(*) {
		flex-shrink: 0;
	}
	.status > :global(.save-indicator) {
		flex-shrink: 1;
		min-width: 0;
	}

	.scan-error {
		color: var(--error);
	}
</style>
