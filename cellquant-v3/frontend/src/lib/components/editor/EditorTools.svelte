<script lang="ts">
	/**
	 * The Edit workspace's Tools panel: the tool in hand (Select, Brush, Eraser, Draw, Split,
	 * Wand) and the brush radius. Picking a tool only sets `editor.tool`; the canvas does the rest.
	 * A tool that edits is off while editing is (view only, cells not indexed, a Mask-menu
	 * operation running, or a save conflict), with the reason as its title.
	 */
	import { Eraser, MousePointer2, Paintbrush, PenTool, Scissors, Wand } from 'lucide-svelte';
	import { conflictReason, editBlockedReason, editor, saveStates } from '$lib/editor/state';
	import type { Tool } from '$lib/editor/tools';

	let open = $derived($editor.info !== null);
	let blocked = $derived(editBlockedReason($editor));
	let conflict = $derived(conflictReason($editor.handle, $saveStates));
	let offReason = $derived(
		!open
			? 'No image open'
			: ($editor.viewOnly ?? blocked ?? ($editor.opRunning !== null ? 'A mask operation is running' : null) ?? conflict)
	);
	let brushing = $derived($editor.tool === 'brush' || $editor.tool === 'erase');

	const TOOLS = [
		{ tool: 'brush', label: 'Brush', keys: 'B', title: 'Paint the selected cell, or a new one; Alt paints over other cells; [ ] size', icon: Paintbrush },
		{ tool: 'erase', label: 'Eraser', keys: 'E', title: 'Erase the selected cell, or any; [ ] size', icon: Eraser },
		{ tool: 'draw', label: 'Draw a cell', keys: 'D', title: 'Click points or drag; Enter or double-click closes, Esc cancels', icon: PenTool },
		{ tool: 'split', label: 'Split', keys: 'S', title: 'Drag a line across cells', icon: Scissors },
		{ tool: 'wand', label: 'Wand', keys: 'W', title: 'Click the background to add the similar region around it', icon: Wand }
	] as const;

	function pick(tool: Tool) {
		editor.update((s) => ({ ...s, tool }));
	}
</script>

<div class="editor-tools" role="toolbar" aria-label="Tools" aria-orientation="vertical">
	<button
		type="button"
		class="tool-btn"
		class:active={$editor.tool === 'select'}
		aria-pressed={$editor.tool === 'select'}
		data-tool="select"
		data-cq-control="editor.tool.select"
		disabled={!open}
		onclick={() => pick('select')}
		title="Select cells: click, Shift+click, drag a box on the background"
	>
		<MousePointer2 size={13} aria-hidden="true" />
		<span class="label">Select</span>
	</button>
	{#each TOOLS as t (t.tool)}
		<button
			type="button"
			class="tool-btn"
			class:active={$editor.tool === t.tool}
			aria-pressed={$editor.tool === t.tool}
			data-tool={t.tool}
			data-cq-control="editor.tool.{t.tool}"
			disabled={offReason !== null}
			onclick={() => pick($editor.tool === t.tool ? 'select' : t.tool)}
			title={offReason ?? `${t.label} (${t.keys}): ${t.title}`}
		>
			<t.icon size={13} aria-hidden="true" />
			<span class="label">{t.label}</span>
			<kbd class="key">{t.keys}</kbd>
		</button>
	{/each}
	<!-- Always present (dimmed unless the brush or eraser is in hand), so the assistant can point at it. -->
	<p
		class="radius"
		class:idle={!brushing}
		data-cq-control="editor.brush_radius"
		title="Brush and eraser radius in image pixels ([ smaller, ] larger)"
	>
		Radius <span class="num">{$editor.brushRadius}</span> px
	</p>
</div>

<style>
	.editor-tools {
		display: flex;
		flex-direction: column;
		gap: 1px;
		padding: var(--cq-s2);
	}
	.tool-btn {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		height: 24px;
		padding: 0 var(--cq-s4);
		border: 0;
		border-radius: var(--cq-r);
		background: transparent;
		color: var(--cq-ink);
		font: inherit;
		text-align: left;
		cursor: default;
	}
	.tool-btn:hover:not(:disabled) {
		background: var(--cq-p3);
	}
	.tool-btn.active {
		background: var(--cq-sel-soft);
	}
	.tool-btn:disabled {
		color: var(--cq-faint);
	}
	.label {
		flex: 1;
	}
	.key {
		color: var(--cq-muted);
		font: var(--cq-fs-mono) var(--cq-font-mono);
	}
	.radius.idle {
		opacity: 0.5;
	}
	.radius {
		margin: var(--cq-s3) var(--cq-s4) 0;
		color: var(--cq-muted);
	}
	.num {
		color: var(--cq-ink);
		font-family: var(--cq-font-mono);
	}
</style>
