<script lang="ts">
	import type { Snippet } from 'svelte';
	import WindowControls from './WindowControls.svelte';

	let {
		project = null,
		workspace = null,
		menus,
		right
	}: {
		project?: string | null;
		workspace?: string | null;
		menus?: Snippet;
		right?: Snippet;
	} = $props();

	// Dragging and double-click-to-maximise come from Tauri's drag region: every element
	// that is not interactive carries data-tauri-drag-region (Tauri reads the event target).
</script>

<header class="cq-titlebar cq-chrome" data-region="title" data-tauri-drag-region>
	<span class="logo" data-tauri-drag-region aria-hidden="true">
		<svg width="18" height="18" viewBox="0 0 24 24" data-tauri-drag-region>
			<circle cx="12" cy="12" r="9.5" fill="none" stroke="currentColor" stroke-width="2" data-tauri-drag-region />
			<ellipse cx="11" cy="12.5" rx="4" ry="3.2" fill="currentColor" data-tauri-drag-region />
		</svg>
	</span>
	{#if menus}
		<div class="menus">{@render menus()}</div>
	{/if}
	<div class="title" data-tauri-drag-region>
		{#if project}<b data-tauri-drag-region>{project}</b>{/if}
		{#if workspace}<span class="ws" data-tauri-drag-region>{workspace}</span>{/if}
		{#if !project && !workspace}<span data-tauri-drag-region>CellQuant</span>{/if}
	</div>
	{#if right}
		<div class="right">{@render right()}</div>
	{/if}
	<WindowControls />
</header>

<style>
	.cq-titlebar {
		display: flex;
		align-items: center;
		height: var(--cq-h-title);
		background: var(--cq-p0);
		border-bottom: 1px solid var(--cq-gutter);
		padding-left: var(--cq-s5);
		min-width: 0;
		overflow: hidden;
	}
	.logo {
		display: grid;
		place-items: center;
		color: var(--cq-accent);
		flex: none;
	}
	.menus {
		margin-left: var(--cq-s4);
		display: flex;
		align-items: center;
		flex: none;
	}
	.title {
		flex: 1;
		min-width: 0;
		align-self: stretch;
		display: flex;
		align-items: center;
		justify-content: center;
		gap: var(--cq-s3);
		color: var(--cq-muted);
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
		padding: 0 var(--cq-s6);
	}
	.title b {
		color: var(--cq-ink);
		font-weight: 500;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.right {
		display: flex;
		align-items: center;
		gap: var(--cq-s5);
		margin-right: var(--cq-s3);
		flex: none;
	}
</style>
