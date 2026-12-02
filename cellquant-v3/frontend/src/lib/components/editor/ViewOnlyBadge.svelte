<script lang="ts">
	/** Shown whenever the open mask cannot be edited (never for a preview). */
	import { editor } from '$lib/editor/state';
</script>

{#if $editor.viewOnly}
	<span class="view-only font-ui" role="status">View only — {$editor.viewOnly}</span>
{/if}

<style>
	.view-only {
		padding: 3px 8px;
		border-radius: var(--radius-pill);
		background: var(--warning-soft);
		color: var(--warning);
		font-size: 11px;
		font-weight: 600;
		white-space: nowrap;
	}
</style>
