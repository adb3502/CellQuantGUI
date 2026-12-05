<script lang="ts">
	// The root of a migrated route: the shell gives it the whole main area (no legacy padding).
	import { onMount, type Snippet } from 'svelte';
	import type { WorkspaceId } from './workspaces';
	import { markShell, takeSwitchInput } from './perf';

	let {
		id,
		children,
		class: klass = ''
	}: { id: WorkspaceId; children: Snippet; class?: string } = $props();

	onMount(() => markShell('workspace-switch', takeSwitchInput()));
</script>

<div class="cq-workspace {klass}" data-workspace={id}>
	{@render children()}
</div>

<style>
	.cq-workspace {
		display: flex;
		flex-direction: column;
		height: 100%;
		min-height: 0;
		min-width: 0;
		overflow: hidden;
		background: var(--cq-bg);
	}
</style>
