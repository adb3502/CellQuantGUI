<script lang="ts">
	// Test fixture: a page that may be migrated and may own a context-bar snippet.
	import Workspace from '../Workspace.svelte';
	import { useContextBar } from '../context-bar';

	let { migrated, withContext }: { migrated: boolean; withContext: boolean } = $props();
	// svelte-ignore state_referenced_locally
	if (withContext) useContextBar(ctx);
</script>

{#snippet ctx()}
	<span class="ctx-field">Folder field</span>
{/snippet}

{#if migrated}
	<Workspace id="results"><p>migrated</p></Workspace>
{:else}
	<div class="legacy-page"><p>legacy</p></div>
{/if}
