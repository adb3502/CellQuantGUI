<script lang="ts">
	// Test fixture: the shell around a page that is migrated (<Workspace>) or not.
	import AppShell from '../AppShell.svelte';
	import FixturePage from './FixturePage.svelte';

	let { migrated, withContext = false }: { migrated: boolean; withContext?: boolean } = $props();
	let shown = $state(true);
</script>

<AppShell>
	{#if shown}
		<FixturePage {migrated} {withContext} />
	{/if}
	<button class="toggle-page" type="button" onclick={() => (shown = !shown)}>toggle</button>
</AppShell>
