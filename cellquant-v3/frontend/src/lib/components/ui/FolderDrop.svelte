<script lang="ts">
	import { onMount } from 'svelte';
	import { get } from 'svelte/store';
	import { goto } from '$app/navigation';
	import { engine } from '$api/base';
	import { onFolderDropped } from '$lib/desktop';
	import { authToken } from '$stores/auth';
	import { segRunning, nellieRunning } from '$stores/segmentation';
	import { quantRunning } from '$stores/quantification';
	import { pendingScanFolder } from '$stores/experiment';
	import ConfirmDialog from '$components/ui/ConfirmDialog.svelte';

	let hovering = $state(false);
	let confirmFolder = $state<string | null>(null);

	// Dropping a folder only makes sense when signed in and the engine can answer.
	const canOpen = () => get(authToken) !== null && get(engine).state === 'Ready';

	function openFolder(path: string) {
		pendingScanFolder.set(path);
		void goto('/experiment');
	}

	function handleDrop(path: string) {
		if (!canOpen()) return;
		if (get(segRunning) || get(nellieRunning) || get(quantRunning)) {
			confirmFolder = path;
			return;
		}
		openFolder(path);
	}

	onMount(() =>
		onFolderDropped(handleDrop, { onHover: (active) => (hovering = active && canOpen()) })
	);
</script>

{#if hovering}
	<div class="drop-overlay font-ui" role="presentation">
		<div class="drop-card">Drop a folder to open it</div>
	</div>
{/if}

<ConfirmDialog
	open={confirmFolder !== null}
	title="Open a different experiment?"
	message="An analysis is still running. Opening another folder replaces the current experiment and leaves that analysis behind."
	actions={[
		{ label: 'Keep working', variant: 'secondary', onclick: () => (confirmFolder = null) },
		{
			label: 'Open folder',
			variant: 'danger',
			onclick: () => {
				const path = confirmFolder;
				confirmFolder = null;
				if (path) openFolder(path);
			}
		}
	]}
/>

<style>
	.drop-overlay {
		position: fixed;
		inset: 0;
		z-index: 9000;
		display: flex;
		align-items: center;
		justify-content: center;
		background: rgba(20, 24, 33, 0.55);
		pointer-events: none;
	}
	.drop-card {
		padding: 28px 44px;
		border: 2px dashed #fff;
		border-radius: 14px;
		color: #fff;
		font-size: 1.25rem;
		font-weight: 600;
	}
</style>
