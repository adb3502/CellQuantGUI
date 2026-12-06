<script lang="ts">
	import { onMount } from 'svelte';
	import { get } from 'svelte/store';
	import { goto } from '$app/navigation';
	import { engine } from '$api/base';
	import { onFolderDropped } from '$lib/desktop';
	import { authToken } from '$stores/auth';
	import { segRunning, nellieRunning } from '$stores/segmentation';
	import { quantRunning } from '$stores/quantification';
	import { pendingScanFolder, scanInProgress } from '$stores/experiment';
	import ConfirmDialog from '$components/ui/ConfirmDialog.svelte';

	let hovering = $state(false);
	let confirmFolder = $state<string | null>(null);
	let notice = $state('');
	let noticeTimer: ReturnType<typeof setTimeout> | undefined;

	function showNotice(text: string) {
		notice = text;
		clearTimeout(noticeTimer);
		noticeTimer = setTimeout(() => (notice = ''), 4000);
	}

	// Dropping a folder only makes sense when signed in and the engine can answer.
	const canOpen = () => get(authToken) !== null && get(engine).state === 'Ready';

	function openFolder(path: string) {
		pendingScanFolder.set(path);
		void goto('/experiment');
	}

	function handleDrop(path: string) {
		if (!canOpen()) return;
		// A second scan would race the first and leave the page showing the wrong folder.
		if (get(scanInProgress)) return;
		if (get(segRunning) || get(nellieRunning) || get(quantRunning)) {
			confirmFolder = path;
			return;
		}
		openFolder(path);
	}

	onMount(() => {
		const stop = onFolderDropped(handleDrop, {
			onHover: (active) => (hovering = active && canOpen()),
			onUnreachable: () => canOpen() && showNotice('That location is not reachable.')
		});
		return () => {
			stop();
			clearTimeout(noticeTimer);
		};
	});
</script>

{#if hovering}
	<div class="drop-overlay font-ui" role="presentation">
		<div class="drop-card">Drop a folder to open it</div>
	</div>
{/if}

{#if notice}
	<div class="drop-notice font-ui" role="status">{notice}</div>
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
	.drop-notice {
		position: fixed;
		bottom: 24px;
		left: 50%;
		transform: translateX(-50%);
		z-index: 9000;
		padding: 10px 18px;
		border-radius: var(--cq-r);
		background: rgba(20, 24, 33, 0.92);
		color: #fff;
		pointer-events: none;
	}
	.drop-card {
		padding: 28px 44px;
		border: 2px dashed #fff;
		border-radius: var(--cq-r);
		color: #fff;
		font-size: 1.25rem;
		font-weight: 600;
	}
</style>
