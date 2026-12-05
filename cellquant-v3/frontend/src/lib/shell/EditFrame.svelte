<script lang="ts">
	/**
	 * The Edit workspace's dock frame (spec §14.4), built ahead of Task 13 so integrating the
	 * ROI editor is a mount, not a redesign. The editor route passes its canvas as `canvas` and
	 * fills the side panels when Task 13 lands; until then each side panel shows a placeholder.
	 * Nothing here touches the editor's state, IPC or canvas.
	 */
	import type { Snippet } from 'svelte';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import DockStack from '$lib/ui/DockStack.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import Workspace from './Workspace.svelte';
	import WorkspaceDock from './WorkspaceDock.svelte';

	let {
		canvas,
		images,
		channels,
		navigator,
		inspector,
		cells,
		narrow
	}: {
		canvas: Snippet;
		images?: Snippet;
		channels?: Snippet;
		navigator?: Snippet;
		inspector?: Snippet;
		cells?: Snippet;
		narrow?: boolean;
	} = $props();
</script>

{#snippet placeholder(what: string)}
	<p class="placeholder">{what} arrives with the editor integration.</p>
{/snippet}

<Workspace id="edit">
	<WorkspaceDock id="edit" sides={['left', 'right']} {narrow} data-testid="edit-frame">
		<DockColumn id="left" size={240} min={180} max={360} collapsible label="Images and channels">
			<DockStack id="left">
				<Panel id="images" title="Images" fill collapsible>
					{#if images}{@render images()}{:else}{@render placeholder('The image list')}{/if}
				</Panel>
				<Panel id="channels" title="Channels" size={180} min={80} collapsible>
					{#if channels}{@render channels()}{:else}{@render placeholder('Channel controls')}{/if}
				</Panel>
			</DockStack>
		</DockColumn>
		<DockColumn id="centre" fill label="Canvas">
			<div class="canvas-slot" data-testid="edit-canvas-slot">{@render canvas()}</div>
		</DockColumn>
		<DockColumn id="right" size={300} min={240} max={420} collapsible label="Navigator and inspector">
			<DockStack id="right">
				<Panel id="navigator" title="Navigator" size={168} min={80} collapsible>
					{#if navigator}{@render navigator()}{:else}{@render placeholder('The navigator')}{/if}
				</Panel>
				<Panel id="inspector" title="Inspector" size={220} min={100} collapsible>
					{#if inspector}{@render inspector()}{:else}{@render placeholder('The cell inspector')}{/if}
				</Panel>
				<Panel id="cells" title="Cells" fill collapsible>
					{#if cells}{@render cells()}{:else}{@render placeholder('The cell list')}{/if}
				</Panel>
			</DockStack>
		</DockColumn>
	</WorkspaceDock>
</Workspace>

<style>
	.canvas-slot {
		position: relative;
		height: 100%;
		min-height: 0;
		background: var(--cq-canvas);
		overflow: hidden;
	}
	.placeholder {
		margin: 0;
		padding: var(--cq-s5);
		color: var(--cq-faint-aa);
	}
</style>
