<script lang="ts">
	/**
	 * The Edit workspace's dock frame (spec §14.4). The editor route passes its canvas as
	 * `canvas` (it fills the centre column) and fills the side panels: Images, Tools and
	 * Channels on the left, Inspector and Cells on the right. Nothing here touches the editor's
	 * state, IPC or canvas.
	 *
	 * The navigator panel is shown only when a navigator is given: the editor has none yet.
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
		tools,
		channels,
		navigator,
		inspector,
		cellList,
		imagesMeta,
		cellsMeta,
		narrow
	}: {
		canvas: Snippet;
		images?: Snippet;
		tools?: Snippet;
		channels?: Snippet;
		navigator?: Snippet;
		inspector?: Snippet;
		cellList?: Snippet;
		imagesMeta?: string;
		cellsMeta?: string;
		narrow?: boolean;
	} = $props();
</script>

{#snippet placeholder(what: string)}
	<p class="placeholder">{what} appears when an image is open.</p>
{/snippet}

<Workspace id="edit">
	<WorkspaceDock id="edit" sides={['left', 'right']} {narrow} data-testid="edit-frame">
		<DockColumn id="left" size={240} min={180} max={360} collapsible label="Images, tools and channels">
			<DockStack id="left">
				<Panel id="images" title="Images" meta={imagesMeta} fill collapsible>
					{#if images}{@render images()}{:else}{@render placeholder('The image list')}{/if}
				</Panel>
				<!-- Sized to show every tool and the Radius line (24 px head + 6 x 24 px tools + the line). -->
				<Panel id="tools" title="Tools" size={212} min={60} collapsible data-testid="edit-tools">
					{#if tools}{@render tools()}{:else}{@render placeholder('The tools')}{/if}
				</Panel>
				<Panel id="channels" title="Channels" size={180} min={80} collapsible>
					{#if channels}{@render channels()}{:else}{@render placeholder('Channel controls')}{/if}
				</Panel>
			</DockStack>
		</DockColumn>
		<DockColumn id="centre" fill label="Canvas">
			<div class="canvas-slot" data-testid="edit-canvas-slot">{@render canvas()}</div>
		</DockColumn>
		<DockColumn id="right" size={300} min={240} max={420} collapsible label="Inspector and cells">
			<DockStack id="right">
				{#if navigator}
					<Panel id="navigator" title="Navigator" size={168} min={80} collapsible>
						{@render navigator()}
					</Panel>
				{/if}
				<Panel id="inspector" title="Inspector" size={220} min={100} collapsible data-testid="edit-inspector">
					{#if inspector}{@render inspector()}{:else}{@render placeholder('The cell inspector')}{/if}
				</Panel>
				<Panel id="cells" title="Cells" meta={cellsMeta} fill collapsible data-testid="edit-cells">
					{#if cellList}{@render cellList()}{:else}{@render placeholder('The cell list')}{/if}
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
		display: flex;
		flex-direction: column;
		background: var(--cq-canvas);
		overflow: hidden;
	}
	.placeholder {
		margin: 0;
		padding: var(--cq-s5);
		color: var(--cq-faint-aa);
	}
</style>
