<script lang="ts">
	// Test fixture (imported only by *.test.ts): the Edit workspace's dock shape from spec §14.4,
	// with a VirtualTable in the right column.
	import Dock from '../Dock.svelte';
	import DockColumn from '../DockColumn.svelte';
	import DockStack from '../DockStack.svelte';
	import Panel from '../Panel.svelte';
	import VirtualTable, { type Column } from '../VirtualTable.svelte';
	import type { RowSource } from '../sources';

	let {
		workspace = 'edit',
		source,
		columns,
		forceCollapsed,
		onexpandrequest
	}: {
		workspace?: string;
		source: RowSource;
		columns: Column[];
		forceCollapsed?: string[];
		onexpandrequest?: (id: string) => void;
	} = $props();
</script>

<Dock id={workspace} {forceCollapsed} {onexpandrequest} data-testid="dock">
	<DockColumn id="left" size={220} min={180} max={360} collapsible label="Navigator column">
		<DockStack id="left">
			<Panel id="navigator" title="Navigator" size={168} min={80} collapsible meta="168%">
				<div class="probe-navigator">thumbnail</div>
			</Panel>
			<Panel id="channels" title="Channels" fill>
				<div class="probe-channels">channels</div>
			</Panel>
		</DockStack>
	</DockColumn>
	<DockColumn id="centre" fill label="Canvas">
		<Panel id="canvas" title="Image" fill>
			<div class="probe-canvas">canvas</div>
		</Panel>
	</DockColumn>
	<DockColumn id="right" size={300} min={240} max={420} collapsible label="Inspector column">
		<Panel id="cells" title="Cells" fill collapsible>
			<VirtualTable id="cells" label="Cells" {columns} {source} />
		</Panel>
	</DockColumn>
</Dock>
