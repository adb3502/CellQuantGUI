<script lang="ts">
	import type { Snippet } from 'svelte';
	import Dock from './Dock.svelte';

	// A vertical stack of Panels with splitters between them, inside a DockColumn. Its sizes
	// persist under layout.{workspace}.{id}.
	let {
		id,
		children,
		class: klass = '',
		'data-testid': testid
	}: { id: string; children: Snippet; class?: string; 'data-testid'?: string } = $props();
</script>

<Dock {id} direction="column" class={klass} data-testid={testid}>{@render children()}</Dock>
