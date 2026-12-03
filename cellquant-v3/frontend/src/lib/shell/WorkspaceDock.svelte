<script lang="ts">
	/**
	 * A workspace's dock with the narrow-window rule: below 1100 px its side columns collapse
	 * to their headers (Dock's forceCollapsed); expanding one opens it until the width crosses
	 * the line again. Every migrated workspace builds its layout on this.
	 */
	import type { Snippet } from 'svelte';
	import Dock from '$lib/ui/Dock.svelte';
	import { forcedSides, narrowWindow } from './dock-narrow';

	let {
		id,
		sides = [],
		narrow: narrowOverride,
		children,
		'data-testid': testid
	}: {
		/** The workspace id (the layout's storage key). */
		id: string;
		/** Ids of the side columns that collapse in a narrow window. */
		sides?: readonly string[];
		/** For tests: the narrow state instead of the window's. */
		narrow?: boolean;
		children: Snippet;
		'data-testid'?: string;
	} = $props();

	let opened = $state<Set<string>>(new Set());
	const narrow = $derived(narrowOverride ?? $narrowWindow);

	// Crossing the line either way forgets what was opened while narrow.
	let wasNarrow = false;
	$effect(() => {
		if (narrow !== wasNarrow) {
			wasNarrow = narrow;
			opened = new Set();
		}
	});

	const forced = $derived(forcedSides(narrow, sides, opened));
</script>

<Dock {id} forceCollapsed={forced} onexpandrequest={(col) => (opened = new Set([...opened, col]))} data-testid={testid}>
	{@render children()}
</Dock>
