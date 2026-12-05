<script lang="ts">
	import type { Snippet } from 'svelte';
	import { ContextMenu } from 'bits-ui';
	import MenuItems from './MenuItems.svelte';
	import { tidySeparators, type MenuItem } from './menu';

	let {
		items,
		children,
		class: klass = '',
		'data-testid': testid
	}: {
		/** The menu, or a function read each time it opens (for the object under the pointer). */
		items: MenuItem[] | (() => MenuItem[]);
		/** The area that opens the menu on right-click (or Shift+F10 / the Menu key). */
		children: Snippet;
		class?: string;
		'data-testid'?: string;
	} = $props();

	let open = $state(false);
	let current = $state<MenuItem[]>([]);

	function onOpenChange(o: boolean) {
		if (!o) return;
		current = tidySeparators(typeof items === 'function' ? items() : items);
		// Nothing to offer for what is under the pointer: no menu (and no browser menu either).
		if (current.length === 0) open = false;
	}
</script>

<ContextMenu.Root bind:open {onOpenChange}>
	<!-- data-native-menu: the app's context-menu guard (plan Task 3) lets this right-click through. -->
	<ContextMenu.Trigger class="cq-context-area {klass}" data-native-menu="" data-testid={testid}>
		{@render children()}
	</ContextMenu.Trigger>
	<ContextMenu.Portal>
		<ContextMenu.Content class="cq-menu">
			<MenuItems items={current} />
		</ContextMenu.Content>
	</ContextMenu.Portal>
</ContextMenu.Root>

<style>
	:global(.cq-context-area) {
		display: contents;
	}
</style>
