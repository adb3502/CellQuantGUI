<script lang="ts">
	import type { Snippet } from 'svelte';
	import { DropdownMenu } from 'bits-ui';
	import { ChevronDown } from 'lucide-svelte';
	import MenuItems from './MenuItems.svelte';
	import { tidySeparators, type MenuItem } from './menu';

	let {
		items,
		trigger,
		label,
		class: klass = '',
		'data-testid': testid
	}: {
		items: MenuItem[];
		/** The button's content, e.g. "Mask" or "More". */
		trigger: Snippet;
		/** An accessible name when the trigger content is not text. */
		label?: string;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const tidy = $derived(tidySeparators(items));
</script>

<DropdownMenu.Root>
	<DropdownMenu.Trigger class="cq-menu-trigger {klass}" aria-label={label} data-testid={testid}>
		{@render trigger()}
		<ChevronDown size={11} aria-hidden="true" />
	</DropdownMenu.Trigger>
	<DropdownMenu.Portal>
		<DropdownMenu.Content class="cq-menu" sideOffset={4} align="start">
			<MenuItems items={tidy} />
		</DropdownMenu.Content>
	</DropdownMenu.Portal>
</DropdownMenu.Root>

<style>
	:global(.cq-menu-trigger) {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: var(--cq-h-control);
		padding: 0 6px 0 8px;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p3);
		color: var(--cq-ink);
		font-size: var(--cq-fs-base);
		white-space: nowrap;
		cursor: default;
	}
	:global(.cq-menu-trigger:hover),
	:global(.cq-menu-trigger[data-state='open']) {
		background: color-mix(in srgb, var(--cq-p3), var(--cq-ink) 8%);
	}
</style>
