<script lang="ts">
	// The items of a dropdown or context menu (bits-ui shares its item parts between the two).
	import { DropdownMenu } from 'bits-ui';
	import { Check, ChevronRight } from 'lucide-svelte';
	import Kbd from './Kbd.svelte';
	import Self from './MenuItems.svelte';
	import type { MenuItem } from './menu';

	let { items }: { items: MenuItem[] } = $props();
</script>

{#each items as item, i (i)}
	{#if item.kind === 'separator'}
		<!-- bits-ui marks a menu separator role="group"; it is a separator. -->
		<DropdownMenu.Separator>
			{#snippet child({ props })}<div {...props} role="separator" class="cq-menu-sep"></div>{/snippet}
		</DropdownMenu.Separator>
	{:else if item.kind === 'submenu'}
		<DropdownMenu.Sub>
			<DropdownMenu.SubTrigger class="cq-menu-item">
				<span class="cq-menu-check"></span>
				<span class="label">{item.label}</span>
				<ChevronRight size={12} aria-hidden="true" class="cq-menu-chevron" />
			</DropdownMenu.SubTrigger>
			<DropdownMenu.SubContent class="cq-menu" sideOffset={2}>
				<Self items={item.items} />
			</DropdownMenu.SubContent>
		</DropdownMenu.Sub>
	{:else if item.checked !== undefined}
		<DropdownMenu.CheckboxItem class="cq-menu-item" checked={item.checked} disabled={item.disabled} onSelect={item.run}>
			<span class="cq-menu-check">{#if item.checked}<Check size={12} aria-hidden="true" />{/if}</span>
			<span class="label">{item.label}</span>
			{#if item.keys}<Kbd keys={item.keys} class="cq-menu-keys" />{/if}
		</DropdownMenu.CheckboxItem>
	{:else}
		<DropdownMenu.Item class="cq-menu-item" disabled={item.disabled} onSelect={item.run}>
			<span class="cq-menu-check"></span>
			<span class="label">{item.label}</span>
			{#if item.keys}<Kbd keys={item.keys} class="cq-menu-keys" />{/if}
		</DropdownMenu.Item>
	{/if}
{/each}

<style>
	/* Shared by Menu, ContextMenu and the menu bar (Task 24). */
	/* Positioned, so its z-index is a real value: bits-ui copies the computed z-index onto its
	   floating wrapper, and a non-positioned element may report auto (menus must sit over dialogs). */
	:global(.cq-menu) {
		position: relative;
		z-index: var(--cq-z-menu);
		min-width: 180px;
		max-height: calc(100vh - 16px);
		overflow: auto;
		padding: 4px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-xl);
		background: var(--cq-p2);
		box-shadow: var(--cq-e1);
		color: var(--cq-ink);
		font: var(--cq-fs-base) / 1.35 var(--cq-font-ui);
		user-select: none;
		cursor: default;
		outline: none;
		animation: cq-menu-in var(--cq-dur) var(--cq-ease);
	}
	@keyframes cq-menu-in {
		from {
			opacity: 0;
			transform: scale(0.98);
		}
	}
	:global(.cq-menu-item) {
		display: flex;
		align-items: center;
		gap: 6px;
		height: 24px;
		padding: 0 8px 0 4px;
		border-radius: var(--cq-r-sm);
		outline: none;
		white-space: nowrap;
	}
	:global(.cq-menu-item[data-highlighted]) {
		background: var(--cq-sel-soft);
	}
	:global(.cq-menu-item[data-disabled]) {
		color: var(--cq-faint);
	}
	:global(.cq-menu-item .label) {
		flex: 1;
	}
	:global(.cq-menu-check) {
		display: inline-grid;
		place-items: center;
		width: 14px;
		flex: none;
		color: var(--cq-accent);
	}
	:global(.cq-menu-keys) {
		margin-left: 16px;
	}
	:global(.cq-menu-chevron) {
		margin-left: 16px;
		color: var(--cq-muted);
	}
	:global(.cq-menu-sep) {
		height: 1px;
		margin: 4px 6px;
		background: var(--cq-line);
	}
</style>
