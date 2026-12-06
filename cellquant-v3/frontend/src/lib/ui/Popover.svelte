<script lang="ts">
	import type { Snippet } from 'svelte';
	import { Popover } from 'bits-ui';

	let {
		open = $bindable(false),
		trigger,
		children,
		onclose,
		label,
		class: klass = '',
		'data-testid': testid
	}: {
		open: boolean;
		/** The button's content (the queue chip, the user chip). */
		trigger: Snippet;
		children: Snippet;
		onclose?: () => void;
		label?: string;
		class?: string;
		'data-testid'?: string;
	} = $props();
</script>

<Popover.Root
	bind:open
	onOpenChange={(o) => {
		if (!o) onclose?.();
	}}
>
	<Popover.Trigger class="cq-popover-trigger {klass}" aria-label={label} data-testid={testid}>
		{@render trigger()}
	</Popover.Trigger>
	<Popover.Portal>
		<Popover.Content class="cq-popover" sideOffset={4} align="end" collisionPadding={8}>
			{@render children()}
		</Popover.Content>
	</Popover.Portal>
</Popover.Root>

<style>
	:global(.cq-popover-trigger) {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		height: var(--cq-h-control);
		padding: 0 8px;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: transparent;
		color: var(--cq-muted);
		font-size: var(--cq-fs-base);
		cursor: default;
	}
	:global(.cq-popover-trigger:hover),
	:global(.cq-popover-trigger[data-state='open']) {
		background: var(--cq-p2);
		color: var(--cq-ink);
	}
	/* Positioned, so its z-index is a real value: bits-ui copies the computed z-index onto its
	   floating wrapper, and a non-positioned element may report auto (menus must sit over dialogs). */
	:global(.cq-popover) {
		position: relative;
		z-index: var(--cq-z-menu);
		min-width: 220px;
		max-width: min(420px, calc(100vw - 16px));
		padding: 8px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-xl);
		background: var(--cq-p2);
		box-shadow: var(--cq-e1);
		color: var(--cq-ink);
		font: var(--cq-fs-base) / 1.35 var(--cq-font-ui);
		outline: none;
		animation: cq-popover-in var(--cq-dur) var(--cq-ease);
	}
	@keyframes cq-popover-in {
		from {
			opacity: 0;
			transform: scale(0.98);
		}
	}
</style>
