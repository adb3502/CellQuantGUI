<script lang="ts" module>
	import type { Icon } from 'lucide-svelte';
	/** A lucide icon component. */
	export type IconComponent = typeof Icon;
</script>

<script lang="ts">
	import type { Snippet } from 'svelte';
	import type { HTMLButtonAttributes } from 'svelte/elements';
	import Kbd from './Kbd.svelte';

	let {
		variant = 'default',
		keys,
		icon,
		disabled = false,
		title,
		type = 'button',
		onclick,
		children,
		class: klass = '',
		'data-testid': testid,
		...rest
	}: {
		variant?: 'default' | 'primary' | 'ghost' | 'danger';
		/** A chord shown inside the button, e.g. 'Ctrl+R'. */
		keys?: string;
		icon?: IconComponent;
		disabled?: boolean;
		title?: string;
		type?: 'button' | 'submit' | 'reset';
		onclick?: (e: MouseEvent) => void;
		children?: Snippet;
		class?: string;
		'data-testid'?: string;
	} & Omit<HTMLButtonAttributes, 'type' | 'class' | 'onclick' | 'children' | 'disabled' | 'title'> = $props();
</script>

<button
	{...rest}
	{type}
	{disabled}
	{title}
	{onclick}
	class="cq-btn {variant} {klass}"
	data-testid={testid}
>
	{#if icon}{@const I = icon}<I size={12} aria-hidden="true" />{/if}
	{#if children}<span class="label">{@render children()}</span>{/if}
	{#if keys}<Kbd {keys} class="keys" />{/if}
</button>

<style>
	.cq-btn {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: var(--cq-h-control);
		padding: 0 8px;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p3);
		color: var(--cq-ink);
		font-size: var(--cq-fs-base);
		white-space: nowrap;
		cursor: default;
		user-select: none;
		flex: none;
		transition: background-color var(--cq-dur-fast) var(--cq-ease), color var(--cq-dur-fast) var(--cq-ease);
	}
	.cq-btn:hover:not(:disabled) {
		background: color-mix(in srgb, var(--cq-p3), var(--cq-ink) 8%);
	}
	.cq-btn:active:not(:disabled) {
		background: var(--cq-p2);
	}

	.primary {
		background: var(--cq-accent);
		color: var(--cq-on-accent);
		font-weight: 600;
	}
	.primary:hover:not(:disabled) {
		background: color-mix(in srgb, var(--cq-accent), var(--cq-ink) 14%);
	}
	.primary:active:not(:disabled) {
		background: color-mix(in srgb, var(--cq-accent), var(--cq-on-accent) 12%);
	}
	/* Keys on the accent read in the button's own ink. */
	.primary :global(.keys .cq-kbd) {
		background: color-mix(in srgb, var(--cq-on-accent) 14%, transparent);
		color: var(--cq-on-accent);
	}

	.ghost {
		background: transparent;
		color: var(--cq-muted);
	}
	.ghost:hover:not(:disabled) {
		background: var(--cq-p2);
		color: var(--cq-ink);
	}

	.danger {
		background: var(--cq-bad-soft);
		color: var(--cq-bad);
	}
	.danger:hover:not(:disabled) {
		background: color-mix(in srgb, var(--cq-bad) 26%, transparent);
	}

	.cq-btn:disabled {
		color: var(--cq-faint);
	}
	.primary:disabled {
		background: var(--cq-p3);
		font-weight: 400;
	}

	.label {
		display: inline-flex;
		align-items: center;
		gap: 5px;
	}
	.cq-btn :global(.keys) {
		margin-left: 2px;
	}
</style>
