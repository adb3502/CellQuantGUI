<script lang="ts">
	import type { IconComponent } from './Button.svelte';

	let {
		label,
		icon,
		onclick,
		pressed,
		keys,
		disabled = false,
		size = 13,
		class: klass = '',
		'data-testid': testid
	}: {
		/** The accessible name (an icon button has no visible text). */
		label: string;
		icon: IconComponent;
		onclick: (e: MouseEvent) => void;
		/** Set for a toggle; omit for a plain action. */
		pressed?: boolean;
		/** The chord this action has, announced with the name (shown by a wrapping Tooltip). */
		keys?: string;
		disabled?: boolean;
		size?: number;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const I = $derived(icon);
</script>

<button
	type="button"
	class="cq-icon-btn {klass}"
	class:on={pressed}
	aria-label={label}
	aria-pressed={pressed === undefined ? undefined : pressed}
	aria-keyshortcuts={keys?.replace(/\bCtrl\b/g, 'Control') || undefined}
	{disabled}
	{onclick}
	data-testid={testid}
>
	<I {size} aria-hidden="true" />
</button>

<style>
	.cq-icon-btn {
		display: inline-grid;
		place-items: center;
		width: var(--cq-h-control);
		height: var(--cq-h-control);
		padding: 0;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: transparent;
		color: var(--cq-muted);
		cursor: default;
		flex: none;
		transition: background-color var(--cq-dur-fast) var(--cq-ease), color var(--cq-dur-fast) var(--cq-ease);
	}
	.cq-icon-btn:hover:not(:disabled) {
		background: var(--cq-p3);
		color: var(--cq-ink);
	}
	.cq-icon-btn.on {
		background: var(--cq-accent);
		color: var(--cq-on-accent);
	}
	.cq-icon-btn:disabled {
		color: var(--cq-faint);
	}
</style>
