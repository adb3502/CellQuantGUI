<script lang="ts">
	import type { Snippet } from 'svelte';

	let {
		checked,
		label,
		disabled = false,
		onchange,
		class: klass = '',
		'data-testid': testid
	}: {
		checked: boolean;
		label: string | Snippet;
		disabled?: boolean;
		onchange: (v: boolean) => void;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const uid = $props.id();
</script>

<span class="cq-switch-row {klass}" class:disabled data-testid={testid}>
	<button
		type="button"
		role="switch"
		class="cq-switch"
		aria-checked={checked}
		aria-labelledby="{uid}-label"
		{disabled}
		onclick={() => onchange(!checked)}
	>
		<span class="thumb"></span>
	</button>
	<!-- Clicking the text toggles too, as with a native label. -->
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
	<span class="cq-switch-label" id="{uid}-label" onclick={() => !disabled && onchange(!checked)}>
		{#if typeof label === 'string'}{label}{:else}{@render label()}{/if}
	</span>
</span>

<style>
	.cq-switch-row {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		height: var(--cq-h-control);
		user-select: none;
		cursor: default;
		white-space: nowrap;
	}
	.cq-switch {
		position: relative;
		width: 24px;
		height: 14px;
		padding: 0;
		border: 0;
		border-radius: var(--cq-r);
		background: var(--cq-p3);
		cursor: default;
		flex: none;
		transition: background-color var(--cq-dur-fast) var(--cq-ease);
	}
	.thumb {
		position: absolute;
		top: 2px;
		left: 2px;
		width: 10px;
		height: 10px;
		border-radius: 2px; /* inside the 3px track */
		background: var(--cq-muted);
		transition: transform var(--cq-dur-fast) var(--cq-ease), background-color var(--cq-dur-fast) var(--cq-ease);
	}
	.cq-switch[aria-checked='true'] {
		background: var(--cq-accent);
	}
	.cq-switch[aria-checked='true'] .thumb {
		transform: translateX(10px);
		background: var(--cq-on-accent);
	}
	.cq-switch:disabled {
		background: var(--cq-p2);
	}
	.cq-switch:disabled .thumb {
		background: var(--cq-faint);
	}
	.disabled .cq-switch-label {
		color: var(--cq-faint);
	}
</style>
