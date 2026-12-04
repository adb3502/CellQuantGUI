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
</script>

<label class="cq-check {klass}" class:disabled data-testid={testid}>
	<input type="checkbox" {checked} {disabled} onchange={(e) => onchange(e.currentTarget.checked)} />
	<span class="cq-check-label">
		{#if typeof label === 'string'}{label}{:else}{@render label()}{/if}
	</span>
</label>

<style>
	.cq-check {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		height: var(--cq-h-control);
		color: var(--cq-ink);
		user-select: none;
		cursor: default;
		white-space: nowrap;
	}
	input {
		width: 13px;
		height: 13px;
		margin: 0;
		accent-color: var(--cq-accent);
		color-scheme: dark;
		cursor: default;
	}
	.cq-check:not(.disabled):hover input {
		outline: 1px solid var(--cq-palette-line);
		outline-offset: 1px;
	}
	.disabled {
		color: var(--cq-faint);
	}
</style>
