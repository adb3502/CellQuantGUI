<script lang="ts">
	// A 21 px text input in the Studio Panels style (the kit has none of its own yet).
	import type { HTMLInputAttributes } from 'svelte/elements';

	let {
		value,
		label,
		placeholder,
		disabled = false,
		id,
		type = 'text',
		autocomplete = 'off',
		mono = false,
		oninput,
		onchange,
		onkeydown,
		'data-testid': testid
	}: {
		value: string;
		/** The accessible name when no visible <label for> points here. */
		label?: string;
		placeholder?: string;
		disabled?: boolean;
		id?: string;
		type?: 'text' | 'password' | 'email' | 'search' | 'date';
		autocomplete?: HTMLInputAttributes['autocomplete'];
		mono?: boolean;
		oninput?: (v: string) => void;
		onchange?: (v: string) => void;
		onkeydown?: (e: KeyboardEvent) => void;
		'data-testid'?: string;
	} = $props();
</script>

<input
	class="cq-text"
	class:mono
	{id}
	{type}
	{placeholder}
	{disabled}
	{autocomplete}
	spellcheck="false"
	aria-label={label}
	{value}
	data-testid={testid}
	oninput={(e) => oninput?.(e.currentTarget.value)}
	onchange={(e) => onchange?.(e.currentTarget.value)}
	{onkeydown}
/>

<style>
	.cq-text {
		height: var(--cq-h-control);
		min-width: 0;
		padding: 0 7px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
		background: var(--cq-p0);
		color: var(--cq-ink);
		font-size: var(--cq-fs-base);
		color-scheme: dark;
	}
	.cq-text::placeholder {
		color: var(--cq-faint-aa);
	}
	.cq-text:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: 1px;
	}
	.cq-text:disabled {
		color: var(--cq-faint);
	}
	.mono {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
</style>
