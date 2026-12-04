<script lang="ts">
	import NumberField from './NumberField.svelte';

	let {
		value,
		min,
		max,
		step,
		label,
		withNumber = false,
		decimals,
		disabled = false,
		onchange,
		class: klass = '',
		'data-testid': testid
	}: {
		value: number;
		min: number;
		max: number;
		step: number;
		/** The accessible name (both the range and the number field use it). */
		label: string;
		/** Pair the slider with a NumberField for typed values. */
		withNumber?: boolean;
		decimals?: number;
		disabled?: boolean;
		onchange: (v: number) => void;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const fill = $derived(max > min ? ((Math.min(max, Math.max(min, value)) - min) / (max - min)) * 100 : 0);
</script>

<span class="cq-slider {klass}" class:disabled data-testid={testid}>
	<input
		type="range"
		{min}
		{max}
		{step}
		{value}
		{disabled}
		aria-label={label}
		style:--fill="{fill}%"
		oninput={(e) => onchange(Number(e.currentTarget.value))}
	/>
	{#if withNumber}
		<NumberField
			class="cq-slider-number"
			{value}
			{min}
			{max}
			{step}
			{decimals}
			{disabled}
			{label}
			onchange={(v) => v !== null && onchange(v)}
		/>
	{/if}
</span>

<style>
	.cq-slider {
		display: inline-flex;
		align-items: center;
		gap: 8px;
		min-width: 0;
		width: 100%;
	}
	input[type='range'] {
		flex: 1;
		min-width: 60px;
		height: var(--cq-h-control);
		margin: 0;
		background: transparent;
		appearance: none;
		cursor: default;
	}
	input[type='range']::-webkit-slider-runnable-track {
		height: 3px;
		border-radius: var(--cq-r);
		background: linear-gradient(to right, var(--cq-accent) var(--fill), var(--cq-p3) var(--fill));
	}
	input[type='range']::-webkit-slider-thumb {
		appearance: none;
		width: 11px;
		height: 11px;
		margin-top: -4px;
		border-radius: 50%;
		background: var(--cq-ink);
	}
	input[type='range']::-moz-range-track {
		height: 3px;
		border-radius: var(--cq-r);
		background: var(--cq-p3);
	}
	input[type='range']::-moz-range-progress {
		height: 3px;
		background: var(--cq-accent);
	}
	input[type='range']::-moz-range-thumb {
		width: 11px;
		height: 11px;
		border: 0;
		border-radius: 50%;
		background: var(--cq-ink);
	}
	.disabled input[type='range']::-webkit-slider-runnable-track {
		background: var(--cq-p3);
	}
	.disabled input[type='range']::-webkit-slider-thumb {
		background: var(--cq-faint);
	}
	.cq-slider :global(.cq-slider-number) {
		width: 64px;
		flex: none;
	}
</style>
