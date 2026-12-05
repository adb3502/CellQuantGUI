<script lang="ts">
	import { formatNumber, parseNumber, stepValue } from './number';
	import ExplainButton from './ExplainButton.svelte';
	import type { ExplainTarget } from './seams';

	let {
		value,
		min,
		max,
		step = 1,
		decimals,
		unit,
		placeholder,
		allowEmpty = false,
		disabled = false,
		id,
		label,
		explain,
		onchange,
		class: klass = '',
		'data-testid': testid
	}: {
		value: number | null;
		min?: number;
		max?: number;
		step?: number;
		decimals?: number;
		unit?: string;
		placeholder?: string;
		allowEmpty?: boolean;
		disabled?: boolean;
		id?: string;
		/** The accessible name when no visible <label for> points at this field. */
		label?: string;
		explain?: ExplainTarget;
		/** Called only with a valid, committed value: never while typing, never for invalid text. */
		onchange: (v: number | null) => void;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const uid = $props.id();
	const inputId = $derived(id ?? `${uid}-input`);
	const errorId = `${uid}-error`;

	let text = $state('');
	let error = $state<string | null>(null);
	let editing = $state(false);

	// Show the value from outside whenever the person is not mid-edit.
	$effect.pre(() => {
		const shown = formatNumber(value, decimals);
		if (!editing) text = shown;
	});

	const range = $derived({ min, max, allowEmpty });

	function rounded(v: number | null): number | null {
		if (v === null || decimals === undefined) return v;
		let r = Number(v.toFixed(decimals));
		if (min !== undefined) r = Math.max(min, r);
		if (max !== undefined) r = Math.min(max, r);
		return r;
	}

	function revert() {
		text = formatNumber(value, decimals);
		error = null;
		editing = false;
	}

	function commit() {
		const parsed = parseNumber(text, range);
		if (!parsed.ok) {
			error = parsed.message;
			return;
		}
		error = null;
		editing = false;
		// Send exactly what the field shows: 0.456 with decimals=2 is 0.46, not 0.456.
		const next = rounded(parsed.value);
		text = formatNumber(next, decimals);
		if (next !== value) onchange(next);
	}

	function onkeydown(e: KeyboardEvent) {
		if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
			e.preventDefault();
			const parsed = parseNumber(text, { allowEmpty: true });
			const from =
				parsed.ok && parsed.value !== null
					? parsed.value
					: value !== null && Number.isFinite(value)
						? value
						: (min ?? 0);
			const next = rounded(stepValue(from, e.key === 'ArrowUp' ? 1 : -1, step, e.shiftKey, range)) as number;
			text = formatNumber(next, decimals);
			error = null;
			editing = false;
			if (next !== value) onchange(next);
		} else if (e.key === 'Enter') {
			e.preventDefault();
			commit();
		} else if (e.key === 'Escape') {
			// Only swallow Esc when there is something to revert; otherwise it closes the dialog around us.
			if (editing || error) {
				e.preventDefault();
				e.stopPropagation();
			}
			revert();
		}
	}
</script>

<span class="cq-number {klass}" class:invalid={error} class:disabled data-testid={testid}>
	<span class="cq-number-box">
		<input
			id={inputId}
			type="text"
			inputmode="decimal"
			autocomplete="off"
			spellcheck="false"
			{placeholder}
			{disabled}
			role="spinbutton"
			aria-valuenow={value !== null && Number.isFinite(value) ? value : undefined}
			aria-valuemin={min}
			aria-valuemax={max}
			aria-label={label}
			aria-invalid={error ? 'true' : 'false'}
			aria-describedby={error ? errorId : undefined}
			value={text}
			oninput={(e) => {
				text = e.currentTarget.value;
				editing = true;
			}}
			onblur={() => {
				if (editing) commit();
			}}
			{onkeydown}
		/>
		{#if unit}<span class="unit" aria-hidden="true">{unit}</span>{/if}
	</span>
	{#if explain}<ExplainButton target={explain} />{/if}
	{#if error}<span class="cq-number-error" id={errorId}>{error}</span>{/if}
</span>

<style>
	.cq-number {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		min-width: 0;
		position: relative;
	}
	.cq-number-box {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		height: var(--cq-h-control);
		padding: 0 7px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
		background: var(--cq-p0);
		min-width: 0;
		width: 100%;
	}
	.cq-number-box:hover {
		border-color: var(--cq-palette-line);
	}
	.disabled .cq-number-box:hover {
		border-color: var(--cq-line);
	}
	/* The ring sits on the box, not the bare input inside it. */
	.cq-number-box:focus-within {
		outline: 2px solid var(--cq-sel);
		outline-offset: 1px;
	}
	.invalid .cq-number-box {
		border-color: var(--cq-bad);
	}
	input {
		width: 100%;
		min-width: 3ch;
		height: 100%;
		padding: 0;
		border: 0;
		outline: 0;
		background: transparent;
		color: var(--cq-ink);
		font: var(--cq-fs-mono) / 1 var(--cq-font-mono);
		text-align: right;
	}
	input::placeholder {
		color: var(--cq-faint-aa);
		font-family: var(--cq-font-ui);
	}
	.unit {
		color: var(--cq-muted);
		user-select: none;
	}
	.disabled .cq-number-box {
		background: transparent;
	}
	.disabled input {
		color: var(--cq-faint);
	}
	.cq-number-error {
		color: var(--cq-bad);
		font-size: var(--cq-fs-xs);
		white-space: nowrap;
	}
</style>
