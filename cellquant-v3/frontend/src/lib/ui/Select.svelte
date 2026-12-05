<script lang="ts">
	let {
		value,
		options,
		id,
		label,
		disabled = false,
		onchange,
		class: klass = '',
		'data-testid': testid
	}: {
		value: string;
		options: { value: string; label: string; disabled?: boolean }[];
		id?: string;
		/** The accessible name. */
		label: string;
		disabled?: boolean;
		onchange: (v: string) => void;
		class?: string;
		'data-testid'?: string;
	} = $props();
</script>

<!-- Native, so the open list is the Windows one; color-scheme makes it dark (spec §19 #10). -->
<select
	{id}
	class="cq-select {klass}"
	style:color-scheme="dark"
	aria-label={label}
	{disabled}
	{value}
	data-testid={testid}
	onchange={(e) => onchange(e.currentTarget.value)}
>
	{#each options as o (o.value)}
		<option value={o.value} disabled={o.disabled} selected={o.value === value}>{o.label}</option>
	{/each}
</select>

<style>
	.cq-select {
		height: var(--cq-h-control);
		padding: 0 20px 0 7px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
		background-color: var(--cq-p0);
		color: var(--cq-ink);
		font-size: var(--cq-fs-base);
		cursor: default;
		min-width: 0;
		max-width: 100%;
		appearance: none;
		/* A chevron drawn with two gradients: no image, no URL. */
		background-image:
			linear-gradient(45deg, transparent 50%, var(--cq-muted) 50%),
			linear-gradient(135deg, var(--cq-muted) 50%, transparent 50%);
		background-position:
			calc(100% - 10px) 50%,
			calc(100% - 6px) 50%;
		background-size: 4px 4px;
		background-repeat: no-repeat;
	}
	.cq-select:hover:not(:disabled) {
		border-color: var(--cq-palette-line);
	}
	.cq-select:disabled {
		color: var(--cq-faint);
		background-color: transparent;
	}
	option {
		background: var(--cq-p1);
		color: var(--cq-ink);
	}
</style>
