<script lang="ts">
	/**
	 * An inspector row holding one analysis parameter. When the parameter has a knowledge-base
	 * control id, the row carries it as the assistant's `data-cq-control` anchor and passes it
	 * through the explain contract (an ExplainButton, invisible until the assistant is available).
	 */
	import type { Snippet } from 'svelte';
	import KVRow from '$lib/ui/KVRow.svelte';
	import type { ExplainTarget } from '$lib/shell/explain';

	let {
		key,
		control,
		value,
		mono = false,
		children,
		'data-testid': testid
	}: {
		/** The visible label. */
		key: string;
		/** Knowledge-base control id, e.g. `video.stim_frame`; omit when the control has none. */
		control?: string;
		/** The current value, sent with an explain request. */
		value?: unknown;
		mono?: boolean;
		children: Snippet;
		'data-testid'?: string;
	} = $props();

	const explain = $derived<ExplainTarget | undefined>(
		control ? { kind: 'parameter', id: control, label: key, value } : undefined
	);
</script>

<div class="cq-param" data-cq-control={control} data-testid={testid}>
	<KVRow {key} {mono} {explain}>{@render children()}</KVRow>
</div>

<style>
	.cq-param {
		display: contents;
	}
	/* Fields fill the value column. */
	.cq-param :global(.cq-number),
	.cq-param :global(.cq-select),
	.cq-param :global(input[type='text']) {
		width: 100%;
		min-width: 0;
	}
</style>
