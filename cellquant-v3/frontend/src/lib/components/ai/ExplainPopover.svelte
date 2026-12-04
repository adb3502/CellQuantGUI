<!--
  What a setting does, from the knowledge base, for one control id. Works
  with the assistant off (the notes need no provider, consent or budget).

  Props:
    controlId    knowledge-base control id (the control's data-cq-control anchor)
    aiAvailable  show "Ask the assistant about this" (only when the assistant is usable)
    loadParams   () => Promise<KbParam[]>   (default: GET /ai/kb/parameters, cached)
    onask        (message, feature) => void (default: open the panel and send it)
-->
<script lang="ts">
	import './ai.css';
	import { askAssistant } from '$lib/ai/assistant';
	import { fmtValue } from '$lib/ai/apply';
	import { kbParams } from '$lib/ai/kb';
	import type { Feature, KbParam } from '$lib/ai/types';

	let {
		controlId,
		aiAvailable = false,
		loadParams = kbParams,
		onask = askAssistant
	}: {
		controlId: string;
		aiAvailable?: boolean;
		loadParams?: () => Promise<KbParam[]>;
		onask?: (message: string, feature: Feature) => void;
	} = $props();

	let param = $state<KbParam | null | undefined>(undefined);
	let failed = $state(false);

	$effect(() => {
		const id = controlId;
		param = undefined;
		failed = false;
		loadParams().then(
			(all) => (param = all.find((p) => p.control === id) ?? null),
			() => (failed = true)
		);
	});
</script>

<div class="explain cq-ai" role="note" aria-label="About this setting">
	{#if failed}
		<p>The notes for this setting could not be loaded.</p>
	{:else if param === undefined}
		<p>Loading…</p>
	{:else if param === null}
		<p>No notes for this control.</p>
	{:else}
		<h4>{param.label}</h4>
		<p>{param.plain}</p>
		{#if param.when_to_change}<p><strong>When to change it:</strong> {param.when_to_change}</p>{/if}
		{#if param.range}
			<p class="meta">Range: {param.range[0]} to {param.range[1]}{param.unit ? ` ${param.unit}` : ''}</p>
		{/if}
		{#if param.choices}<p class="meta">Choices: {param.choices.join(', ')}</p>{/if}
		<p class="meta">Default: {fmtValue(param.default)}</p>
		{#if aiAvailable}
			<button
				type="button"
				onclick={() => onask(`Explain the setting "${param!.label}" and whether I should change it for my experiment.`, 'explain')}
			>
				Ask the assistant about this
			</button>
		{/if}
	{/if}
</div>

<style>
	.explain {
		max-width: 340px;
		padding: var(--cq-s4) var(--cq-s5);
	}
	.explain h4 {
		margin-bottom: var(--cq-s2);
	}
	.explain p {
		margin-bottom: var(--cq-s3);
	}
	.meta {
		color: var(--cq-muted);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
</style>
