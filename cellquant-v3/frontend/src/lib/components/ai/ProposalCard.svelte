<!--
  One suggestion from the assistant: the exact change, Apply / Dismiss.

  Props:
    proposal  the engine's Proposal (all of its strings are shown as text)
    deps      the apply flow's dependencies (default: the app's)
    onresult  called with the ApplyResult, or 'dismissed'
  Nothing changes until Apply, and then only after /apply agreed (lib/ai/apply.ts).
-->
<script lang="ts">
	import { applyDeps } from '$lib/ai/assistant';
	import { applyProposalFlow, dismissProposal, fmtValue, type ApplyDeps, type ApplyResult } from '$lib/ai/apply';
	import type { Proposal } from '$lib/ai/types';

	let {
		proposal,
		deps = applyDeps,
		onresult
	}: { proposal: Proposal; deps?: ApplyDeps; onresult?: (r: ApplyResult | 'dismissed') => void } = $props();

	type Phase = 'open' | 'working' | 'stale' | 'applied' | 'dismissed' | 'problem';
	let phase = $state<Phase>('open');
	let message = $state('');
	let staleIds = $state<string[]>([]);

	const applyLabel = $derived(
		proposal.kind === 'navigate'
			? 'Take me there'
			: proposal.kind === 'run'
				? 'Run'
				: proposal.kind === 'export'
					? 'Export'
					: 'Apply'
	);

	function labelOf(paramId: string): string {
		return proposal.changes?.find((c) => c.param_id === paramId)?.label ?? paramId;
	}

	async function apply(force = false) {
		phase = 'working';
		message = '';
		const r = await applyProposalFlow(proposal, deps, force);
		if (r.state === 'applied') phase = 'applied';
		else if (r.state === 'stale') {
			phase = 'stale';
			staleIds = r.stale;
			message = r.message;
		} else {
			phase = 'problem';
			message = r.message;
		}
		onresult?.(r);
	}

	async function dismiss() {
		phase = 'dismissed';
		await dismissProposal(proposal, deps);
		onresult?.('dismissed');
	}

	const ROLE = { nuclear: 'Nuclear', whole_cell: 'Whole cell', marker: 'Marker' } as Record<string, string>;
	const role = (r: string | null) => (r ? (ROLE[r] ?? r) : 'empty');
</script>

<article class="proposal" aria-label="Suggestion: {proposal.title}">
	<h4 class="title">{proposal.title}</h4>
	{#if proposal.reason}<p class="reason">{proposal.reason}</p>{/if}

	{#if proposal.kind === 'settings' && proposal.changes}
		<ul class="changes">
			{#each proposal.changes as c (c.param_id + (c.condition ?? ''))}
				<li>
					<span class="label">{c.label}{#if c.condition} ({c.condition}){/if}:</span>
					<span class="from">{fmtValue(c.from_value)}</span> →
					<span class="to">{fmtValue(c.to_value)}</span>{#if c.unit}&nbsp;{c.unit}{/if}
				</li>
			{/each}
		</ul>
	{:else if proposal.kind === 'channel_roles' && proposal.channel_roles}
		<table class="roles">
			<thead><tr><th scope="col">Channel</th><th scope="col">Role</th><th scope="col">Name</th><th scope="col">Seg</th><th scope="col">Quant</th><th scope="col">Mito</th></tr></thead>
			<tbody>
				{#each proposal.channel_roles as r (r.suffix)}
					<tr>
						<td>{r.suffix}</td>
						<td>{role(r.from.role)} → {role(r.to.role)}</td>
						<td>{fmtValue(r.from.name)} → {fmtValue(r.to.name)}</td>
						<td>{fmtValue(r.from.useForSegmentation)} → {fmtValue(r.to.useForSegmentation)}</td>
						<td>{fmtValue(r.from.quantify)} → {fmtValue(r.to.quantify)}</td>
						<td>{fmtValue(r.from.isMitochondrial)} → {fmtValue(r.to.isMitochondrial)}</td>
					</tr>
				{/each}
			</tbody>
		</table>
	{:else if proposal.kind === 'run' && proposal.run}
		<p class="detail">{proposal.run.image_sets} image sets.</p>
		{#each proposal.run.notes as n (n)}<p class="note">{n}</p>{/each}
	{/if}

	<div class="status" role="status" aria-live="polite">
		{#if phase === 'applied'}Done.{:else if phase === 'dismissed'}Dismissed.{:else if phase === 'working'}Checking…{/if}
		{#if phase === 'stale'}
			<p>{message}</p>
			<ul>{#each staleIds as id (id)}<li>{labelOf(id)}</li>{/each}</ul>
		{:else if phase === 'problem'}<p class="problem">{message}</p>{/if}
	</div>

	{#if phase === 'open' || phase === 'problem'}
		<div class="actions">
			<button type="button" class="primary" onclick={() => apply(false)}>{applyLabel}</button>
			<button type="button" onclick={dismiss}>Dismiss</button>
		</div>
	{:else if phase === 'stale'}
		<div class="actions">
			<button type="button" class="primary" onclick={() => apply(true)}>Apply anyway</button>
			<button type="button" onclick={dismiss}>Dismiss</button>
		</div>
	{/if}
</article>

<style>
	.proposal {
		border: 1px solid var(--border, #ccc);
		border-radius: 6px;
		padding: 8px 10px;
		margin: 6px 0;
		background: var(--bg-card, transparent);
	}
	.title {
		margin: 0 0 4px;
		font-size: 0.95em;
		overflow-wrap: anywhere;
	}
	.reason,
	.detail,
	.note {
		margin: 0 0 4px;
		overflow-wrap: anywhere;
	}
	.changes {
		margin: 0 0 6px 1em;
		padding: 0;
	}
	.roles {
		border-collapse: collapse;
		font-size: 0.85em;
		margin-bottom: 6px;
	}
	.roles th,
	.roles td {
		border: 1px solid var(--border, #ccc);
		padding: 2px 4px;
		text-align: left;
	}
	.problem {
		color: var(--danger, #b00020);
	}
	.actions {
		display: flex;
		gap: 6px;
	}
</style>
