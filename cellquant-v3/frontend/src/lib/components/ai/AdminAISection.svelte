<!--
  Administration → AI assistant: provider status, the switches, model,
  effort, daily budget per login, the API key, and today's usage per login.

  The key field is write-only: no endpoint returns the key, so the section
  shows only "Key configured (file / environment)", plus the last 4
  characters of a key set from this page in this session (kept in memory,
  never the whole key). The field is cleared after every submit, whatever the
  outcome. Props: api (default: the real client) for tests.
-->
<script lang="ts">
	import './ai.css';
	import { onMount } from 'svelte';
	import * as client from '$lib/ai/client';
	import { fmtUnits } from '$lib/ai/chat';
	import { ALLOWED_EFFORTS, ALLOWED_MODELS, BUDGET_MAX, BUDGET_MIN } from '$lib/ai/types';
	import type { AdminAiSettings, AdminAiState, UsageRow } from '$lib/ai/types';

	type Api = Pick<
		typeof client,
		'getAdminSettings' | 'putAdminSettings' | 'setApiKey' | 'removeApiKey' | 'getAdminUsage'
	>;
	let { api = client }: { api?: Api } = $props();

	const MODEL_LABELS: Record<string, string> = {
		'claude-opus-5-5': 'Claude Opus 5.5',
		'claude-sonnet-5-5': 'Claude Sonnet 5.5',
		'claude-fable-5-2': 'Claude Fable 5.2'
	};

	let admin = $state<AdminAiState | null>(null);
	let form = $state<AdminAiSettings | null>(null);
	let usage = $state<UsageRow[]>([]);
	let keyDraft = $state('');
	let keyTail = $state<string | null>(null);
	let message = $state('');
	let problem = $state('');
	let saving = $state(false);

	const errorText = (e: unknown) => (e instanceof Error && e.message ? e.message : 'That did not work.');

	async function load() {
		try {
			admin = await api.getAdminSettings();
			form = { ...admin.settings };
			usage = await api.getAdminUsage();
		} catch (e) {
			problem = errorText(e);
		}
	}
	onMount(() => {
		void load();
	});

	let budgetValid = $derived(
		!!form && Number.isInteger(form.daily_budget) && form.daily_budget >= BUDGET_MIN && form.daily_budget <= BUDGET_MAX
	);

	async function save(e: Event) {
		e.preventDefault();
		if (!form || !budgetValid) return;
		saving = true;
		message = problem = '';
		try {
			admin = await api.putAdminSettings({ ...form });
			form = { ...admin.settings };
			message = 'Saved.';
		} catch (err) {
			problem = errorText(err);
		} finally {
			saving = false;
		}
	}

	async function submitKey(e: Event) {
		e.preventDefault();
		const key = keyDraft.trim();
		keyDraft = ''; // never kept in the field, whatever happens next
		if (!key) return;
		message = problem = '';
		try {
			await api.setApiKey(key);
			keyTail = key.slice(-4);
			message = 'Key saved.';
			admin = await api.getAdminSettings();
		} catch (err) {
			problem = errorText(err);
		}
	}

	async function removeKey() {
		message = problem = '';
		try {
			await api.removeApiKey();
			keyTail = null;
			message = 'Key removed.';
			admin = await api.getAdminSettings();
		} catch (err) {
			problem = errorText(err);
		}
	}
</script>

<section class="ai-admin cq-ai" aria-labelledby="ai-admin-title">
	<h3 id="ai-admin-title">AI assistant</h3>
	{#if admin}
		<p class="provider">
			{#if admin.provider_label}Provider: {admin.provider_label}.{/if}
			{#if admin.reason}<!-- Red only when something is wrong: no key yet, or switched off, is routine. --><span
					class="reason"
					class:routine={!admin.key_configured || !admin.settings.enabled}>{admin.reason}</span
				>{:else}Ready.{/if}
		</p>
	{/if}

	{#if form}
		<form onsubmit={save} class="settings">
			<label><input type="checkbox" bind:checked={form.enabled} /> Assistant enabled</label>
			<label><input type="checkbox" bind:checked={form.previews_enabled} /> Allow image previews</label>
			<label>
				Model
				<select bind:value={form.model}>
					{#each ALLOWED_MODELS as m (m)}<option value={m}>{MODEL_LABELS[m] ?? m}</option>{/each}
				</select>
			</label>
			<label>
				Effort
				<select bind:value={form.effort}>
					{#each ALLOWED_EFFORTS as e (e)}<option value={e}>{e}</option>{/each}
				</select>
			</label>
			<label>
				Daily budget per login (units)
				<input
					type="number"
					min={BUDGET_MIN}
					max={BUDGET_MAX}
					step="1000"
					bind:value={form.daily_budget}
					aria-invalid={!budgetValid}
				/>
			</label>
			{#if !budgetValid}<p class="problem">The budget must be a whole number from {BUDGET_MIN} to {BUDGET_MAX}.</p>{/if}
			<button type="submit" disabled={saving || !budgetValid}>Save settings</button>
		</form>
	{/if}

	<form onsubmit={submitKey} class="key">
		<p class="key-state">
			{#if admin?.key_configured}
				Key configured ({admin.key_source === 'env' ? 'environment' : 'file'}){#if keyTail}, ending in …{keyTail}{/if}.
			{:else}
				No API key is configured.
			{/if}
		</p>
		<label>
			{admin?.key_configured ? 'Replace the API key' : 'Set the API key'}
			<input type="password" autocomplete="off" spellcheck="false" bind:value={keyDraft} placeholder="sk-ant-…" />
		</label>
		<div class="actions">
			<button type="submit" disabled={!keyDraft.trim()}>{admin?.key_configured ? 'Replace' : 'Set'}</button>
			{#if admin?.key_configured && admin.key_source === 'file'}
				<button type="button" onclick={removeKey}>Remove</button>
			{/if}
		</div>
	</form>

	<div role="status" aria-live="polite">
		{#if message}<p>{message}</p>{/if}
		{#if problem}<p class="problem">{problem}</p>{/if}
	</div>

	<table class="usage">
		<caption>Today's usage per login</caption>
		<thead><tr><th scope="col">Login</th><th scope="col" class="num">Units</th><th scope="col" class="num">Requests</th></tr></thead>
		<tbody>
			{#each usage as u (u.username)}
				<tr><td>{u.username}</td><td class="num">{fmtUnits(u.units)}</td><td class="num">{u.requests}</td></tr>
			{:else}
				<tr><td colspan="3">No use today.</td></tr>
			{/each}
		</tbody>
	</table>
</section>

<style>
	.ai-admin {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s5);
		padding: var(--cq-s5) var(--cq-s6);
		overflow: auto;
		min-height: 0;
	}
	.ai-admin h3 {
		margin: 0;
	}
	.provider {
		color: var(--cq-muted);
	}
	.settings,
	.key {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s3);
		max-width: 460px;
	}
	.settings label,
	.key label {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		color: var(--cq-muted);
	}
	.settings label > select,
	.settings label > input[type='number'],
	.key label > input {
		margin-left: auto;
		width: 220px;
	}
	.settings > button,
	.actions {
		align-self: flex-start;
	}
	.actions {
		display: flex;
		gap: var(--cq-s3);
	}
	.usage {
		max-width: 460px;
	}
	.reason.routine {
		color: var(--cq-ink);
	}
	.usage .num {
		text-align: right;
		font-variant-numeric: tabular-nums;
	}
	.usage caption {
		text-align: left;
		padding-bottom: var(--cq-s2);
		color: var(--cq-muted);
		font-weight: 600;
	}
</style>
