<script lang="ts">
	/**
	 * Video results on the Results page: response metrics by condition and
	 * by recording, and the population mean trace.
	 *
	 * Renders nothing when the session has no video results, so image-only
	 * experiments see the Results page exactly as before.
	 */
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { Film } from 'lucide-svelte';
	import {
		getVideoPerVideo, getVideoPerCondition,
		type PerVideoRow, type PerConditionRow
	} from '$lib/api/client';
	import { sessionId } from '$lib/stores/session';
	import { videoFocus } from '$lib/stores/video';
	import ResponseStatsTable from './ResponseStatsTable.svelte';
	import MeanTraceChart from './MeanTraceChart.svelte';
	import VideoExportButtons from './VideoExportButtons.svelte';

	let rows = $state<PerVideoRow[]>([]);
	let conds = $state<PerConditionRow[]>([]);
	let loaded = $state(false);
	let groupBy = $state<'condition' | 'recording'>('condition');
	// Mean trace target: a condition, optionally narrowed to one recording.
	let traceCond = $state('');
	let traceVideo = $state('');

	onMount(async () => {
		if (!$sessionId) return;
		try {
			const [v, c] = await Promise.all([getVideoPerVideo($sessionId), getVideoPerCondition($sessionId)]);
			rows = v.videos;
			conds = c.conditions;
			traceCond = conds[0]?.condition ?? '';
		} catch {
			rows = [];
		}
		loaded = true;
	});

	let totalCells = $derived(rows.reduce((s, r) => s + r.n_cells, 0));
	let totalResponders = $derived(rows.reduce((s, r) => s + r.n_responders, 0));
	let videosOfCond = $derived(rows.filter((r) => r.condition === traceCond));

	function open(r: PerVideoRow) {
		videoFocus.set({ condition: r.condition, baseName: r.image_set });
		goto('/video');
	}

	let tableRows = $derived(
		groupBy === 'condition'
			? conds.map((c) => ({ label: c.condition, sub: `${c.n_videos} recording${c.n_videos === 1 ? '' : 's'}`, stats: c }))
			: rows.map((r) => ({ label: r.image_set, sub: r.condition, stats: r, onOpen: () => open(r) }))
	);
</script>

{#if loaded && rows.length > 0}
	<section class="panel video-results">
		<h2 class="section-header">
			<Film size={14} /> Video results
			<span class="sub font-ui">
				{rows.length} recordings · {totalCells.toLocaleString()} cells ·
				{totalResponders.toLocaleString()} responding
			</span>
		</h2>

		<div class="toolbar font-ui">
			<span class="style-toggle">
				<button class="style-btn" class:active={groupBy === 'condition'} onclick={() => (groupBy = 'condition')}>By condition</button>
				<button class="style-btn" class:active={groupBy === 'recording'} onclick={() => (groupBy = 'recording')}>By recording</button>
			</span>
		</div>
		<div class="toolbar">
			<VideoExportButtons sessionId={$sessionId!} />
		</div>

		<ResponseStatsTable rows={tableRows} />

		<h3 class="sub-header font-ui">Mean response</h3>
		<div class="toolbar font-ui">
			<label class="label" for="mt-cond">Condition</label>
			<select id="mt-cond" class="field-input" bind:value={traceCond} onchange={() => (traceVideo = '')}>
				{#each conds as c}<option value={c.condition}>{c.condition}</option>{/each}
			</select>
			<label class="label" for="mt-vid">Recording</label>
			<select id="mt-vid" class="field-input" bind:value={traceVideo}>
				<option value="">All recordings (pooled)</option>
				{#each videosOfCond as v}<option value={v.image_set}>{v.image_set}</option>{/each}
			</select>
		</div>
		{#if traceCond}
			<MeanTraceChart sessionId={$sessionId!} condition={traceCond} baseName={traceVideo || null} />
		{/if}
	</section>
{/if}

<style>
	.video-results {
		margin-bottom: 24px;
	}
	.sub {
		font-size: 12px;
		font-weight: 400;
		color: var(--text-muted);
		margin-left: 8px;
		text-transform: none;
		letter-spacing: 0;
	}
	.toolbar {
		display: flex;
		align-items: center;
		gap: 8px;
		margin-bottom: 12px;
		font-size: 12px;
	}
	.label {
		color: var(--text-muted);
	}
	.sub-header {
		font-size: 13px;
		font-weight: 600;
		margin: 20px 0 8px;
	}
	.field-input {
		font-size: 12px;
		padding: 4px 8px;
		border: 1px solid var(--border);
		border-radius: var(--radius-md);
		background: var(--bg-elevated);
		color: var(--text);
		max-width: 320px;
	}
	.style-toggle {
		display: inline-flex;
		border: 1px solid var(--border);
		border-radius: var(--radius-md);
		overflow: hidden;
	}
	.style-btn {
		background: var(--bg-elevated);
		border: none;
		padding: 6px 12px;
		font-size: 12px;
		color: var(--text-muted);
		cursor: pointer;
	}
	.style-btn.active {
		background: var(--accent);
		color: #fff;
	}
</style>
