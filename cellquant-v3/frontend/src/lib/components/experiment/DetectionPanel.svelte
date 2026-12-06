<script lang="ts">
	/** Setup's Detection panel: what the scan found, and each condition's active sets and TIFFs. */
	import Panel from '$lib/ui/Panel.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import KVRow from '$lib/ui/KVRow.svelte';
	import type { ChannelRole, ConditionInfo, DetectionResult } from '$api/types';

	let {
		conditions,
		detection,
		channels,
		excludedConditions,
		excludedTiffs,
		activeSets,
		totalSets,
		activeTiffs,
		totalTiffs,
		output
	}: {
		conditions: ConditionInfo[];
		detection: DetectionResult | null;
		channels: ChannelRole[];
		excludedConditions: ReadonlySet<string>;
		excludedTiffs: ReadonlySet<string>;
		activeSets: number;
		totalSets: number;
		activeTiffs: number;
		totalTiffs: number;
		output: string | null;
	} = $props();

	const excludedCh = $derived(new Set(channels.filter((c) => c.excluded).map((c) => c.suffix)));
	const activeChannels = $derived(channels.filter((c) => !c.excluded).length);
	const dataType = $derived(
		detection?.data_type === 'timelapse' ? 'Time-lapse' : detection?.data_type === 'zstack' ? 'Z-stack' : detection ? 'Images' : '—'
	);

	const perCondition = $derived(
		conditions.map((c) => {
			const out = excludedConditions.has(c.name);
			let sets = 0;
			let tiffs = 0;
			for (const s of c.image_sets) {
				const n = out
					? 0
					: Object.keys(s.channels).filter((ch) => !excludedCh.has(ch) && !excludedTiffs.has(`${c.name}/${s.base_name}/${ch}`)).length;
				tiffs += n;
				if (n > 0) sets++;
			}
			const total = c.n_image_sets * channels.length;
			return { name: c.name, sets, n: c.n_image_sets, tiffs, total, status: out ? 'Excluded' : tiffs < total ? 'Partial' : '' }; // the rule (all present) says nothing
		})
	);
</script>

<Panel id="detection" title="Detection" size={250} min={110} collapsible data-testid="setup-detection">
	<div class="cq-scroll">
		<KeyValue>
			<KVRow key="Conditions" mono>{conditions.length - excludedConditions.size}/{conditions.length}</KVRow>
			<KVRow key="Total" mono data-testid="setup-total">{activeSets}/{totalSets}</KVRow>
			<KVRow key="TIFFs" mono>{activeTiffs}/{totalTiffs}</KVRow>
			<KVRow key="Channels" mono>{activeChannels}/{channels.length}</KVRow>
			<KVRow key="Missing" mono><span class:ok={!detection?.n_incomplete} class:bad={!!detection?.n_incomplete}>{detection?.n_incomplete ?? 0}</span></KVRow>
			<KVRow key="Data">{dataType}{#if detection?.n_frames_typical && detection.n_frames_typical > 1}, {detection.n_frames_typical} frames{/if}</KVRow>
			<!-- The whole path, cut at its start: the folder name at its end is the part that tells outputs apart. -->
			<KVRow key="Output" mono
				>{#if output}<span class="path-start" title={output} data-testid="setup-output"><bdi>{output}</bdi></span>{:else}—{/if}</KVRow
			>
		</KeyValue>
		<table class="cq-table per-condition" aria-label="Image sets per condition">
			<thead>
				<tr><th>Condition</th><th class="n">Sets</th><th class="n">TIFFs</th><th>Status</th></tr>
			</thead>
			<tbody>
				{#each perCondition as r (r.name)}
					<tr class:muted={r.status === 'Excluded'}>
						<td>{r.name}</td>
						<td class="n">{r.sets}/{r.n}</td>
						<td class="n">{r.tiffs}/{r.total}</td>
						<td class:warn={r.status === 'Partial'}>{r.status}</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
</Panel>

<style>
	.ok {
		color: var(--cq-ok);
	}
	.bad {
		color: var(--cq-bad);
	}
	.warn {
		color: var(--cq-warn);
	}
	/* Start-truncated: right-to-left so the overflow (and its ellipsis) falls at the start;
	   the path itself is isolated in <bdi> so it still reads left to right. */
	.path-start {
		display: block;
		overflow: hidden;
		white-space: nowrap;
		text-overflow: ellipsis;
		direction: rtl;
		text-align: left;
	}
	.per-condition {
		margin-top: var(--cq-s4);
	}
</style>
