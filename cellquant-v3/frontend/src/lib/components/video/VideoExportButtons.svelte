<script lang="ts">
	/** Downloads for every calculated video table, plus all of them as one ZIP. */
	import { Download, FileText } from 'lucide-svelte';
	import { videoExportAllUrl, videoExportUrl } from '$lib/api/client';

	let { sessionId }: { sessionId: string } = $props();

	const files = [
		{ kind: 'summary', label: 'Per cell', hint: 'Every metric for every cell' },
		{ kind: 'per_video', label: 'Per recording', hint: 'Mean, SEM, median and n of each metric per recording' },
		{ kind: 'per_condition', label: 'Per condition', hint: 'Same, with cells pooled across each condition' },
		{ kind: 'traces', label: 'Traces', hint: 'Raw, background-corrected and ΔF/F₀ for every cell and frame' }
	] as const;
</script>

<div class="export font-ui">
	<a class="btn-export primary" href={videoExportAllUrl(sessionId)} download
		title="ZIP with the per-cell, per-recording, per-condition and per-frame tables as CSV">
		<Download size={14} /> Export all results
	</a>
	<span class="label">or CSV:</span>
	{#each files as f}
		<a class="btn-export" href={videoExportUrl(sessionId, f.kind)} download title={f.hint}>
			<FileText size={13} /> {f.label}
		</a>
	{/each}
</div>

<style>
	.export {
		display: flex;
		align-items: center;
		gap: 8px;
		flex-wrap: wrap;
		font-size: 12px;
	}
	.label {
		color: var(--text-muted);
	}
	.btn-export {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		padding: 6px 12px;
		border: 1px solid var(--border);
		border-radius: var(--radius-md);
		color: var(--text);
		text-decoration: none;
		background: var(--bg-elevated);
	}
	.btn-export:hover {
		background: var(--bg-hover);
		border-color: var(--accent);
	}
	.btn-export.primary {
		background: var(--accent);
		border-color: var(--accent);
		color: #fff;
		font-weight: 600;
	}
	.btn-export.primary:hover {
		filter: brightness(1.08);
	}
</style>
