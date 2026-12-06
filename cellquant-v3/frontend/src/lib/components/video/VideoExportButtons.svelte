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
	/* Studio Panels: 21 px buttons on tokens (the links and their downloads are unchanged). */
	.export {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		flex-wrap: wrap;
		font-size: var(--cq-fs-base);
	}
	.label {
		color: var(--cq-faint-aa);
	}
	.btn-export {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: var(--cq-h-control);
		padding: 0 8px;
		border-radius: var(--cq-r-sm);
		color: var(--cq-ink);
		text-decoration: none;
		background: var(--cq-p3);
		white-space: nowrap;
		cursor: default;
	}
	.btn-export:hover {
		background: color-mix(in srgb, var(--cq-p3), var(--cq-ink) 8%);
	}
	.btn-export:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: 1px;
	}
	.btn-export.primary {
		background: var(--cq-accent);
		color: var(--cq-on-accent);
		font-weight: 600;
	}
	.btn-export.primary:hover {
		background: color-mix(in srgb, var(--cq-accent), var(--cq-ink) 14%);
	}
</style>
