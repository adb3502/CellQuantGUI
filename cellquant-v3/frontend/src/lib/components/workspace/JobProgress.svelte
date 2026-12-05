<script lang="ts">
	// A job's progress as a dense status row: a 4 px bar, the percentage and the engine's message.
	let {
		progress,
		message = '',
		label = 'Progress',
		'data-testid': testid
	}: {
		/** 0–100. */
		progress: number;
		message?: string;
		label?: string;
		'data-testid'?: string;
	} = $props();

	const pct = $derived(Math.max(0, Math.min(100, Number.isFinite(progress) ? progress : 0)));
</script>

<div class="cq-job" role="status" data-testid={testid}>
	<div class="bar" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)}>
		<span style:width="{pct}%"></span>
	</div>
	<span class="pct">{pct.toFixed(0)}%</span>
	{#if message}<span class="msg" title={message}>{message}</span>{/if}
</div>

<style>
	.cq-job {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		min-height: var(--cq-h-kv);
		padding: 0 8px;
		min-width: 0;
	}
	.bar {
		flex: 0 0 90px;
		height: 4px;
		border-radius: var(--cq-r);
		background: var(--cq-p3);
		overflow: hidden;
	}
	.bar span {
		display: block;
		height: 100%;
		background: var(--cq-accent);
	}
	.pct {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		color: var(--cq-ink);
		flex: none;
	}
	.msg {
		color: var(--cq-muted);
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
</style>
