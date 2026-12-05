<script lang="ts">
	/**
	 * The title bar's queue chip ("Queue: N jobs" with a 70 px bar) and its popover: each job's
	 * name, stage, progress and Cancel. Shown only while jobs exist.
	 */
	import { X } from 'lucide-svelte';
	import Popover from '$lib/ui/Popover.svelte';
	import { cancelTask } from '$api/client';
	import type { TaskStatusItem } from '$api/types';
	import { jobName } from './status';

	let { jobs, oncancel = cancelTask }: { jobs: TaskStatusItem[]; oncancel?: (id: string) => Promise<unknown> } =
		$props();

	let open = $state(false);
	let cancelling = $state<Set<string>>(new Set());

	const mean = $derived(
		jobs.length ? jobs.reduce((s, j) => s + (j.state === 'running' ? (j.progress ?? 0) : 0), 0) / jobs.length : 0
	);

	function stage(j: TaskStatusItem): string {
		if (j.state === 'queued') return 'Queued';
		if (j.state === 'waiting_gpu') return j.message ?? 'Waiting for GPU';
		return j.message ?? 'Running';
	}

	async function cancel(id: string) {
		cancelling = new Set([...cancelling, id]);
		try {
			await oncancel(id);
		} catch {
			// The next poll shows whether it stopped.
		}
	}
</script>

{#if jobs.length}
	<Popover bind:open label="Jobs" data-testid="queue-chip" class="cq-queue-chip">
		{#snippet trigger()}
			<span class="dot" aria-hidden="true"></span>
			<span>Queue: {jobs.length} {jobs.length === 1 ? 'job' : 'jobs'}</span>
			<span class="bar" aria-hidden="true"><span style="width: {Math.round(mean)}%"></span></span>
		{/snippet}
		<div class="jobs" data-testid="jobs-popover">
			<div class="head">Jobs</div>
			{#each jobs as j (j.task_id)}
				<div class="job">
					<div class="line">
						<span class="name">{jobName(j.kind)}</span>
						<span class="meta">{j.state === 'running' && j.progress != null ? `${Math.round(j.progress)}%` : ''}</span>
						<button
							type="button"
							class="cancel"
							disabled={cancelling.has(j.task_id)}
							aria-label="Cancel {jobName(j.kind)}"
							onclick={() => cancel(j.task_id)}
						>
							<X size={12} aria-hidden="true" /> Cancel
						</button>
					</div>
					<div class="stage">{stage(j)}</div>
					<div class="progress" aria-hidden="true">
						<span style="width: {j.state === 'running' ? Math.round(j.progress ?? 0) : 0}%"></span>
					</div>
				</div>
			{/each}
		</div>
	</Popover>
{/if}

<style>
	:global(.cq-queue-chip) {
		display: inline-flex;
		align-items: center;
		gap: var(--cq-s3);
		height: 22px;
		padding: 0 var(--cq-s3);
		border: 0;
		border-radius: var(--cq-r-sm);
		background: transparent;
		color: var(--cq-muted);
		cursor: default;
		white-space: nowrap;
	}
	:global(.cq-queue-chip:hover),
	:global(.cq-queue-chip[data-state='open']) {
		background: var(--cq-p2);
		color: var(--cq-ink);
	}
	.dot {
		width: 7px;
		height: 7px;
		border-radius: 50%;
		background: var(--cq-accent);
	}
	.bar,
	.progress {
		display: block;
		width: 70px;
		height: 3px;
		border-radius: var(--cq-r);
		background: var(--cq-p3);
		overflow: hidden;
	}
	.bar span,
	.progress span {
		display: block;
		height: 100%;
		background: var(--cq-accent);
	}
	.jobs {
		width: 300px;
		padding: var(--cq-s2) 0;
	}
	.head {
		padding: var(--cq-s2) var(--cq-s5);
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-xs);
	}
	.job {
		padding: var(--cq-s3) var(--cq-s5);
		border-top: 1px solid var(--cq-line-2);
	}
	.line {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
	}
	.name {
		color: var(--cq-ink);
		font-weight: 600;
	}
	.meta {
		margin-left: auto;
		font: var(--cq-fs-mono) var(--cq-font-mono);
		color: var(--cq-muted);
	}
	.cancel {
		display: inline-flex;
		align-items: center;
		gap: 3px;
		height: 20px;
		padding: 0 var(--cq-s3);
		border: 0;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p3);
		color: var(--cq-ink);
		cursor: default;
	}
	.cancel:disabled {
		color: var(--cq-faint);
	}
	.stage {
		margin: 2px 0 4px;
		color: var(--cq-muted);
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.progress {
		width: 100%;
	}
</style>
