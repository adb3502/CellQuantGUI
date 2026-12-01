<script lang="ts">
	import { goto } from '$app/navigation';
	import { Lock } from 'lucide-svelte';
	import { projectAccess, experimentPath, pendingScanFolder, scanInProgress } from '$stores/experiment';

	// Scanning again refreshes a read-only window (it does not see the holder's
	// later edits until then) and notices that the project has become writable.
	// Every scan opens a new session that must be configured again, and the
	// experiment page's scan flow is the one place that does that: hand it the folder.
	function tryAgain() {
		const folder = $experimentPath;
		if (folder) $pendingScanFolder = folder;
		void goto('/experiment');
	}
</script>

{#if $projectAccess.readOnly}
	<div class="read-only-banner font-ui" role="status">
		<Lock size={15} />
		<span class="read-only-text">
			{#if $projectAccess.lockedBy}
				Read-only — this project is open in another CellQuant window (<strong>{$projectAccess.lockedBy}</strong>). You can look, but changes are disabled.
			{:else}
				Read-only — this folder cannot be written by this Windows account. You can look, but changes are disabled.
			{/if}
		</span>
		<button class="action font-ui" onclick={tryAgain} disabled={$scanInProgress}>Try again</button>
	</div>
{/if}

<style>
	.read-only-banner {
		display: flex;
		align-items: center;
		gap: 10px;
		padding: 8px 16px;
		font-size: 13px;
		background: var(--warning-soft);
		color: var(--text);
		border-bottom: 1px solid var(--warning);
	}

	.read-only-text {
		flex: 1;
		min-width: 0;
	}

	.read-only-banner :global(svg) {
		color: var(--warning);
		flex-shrink: 0;
	}
	.action {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		padding: 6px 12px;
		border-radius: var(--radius-md);
		font-size: 12px;
		font-weight: 600;
		cursor: pointer;
		background: var(--bg);
		color: var(--text);
		border: 1px solid var(--border);
		flex-shrink: 0;
	}

	.action:hover:not(:disabled) {
		border-color: var(--accent);
		color: var(--accent);
	}

	.action:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}
</style>
