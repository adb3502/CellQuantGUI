<script lang="ts" module>
	export const CONFLICT_TEXT =
		'This mask was changed outside the editor (for example re-segmented) since you opened it.';
	/** The engine's own conflict text: the dialog says it already, in other words. */
	const ENGINE_CONFLICT = 'The mask was changed outside the editor since it was opened';
</script>

<script lang="ts">
	/**
	 * Whether the open mask's edits are on disk: "Saved", "Saving…",
	 * "Unsaved changes" or "Not saved — {why}" with Retry. When the mask was
	 * changed outside the editor, asks the person to keep or discard their edits.
	 */
	import ConfirmDialog from '$components/ui/ConfirmDialog.svelte';
	import { resolveConflict, save } from '$lib/editor/core';
	import type { ConflictChoice, SaveEvent } from '$lib/editor/protocol';
	import { editor, saveStates } from '$lib/editor/state';

	/** `onDiscarded` runs after a discard reloaded the mask: the canvas fetches its labels again. */
	let { onDiscarded }: { onDiscarded?: () => void } = $props();

	let handle = $derived($editor.handle);
	let event = $derived<SaveEvent | undefined>(handle === null ? undefined : $saveStates.get(handle));
	let saveState = $derived(event?.state ?? 'clean');
	let busy = $state(false);
	/**
	 * The conflict event the person put off with "Decide later". A newer one
	 * (a failed "Keep my edits", or Ctrl+S while in conflict) asks again.
	 */
	let deferred = $state.raw<SaveEvent | null>(null);

	let label = $derived.by(() => {
		switch (saveState) {
			case 'saving':
				// A large mask takes seconds: how much is written, then the commit.
				if (event?.progress === undefined) return 'Saving…';
				return event.progress >= 100 ? 'Saving… finishing' : `Saving… ${event.progress}%`;
			case 'dirty':
				return 'Unsaved changes';
			case 'error':
			case 'conflict':
				return `Not saved — ${event?.message || 'unknown error'}`;
			default:
				return 'Saved';
		}
	});

	function retry() {
		if (handle === null) return;
		// The outcome arrives as a save event; a failure needs no second report.
		save(handle).catch(() => {});
	}

	async function choose(choice: ConflictChoice) {
		if (handle === null || busy) return;
		busy = true;
		try {
			await resolveConflict(handle, choice);
			if (choice === 'discard') onDiscarded?.();
		} catch {
			// Reported by the save event (for example: the edits cannot be kept).
		} finally {
			busy = false;
		}
	}

	let dialogOpen = $derived(saveState === 'conflict' && !busy && (deferred === null || deferred !== event));
</script>

{#if handle !== null && !$editor.viewOnly}
	<span class="save-indicator font-ui" data-state={saveState} role="status">
		{label}
		{#if saveState === 'error'}
			<button class="retry font-ui" onclick={retry}>Retry</button>
		{:else if saveState === 'conflict' && deferred !== null && deferred === event}
			<button class="retry font-ui" onclick={() => (deferred = null)}>Resolve…</button>
		{/if}
	</span>
{/if}

<ConfirmDialog
	open={dialogOpen}
	title="The mask changed on disk"
	message={CONFLICT_TEXT}
	actions={[
		{ label: 'Keep my edits (overwrite)', variant: 'primary', onclick: () => void choose('overwrite') },
		{ label: 'Discard my edits', variant: 'danger', onclick: () => void choose('discard') },
		{ label: 'Decide later', variant: 'secondary', onclick: () => (deferred = event ?? null) }
	]}
>
	{#snippet body()}
		<p class="dialog-text font-ui">{CONFLICT_TEXT}</p>
		{#if event?.message && event.message !== ENGINE_CONFLICT}
			<p class="dialog-text dialog-why font-ui">{event.message}</p>
		{/if}
		<p class="dialog-text font-ui">Nothing is saved until you choose.</p>
	{/snippet}
</ConfirmDialog>

<style>
	.save-indicator {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		font-size: 11px;
		color: var(--text-muted);
		white-space: nowrap;
		max-width: 360px;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.save-indicator[data-state='dirty'],
	.save-indicator[data-state='saving'] {
		color: var(--text);
	}
	.save-indicator[data-state='error'],
	.save-indicator[data-state='conflict'] {
		color: var(--error);
	}
	.retry {
		padding: 1px 6px;
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		background: transparent;
		color: var(--text);
		font-size: 11px;
		cursor: pointer;
	}
	.dialog-text {
		margin: 0 0 12px;
		font-size: 13px;
		color: var(--text-muted);
		line-height: 1.5;
	}
	.dialog-why {
		color: var(--error);
	}
</style>
