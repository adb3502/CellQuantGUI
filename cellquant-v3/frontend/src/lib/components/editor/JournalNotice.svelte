<script lang="ts">
	import { undoRecovery } from '$lib/editor/core';
	import { toEditorError } from '$lib/editor/protocol';
	import { dismissNotice, journalNotices, noteEdited } from '$lib/editor/recovery';
	import { showToast } from '$stores/toast';

	/**
	 * The open image's edit-journal notice: edits recovered at the open (with
	 * "Undo recovered edits" until the next edit), what the journal has to say
	 * (another login's edits, a journal kept aside), and any warning that
	 * edits are not protected against a crash. Text can be selected and
	 * copied; the notice can be dismissed. Nothing for previews.
	 */
	let { handle, onUndone }: { handle: number | null; onUndone?: () => void } = $props();

	let busy = $state(false);
	let s = $derived(handle === null ? undefined : $journalNotices.get(handle));
	let lines = $derived(
		s
			? [
					s.recovered > 0 ? `Recovered ${s.recovered} unsaved edit(s) from the edit journal; they are saved as usual.` : null,
					s.notice,
					s.warning ? (s.untilSaved ? `${s.warning}.` : s.warning) : null
				].filter((l): l is string => !!l)
			: []
	);
	let shown = $derived(!!s && !s.dismissed && lines.length > 0);

	async function undo() {
		if (handle === null || busy) return;
		const h = handle;
		busy = true;
		try {
			const n = await undoRecovery(h);
			noteEdited(h);
			showToast(`Undid ${n} recovered edit(s); Undo brings them back`, 'info');
			onUndone?.();
		} catch (e) {
			showToast(`Could not undo the recovered edits: ${toEditorError(e).message}`, 'error');
		} finally {
			busy = false;
		}
	}
</script>

{#if shown && s}
	<div class="journal-notice font-ui" role="status" data-testid="journal-notice">
		<div class="text">
			{#each lines as line, i (i)}<p>{line}</p>{/each}
		</div>
		<div class="actions">
			{#if s.canUndo && s.recovered > 0}
				<button class="action" type="button" disabled={busy} onclick={undo}>Undo recovered edits</button>
			{/if}
			<button
				class="close"
				type="button"
				aria-label="Dismiss"
				title="Dismiss"
				onclick={() => handle !== null && dismissNotice(handle)}>×</button
			>
		</div>
	</div>
{/if}

<style>
	.journal-notice {
		display: flex;
		align-items: flex-start;
		gap: 12px;
		padding: 8px 12px;
		border-bottom: 1px solid var(--border);
		border-left: 3px solid var(--warning, #d29922);
		background: var(--bg-elevated);
		color: var(--text);
		font-size: 12px;
		line-height: 1.4;
		flex-shrink: 0;
	}

	.text {
		flex: 1;
		min-width: 0;
		user-select: text;
		overflow-wrap: anywhere;
	}

	.text p {
		margin: 0;
	}

	.actions {
		display: flex;
		gap: 6px;
		align-items: center;
		flex-shrink: 0;
	}

	.action,
	.close {
		padding: 4px 8px;
		background: transparent;
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		color: var(--text);
		font-size: 11px;
		cursor: pointer;
	}

	.close {
		border-color: transparent;
		font-size: 14px;
		line-height: 1;
	}

	.action:disabled {
		opacity: 0.5;
		cursor: default;
	}
</style>
