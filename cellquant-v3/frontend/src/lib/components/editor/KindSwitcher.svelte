<script lang="ts">
	/**
	 * Cells | Nuclei | Video ROIs | Tracked. Only the open image's available
	 * kinds are enabled. Choosing one opens the same image in that kind at
	 * once: the store left behind closes and saves in the background, as when
	 * leaving an image, and the status here says where its edits are until
	 * they are on disk (or in the journal, when saving fails).
	 */
	import { get } from 'svelte/store';
	import { KIND_LABELS, VIDEO_ROI_NOTICE, kindButtons, stepKind, switchNotice, type EditorKind } from '$lib/editor/kinds';
	import { editor, saveStates } from '$lib/editor/state';

	/**
	 * `onSwitch` may refuse (the editor page's leave guard: a stroke or a Mask
	 * operation in progress) by answering false; the switcher then says nothing
	 * about the kind it did not leave.
	 */
	let {
		kind,
		onSwitch
	}: { kind: EditorKind; onSwitch: (kind: EditorKind) => void | boolean | Promise<void | boolean> } = $props();

	let available = $derived($editor.info?.available_kinds ?? ['cell']);
	let buttons = $derived(kindButtons(available, kind));
	/** The editable store last switched away from. */
	let left = $state<{ handle: number; label: string } | null>(null);
	let leftNotice = $derived(left ? switchNotice(left.label, $saveStates.get(left.handle)?.state) : null);
	let videoNotice = $derived(kind === 'video' && $editor.info?.kind === 'video' && $editor.viewOnly === null && !$editor.info.preview);

	async function choose(next: EditorKind) {
		if (next === kind || !available.includes(next)) return;
		const s = get(editor);
		const leaving =
			s.handle !== null && s.info && s.info.editable && !s.info.preview
				? { handle: s.handle, label: KIND_LABELS[s.info.kind] }
				: null;
		// Said at once (the switch never waits for a save); taken back if the switch was refused.
		const before = left;
		if (leaving) left = leaving;
		if ((await onSwitch(next)) === false) left = before;
	}

	/** The K / Shift+K shortcut. */
	export function step(dir: 1 | -1) {
		const next = stepKind(available, kind, dir);
		if (next) choose(next);
	}
</script>

<div class="kind-row font-ui" data-cq-control="editor.kind_switcher">
	<div class="kind-switcher" role="group" aria-label="Mask kind (K: next, Shift+K: previous)">
		{#each buttons as b (b.kind)}
			<button
				class="kind-btn"
				class:active={b.active}
				data-kind={b.kind}
				aria-pressed={b.active ? 'true' : 'false'}
				disabled={!b.enabled && !b.active}
				title={b.enabled ? `${b.label} (K / Shift+K)` : `This image has no ${b.label}`}
				onclick={() => choose(b.kind)}
			>
				{b.label}
			</button>
		{/each}
	</div>
	{#if leftNotice}
		<span class="kind-left" role="status" data-testid="kind-left">{leftNotice}</span>
	{/if}
	{#if videoNotice}
		<span class="video-notice" role="note" data-testid="video-roi-notice">{VIDEO_ROI_NOTICE}</span>
	{/if}
</div>

<style>
	.kind-row {
		display: flex;
		align-items: center;
		flex-wrap: wrap;
		gap: 10px;
		padding: 4px 12px;
		background: var(--bg-elevated);
		border-bottom: 1px solid var(--border);
		font-size: 11px;
	}

	.kind-switcher {
		display: inline-flex;
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		overflow: hidden;
	}

	.kind-btn {
		padding: 4px 10px;
		background: transparent;
		border: none;
		border-right: 1px solid var(--border);
		color: var(--text-muted);
		font-size: 11px;
		font-weight: 500;
		cursor: pointer;
	}
	.kind-btn:last-child {
		border-right: none;
	}
	.kind-btn.active {
		color: var(--accent);
		background: var(--accent-soft);
	}
	.kind-btn:disabled {
		opacity: 0.4;
		cursor: not-allowed;
	}
	.kind-btn:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: -2px;
	}

	.kind-left {
		color: var(--text-muted);
	}

	.video-notice {
		color: var(--text);
		padding: 2px 8px;
		border-radius: var(--radius-sm);
		background: var(--warning-soft);
	}
</style>
